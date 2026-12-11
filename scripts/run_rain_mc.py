"""Paired, two-lap Monte Carlo experiment for the probabilistic friction belief."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from racing_mpc.friction import _overlap, default_field
from racing_mpc.info import FrictionBelief, LEVELS
from racing_mpc.nmpc_dyn import DynNMPCConfig
from racing_mpc.plant import VehicleParams
from racing_mpc.sim import SimConfig, run
from scripts.run_sweep import get_track


def sample_field(base, seed, trial, jitter_frac, factor_range):
    """Perturb the braking rain, holding the track, static map and rain growth fixed."""
    rng = np.random.default_rng([seed, trial])
    front = base.rain
    for _ in range(1000):
        start = (front.s_start + rng.uniform(-jitter_frac, jitter_frac) * base.L) % base.L
        # Keep the dry map identical across trials. Exclude overlap across the lap seam too.
        if not any(_overlap(start, start + front.length, p.s0, p.s1, base.L, gap=base.edge)
                   for p in base.patches):
            factor = rng.uniform(*factor_range)
            return replace(base, rain=replace(front, s_start=start, factor=factor))
    raise ValueError("No admissible rain start sampled. Increase --jitter-frac for this track.")


def unseen_counts(log, cfg, belief, field):
    """Check the unscaled stage friction bound against hidden truth at the solve time."""
    offsets = (np.arange(cfg.N) + 0.5) * cfg.ds
    offsets = offsets[offsets > belief.d_vis]
    if not offsets.size:
        return 0, 0
    misses = 0
    for s, t, felt in zip(log["s"], log["t"], log["mu_true"]):
        s = s % field.L
        points = s + offsets
        bound = belief.stage_mu(points, s, t, field, felt)
        misses += np.count_nonzero(bound > field.mu(points, t) + 1e-9)
    return int(misses), int(len(log["t"]) * offsets.size)


def trial_metrics(result, track, vehicle_width):
    log = result["log"]
    ey, s = log["ey"], log["s"]
    side_width = np.where(ey >= 0, track.width_left(s), track.width_right(s))
    excursion = np.abs(ey) + vehicle_width / 2 - side_width
    reason = result["dnf_reason"]
    return dict(
        steps=len(s), exit_steps=int(np.count_nonzero(excursion > 0)),
        max_excursion_m=float(max(0, np.max(excursion))),
        finished=result["finished"], dnf=reason is not None,
        timeout=not result["finished"] and reason is None, dnf_reason=reason or "",
        flying_lap_s=result["lap_times"][1] if result["finished"] else np.nan,
        solver_failures=result["metrics"]["n_solver_fail"],
    )


def run_trial(trial, args):
    track = get_track(args.track)
    base = default_field(track.L, track=track, scenario="braking_rain")
    field = sample_field(base, args.seed, trial, args.jitter_frac, args.factor_range)
    cfg = DynNMPCConfig(terminal=args.terminal)
    sim = SimConfig(nmpc=cfg, n_laps=2, v0=3.0, t_max=20.0 + 2 * track.L / 3.0)
    vehicle = VehicleParams()
    rows = []
    for label in args.levels:
        level = "prob" if label == "gaussian" else label
        belief = FrictionBelief(level, d_vis=args.vis,
                                p_rain=0.0 if label == "gaussian" else args.p_rain,
                                wet_factor=args.wet_factor, z=-ndtri(args.epsilon),
                                mixture_in_stage=args.mixture_in_stage)
        result = run(track, field, belief, sim, vp=vehicle)
        misses, queries = unseen_counts(result["log"], cfg, belief, field)
        row = dict(track=track.name, trial=trial, seed=args.seed, level=label,
                   model=cfg.model, terminal=cfg.terminal, visibility_m=args.vis,
                   jitter_frac=args.jitter_frac, factor_low=args.factor_range[0],
                   factor_high=args.factor_range[1], rain_start_m=field.rain.s_start,
                   rain_length_m=field.rain.length, rain_factor=field.rain.factor,
                   p_rain=belief.p_rain if level == "prob" else np.nan,
                   wet_factor=belief.wet_factor if level == "prob" else np.nan,
                   epsilon=args.epsilon if level == "prob" else np.nan,
                   unseen_misses=misses, unseen_queries=queries,
                   **trial_metrics(result, track, vehicle.width))
        rows.append(row)
        print(f"{track.name} trial {trial + 1} {label}: {row['exit_steps']} exit steps, "
              f"{misses}/{queries} unseen misses, finished={row['finished']}", flush=True)
    return rows


def summarize(trials):
    rows = []
    for level, group in trials.groupby("level", sort=False):
        n = len(group)
        row = dict(track=group.track.iloc[0], level=level, trials=n, finishes=int(group.finished.sum()),
                   timeouts=int(group.timeout.sum()), mean_finished_flying_lap_s=group.flying_lap_s.mean(),
                   mean_exit_step_fraction=(group.exit_steps / group.steps).mean(),
                   max_excursion_m=group.max_excursion_m.max(),
                   solver_failures=int(group.solver_failures.sum()))
        for event, occurred in (("track_exit", group.exit_steps > 0), ("dnf", group.dnf)):
            count = int(occurred.sum())
            ci = binomtest(count, n).proportion_ci(confidence_level=0.95, method="exact")
            row.update({f"{event}_trials": count, f"{event}_rate": count / n,
                        f"{event}_95lo": ci.low, f"{event}_95hi": ci.high})
        # Each placement has one vote. Stages and repeated observations within a run are correlated.
        row["mean_unseen_miss_rate"] = (group.unseen_misses / group.unseen_queries.replace(0, np.nan)).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=5, help="independent placements per strategy")
    ap.add_argument("--seed", type=int, default=231)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--levels", nargs="+", choices=(*LEVELS, "gaussian"), default=["map", "gaussian", "prob"])
    ap.add_argument("--track", help="F1TENTH centerline CSV (default: synthetic)")
    ap.add_argument("--terminal", choices=["none", "profile", "stop"], default="profile")
    ap.add_argument("--vis", type=float, default=3.0, help="visibility [m]")
    ap.add_argument("--p-rain", type=float, default=FrictionBelief.p_rain)
    ap.add_argument("--mixture-in-stage", action="store_true",
                    help="also use the mixture quantile for the stage (tire-model) friction")
    ap.add_argument("--wet-factor", type=float, default=FrictionBelief.wet_factor)
    ap.add_argument("--epsilon", type=float, default=ndtr(-FrictionBelief.z), help="lower-tail risk per stage")
    ap.add_argument("--jitter-frac", type=float, default=0.05,
                    help="rain-start offset uniform within +/- this fraction of the lap (0.5: whole lap)")
    ap.add_argument("--factor-range", type=float, nargs=2, default=(0.45, 0.55),
                    metavar=("LOW", "HIGH"), help="uniform rain multipliers (use equal values for fixed strength)")
    ap.add_argument("--out", type=Path, default=Path("results/rain_mc"))
    ap.add_argument("--force", action="store_true", help="overwrite existing trials.csv/summary.csv in --out")
    args = ap.parse_args()
    if min(args.trials, args.jobs) < 1 or args.seed < 0 or len(set(args.levels)) != len(args.levels):
        ap.error("Provide positive trial/job counts, a nonnegative seed and distinct levels.")
    if not (0 < args.epsilon < 0.5 and 0 <= args.p_rain <= 1 and 0 < args.wet_factor <= 1):
        ap.error("Require 0 < epsilon < 0.5, 0 <= p-rain <= 1 and 0 < wet-factor <= 1.")
    if not (args.vis >= 0 and 0 <= args.jitter_frac <= 0.5 and 0 < args.factor_range[0] <= args.factor_range[1] <= 1):
        ap.error("Check visibility, jitter fraction [0, 0.5] and ordered rain multipliers in (0, 1].")
    if (args.out / "summary.csv").exists() and not args.force:
        ap.error(f"{args.out / 'summary.csv'} exists; pass --force to overwrite it or choose another --out")

    worker = partial(run_trial, args=args)
    if args.jobs == 1:
        batches = list(map(worker, range(args.trials)))
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, args.trials)) as pool:
            batches = list(pool.map(worker, range(args.trials)))
    trials = pd.DataFrame([row for batch in batches for row in batch])
    summary = summarize(trials)
    args.out.mkdir(parents=True, exist_ok=True)
    trials.to_csv(args.out / "trials.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
