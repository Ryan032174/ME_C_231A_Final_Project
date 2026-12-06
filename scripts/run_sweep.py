"""Sweep visibility x information level x terminal formulation (parallel over CPU cores).

Example (reduced grid, ~36 runs):
    python scripts/run_sweep.py --rain --vis 3 8 1e9 --jobs 4
Writes results/sweep.csv and results/sweep_<metric>.png.
"""
import argparse
import itertools
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from racing_mpc.benchmark import min_time_lap, min_time_lap_dyn  # noqa: E402
from racing_mpc.friction import default_field  # noqa: E402
from racing_mpc.info import FrictionBelief  # noqa: E402
from racing_mpc.nmpc import NMPCConfig  # noqa: E402
from racing_mpc.nmpc_dyn import DynNMPCConfig  # noqa: E402
from racing_mpc.plots import plot_sweep  # noqa: E402
from racing_mpc.sim import SimConfig, run  # noqa: E402
from racing_mpc.runio import save_run  # noqa: E402
from racing_mpc.track import load_f1tenth_csv, synthetic_track  # noqa: E402


def make_cfg(model, terminal, mu_scale):
    if model == "dyn":
        return DynNMPCConfig(terminal=terminal, mu_scale=0.95 if mu_scale is None else mu_scale)
    return NMPCConfig(terminal=terminal, mu_scale=0.75 if mu_scale is None else mu_scale)


def get_track(track_csv):
    if not track_csv:
        return synthetic_track()
    name = os.path.basename(track_csv).replace("_centerline.csv", "")
    return load_f1tenth_csv(track_csv, name=name)


def one(args):
    level, terminal, vis, rain, mu_scale, model, scenario, sigma_max, sigma_rate, track_csv, save_dir = args
    track = get_track(track_csv)
    fric = default_field(track.L, rain=rain, scenario=scenario, track=track)
    ncfg = make_cfg(model, terminal, mu_scale)
    res = run(track, fric, FrictionBelief(level, d_vis=vis, sigma_max=sigma_max, sigma_rate=sigma_rate), SimConfig(nmpc=ncfg, v0=3.0, t_max=20.0 + 2 * track.L / 3.0))
    m = dict(res["metrics"], level=level, terminal=terminal, d_vis=vis, rain=rain, mu_scale=ncfg.mu_scale,
             model=model, scenario=scenario, sigma_max=sigma_max, sigma_rate=sigma_rate, finished=res["finished"],
             dnf_reason=res["dnf_reason"] or "",
             t_fly=res["lap_start_times"][-1] if len(res["lap_start_times"]) >= 2 else np.nan)
    if save_dir:  # same file name and title as run_demo.py, so export_replay.py --all picks it up
        vis_txt = "full" if vis > 1e6 else f"{vis:g}m"
        tag = f"{track.name}_{model}_{level}_{terminal}_vis{vis_txt}{'_rain' if rain else ''}"
        save_run(os.path.join(save_dir, f"run_{tag}.npz"), res, track, fric, vis, ncfg.ds,
                 title=f"{track.name} / {model} / {level} / terminal {terminal} / visibility {vis_txt}")
    print(f"{level:8s} {terminal:8s} vis={vis:<6g} lap={m['lap_time']:.2f} exits={m['n_track_exit']} "
          f"fails={m['n_solver_fail']}", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", default=["oracle", "map", "onboard", "prob"])
    ap.add_argument("--terminals", nargs="+", default=["none", "stop", "profile"])
    ap.add_argument("--vis", nargs="+", type=float, default=[3.0, 8.0, 1e9])
    ap.add_argument("--rain", action="store_true")
    ap.add_argument("--model", default="dyn", choices=["kin", "dyn"])
    ap.add_argument("--mu-scale", type=float, default=None, help="default 0.75 (kin) / 0.95 (dyn)")
    ap.add_argument("--scenario", default="braking_rain", choices=["baseline", "braking_rain"])
    ap.add_argument("--sigma-max", nargs="+", type=float, default=[0.4],
                    help="prob level: cap on sigma beyond the frontier (several values = extra sweep axis)")
    ap.add_argument("--sigma-rate", nargs="+", type=float, default=[0.10],
                    help="prob level: sigma growth per metre beyond the frontier")
    ap.add_argument("--track", default="", help="f1tenth_racetracks *_centerline.csv (default: synthetic)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save-runs", nargs="?", const="results", default=None, metavar="DIR",
                    help="also save every run as DIR/run_*.npz for the replay viewers (default DIR: results); "
                         "replaces a saved run with the same settings")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if a.save_runs:
        os.makedirs(a.save_runs, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)

    grid = list(itertools.product(a.levels, a.terminals, a.vis, [a.rain], [a.mu_scale], [a.model], [a.scenario], a.sigma_max, a.sigma_rate, [a.track], [a.save_runs]))
    with Pool(a.jobs) as pool:
        rows = pool.map(one, grid)
    df = pd.DataFrame(rows)
    df["vis_label"] = df["d_vis"].map(lambda v: "full" if v > 1e6 else f"{v:g} m")
    track = get_track(a.track)
    # benchmark starts its flying lap at the median flying-lap start time of the runs (rain is time-varying)
    t_fly = float(np.nanmedian(df["t_fly"]))
    bfun = min_time_lap_dyn if a.model == "dyn" else min_time_lap
    bench = bfun(track, default_field(track.L, rain=a.rain, scenario=a.scenario, track=track),
                 make_cfg(a.model, "profile", a.mu_scale), t_start=t_fly)
    df["bench_lap_time"] = bench["lap_time"]
    tag = f"{(get_track(a.track).name + '_') if a.track else ''}{a.model}_{a.scenario}{'_rain' if a.rain else ''}{a.tag}"
    df.to_csv(os.path.join(a.out, f"sweep_{tag}.csv"), index=False)
    for metric, lab, b in (("lap_time", "flying lap time [s]", bench["lap_time"]),
                           ("frac_past_peak", "fraction of steps with slip past the tire peak", None),
                           ("n_track_exit", "steps with car outside track", None)):
        d = df.copy()
        if metric == "lap_time":
            d.loc[~d["finished"], metric] = np.nan
        plot_sweep(d, os.path.join(a.out, f"sweep_{tag}_{metric}.png"), metric, lab, b)
    print(df.drop(columns=["vis_label"]).to_string())


if __name__ == "__main__":
    main()
