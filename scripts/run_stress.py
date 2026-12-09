"""Stress tests: break the assumptions behind the guarantees on purpose, and test one design fix.

    python scripts/run_stress.py --jobs 8
    python scripts/run_stress.py --track ../f1tenth_racetracks/Oschersleben/Oschersleben_centerline.csv

All at 3 m visibility (unless noted), rain on, speed-profile terminal set. Cases:
  base            frozen defaults
  rain_0.35       rain factor 0.35 instead of 0.5: rain friction below onboard's c_mu x floor (0.38), so A2 fails
  rain_0.30       rain factor 0.30
  bias_1.15       the surface sensor overestimates friction within sight by 15% (no longer perfect)
  bias_1.30       ... by 30%
  prob_mean       prob with the mixture mean in the stages (best estimate in the tire model), quantile kept for braking
  prob_mean_vis0  the same at 0 m visibility
  delay3_comp     150 ms actuation delay with delay compensation
  onboard_floor   onboard planning the stages beyond sight with the braking floor too (instead of felt friction)
  onboard_floor_bias_1.15   ... with the 15% sensor overestimate
  rain_0.30_fast_oracle     rain 0.30, oracle broadcasting every 50 ms instead of 1 s

Writes <out>/stress_<track>.csv; refuses to overwrite an existing file unless --force.
"""
import argparse
import os
import sys
from dataclasses import replace
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from racing_mpc.friction import default_field  # noqa: E402
from racing_mpc.info import FrictionBelief  # noqa: E402
from racing_mpc.nmpc_dyn import DynNMPCConfig  # noqa: E402
from racing_mpc.sim import SimConfig, run  # noqa: E402
from scripts.run_sweep import get_track  # noqa: E402

LEVELS3 = ("oracle", "onboard", "prob")
CASES = {
    "base": dict(levels=LEVELS3),
    "rain_0.35": dict(levels=LEVELS3, rain=0.35),
    "rain_0.30": dict(levels=LEVELS3, rain=0.30),
    "bias_1.15": dict(levels=LEVELS3, belief=dict(seen_bias=1.15)),
    "bias_1.30": dict(levels=LEVELS3, belief=dict(seen_bias=1.30)),
    "prob_mean": dict(levels=("prob",), belief=dict(stage_mode="mean")),
    "prob_mean_vis0": dict(levels=("prob",), belief=dict(stage_mode="mean"), vis=0.0),
    "delay3_comp": dict(levels=("oracle", "onboard"), sim=dict(input_delay=3, delay_comp=True)),
    "onboard_floor": dict(levels=("onboard",), belief=dict(onboard_stage="floor")),
    "onboard_floor_bias_1.15": dict(levels=("onboard",), belief=dict(onboard_stage="floor", seen_bias=1.15)),
    "rain_0.30_fast_oracle": dict(levels=("oracle",), rain=0.30, belief=dict(oracle_period=0.05)),
}


def one(args):
    case, level, track_csv = args
    spec = CASES[case]
    track = get_track(track_csv)
    fric = default_field(track.L, rain=True, scenario="braking_rain", track=track)
    if "rain" in spec:
        fric = replace(fric, rain=replace(fric.rain, factor=spec["rain"]))
    vis = spec.get("vis", 3.0)
    sim = SimConfig(nmpc=DynNMPCConfig(terminal="profile"), v0=3.0, t_max=20.0 + 2 * track.L / 3.0,
                    **spec.get("sim", {}))
    res = run(track, fric, FrictionBelief(level, d_vis=vis, **spec.get("belief", {})), sim)
    m = dict(res["metrics"], case=case, level=level, d_vis=vis, finished=res["finished"],
             dnf_reason=res["dnf_reason"] or "", track=track.name,
             max_slack_term=float(np.max(res["log"]["slack_term"])))
    print(f"{track.name:12s} {case:14s} {level:8s} lap={m['lap_time']:.2f} exits={m['n_track_exit']} "
          f"fails={m['n_solver_fail']} {'' if res['finished'] else 'DNF ' + m['dnf_reason']}", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    ap.add_argument("--track", default="", help="f1tenth_racetracks *_centerline.csv (default: synthetic)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/robustness")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"stress_{get_track(a.track).name}.csv")
    if os.path.exists(path) and not a.force:
        sys.exit(f"{path} exists; use --force or another --out")
    grid = [(c, lv, a.track) for c in a.cases for lv in CASES[c]["levels"]]
    with Pool(a.jobs) as pool:
        rows = pool.map(one, grid)
    df = pd.DataFrame(rows)
    df.loc[~df["finished"], "lap_time"] = np.nan
    df.to_csv(path, index=False)
    print(df.pivot_table(index="case", columns="level", values="lap_time").round(2).to_string())
    print(path)


if __name__ == "__main__":
    main()
