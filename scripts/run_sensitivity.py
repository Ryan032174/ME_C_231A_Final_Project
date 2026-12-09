"""Sensitivity of the main result to controller settings that were fixed by hand.

    python scripts/run_sensitivity.py --jobs 8
    python scripts/run_sensitivity.py --track ../f1tenth_racetracks/Oschersleben/Oschersleben_centerline.csv

One setting changes at a time from the frozen defaults; every information level runs at 3 m
visibility with rain and the speed-profile terminal set. Variants:
  base          frozen defaults (mu_scale 0.95, N 30 = 15 m horizon, floor 0.4, r_ddelta 0.01)
  cmu_0.90      friction margin c_mu = 0.90
  cmu_1.00      no friction margin
  N20           10 m horizon
  N40           20 m horizon
  floor_0.3     braking floor 0.3 (onboard, prob)
  floor_0.5     braking floor 0.5 (onboard, prob); 0.95 x 0.5 = 0.475 is still below the rain's 0.5
  rdd_0.003     steering-rate penalty 0.003
  rdd_0.03      steering-rate penalty 0.03

Writes <out>/sensitivity_<track>.csv; refuses to overwrite an existing file unless --force.
"""
import argparse
import itertools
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

VARIANTS = {
    "base": ({}, {}),
    "cmu_0.90": ({"mu_scale": 0.90}, {}),
    "cmu_1.00": ({"mu_scale": 1.00}, {}),
    "N20": ({"N": 20}, {}),
    "N40": ({"N": 40}, {}),
    "floor_0.3": ({}, {"mu_floor": 0.3}),
    "floor_0.5": ({}, {"mu_floor": 0.5}),
    "rdd_0.003": ({"r_ddelta": 0.003}, {}),
    "rdd_0.03": ({"r_ddelta": 0.03}, {}),
}


def one(args):
    variant, level, vis, track_csv = args
    ncfg_kw, belief_kw = VARIANTS[variant]
    track = get_track(track_csv)
    fric = default_field(track.L, rain=True, scenario="braking_rain", track=track)
    ncfg = replace(DynNMPCConfig(terminal="profile"), **ncfg_kw)
    sim = SimConfig(nmpc=ncfg, v0=3.0, t_max=20.0 + 2 * track.L / 3.0)
    res = run(track, fric, FrictionBelief(level, d_vis=vis, **belief_kw), sim)
    m = dict(res["metrics"], variant=variant, level=level, d_vis=vis, finished=res["finished"],
             dnf_reason=res["dnf_reason"] or "", track=track.name)
    print(f"{track.name:12s} {variant:10s} {level:8s} lap={m['lap_time']:.2f} exits={m['n_track_exit']} "
          f"{'' if res['finished'] else 'DNF ' + m['dnf_reason']}", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--levels", nargs="+", default=["oracle", "map", "onboard", "prob"])
    ap.add_argument("--vis", type=float, default=3.0)
    ap.add_argument("--track", default="", help="f1tenth_racetracks *_centerline.csv (default: synthetic)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/robustness")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"sensitivity_{get_track(a.track).name}.csv")
    if os.path.exists(path) and not a.force:
        sys.exit(f"{path} exists; use --force or another --out")
    grid = list(itertools.product(a.variants, a.levels, [a.vis], [a.track]))
    with Pool(a.jobs) as pool:
        rows = pool.map(one, grid)
    df = pd.DataFrame(rows)
    df.loc[~df["finished"], "lap_time"] = np.nan
    df.to_csv(path, index=False)
    print(df.pivot_table(index="variant", columns="level", values="lap_time").round(2).to_string())
    print(path)


if __name__ == "__main__":
    main()
