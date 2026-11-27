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

from racing_mpc.benchmark import min_time_lap  # noqa: E402
from racing_mpc.friction import default_field  # noqa: E402
from racing_mpc.info import FrictionBelief  # noqa: E402
from racing_mpc.nmpc import NMPCConfig  # noqa: E402
from racing_mpc.plots import plot_sweep  # noqa: E402
from racing_mpc.sim import SimConfig, run  # noqa: E402
from racing_mpc.track import synthetic_track  # noqa: E402


def one(args):
    level, terminal, vis, rain, mu_scale = args
    track = synthetic_track()
    fric = default_field(track.L, rain=rain)
    ncfg = NMPCConfig(terminal=terminal, mu_scale=mu_scale)
    res = run(track, fric, FrictionBelief(level, d_vis=vis), SimConfig(nmpc=ncfg))
    m = dict(res["metrics"], level=level, terminal=terminal, d_vis=vis, rain=rain, mu_scale=mu_scale,
             finished=res["finished"])
    print(f"{level:8s} {terminal:8s} vis={vis:<6g} lap={m['lap_time']:.2f} exits={m['n_track_exit']} "
          f"fails={m['n_solver_fail']}", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", default=["oracle", "map", "onboard", "prob"])
    ap.add_argument("--terminals", nargs="+", default=["none", "stop", "profile"])
    ap.add_argument("--vis", nargs="+", type=float, default=[3.0, 8.0, 1e9])
    ap.add_argument("--rain", action="store_true")
    ap.add_argument("--mu-scale", type=float, default=0.75)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    grid = list(itertools.product(a.levels, a.terminals, a.vis, [a.rain], [a.mu_scale]))
    with Pool(a.jobs) as pool:
        rows = pool.map(one, grid)
    df = pd.DataFrame(rows)
    df["vis_label"] = df["d_vis"].map(lambda v: "full" if v > 1e6 else f"{v:g} m")
    track = synthetic_track()
    bench = min_time_lap(track, default_field(track.L, rain=a.rain), NMPCConfig(mu_scale=a.mu_scale))
    df["bench_lap_time"] = bench["lap_time"]
    df.to_csv(os.path.join(a.out, "sweep.csv"), index=False)
    for metric, lab, b in (("lap_time", "flying lap time [s]", bench["lap_time"]),
                           ("frac_axle_sat", "fraction of steps with a saturated axle", None),
                           ("n_track_exit", "steps with car outside track", None)):
        d = df.copy()
        if metric == "lap_time":
            d.loc[~d["finished"], metric] = np.nan
        plot_sweep(d, os.path.join(a.out, f"sweep_{metric}.png"), metric, lab, b)
    print(df.drop(columns=["vis_label"]).to_string())


if __name__ == "__main__":
    main()
