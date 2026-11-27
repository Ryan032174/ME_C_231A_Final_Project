"""Run one closed-loop configuration and plot it against the god's-eye benchmark.

Example:
    python scripts/run_demo.py --level oracle --terminal profile --vis 1e9
    python scripts/run_demo.py --level onboard --terminal stop --vis 4 --rain
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from racing_mpc.benchmark import min_time_lap  # noqa: E402
from racing_mpc.friction import default_field  # noqa: E402
from racing_mpc.info import FrictionBelief  # noqa: E402
from racing_mpc.nmpc import NMPCConfig  # noqa: E402
from racing_mpc.plots import plot_run  # noqa: E402
from racing_mpc.sim import SimConfig, run  # noqa: E402
from racing_mpc.track import load_f1tenth_csv, synthetic_track  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="oracle", choices=["oracle", "map", "onboard", "prob"])
    ap.add_argument("--terminal", default="profile", choices=["none", "profile", "stop"])
    ap.add_argument("--vis", type=float, default=1e9, help="visibility distance [m]")
    ap.add_argument("--rain", action="store_true")
    ap.add_argument("--mu-scale", type=float, default=0.75)
    ap.add_argument("--track", default=None, help="f1tenth_racetracks centerline CSV (optional)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    track = load_f1tenth_csv(a.track) if a.track else synthetic_track()
    fric = default_field(track.L, rain=a.rain)
    ncfg = NMPCConfig(terminal=a.terminal, mu_scale=a.mu_scale)
    res = run(track, fric, FrictionBelief(a.level, d_vis=a.vis), SimConfig(nmpc=ncfg, verbose=True))
    t_fly = res["lap_start_times"][-1] if len(res["lap_start_times"]) >= 2 else 0.0
    bench = min_time_lap(track, fric, ncfg, t_start=t_fly)
    vis_txt = "full" if a.vis > 1e6 else f"{a.vis:g} m"
    tag = f"{a.level}_{a.terminal}_vis{vis_txt.replace(' ', '')}{'_rain' if a.rain else ''}"
    m = dict(res["metrics"], bench_lap_time=bench["lap_time"])
    print(json.dumps(m, indent=2))
    plot_run(res, track, fric, bench, title=f"{a.level} / terminal {a.terminal} / visibility {vis_txt}{' / rain' if a.rain else ''}",
             path=os.path.join(a.out, f"run_{tag}.png"))
    with open(os.path.join(a.out, f"run_{tag}.json"), "w") as fh:
        json.dump(m, fh, indent=2)


if __name__ == "__main__":
    main()
