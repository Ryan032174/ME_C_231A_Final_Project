"""Run one closed-loop configuration and plot it against the god's-eye benchmark.

Example:
    python scripts/run_demo.py --level oracle --terminal profile --vis 1e9
    python scripts/run_demo.py --level onboard --terminal stop --vis 4 --rain
"""
import argparse
from dataclasses import asdict
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from racing_mpc.benchmark import min_time_lap, min_time_lap_dyn  # noqa: E402
from racing_mpc.friction import default_field  # noqa: E402
from racing_mpc.info import FrictionBelief  # noqa: E402
from racing_mpc.nmpc import NMPCConfig  # noqa: E402
from racing_mpc.nmpc_dyn import DynNMPCConfig  # noqa: E402
from racing_mpc.plant import Plant  # noqa: E402
from racing_mpc.runio import save_run  # noqa: E402
from racing_mpc.plots import plot_run  # noqa: E402
from racing_mpc.sim import SimConfig, run  # noqa: E402
from racing_mpc.track import load_f1tenth_csv, synthetic_track  # noqa: E402


def make_cfg(model, terminal, mu_scale):
    if model == "dyn":
        return DynNMPCConfig(terminal=terminal, mu_scale=0.95 if mu_scale is None else mu_scale)
    return NMPCConfig(terminal=terminal, mu_scale=0.75 if mu_scale is None else mu_scale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="oracle", choices=["oracle", "map", "onboard", "prob"])
    ap.add_argument("--terminal", default="profile", choices=["none", "profile", "stop"])
    ap.add_argument("--vis", type=float, default=1e9, help="visibility distance [m]")
    ap.add_argument("--rain", action="store_true")
    ap.add_argument("--model", default="dyn", choices=["kin", "dyn"])
    ap.add_argument("--mu-scale", type=float, default=None, help="default 0.75 (kin) / 0.95 (dyn)")
    ap.add_argument("--scenario", default="braking_rain", choices=["baseline", "braking_rain"])
    ap.add_argument("--track", default=None, help="f1tenth_racetracks centerline CSV (optional)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--force", action="store_true", help="overwrite an existing run file with the same name")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    if a.track:
        track = load_f1tenth_csv(a.track, name=os.path.basename(a.track).replace("_centerline.csv", ""))
    else:
        track = synthetic_track()
    vis_txt = "full" if a.vis > 1e6 else f"{a.vis:g} m"
    tag = f"{track.name}_{a.model}_{a.level}_{a.terminal}_vis{vis_txt.replace(' ', '')}{'_rain' if a.rain else ''}"
    if a.mu_scale is not None and abs(a.mu_scale - (0.95 if a.model == "dyn" else 0.75)) > 1e-9:
        tag += f"_cmu{a.mu_scale:g}"
    if a.scenario != "braking_rain":
        tag += f"_{a.scenario}"
    if os.path.exists(os.path.join(a.out, f"run_{tag}.npz")) and not a.force:
        sys.exit(f"{os.path.join(a.out, f'run_{tag}.npz')} exists; pass --force to overwrite it or --out to write elsewhere")
    fric = default_field(track.L, rain=a.rain, scenario=a.scenario, track=track)
    ncfg = make_cfg(a.model, a.terminal, a.mu_scale)
    res = run(track, fric, FrictionBelief(a.level, d_vis=a.vis), SimConfig(nmpc=ncfg, verbose=True, v0=3.0, t_max=20.0 + 2 * track.L / 3.0))
    t_fly = res["lap_start_times"][-1] if len(res["lap_start_times"]) >= 2 else 0.0
    bench = (min_time_lap_dyn if a.model == "dyn" else min_time_lap)(track, fric, ncfg, t_start=t_fly)
    m = dict(res["metrics"], bench_lap_time=bench["lap_time"])
    print(json.dumps(m, indent=2))
    plot_run(res, track, fric, bench, title=f"{a.model} model / {a.level} / terminal {a.terminal} / visibility {vis_txt}{' / rain' if a.rain else ''}",
             path=os.path.join(a.out, f"run_{tag}.png"), alpha_peak=Plant().peak_slip())
    save_run(os.path.join(a.out, f"run_{tag}.npz"), res, track, fric, a.vis, ncfg.ds,
             title=f"{track.name} / {a.model} / {a.level} / terminal {a.terminal} / visibility {vis_txt}",
             config=dict(script="run_demo", level=a.level, terminal=a.terminal, model=a.model, scenario=a.scenario,
                         rain=a.rain, nmpc=asdict(ncfg)))
    with open(os.path.join(a.out, f"run_{tag}.json"), "w") as fh:
        json.dump(m, fh, indent=2)


if __name__ == "__main__":
    main()
