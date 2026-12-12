"""LMPC learning run: seed laps with the speed-profile NMPC, then LMPC laps.

Example:
    python scripts/run_lmpc.py --laps 8            # dry: lap times should fall toward the benchmark
    python scripts/run_lmpc.py --laps 8 --rain-lap 5   # rain arrives on lap 5: stored laps no longer safe
"""
import argparse
from dataclasses import asdict
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from racing_mpc.benchmark import min_time_lap_dyn  # noqa: E402
from racing_mpc.friction import FrictionField, default_field  # noqa: E402
from racing_mpc.info import FrictionBelief  # noqa: E402
from racing_mpc.nmpc_dyn import DynNMPCConfig  # noqa: E402
from racing_mpc.runio import save_run  # noqa: E402
from racing_mpc.plots import plot_lmpc  # noqa: E402
from racing_mpc.sim import SimConfig, run  # noqa: E402
from racing_mpc.track import synthetic_track  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--laps", type=int, default=8)
    ap.add_argument("--level", default="oracle", choices=["oracle", "map", "onboard", "prob"])
    ap.add_argument("--vis", type=float, default=1e9)
    ap.add_argument("--rain-lap", type=int, default=0, help="lap index (1-based) when rain starts; 0 = dry")
    ap.add_argument("--cap", action="store_true", help="add the info-aware terminal speed cap to LMPC")
    ap.add_argument("--filter", action="store_true", help="condition-aware safe set (drop laps driven on higher friction)")
    ap.add_argument("--with-nmpc", action="store_true",
                    help="also drive the same laps with the speed-profile NMPC on the same friction, saved as <tag>__nmpc.npz "
                         "(an LMPC-vs-NMPC scene in the 3D replay)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--force", action="store_true", help="overwrite existing lmpc_* files with the same name")
    a = ap.parse_args()
    if a.rain_lap == 1 or a.rain_lap < 0:
        ap.error("--rain-lap must be 0 (dry) or at least 2: the rain is switched on when a lap ends")
    if a.rain_lap > a.laps:
        ap.error("--rain-lap is after the last lap, so the run would stay dry")
    os.makedirs(a.out, exist_ok=True)
    vis_tag = "" if a.vis > 1e6 else f"_vis{a.vis:g}m"  # full visibility keeps the original name
    tag = (f"lmpc_{a.level}{vis_tag}_laps{a.laps}{f'_rain{a.rain_lap}' if a.rain_lap else ''}"
           f"{'_cap' if a.cap else ''}{'_filter' if a.filter else ''}")
    legacy = tag.replace(vis_tag, "", 1) if vis_tag else tag  # runs saved before the visibility was in the name
    for t in {tag, legacy}:
        if os.path.exists(os.path.join(a.out, f"{t}.npz")) and not a.force:
            note = "" if t == tag else " (a run saved before the visibility was in the file name, or a full-visibility run)"
            sys.exit(f"{os.path.join(a.out, t + '.npz')} exists{note}; use --out to write elsewhere, or --force to run anyway")

    track = synthetic_track()
    fric: FrictionField = default_field(track.L, rain=False)
    if a.rain_lap:
        wet = default_field(track.L, rain=True, scenario="braking_rain")
        fric.rain = wet.rain
        fric.rain.t_start = 1e9  # set once the rain lap begins (below)
    cfg = DynNMPCConfig(terminal="lmpc", lmpc_profile_cap=a.cap, ss_filter=a.filter)
    scfg = SimConfig(nmpc=cfg, n_laps=a.laps, t_max=40.0 * a.laps, v0=3.0, verbose=True)

    t_rain = {}

    def on_lap(k, t):  # k laps completed at time t
        if a.rain_lap and k + 1 == a.rain_lap:
            t_rain["t"] = t
            fric.rain.t_start = t - 3.0  # rain almost fully developed as the lap starts, complete before the car reaches it
            print(f"--- rain on from lap {a.rain_lap} (t = {t:.2f} s)")

    res = run(track, fric, FrictionBelief(a.level, d_vis=a.vis), scfg, on_lap=on_lap)
    bench = min_time_lap_dyn(track, default_field(track.L, rain=False), cfg)
    bench_wet = min_time_lap_dyn(track, fric, cfg, t_start=t_rain["t"])["lap_time"] if t_rain else None
    out = dict(lap_times=res["lap_times"], bench_dry=bench["lap_time"], bench_wet=bench_wet, metrics=res["metrics"])
    with open(os.path.join(a.out, f"{tag}.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))
    save_run(os.path.join(a.out, f"{tag}.npz"), res, track, fric, a.vis, cfg.ds, title=f"LMPC / {a.level} / {tag}",
             config=dict(script="run_lmpc", level=a.level, laps=a.laps, rain_lap=a.rain_lap, nmpc=asdict(cfg)))
    if a.with_nmpc:  # same track, friction (rain onset already fixed by the LMPC run) and number of laps
        ncfg = DynNMPCConfig(terminal="profile")
        res_n = run(track, fric, FrictionBelief(a.level, d_vis=a.vis),
                    SimConfig(nmpc=ncfg, n_laps=a.laps, t_max=40.0 * a.laps, v0=3.0, verbose=True))
        save_run(os.path.join(a.out, f"{tag}__nmpc.npz"), res_n, track, fric, a.vis, ncfg.ds,
                 title=f"NMPC / {a.level} / speed-profile terminal set, same laps as {tag}",
                 config=dict(script="run_lmpc", level=a.level, laps=a.laps, rain_lap=a.rain_lap, nmpc=asdict(ncfg)))
        print(f"NMPC laps: {[round(float(x), 2) for x in res_n['lap_times']]}")
    plot_lmpc(res, bench["lap_time"], cfg.seed_laps, a.rain_lap, os.path.join(a.out, f"{tag}.png"), bench_wet)


if __name__ == "__main__":
    main()
