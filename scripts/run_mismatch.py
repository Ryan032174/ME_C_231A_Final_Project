"""Plant-model mismatch: the NMPC keeps its nominal model while the plant changes.

    python scripts/run_mismatch.py --jobs 4
    python scripts/run_mismatch.py --track ../f1tenth_racetracks/Oschersleben/Oschersleben_centerline.csv

Cases (plant only; the NMPC always uses the nominal VehicleParams):
  nominal       no mismatch
  tire_soft     Pacejka stiffness B -15%   (less cornering stiffness than modelled)
  tire_stiff    Pacejka stiffness B +15%
  mass          m +10%, Iz unchanged       (payload near the axles; m and Iz scaled together cancel)
  delay         one control period (50 ms) between solve and actuation
  delay_comp    same delay, NMPC solves from the state predicted through the queued commands
  delay2_comp   two periods (100 ms), compensated
  kin_model     kinematic NMPC on the dynamic plant (structural model mismatch)

Writes <out>/mismatch_<track>.csv. Refuses to overwrite an existing file unless --force.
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
from racing_mpc.plant import VehicleParams  # noqa: E402
from racing_mpc.sim import SimConfig, run  # noqa: E402
from scripts.run_sweep import get_track, make_cfg  # noqa: E402

NOM = VehicleParams()
CASES = {
    "nominal": dict(plant=NOM),
    "tire_soft": dict(plant=replace(NOM, B=NOM.B * 0.85)),
    "tire_stiff": dict(plant=replace(NOM, B=NOM.B * 1.15)),
    "mass": dict(plant=replace(NOM, m=NOM.m * 1.10)),  # Iz unchanged: scaling both would cancel exactly
    "delay": dict(plant=NOM, delay=1),
    "delay_comp": dict(plant=NOM, delay=1, comp=True),
    "delay2_comp": dict(plant=NOM, delay=2, comp=True),
    "kin_model": dict(plant=NOM, model="kin"),
}


def one(args):
    case, level, terminal, vis, rain, track_csv = args
    spec = CASES[case]
    track = get_track(track_csv)
    fric = default_field(track.L, rain=rain, scenario="braking_rain", track=track)
    model = spec.get("model", "dyn")
    ncfg = make_cfg(model, terminal, None)
    sim = SimConfig(nmpc=ncfg, v0=3.0, t_max=20.0 + 2 * track.L / 3.0, input_delay=spec.get("delay", 0),
                    delay_comp=spec.get("comp", False))
    res = run(track, fric, FrictionBelief(level, d_vis=vis), sim, vp=NOM, plant_vp=spec["plant"])
    m = dict(res["metrics"], case=case, level=level, terminal=terminal, d_vis=vis, rain=rain, model=model,
             mu_scale=ncfg.mu_scale, finished=res["finished"], dnf_reason=res["dnf_reason"] or "",
             track=track.name)
    print(f"{case:10s} {level:8s} lap={m['lap_time']:.2f} exits={m['n_track_exit']} "
          f"fails={m['n_solver_fail']} {'' if res['finished'] else 'DNF ' + m['dnf_reason']}", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    ap.add_argument("--levels", nargs="+", default=["oracle", "onboard"])
    ap.add_argument("--terminal", default="profile", choices=["none", "profile", "stop"])
    ap.add_argument("--vis", type=float, default=3.0)
    ap.add_argument("--no-rain", action="store_true")
    ap.add_argument("--track", default="", help="f1tenth_racetracks *_centerline.csv (default: synthetic)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/mismatch")
    ap.add_argument("--force", action="store_true", help="overwrite an existing CSV")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"mismatch_{get_track(a.track).name}.csv")
    if os.path.exists(path) and not a.force:
        sys.exit(f"{path} exists; use --force or another --out")
    grid = list(itertools.product(a.cases, a.levels, [a.terminal], [a.vis], [not a.no_rain], [a.track]))
    with Pool(a.jobs) as pool:
        rows = pool.map(one, grid)
    df = pd.DataFrame(rows)
    df.loc[~df["finished"], "lap_time"] = np.nan
    df.to_csv(path, index=False)
    cols = ["case", "level", "lap_time", "n_track_exit", "n_solver_fail", "max_abs_ey", "finished"]
    print(df[[c for c in cols if c in df]].to_string(index=False))
    print(path)


if __name__ == "__main__":
    main()
