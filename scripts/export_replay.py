"""Export saved runs for the 3D viewer (viewer/replay.html).

    python scripts/export_replay.py --all
        every results/run_*.npz, grouped into scenes (same track, model, terminal set, visibility
        and rain; one car per information level), written to results/replays/. The viewer picks
        these up by itself: open viewer/replay.html and choose a scene. Rerun after new runs.
        If results/osm/<Track>.json exists (scripts/fetch_osm.py), the track's real surroundings
        from OpenStreetMap are added as results/replays/scenery_<Track>.js.

    python scripts/export_replay.py results/run_A.npz --compare results/run_B.npz --out my_replay.json
        a single scene as a .json file, for sharing; load it with "Add replay file" in the viewer.

Reads the .npz files written by run_demo.py; changes nothing in them. Uses numpy only.
"""
import argparse
import base64
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

import driver_view as dv  # noqa: E402  (same camera signals as the 2D driver's-eye view)
import osm_scenery  # noqa: E402

COLORS = {"map": "#e8692c", "oracle": "#2b7de0", "onboard": "#2fa36b", "prob": "#9b59d0"}
FALLBACK = ["#2b7de0", "#e8692c"]


def _r(a, d=3):
    return [round(float(x), d) for x in np.asarray(a).ravel()]


def _run_dict(R, k):
    log, meta = R.log, R.meta
    n = len(log["t"])
    pred = R.r["pred_xy"]                                   # (n, 2, N+1)
    fog_assumed, fog_actual = [], []
    if R.belief is not None and R.d_vis < 1e6:
        for i in range(n):
            s_car, t = log["s"][i], log["t"][i]
            s_f = s_car + R.d_vis + 2.0
            fog_assumed.append(float(R.belief.stage_mu([s_f], s_car, t, R.fric, log["mu_true"][i])[0]))
            fog_actual.append(float(R.fric.mu(s_f, t)))
    level = R.belief.level if R.belief is not None else f"run {k + 1}"
    return dict(
        name=level, color=COLORS.get(level, FALLBACK[k % 2]), title=meta["title"],
        d_vis=float(min(R.d_vis, 1e4)), ds=float(meta["ds"]),
        lap_times=_r(meta["lap_times"]), dnf=meta.get("dnf_reason"),
        t=_r(log["t"]), s=_r(log["s"]), X=_r(log["X"]), Y=_r(log["Y"]), yaw=_r(R.yaw, 4),
        v=_r(log["v"], 2), delta=_r(log["delta"], 4), pitch=_r(R.pitch - dv.PITCH, 4), roll=_r(R.roll, 4),
        mu=_r(log["mu_true"], 2), beta=_r(log["beta"], 3),
        pred=_r(np.where(np.isfinite(pred), pred, 0.0)), predN=int(pred.shape[2]),
        fog_assumed=_r(fog_assumed, 2), fog_actual=_r(fog_actual, 2))


FORMAT, VERSION = "racing-mpc-replay", 1
NAME = re.compile(r"^run_(?P<track>.+)_(?P<model>dyn|kin)_(?P<level>oracle|map|onboard|prob)_(?P<term>none|profile|stop|lmpc)"
                  r"_vis(?P<vis>[^_]+?)(?P<rain>_rain)?\.npz$")


def _load(path):
    if not os.path.isfile(path):
        raise SystemExit(f"error: {path} does not exist")
    if not path.endswith(".npz"):
        raise SystemExit(f"error: {path} is not a .npz run file")
    try:
        R = dv.Run(path, 0)
    except Exception as err:                      # not written by runio.save_run, or truncated
        raise SystemExit(f"error: {path} is not a saved run ({type(err).__name__}: {err})")
    if len(R.log["t"]) < 2 or R.r["pred_xy"].shape[0] != len(R.log["t"]):
        raise SystemExit(f"error: {path} has an empty or inconsistent log")
    return R


def export(paths, title=None):
    runs = [_load(p) for p in paths]
    for p, R in zip(paths[1:], runs[1:]):         # the road and friction come from the first run
        if abs(R.tr["L"] - runs[0].tr["L"]) > 1e-6 or R.meta["fric"] != runs[0].meta["fric"]:
            raise SystemExit(f"error: {p} is on a different track or friction scenario than {paths[0]}")
    R0 = runs[0]
    tr, fric = R0.tr, R0.fric
    step = max(1, int(round(0.25 / (tr["s"][1] - tr["s"][0]))))
    idx = np.arange(0, len(tr["s"]), step)
    s = tr["s"][idx]
    t_end = max(float(R.log["t"][-1]) for R in runs)
    tg = np.arange(0.0, t_end + 0.5, 0.5)
    grid = np.stack([np.clip(fric.mu(s, t), 0, 1) for t in tg])     # true friction over (time, arc length)
    return dict(
        format=FORMAT, version=VERSION,
        title=title or " vs ".join(R.meta["title"] for R in runs),
        L=float(tr["L"]), mu_dry=float(fric.mu_dry), rain=fric.rain is not None,
        track=dict(s=_r(s), x=_r(tr["x"][idx]), y=_r(tr["y"][idx]),
                   lx=_r(tr["edge_l"][0][idx]), ly=_r(tr["edge_l"][1][idx]),
                   rx=_r(tr["edge_r"][0][idx]), ry=_r(tr["edge_r"][1][idx])),
        mu_grid=dict(dt=0.5, nt=len(tg), ns=len(s),
                     b64=base64.b64encode(np.round(grid * 100).astype(np.uint8).tobytes()).decode()),
        runs=[_run_dict(R, k) for k, R in enumerate(runs)])


def _scenery(results, out_dir, track, tr):
    """real surroundings from results/osm/<track>.json (scripts/fetch_osm.py), if present"""
    path = osm_scenery.find(results, track)
    if not path:
        return False
    try:
        sc = osm_scenery.build({k: np.asarray(v) for k, v in tr.items()}, path)
    except Exception as err:                      # a broken download must not stop the export
        print(f"scenery {track}: skipped ({type(err).__name__}: {err})")
        return False
    if not sc:
        print(f"scenery {track}: no highway=raceway in {path}; generic scenery")
        return False
    if sc.get("fit_failed"):
        print(f"scenery {track}: the OSM circuit does not match this track (fit error {sc.get('rms')} m); generic scenery")
        return False
    with open(os.path.join(out_dir, f"scenery_{track}.js"), "w") as fh:
        fh.write("(window.REPLAY_SCENERY = window.REPLAY_SCENERY || {})[" + json.dumps(track) + "] = ")
        json.dump(sc, fh, separators=(",", ":"))
        fh.write(";\n")
    print(f"scenery {track}: {len(sc['buildings'])} buildings, {len(sc['areas'])} areas, {len(sc['roads'])} roads "
          f"(scale 1:{sc['scale']:.1f}, fit error {sc['fit_rms_m']} m)")
    return True


def export_all(results="results"):
    """Group results/run_*.npz into scenes and write results/replays/<scene>.js plus index.js.
    The .js wrapping lets the viewer load them from disk (browsers block fetch() on file://)."""
    groups = {}
    for path in sorted(glob.glob(os.path.join(results, "run_*.npz"))):
        m = NAME.match(os.path.basename(path))
        if not m:
            print(f"skip {os.path.basename(path)} (old or unrecognised file name)")
            continue
        key = f"{m['track']}_{m['model']}_{m['term']}_vis{m['vis']}{m['rain'] or ''}"
        label = f"{m['track']} · visibility {m['vis']}{' · rain' if m['rain'] else ''} · terminal {m['term']}"
        groups.setdefault(key, [label, [], m["track"]])[1].append((m["level"], path))
    out_dir = os.path.join(results, "replays")
    os.makedirs(out_dir, exist_ok=True)
    order = {"oracle": 0, "map": 1, "onboard": 2, "prob": 3}
    index, scenery = [], {}
    for key, (label, members, track) in sorted(groups.items()):
        members.sort(key=lambda lp: order[lp[0]])
        try:
            data = export([p for _, p in members])
        except SystemExit as err:
            print(f"skip scene {key}: {err}")
            continue
        data["title"] = label
        with open(os.path.join(out_dir, key + ".js"), "w") as fh:
            fh.write("(window.REPLAY_SCENES = window.REPLAY_SCENES || {})[" + json.dumps(key) + "] = ")
            json.dump(data, fh, separators=(",", ":"))
            fh.write(";\n")
        if track not in scenery:
            scenery[track] = _scenery(results, out_dir, track, data["track"])
        entry = dict(key=key, title=data["title"], cars=[lv for lv, _ in members])
        if scenery[track]:
            entry["scenery"] = track
        index.append(entry)
        print(f"{key}: {', '.join(lv for lv, _ in members)}")
    with open(os.path.join(out_dir, "index.js"), "w") as fh:
        fh.write("window.REPLAY_INDEX = " + json.dumps(index, indent=1) + ";\n")
    print(f"{len(index)} scenes -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", help="one run file (omit with --all)")
    ap.add_argument("--all", action="store_true", help="export every results/run_*.npz as scenes for the viewer")
    ap.add_argument("--results", default="results")
    ap.add_argument("--compare", default=None, help="a second run on the same track, shown as a second car")
    ap.add_argument("--title", default=None, help="scene name shown in the viewer")
    ap.add_argument("--out", default=None, help="default: results/replay_<run name>.json")
    a = ap.parse_args()
    if a.all:
        export_all(a.results)
        return
    if not a.run:
        ap.error("give a run file, or --all")
    paths = [a.run] + ([a.compare] if a.compare else [])
    data = export(paths, a.title)
    out = a.out or os.path.join(a.results, "replay_" + os.path.splitext(os.path.basename(a.run))[0].removeprefix("run_") + ".json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fh:
        json.dump(data, fh, separators=(",", ":"))
    print(f"{out}  ({os.path.getsize(out) // 1024} KB)")


if __name__ == "__main__":
    main()