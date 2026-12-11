"""Export saved runs for the 3D viewer (viewer/replay.html).

    python scripts/export_replay.py --all
        every results/run_*.npz, grouped into scenes (same track, model, terminal set, visibility
        and rain; one car per information level), written to results/replays/. Also scenes that
        compare terminal sets (same belief and visibility) or visibilities (same belief and terminal
        set), dynamic vs kinematic NMPC, and LMPC vs NMPC (run_lmpc.py --with-nmpc), whenever two
        or more runs differ in only that setting. --tracks and --kinds limit what is made. The viewer picks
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
TERM_COLORS = {"none": "#e8692c", "profile": "#2b7de0", "stop": "#2fa36b", "lmpc": "#9b59d0"}
VIS_COLORS = ["#9b59d0", "#e8692c", "#2fa36b", "#2b7de0", "#c9a227"]   # shortest visibility first
MODEL_COLORS = {"dyn": "#2b7de0", "kin": "#e8692c"}
CTRL_COLORS = {"LMPC": "#2fa36b", "NMPC": "#2b7de0"}
KINDS = ("beliefs", "terminals", "visibility", "models", "controllers")
FALLBACK = ["#2b7de0", "#e8692c"]


def _r(a, d=3):
    return [round(float(x), d) for x in np.asarray(a).ravel()]


def _run_dict(R, k, name=None, color=None):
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
        name=name or level, color=color or COLORS.get(level, FALLBACK[k % 2]), title=meta["title"],
        d_vis=float(min(R.d_vis, 1e4)), ds=float(meta["ds"]),
        lap_times=_r(meta["lap_times"]), dnf=meta.get("dnf_reason"),
        t=_r(log["t"]), s=_r(log["s"]), X=_r(log["X"]), Y=_r(log["Y"]), yaw=_r(R.yaw, 4),
        v=_r(log["v"], 2), delta=_r(log["delta"], 4), pitch=_r(R.pitch - dv.PITCH, 4), roll=_r(R.roll, 4),
        mu=_r(log["mu_true"], 2), beta=_r(log["beta"], 3),
        pred=_r(np.where(np.isfinite(pred), pred, 0.0)), predN=int(pred.shape[2]),
        fog_assumed=_r(fog_assumed, 2), fog_actual=_r(fog_actual, 2))


FORMAT, VERSION = "racing-mpc-replay", 1
LMPC_NAME = re.compile(r"^lmpc_(?P<level>oracle|map|onboard|prob)(?:_vis[0-9.e+-]+m)?_laps(?P<laps>\d+)(?P<rest>(?:_[A-Za-z0-9]+)*?)(?P<nmpc>__nmpc)?\.npz$")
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


def export(paths, title=None, names=None, colors=None):
    """names/colors: optional per-run car labels and colours (default: the information level)"""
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
        runs=[_run_dict(R, k, (names or [None] * len(runs))[k], (colors or [None] * len(runs))[k])
              for k, R in enumerate(runs)])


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


def _vis_value(v):
    """file-name visibility ('0m', '3m', 'full') -> metres, for sorting"""
    return float("inf") if v == "full" else float(v.rstrip("m"))


def _track_of(path):
    """track name stored in a run file (LMPC file names don't carry it)"""
    try:
        with np.load(path, allow_pickle=False) as z:
            return json.loads(str(z["meta"])).get("track") or "synthetic"
    except Exception as e:  # unreadable file: say so instead of silently labelling it
        print(f"warning: cannot read the track name from {path} ({e}); assuming synthetic", file=sys.stderr)
        return "synthetic"


def _scenes(results, tracks=None, kinds=KINDS):
    """Scenes from results/run_*.npz, each comparing one thing with everything else equal:
      beliefs    - one car per information level (same track, terminal set, visibility, rain)
      terminals  - one car per terminal set (same belief and visibility)
      visibility - one car per visibility (same belief and terminal set)
      models     - one car per prediction model, dynamic vs kinematic NMPC (everything else equal)
      controllers- LMPC vs the speed-profile NMPC on the same laps (scripts/run_lmpc.py --with-nmpc)
    All but the first are made only when at least two runs differ in that one setting
    (an LMPC run without its NMPC partner is shown on its own)."""
    runs = []
    for path in sorted(glob.glob(os.path.join(results, "run_*.npz"))):
        m = NAME.match(os.path.basename(path))
        if not m:
            print(f"skip {os.path.basename(path)} (old or unrecognised file name)")
            continue
        if tracks and m["track"] not in tracks:
            continue
        runs.append(dict(m.groupdict(), rain=m["rain"] or "", path=path))
    order = {"oracle": 0, "map": 1, "onboard": 2, "prob": 3}
    t_order = {"none": 0, "profile": 1, "stop": 2, "lmpc": 3}
    vis = lambda v: "full" if v == "full" else v.replace("m", " m")
    rain = lambda r: " · rain" if r else ""
    specs = [  # kind, key of the scene, label, car name, sort key, minimum cars
        ("beliefs", lambda r: f"{r['track']}_{r['model']}_{r['term']}_vis{r['vis']}{r['rain']}",
         lambda r: f"{r['track']} · visibility {r['vis']}{rain(r['rain'])} · terminal {r['term']}",
         lambda r: r["level"], lambda r: order[r["level"]], 1),
        ("terminals", lambda r: f"{r['track']}_{r['model']}_{r['level']}_vis{r['vis']}{r['rain']}_terminals",
         lambda r: f"{r['track']} · visibility {r['vis']}{rain(r['rain'])} · {r['level']} · terminal sets compared",
         lambda r: f"terminal {r['term']}", lambda r: t_order[r["term"]], 2),
        ("visibility", lambda r: f"{r['track']}_{r['model']}_{r['level']}_{r['term']}{r['rain']}_visibility",
         lambda r: f"{r['track']}{rain(r['rain'])} · {r['level']} · terminal {r['term']} · visibilities compared",
         lambda r: f"visibility {vis(r['vis'])}", lambda r: _vis_value(r["vis"]), 2),
        ("models", lambda r: f"{r['track']}_{r['level']}_{r['term']}_vis{r['vis']}{r['rain']}_models",
         lambda r: f"{r['track']} · visibility {r['vis']}{rain(r['rain'])} · {r['level']} · terminal {r['term']} · prediction models compared",
         lambda r: "dynamic model" if r["model"] == "dyn" else "kinematic model", lambda r: r["model"] != "dyn", 2),
    ]
    specs = [sp for sp in specs if sp[0] in kinds]
    scenes = []
    for kind, key_fn, label_fn, name_fn, sort_fn, least in specs:
        groups = {}
        for r in runs:
            groups.setdefault(key_fn(r), []).append(r)
        for key, members in sorted(groups.items()):
            if len(members) < least:
                continue
            members.sort(key=sort_fn)
            if kind == "beliefs":
                colors = [None] * len(members)
            elif kind == "terminals":
                colors = [TERM_COLORS.get(r["term"], FALLBACK[0]) for r in members]
            elif kind == "models":
                colors = [MODEL_COLORS.get(r["model"], FALLBACK[0]) for r in members]
            else:
                colors = [VIS_COLORS[k % len(VIS_COLORS)] for k in range(len(members))]
            scenes.append(dict(key=key, kind=kind, label=label_fn(members[0]), track=members[0]["track"],
                               paths=[r["path"] for r in members], names=[name_fn(r) for r in members],
                               colors=colors, cars=[r["level"] if kind == "beliefs" else name_fn(r) for r in members]))
    if "controllers" in kinds:
        for path in sorted(glob.glob(os.path.join(results, "lmpc_*.npz"))):
            m = LMPC_NAME.match(os.path.basename(path))
            if not m or m["nmpc"]:
                continue
            track = _track_of(path)
            if tracks and track not in tracks:
                continue
            stem = os.path.basename(path)[:-4]
            partner = os.path.join(results, stem + "__nmpc.npz")
            rain_lap = next((w[4:] for w in m["rest"].split("_") if w.startswith("rain")), "")
            label = (f"{track} · LMPC{' vs NMPC' if os.path.isfile(partner) else ''} · {m['level']} · {m['laps']} laps"
                     f"{f' · rain from lap {rain_lap}' if rain_lap else ' · dry'}")
            paths, names = [path], ["LMPC"]
            if os.path.isfile(partner):
                paths.append(partner); names.append("NMPC")
            scenes.append(dict(key=stem, kind="controllers", label=label, track=track, paths=paths, names=names,
                               colors=[CTRL_COLORS[n] for n in names], cars=names))
    return scenes


def export_all(results="results", tracks=None, kinds=KINDS, runs=None):
    """Group results/run_*.npz into scenes and write results/replays/<scene>.js plus index.js.
    The .js wrapping lets the viewer load them from disk (browsers block fetch() on file://)."""
    out_dir = os.path.join(results, "replays")
    os.makedirs(out_dir, exist_ok=True)
    index, scenery = [], {}
    for sc in _scenes(runs or results, tracks, kinds):  # runs: read run files from another folder
        key, track = sc["key"], sc["track"]
        names = None if sc["kind"] == "beliefs" else sc["names"]
        colors = None if sc["kind"] == "beliefs" else sc["colors"]
        try:
            data = export(sc["paths"], names=names, colors=colors)
        except SystemExit as err:
            print(f"skip scene {key}: {err}")
            continue
        data["title"] = sc["label"]
        with open(os.path.join(out_dir, key + ".js"), "w") as fh:
            fh.write("(window.REPLAY_SCENES = window.REPLAY_SCENES || {})[" + json.dumps(key) + "] = ")
            json.dump(data, fh, separators=(",", ":"))
            fh.write(";\n")
        if track not in scenery:
            scenery[track] = _scenery(results, out_dir, track, data["track"])
        entry = dict(key=key, title=data["title"], cars=sc["cars"], compare=sc["kind"])
        if scenery[track]:
            entry["scenery"] = track
        index.append(entry)
        print(f"{key}: {', '.join(sc['cars'])}")
    with open(os.path.join(out_dir, "index.js"), "w") as fh:
        fh.write("window.REPLAY_INDEX = " + json.dumps(index, indent=1) + ";\n")
    print(f"{len(index)} scenes -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", help="one run file (omit with --all)")
    ap.add_argument("--all", action="store_true", help="export every results/run_*.npz as scenes for the viewer")
    ap.add_argument("--runs", default=None,
                    help="with --all: read run_*.npz from this folder (e.g. results/final/runs); "
                         "scenes still go to <results>/replays, where the viewer looks")
    ap.add_argument("--results", default="results")
    ap.add_argument("--tracks", nargs="+", default=None, help="with --all: only these tracks (keeps the files small)")
    ap.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS,
                    help="with --all: which comparisons to make (default: all)")
    ap.add_argument("--compare", default=None, help="a second run on the same track, shown as a second car")
    ap.add_argument("--title", default=None, help="scene name shown in the viewer")
    ap.add_argument("--out", default=None, help="default: results/replay_<run name>.json")
    a = ap.parse_args()
    if a.all:
        export_all(a.results, a.tracks, a.kinds, a.runs)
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
