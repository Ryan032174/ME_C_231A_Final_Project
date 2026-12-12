"""Save / load a closed-loop run for replay (results/run_*.npz).

The file is self-contained: track geometry, friction-field parameters, the closed-loop log,
and the MPC's predicted trajectory at every step (already converted to x, y).
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict

import numpy as np

from .friction import FrictionField, Patch, RainFront
from .track import Track


def _git_hash():
    """Commit of the code that produced a run (None outside a git checkout)."""
    import subprocess
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True,
                              timeout=5, cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or None
    except Exception:  # no git or not a checkout: the run is still saved
        return None


def save_run(path, res, track: Track, fric: FrictionField, d_vis: float, ds: float, title: str = "",
             config: dict | None = None):
    """config: settings that produced the run (level, terminal, model, NMPC config, belief, ...), stored in meta
    together with the git commit and the library versions."""
    log = res["log"]
    n = len(log["t"])
    preds = res["pred"][:n]
    N1 = max(len(X[0]) for _, X in preds) if preds else 0
    pred_xy = np.full((n, 2, N1), np.nan, np.float32)
    for i, (_, X) in enumerate(preds):
        s_nodes = log["s"][i] + ds * np.arange(X.shape[1])
        px, py = track.from_frenet(s_nodes, X[0])
        pred_xy[i, 0, :X.shape[1]], pred_xy[i, 1, :X.shape[1]] = px, py
    fric_d = dict(L=fric.L, mu_dry=fric.mu_dry, edge=fric.edge,
                  patches=[asdict(p) for p in fric.patches],
                  rain=asdict(fric.rain) if fric.rain is not None else None)
    (lx, ly), (rx, ry) = track.edges()
    meta = dict(title=title, d_vis=float(d_vis), ds=float(ds), track=track.name,
                lap_times=[float(x) for x in res["lap_times"]], dnf_reason=res.get("dnf_reason"),
                fric=fric_d)
    import casadi
    meta["config"] = dict(config or {}, git=_git_hash(), numpy=np.__version__, casadi=casadi.__version__)
    arrays = {f"log_{k}": np.asarray(v) for k, v in log.items() if np.asarray(v).dtype != object}
    np.savez_compressed(path, meta=json.dumps(meta, default=float), pred_xy=pred_xy,
                        track_s=track.s, track_x=track.x, track_y=track.y, track_L=track.L,
                        edge_l=np.vstack([lx, ly]), edge_r=np.vstack([rx, ry]), **arrays)
    return path


def load_run(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    fd = meta["fric"]
    fric = FrictionField(L=fd["L"], mu_dry=fd["mu_dry"], edge=fd["edge"],
                         patches=[Patch(**p) for p in fd["patches"]],
                         rain=RainFront(**fd["rain"]) if fd["rain"] else None)
    log = {k[4:]: z[k] for k in z.files if k.startswith("log_")}
    return dict(meta=meta, fric=fric, log=log, pred_xy=z["pred_xy"],
                track=dict(s=z["track_s"], x=z["track_x"], y=z["track_y"], L=float(z["track_L"]),
                           edge_l=z["edge_l"], edge_r=z["edge_r"]))
