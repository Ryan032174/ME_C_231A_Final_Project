"""Replay a saved closed-loop run as an animation (MP4 or GIF), or step through it.

    python scripts/run_demo.py --level map --vis 3 --rain          # writes results/run_*.npz
    python scripts/replay.py results/run_synthetic_dyn_map_profile_vis3m_rain.npz
    python scripts/replay.py <run.npz> --out lap.gif --lap 2 --follow
    python scripts/replay.py <run.npz> --frame 412                 # one still frame (PNG) for debugging

Map: track surface coloured by friction at that instant (rain grows), the car and its trail,
the MPC's predicted trajectory, and the visibility frontier. Side panels: speed with the
terminal speed cap, friction under the car, and slip angle relative to the tire peak.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402

from racing_mpc.plant import Plant  # noqa: E402
from racing_mpc.plots import SERIES, TEXT2  # noqa: E402
from racing_mpc.runio import load_run  # noqa: E402

MU_CMAP = LinearSegmentedColormap.from_list("mu", ["#1757ac", "#6aabf1", "#cce3fd", "#f2f2f2"])  # wet -> dry
MU_NORM = Normalize(0.3, 1.0)


def build(run, args):
    log, tr, fric, meta = run["log"], run["track"], run["fric"], run["meta"]
    t = log["t"]
    n = len(t)
    lap_starts = np.concatenate([[0.0], np.cumsum(meta["lap_times"])])
    if args.lap:
        a = lap_starts[args.lap - 1] if args.lap - 1 < len(lap_starts) else t[-1]
        b = lap_starts[args.lap] if args.lap < len(lap_starts) else t[-1] + 1
        idx = np.where((t >= a) & (t < b))[0]
    else:
        idx = np.arange(n)
    frames = idx[:: args.stride]

    # track surface as quads between the edges
    L_e, R_e = tr["edge_l"], tr["edge_r"]
    m = L_e.shape[1]
    quads = [np.array([L_e[:, i], L_e[:, (i + 1) % m], R_e[:, (i + 1) % m], R_e[:, i]]) for i in range(m)]
    s_mid = (tr["s"] + 0.5 * (tr["s"][1] - tr["s"][0])) % tr["L"]

    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1], hspace=0.5, wspace=0.18)
    ax = fig.add_subplot(gs[:, 0])
    surf = PolyCollection(quads, cmap=MU_CMAP, norm=MU_NORM, edgecolors="face", linewidths=0.4, zorder=0)
    surf.set_array(fric.mu(s_mid, t[frames[0]]))
    ax.add_collection(surf)
    ax.plot(*L_e, color=TEXT2, lw=0.8)
    ax.plot(*R_e, color=TEXT2, lw=0.8)
    cb = fig.colorbar(surf, ax=ax, orientation="horizontal", shrink=0.55, pad=0.06)
    cb.set_label("friction μ (rain shows up as it falls)")
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    pad = 1.5
    ax.set_xlim(min(L_e[0].min(), R_e[0].min()) - pad, max(L_e[0].max(), R_e[0].max()) + pad)
    ax.set_ylim(min(L_e[1].min(), R_e[1].min()) - pad, max(L_e[1].max(), R_e[1].max()) + pad)

    trail, = ax.plot([], [], color=SERIES[0], lw=1.5, alpha=0.6, zorder=3)
    plan, = ax.plot([], [], color=SERIES[1], lw=2.0, zorder=4, label="MPC predicted path")
    frontier, = ax.plot([], [], color=SERIES[7], lw=2.5, zorder=4, label="visibility frontier")
    car = ax.scatter([], [], s=60, color=SERIES[0], edgecolors="white", linewidths=1.5, zorder=5,
                     label="car")
    head, = ax.plot([], [], color=SERIES[0], lw=2.5, zorder=5)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.0), fontsize=8, ncol=3)
    info = ax.text(0.01, 0.01, "", transform=ax.transAxes, fontsize=9, family="monospace",
                   va="bottom", bbox=dict(fc="white", ec="none", alpha=0.85))
    fig.suptitle(meta.get("title") or "closed-loop replay", x=0.06, ha="left", fontsize=11)

    # side panels: full time series + moving cursor
    tt = t[idx]
    a1 = fig.add_subplot(gs[0, 1])
    a1.plot(tt, log["v"][idx], color=SERIES[0], label="speed")
    if "vN_max" in log:
        a1.plot(tt, np.minimum(log["vN_max"][idx], 12), color=SERIES[2], lw=1, label="terminal cap")
    a1.set_ylabel("m/s"); a1.set_ylim(0, 11.5); a1.legend(fontsize=7, loc="lower right", ncol=2)
    a2 = fig.add_subplot(gs[1, 1], sharex=a1)
    a2.plot(tt, log["mu_true"][idx], color=SERIES[0], label="true μ under car")
    a2.plot(tt, log["mu_stage0"][idx], color=SERIES[1], lw=1.2, label="μ the MPC uses now")
    a2.set_ylabel("μ"); a2.set_ylim(0, 1.1); a2.legend(fontsize=7, loc="lower right", ncol=2)
    a3 = fig.add_subplot(gs[2, 1], sharex=a1)
    if "alpha_f" in log:
        pk = Plant().peak_slip()
        a3.plot(tt, np.maximum(np.abs(log["alpha_f"][idx]), np.abs(log["alpha_r"][idx])) / pk, color=SERIES[0])
        a3.axhline(1.0, color=TEXT2, ls="--", lw=1)
        a3.set_ylabel("|slip| / peak"); a3.set_ylim(0, 1.6)
    a3.set_xlabel("time [s]")
    cursors = [a.axvline(tt[0], color=TEXT2, lw=1) for a in (a1, a2, a3)]

    X, Y = log["X"], log["Y"]
    d_vis = meta["d_vis"]
    ds_tr = tr["s"][1] - tr["s"][0]
    trail_n = int(2.0 / max(np.median(np.diff(t)), 1e-3))

    def draw(i):
        ti = t[i]
        surf.set_array(fric.mu(s_mid, ti))
        j0 = max(0, i - trail_n)
        trail.set_data(X[j0:i + 1], Y[j0:i + 1])
        px, py = run["pred_xy"][i]
        plan.set_data(px, py)
        car.set_offsets([[X[i], Y[i]]])
        k = max(i - 1, 0)
        hx, hy = X[i] - X[k], Y[i] - Y[k]
        nrm = np.hypot(hx, hy) or 1.0
        head.set_data([X[i], X[i] + 0.8 * hx / nrm], [Y[i], Y[i] + 0.8 * hy / nrm])
        if d_vis < 1e6:
            j = int(round(((log["s"][i] + d_vis) % tr["L"]) / ds_tr)) % m
            frontier.set_data([L_e[0, j], R_e[0, j]], [L_e[1, j], R_e[1, j]])
        lap = int(np.searchsorted(np.concatenate([[0.0], np.cumsum(meta["lap_times"])]), ti, side="right"))
        status = "LMPC" if log.get("lmpc") is not None and bool(log["lmpc"][i]) else ""
        ok = "" if bool(log["ok"][i]) else "  SOLVER FAIL"
        info.set_text(f"t = {ti:5.2f} s   lap {lap}\nv = {log['v'][i]:4.1f} m/s   μ = {log['mu_true'][i]:.2f}"
                      f"\nvis = {'full' if d_vis > 1e6 else f'{d_vis:g} m'}  {status}{ok}")
        for c in cursors:
            c.set_xdata([ti, ti])
        if args.follow:
            w = args.window
            ax.set_xlim(X[i] - w, X[i] + w)
            ax.set_ylim(Y[i] - 0.6 * w, Y[i] + 0.6 * w)
        return surf, trail, plan, car, head, frontier, info, *cursors

    return fig, draw, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="results/run_*.npz written by run_demo.py / run_lmpc.py")
    ap.add_argument("--out", default=None, help=".mp4 or .gif (default: next to the run file, .mp4)")
    ap.add_argument("--lap", type=int, default=0, help="replay only this lap (1-based); 0 = everything")
    ap.add_argument("--stride", type=int, default=1, help="use every k-th control step")
    ap.add_argument("--fps", type=int, default=20, help="20 fps with stride 1 = real time (dt = 0.05 s)")
    ap.add_argument("--follow", action="store_true", help="camera follows the car")
    ap.add_argument("--window", type=float, default=12.0, help="half-width of the follow window [m]")
    ap.add_argument("--frame", type=int, default=None, help="save a single frame (log index) as PNG")
    a = ap.parse_args()

    run = load_run(a.run)
    fig, draw, frames = build(run, a)
    base = os.path.splitext(a.run)[0]
    if a.frame is not None:
        draw(a.frame)
        out = a.out or f"{base}_frame{a.frame}.png"
        fig.savefig(out, dpi=130, bbox_inches="tight")
    else:
        out = a.out or f"{base}.mp4"
        anim = FuncAnimation(fig, draw, frames=frames, blit=False)
        writer = "pillow" if out.endswith(".gif") else "ffmpeg"
        anim.save(out, writer=writer, fps=a.fps, dpi=100)
    print(out)


if __name__ == "__main__":
    main()
