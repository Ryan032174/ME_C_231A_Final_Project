"""Driver's-eye replay of a saved run: the road ahead from inside the car.

    python scripts/driver_view.py results/run_<...>.npz --lap 2
    python scripts/driver_view.py results/run_A.npz --compare results/run_B.npz --lap 2 --out side_by_side.mp4
    python scripts/driver_view.py results/run_<...>.npz --frame 300        # one still (PNG)

What you see:
  * the road surface ahead, shaded by friction at that instant (darker blue = wetter);
  * fog: the road fades out at the visibility distance the controller had in that run;
  * the MPC's planned path: solid inside the visible range, dashed where it plans into the fog;
  * a dashboard: speed, true friction under the car, the friction the MPC is using, lap time.
Reads the .npz files written by run_demo.py / run_lmpc.py (racing_mpc.runio); changes nothing.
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
from matplotlib.colors import to_rgb  # noqa: E402

from racing_mpc.info import LEVELS, FrictionBelief  # noqa: E402
from racing_mpc.runio import load_run  # noqa: E402

ASPHALT_DRY, ASPHALT_WET = np.array(to_rgb("#7a7c80")), np.array(to_rgb("#3a414b"))  # wet = darker, bluish
SKY_TOP, SKY_LOW = np.array(to_rgb("#9fbfdc")), np.array(to_rgb("#e4ebf1"))
GRASS, FOG = to_rgb("#7f9a63"), np.array(to_rgb("#d9dde2"))
KERB_RED, KERB_WHITE = np.array(to_rgb("#c8372d")), np.array(to_rgb("#f2f2f2"))
CAR_HALF_W = 0.155   # F1TENTH half width [m]: the bonnet is drawn at true scale
KERB_W = 0.12        # kerb width [m]

PLAN, EDGE, TEXT = "#f47230", "#ffffff", "#2b2b2b"

EYE_H = 0.5          # camera height above the road [m]
PITCH = np.radians(4.0)
FOCAL = 1.0          # 90 deg horizontal field of view on a [-1, 1] screen
AHEAD = 40.0         # road drawn this far ahead [m]
STEP = 0.25          # road strip length [m]


class Run:
    def __init__(self, path, lap):
        self.r = load_run(path)
        log, meta, tr = self.r["log"], self.r["meta"], self.r["track"]
        self.log, self.meta, self.tr, self.fric = log, meta, tr, self.r["fric"]
        t = log["t"]
        starts = np.concatenate([[0.0], np.cumsum(meta["lap_times"])])
        if lap and lap - 1 < len(starts):
            a = starts[lap - 1]
            b = starts[lap] if lap < len(starts) else t[-1] + 1
            self.idx = np.where((t >= a) & (t < b))[0]
            self.t0 = a
        else:
            self.idx, self.t0 = np.arange(len(t)), 0.0
        # heading of travel from neighbouring positions (smooth enough at 20 Hz)
        X, Y = log["X"], log["Y"]
        dX, dY = np.gradient(X), np.gradient(Y)
        self.psi = np.unwrap(np.arctan2(dY, dX))
        self.d_vis = meta["d_vis"]
        ds_tr = tr["s"][1] - tr["s"][0]
        self.stride = max(1, int(round(STEP / ds_tr)))
        self.title = meta.get("title", os.path.basename(path))
        # the information level, read from the run title, lets the dashboard show what the
        # controller assumed beyond the fog (within sight every level uses the true friction)
        words = self.title.replace("/", " ").split()
        lvl = next((w for w in words if w in LEVELS), None)
        self.belief = FrictionBelief(lvl, d_vis=self.d_vis) if lvl else None

    def at(self, k):
        """Log index for frame k (holds the last frame once this run's lap is over)."""
        return self.idx[min(k, len(self.idx) - 1)]


def project(px, py, cx, cy, psi):
    """World ground points -> screen (x, y) and depth; points behind the camera get depth <= 0."""
    dx, dy = px - cx, py - cy
    f = dx * np.cos(psi) + dy * np.sin(psi)          # forward
    lft = -dx * np.sin(psi) + dy * np.cos(psi)       # left
    depth = f * np.cos(PITCH) + EYE_H * np.sin(PITCH)
    up = f * np.sin(PITCH) - EYE_H * np.cos(PITCH)
    with np.errstate(divide="ignore", invalid="ignore"):
        sx = -FOCAL * lft / depth
        sy = FOCAL * up / depth
    return sx, sy, depth


def draw_view(ax, run, k):
    i = run.at(k)
    log, tr = run.log, run.tr
    cx, cy, psi, t = log["X"][i], log["Y"][i], run.psi[i], log["t"][i]
    s_car = log["s"][i] % tr["L"]
    ax.cla()
    ax.set_xlim(-1, 1)
    ax.set_ylim(-0.62, 0.5)
    ax.set_aspect("equal")
    ax.axis("off")
    horizon_y = np.tan(PITCH) * FOCAL  # screen height where the flat ground meets the sky
    sky = np.linspace(0, 1, 32)[:, None, None] * (SKY_TOP - SKY_LOW) + SKY_LOW
    ax.imshow(sky, extent=(-1, 1, horizon_y, 0.5), origin="lower", aspect="auto", zorder=0)
    ax.add_patch(plt.Rectangle((-1, -1), 2, 1.0 + horizon_y, color=GRASS, zorder=0))

    # road strips from far to near (painter's order)
    n = len(tr["s"])
    j0 = int(round(s_car / (tr["s"][1] - tr["s"][0])))
    offs = np.arange(int(-1.0 / STEP), int(AHEAD / STEP)) * run.stride
    js = (j0 + offs) % n
    Lx, Ly = tr["edge_l"][0][js], tr["edge_l"][1][js]
    Rx, Ry = tr["edge_r"][0][js], tr["edge_r"][1][js]
    lsx, lsy, ld = project(Lx, Ly, cx, cy, psi)
    rsx, rsy, rd = project(Rx, Ry, cx, cy, psi)
    dist = offs * (tr["s"][1] - tr["s"][0])                # arc length ahead of the car
    s_pts = (s_car + dist) % tr["L"]
    mu = run.fric.mu(s_pts, t)
    wet = np.clip((run.fric.mu_dry - mu) / 0.5, 0.0, 1.0)[:, None]      # 0 dry ... 1 at half friction
    cols = ASPHALT_DRY * (1 - wet) + ASPHALT_WET * wet
    # kerbs: a strip KERB_W wide inside each edge, red/white every 0.5 m
    width = np.hypot(Lx - Rx, Ly - Ry)
    fr = (KERB_W / np.maximum(width, 1e-6))
    Lix, Liy = Lx + (Rx - Lx) * fr, Ly + (Ry - Ly) * fr
    Rix, Riy = Rx + (Lx - Rx) * fr, Ry + (Ly - Ry) * fr
    lisx, lisy, _ = project(Lix, Liy, cx, cy, psi)
    risx, risy, _ = project(Rix, Riy, cx, cy, psi)
    kerb = np.where(((js // max(1, int(0.5 / STEP / 1))) // run.stride) % 2 == 0, 0, 1)[:, None]
    kcols = KERB_RED * (1 - kerb) + KERB_WHITE * kerb
    if run.d_vis < 1e6:
        fog = np.clip((dist - run.d_vis) / 0.6 + 0.5, 0.0, 1.0)[:, None]
        cols = cols * (1 - fog) + FOG * fog
        kcols = kcols * (1 - fog) + FOG * fog
    polys, fc = [], []
    for m in range(len(js) - 2, -1, -1):
        if min(ld[m], rd[m], ld[m + 1], rd[m + 1]) < 0.05:
            continue
        polys.append([(lsx[m], lsy[m]), (lsx[m + 1], lsy[m + 1]), (rsx[m + 1], rsy[m + 1]), (rsx[m], rsy[m])])
        fc.append(cols[m])
        for (ox, oy, ix, iy) in ((lsx, lsy, lisx, lisy), (rsx, rsy, risx, risy)):
            polys.append([(ox[m], oy[m]), (ox[m + 1], oy[m + 1]), (ix[m + 1], iy[m + 1]), (ix[m], iy[m])])
            fc.append(kcols[m])
    ax.add_collection(PolyCollection(polys, facecolors=fc, edgecolors=fc, linewidths=0.3, zorder=1))
    # track edges, faded by the fog too
    vis = (ld > 0.05) & (rd > 0.05)
    if run.d_vis < 1e6:
        vis &= dist <= run.d_vis + 0.3
    for sx, sy in ((lsx, lsy), (rsx, rsy)):
        ax.plot(np.where(vis, sx, np.nan), np.where(vis, sy, np.nan), color=EDGE, lw=0.8, zorder=2)
    # fog: everything farther than the visibility distance fades out (ground and sky alike)
    if run.d_vis < 1e6:
        d = run.d_vis
        y_v = (d * np.sin(PITCH) - EYE_H * np.cos(PITCH)) / (d * np.cos(PITCH) + EYE_H * np.sin(PITCH))
        ramp = np.linspace(y_v - 0.035, y_v + 0.035, 9)
        for m in range(len(ramp) - 1):
            ax.add_patch(plt.Rectangle((-1, ramp[m]), 2, ramp[m + 1] - ramp[m], color=FOG,
                                       alpha=0.15 + 0.8 * m / (len(ramp) - 2), lw=0, zorder=1.5))
        ax.add_patch(plt.Rectangle((-1, ramp[-1]), 2, 1.0, color=FOG, alpha=0.95, lw=0, zorder=1.5))

    # the MPC's planned path (stage nodes every 0.5 m along the horizon)
    px, py = run.r["pred_xy"][i]
    psx, psy, pd = project(px, py, cx, cy, psi)
    ok = np.isfinite(px) & (pd > 0.05)
    s_nodes = np.arange(len(px)) * float(run.meta["ds"])
    inside = ok & (s_nodes <= run.d_vis)
    outside = ok & (s_nodes >= run.d_vis - 0.5)
    ax.plot(np.where(inside, psx, np.nan), np.where(inside, psy, np.nan), color=PLAN, lw=3, zorder=3,
            solid_capstyle="round")
    if run.d_vis < 1e6:
        ax.plot(np.where(outside, psx, np.nan), np.where(outside, psy, np.nan), color=PLAN, lw=2,
                ls=(0, (2, 2)), alpha=0.8, zorder=3)
    # bonnet at the car's true width: the real nose is below the frame, so its edges are drawn at the
    # nearest visible ground distance; a kerb or edge line under a bonnet corner means a wheel is on it
    d_grid = np.linspace(0.2, 3.0, 300)
    sy_grid = FOCAL * (d_grid * np.sin(PITCH) - EYE_H * np.cos(PITCH)) / (d_grid * np.cos(PITCH) + EYE_H * np.sin(PITCH))
    d_nose = float(np.interp(-0.54, sy_grid, d_grid))
    fx, fy = cx + d_nose * np.cos(psi), cy + d_nose * np.sin(psi)
    nx, ny = -np.sin(psi), np.cos(psi)
    bx, by, _ = project(np.array([fx + CAR_HALF_W * nx, fx - CAR_HALF_W * nx]),
                        np.array([fy + CAR_HALF_W * ny, fy - CAR_HALF_W * ny]), cx, cy, psi)
    ax.add_patch(plt.Polygon([(bx[0], by[0]), (bx[1], by[1]), (bx[1] * 1.6, -0.62), (bx[0] * 1.6, -0.62)],
                             color="#2f343b", zorder=4))
    ax.add_patch(plt.Polygon([(bx[0] * 0.55, by[0] - 0.01), (bx[1] * 0.55, by[1] - 0.01),
                              (bx[1] * 0.9, -0.62), (bx[0] * 0.9, -0.62)], color="#3b424b", zorder=4))
    # rain streaks where it is raining on the car
    mu_here = float(run.fric.mu(log["s"][i], t))
    if run.fric.rain is not None and mu_here < 0.9 * run.fric.mu_dry:
        rng = np.random.default_rng(i)
        n = 70
        x0, y0 = rng.uniform(-1, 1, n), rng.uniform(-0.45, 0.5, n)
        ax.plot(np.vstack([x0, x0 - 0.015]), np.vstack([y0, y0 - 0.06]), color="#ffffff", alpha=0.35, lw=0.8, zorder=5)
    return i


def draw_dash(ax, run, i):
    log = run.log
    ax.cla()
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    v = log["v"][i]
    ax.add_patch(plt.Rectangle((0.02, 0.55), 0.96, 0.18, color="#e6e6e6"))
    ax.add_patch(plt.Rectangle((0.02, 0.55), 0.96 * min(v / 10.0, 1.0), 0.18, color="#257de0"))
    ax.text(0.02, 0.82, f"{v:4.1f} m/s", fontsize=13, color=TEXT, weight="bold", va="bottom")
    vis = "full" if run.d_vis > 1e6 else f"{run.d_vis:g} m"
    ax.text(0.98, 0.82, f"lap time {log['t'][i] - run.t0:5.2f} s", fontsize=10, color=TEXT, ha="right", va="bottom")
    ax.text(0.02, 0.30, f"friction under the car {log['mu_true'][i]:.2f}", fontsize=10, color=TEXT)
    if run.belief is not None and run.d_vis < 1e6:
        s_car = log["s"][i]
        s_fog = s_car + run.d_vis + 2.0
        t = log["t"][i]
        assumed = float(run.belief.stage_mu([s_fog], s_car, t, run.fric, log["mu_true"][i])[0])
        actual = float(run.fric.mu(s_fog, t))
        ax.text(0.98, 0.05, f"2 m into the fog: MPC assumes {assumed:.2f}, road is {actual:.2f}",
                fontsize=10, color=TEXT, ha="right", weight="bold" if assumed > actual + 0.02 else "normal")
    ax.text(0.02, 0.05, f"visibility {vis}", fontsize=9, color="#6b6b6b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--compare", default=None, help="a second run, shown side by side")
    ap.add_argument("--lap", type=int, default=2, help="lap to show (1-based); 0 = whole run")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--fps", type=int, default=20, help="20 fps with stride 1 = real time")
    ap.add_argument("--frame", type=int, default=None, help="save one still at this frame of the lap")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    runs = [Run(a.run, a.lap)] + ([Run(a.compare, a.lap)] if a.compare else [])
    fig = plt.figure(figsize=(6.4 * len(runs), 5.0))
    gs = fig.add_gridspec(2, len(runs), height_ratios=[4.2, 1.0], hspace=0.02, wspace=0.04)
    views = [fig.add_subplot(gs[0, c]) for c in range(len(runs))]
    dashes = [fig.add_subplot(gs[1, c]) for c in range(len(runs))]
    for c, r in enumerate(runs):
        views[c].set_title(r.title, fontsize=9, loc="left", color=TEXT)
    n_frames = max(len(r.idx) for r in runs)

    def draw(k):
        for c, r in enumerate(runs):
            i = draw_view(views[c], r, k)
            views[c].set_title(r.title, fontsize=9, loc="left", color=TEXT)
            draw_dash(dashes[c], r, i)
        return []

    base = os.path.splitext(a.run)[0]
    if a.frame is not None:
        draw(a.frame)
        out = a.out or f"{base}_driver_frame{a.frame}.png"
        fig.savefig(out, dpi=130, bbox_inches="tight")
    else:
        out = a.out or f"{base}_driver.mp4"
        anim = FuncAnimation(fig, draw, frames=range(0, n_frames, a.stride), blit=False)
        anim.save(out, writer="pillow" if out.endswith(".gif") else "ffmpeg", fps=a.fps, dpi=100)
    print(out)


if __name__ == "__main__":
    main()