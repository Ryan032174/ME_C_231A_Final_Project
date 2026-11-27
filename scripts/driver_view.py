"""Driver's-eye replay of a saved run: the road ahead from inside the car.

    python scripts/driver_view.py results/run_<...>.npz --lap 2
    python scripts/driver_view.py results/run_A.npz --compare results/run_B.npz --lap 2 --out side_by_side.mp4
    python scripts/driver_view.py results/run_<...>.npz --frame 300        # one still (PNG)

What you see:
  * the road surface ahead, shaded by friction at that instant (darker blue = wetter);
  * fog: the road fades out at the visibility distance the controller had in that run;
  * the MPC's planned path: solid inside the visible range, dashed where it plans into the fog;
  * a dashboard: speed, true friction under the car, the friction the MPC is using, lap time;
  * the camera follows the car body: it points where the car points (so a slide shows as the road
    swinging sideways), pitches under braking and rolls in corners, from the logged accelerations;
  * a steering wheel turned by the logged steering angle.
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
PITCH_PER_G = np.radians(1.5)   # nose dive under braking (exaggerated ~2x so it reads on screen)
ROLL_PER_G = np.radians(3.0)    # body roll in corners
SUSP_TAU = 0.15                 # suspension lag [s]
WHEEL_RATIO = 6.0               # steering wheel angle / road-wheel angle
FOCAL = 1.0          # 90 deg horizontal field of view on a [-1, 1] screen
AHEAD = 40.0         # road drawn this far ahead [m]
STEP = 0.25          # road strip length [m]


_yy, _xx = np.mgrid[-1:1:120j, -1:1:200j]
_VIGNETTE = np.zeros((120, 200, 4))
_VIGNETTE[..., 3] = 0.35 * np.clip(np.hypot(_xx, _yy * 0.8) - 0.75, 0, None) ** 1.5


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
        # camera: body heading = course - sideslip; pitch and roll lag the accelerations
        beta = log["beta"] if "beta" in log else np.zeros_like(X)
        self.yaw = self.psi - beta
        tt = log["t"]
        dt = np.maximum(np.gradient(tt), 1e-3)
        a_long = _smooth(np.gradient(log["v"]) / dt, 3)
        a_lat = _smooth(log["v"] * np.gradient(self.psi) / dt, 3)
        g = 9.81
        self.pitch = PITCH + _lag(-a_long / g * PITCH_PER_G, dt, SUSP_TAU)
        self.roll = _lag(-a_lat / g * ROLL_PER_G, dt, SUSP_TAU)
        # tree line on the horizon: a fixed silhouette over world azimuth, so it pans as the car turns
        rng = np.random.default_rng(7)
        az = np.linspace(-np.pi, np.pi, 1441)
        h = sum(rng.uniform(0.2, 1.0) * np.sin(kk * az + rng.uniform(0, 2 * np.pi)) / kk for kk in range(3, 60))
        self.trees = (az, 0.018 + 0.012 * (h - h.min()) / (h.max() - h.min()))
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


def _smooth(x, w):
    k = np.ones(2 * w + 1) / (2 * w + 1)
    return np.convolve(np.pad(x, w, mode="edge"), k, mode="valid")


def _lag(x, dt, tau):
    """First-order lag (the suspension does not react instantly)."""
    y = np.zeros_like(x)
    y[0] = x[0]
    for m in range(1, len(x)):
        y[m] = y[m - 1] + min(1.0, dt[m] / tau) * (x[m] - y[m - 1])
    return y


def project(px, py, cx, cy, psi, pitch=PITCH, roll=0.0):
    """World ground points -> screen (x, y) and depth; points behind the camera get depth <= 0."""
    dx, dy = px - cx, py - cy
    f = dx * np.cos(psi) + dy * np.sin(psi)          # forward
    lft = -dx * np.sin(psi) + dy * np.cos(psi)       # left
    depth = f * np.cos(pitch) + EYE_H * np.sin(pitch)
    up = f * np.sin(pitch) - EYE_H * np.cos(pitch)
    with np.errstate(divide="ignore", invalid="ignore"):
        sx = -FOCAL * lft / depth
        sy = FOCAL * up / depth
    if roll:
        c, s_ = np.cos(roll), np.sin(roll)
        sx, sy = c * sx - s_ * sy, s_ * sx + c * sy
    return sx, sy, depth


def _band(y0, y1, roll):
    """A screen-wide horizontal band between heights y0 and y1, tilted by the camera roll."""
    c, s_ = np.cos(roll), np.sin(roll)
    pts = [(-3, y0), (3, y0), (3, y1), (-3, y1)]
    return [(c * x - s_ * y, s_ * x + c * y) for x, y in pts]


def draw_view(ax, run, k):
    i = run.at(k)
    log, tr = run.log, run.tr
    cx, cy, psi, t = log["X"][i], log["Y"][i], run.yaw[i], log["t"][i]
    pitch, roll = run.pitch[i], run.roll[i]

    def proj(px, py):
        return project(px, py, cx, cy, psi, pitch, roll)
    s_car = log["s"][i] % tr["L"]
    ax.cla()
    ax.set_xlim(-1, 1)
    ax.set_ylim(-0.62, 0.5)
    ax.set_aspect("equal")
    ax.axis("off")
    horizon_y = np.tan(pitch) * FOCAL  # screen height where the flat ground meets the sky
    sky = np.linspace(0, 1, 32)[:, None, None] * (SKY_TOP - SKY_LOW) + SKY_LOW
    ax.imshow(sky, extent=(-1, 1, -0.62, 0.5), origin="lower", aspect="auto", zorder=0)
    # tree line: far away, so only the viewing direction matters
    az, th = run.trees
    rel = (az - psi + np.pi) % (2 * np.pi) - np.pi
    order = np.argsort(rel)
    rel, th = rel[order], th[order]
    keep = np.abs(rel) < np.radians(60)
    tx = -FOCAL * np.tan(rel[keep])
    ty = horizon_y + th[keep]
    c, s_ = np.cos(roll), np.sin(roll)
    poly = list(zip(tx, ty)) + [(tx[-1], horizon_y - 0.01), (tx[0], horizon_y - 0.01)]
    ax.add_patch(plt.Polygon([(c * x - s_ * y, s_ * x + c * y) for x, y in poly], color="#5f7451", zorder=0.2))
    ax.add_patch(plt.Polygon(_band(-3, horizon_y, roll), color=GRASS, zorder=0.3))

    # road strips from far to near (painter's order)
    n = len(tr["s"])
    j0 = int(round(s_car / (tr["s"][1] - tr["s"][0])))
    offs = np.arange(int(-1.0 / STEP), int(AHEAD / STEP)) * run.stride
    js = (j0 + offs) % n
    Lx, Ly = tr["edge_l"][0][js], tr["edge_l"][1][js]
    Rx, Ry = tr["edge_r"][0][js], tr["edge_r"][1][js]
    lsx, lsy, ld = proj(Lx, Ly)
    rsx, rsy, rd = proj(Rx, Ry)
    dist = offs * (tr["s"][1] - tr["s"][0])                # arc length ahead of the car
    s_pts = (s_car + dist) % tr["L"]
    mu = run.fric.mu(s_pts, t)
    wet = np.clip((run.fric.mu_dry - mu) / 0.5, 0.0, 1.0)[:, None]      # 0 dry ... 1 at half friction
    cols = ASPHALT_DRY * (1 - wet) + ASPHALT_WET * wet
    # wet asphalt reflects the sky more at grazing angles (farther away)
    gloss = wet * 0.45 * np.clip(dist / 12.0, 0.0, 1.0)[:, None]
    cols = cols * (1 - gloss) + SKY_LOW * gloss
    # subtle patchy texture fixed to the track, so the road visibly streams past
    tex = np.random.default_rng(3).uniform(-1, 1, n)[js][:, None]
    cols = np.clip(cols * (1 + 0.05 * tex), 0, 1)
    # kerbs: a strip KERB_W wide inside each edge, red/white every 0.5 m
    width = np.hypot(Lx - Rx, Ly - Ry)
    fr = (KERB_W / np.maximum(width, 1e-6))
    Lix, Liy = Lx + (Rx - Lx) * fr, Ly + (Ry - Ly) * fr
    Rix, Riy = Rx + (Lx - Rx) * fr, Ry + (Ly - Ry) * fr
    lisx, lisy, _ = proj(Lix, Liy)
    risx, risy, _ = proj(Rix, Riy)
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
        y_v = (d * np.sin(pitch) - EYE_H * np.cos(pitch)) / (d * np.cos(pitch) + EYE_H * np.sin(pitch))
        ramp = np.linspace(y_v - 0.035, y_v + 0.035, 9)
        for m in range(len(ramp) - 1):
            ax.add_patch(plt.Polygon(_band(ramp[m], ramp[m + 1], roll), color=FOG,
                                     alpha=0.15 + 0.8 * m / (len(ramp) - 2), lw=0, zorder=1.5))
        ax.add_patch(plt.Polygon(_band(ramp[-1], 3.0, roll), color=FOG, alpha=0.95, lw=0, zorder=1.5))

    # the MPC's planned path (stage nodes every 0.5 m along the horizon)
    px, py = run.r["pred_xy"][i]
    psx, psy, pd = proj(px, py)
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
        dx_, dy_ = rng.uniform(-0.95, 0.95, 14), rng.uniform(-0.4, 0.45, 14)
        ax.scatter(dx_, dy_, s=rng.uniform(4, 18, 14), facecolors="none", edgecolors="#ffffff", alpha=0.5,
                   linewidths=0.6, zorder=5)
    # steering wheel, turned by the logged steering angle
    if "delta" in log:
        ang = float(log["delta"][i]) * WHEEL_RATIO
        wc, wr = np.array([0.0, -0.86]), 0.34
        th = np.linspace(0, 2 * np.pi, 120)
        ax.plot(wc[0] + wr * np.cos(th), wc[1] + wr * np.sin(th), color="#1c1f24", lw=9, zorder=6,
                solid_capstyle="round")
        mark = wc + wr * np.array([np.sin(-ang), np.cos(-ang)])
        ax.plot(*np.c_[wc + 0.9 * (mark - wc), mark], color="#f2b233", lw=4, zorder=7)
        for side in (-1, 1):   # spokes
            sp = ang + side * np.pi / 2
            ax.plot([wc[0], wc[0] + wr * np.cos(sp)], [wc[1], wc[1] - wr * np.sin(sp)],
                    color="#1c1f24", lw=6, zorder=6)
    # vignette
    ax.imshow(_VIGNETTE, extent=(-1, 1, -0.62, 0.5), aspect="auto", zorder=8)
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