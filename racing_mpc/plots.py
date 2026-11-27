"""Matplotlib figures for single runs and sweeps (one y-axis per panel, fixed color order)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT2 = "#6b6b6b"
GRID = "#e6e6e6"
SPEED_CMAP = LinearSegmentedColormap.from_list("blue_seq", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TEXT2,
    "axes.labelcolor": "#333333", "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2.0,
    "font.size": 9, "legend.frameon": False,
})


def _shade_patches(ax, fric, track, t=None):
    """Grey bands where friction is below dry along s."""
    s = track.s
    mu = fric.mu(s, t) if t is not None else fric.mu_static(s)
    low = mu < fric.mu_dry - 0.02
    edges = np.flatnonzero(np.diff(low.astype(int)))
    starts = list(s[edges[low[edges + 1]] + 1]) if len(edges) else []
    ends = list(s[edges[~low[edges + 1]]]) if len(edges) else []
    if low[0]:
        starts = [0.0] + starts
    if low[-1]:
        ends = ends + [track.L]
    for a, b in zip(starts, ends):
        ax.axvspan(a, b, color="#d9d9d9", alpha=0.6, lw=0)


def plot_run(res, track, fric, bench=None, title="", path="run.png", alpha_peak=None):
    log = res["log"]
    lap = res["lap_start_times"]
    i0 = np.searchsorted(log["t"], lap[-1]) if len(lap) >= 2 else 0  # flying lap only
    sl = slice(i0, None)
    s_lap = log["s"][sl] - (track.L if i0 > 0 else 0.0)

    fig = plt.figure(figsize=(11, 7.5))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1], hspace=0.45, wspace=0.22)

    ax = fig.add_subplot(gs[:, 0])
    (lx, ly), (rx, ry) = track.edges()
    ax.plot(lx, ly, color=TEXT2, lw=1); ax.plot(rx, ry, color=TEXT2, lw=1)
    t_fly = lap[-1] if len(lap) >= 2 else 0.0
    lowmask = fric.mu(track.s, t_fly) < fric.mu_dry - 0.02
    ax.scatter(track.x[lowmask], track.y[lowmask], s=30, color="#d9d9d9", zorder=0, lw=0,
               label="low-μ surface at lap start (terrain + rain)")
    sc = ax.scatter(log["X"][sl], log["Y"][sl], c=log["v"][sl], cmap=SPEED_CMAP, s=6, zorder=3)
    fig.colorbar(sc, ax=ax, orientation="horizontal", shrink=0.7, pad=0.08, label="speed [m/s]")
    ax.set_aspect("equal"); ax.grid(False)
    fig.suptitle(title or "Flying lap", x=0.06, ha="left", fontsize=11)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)

    ax1 = fig.add_subplot(gs[0, 1])
    _shade_patches(ax1, fric, track, t_fly)
    ax1.plot(s_lap, log["v"][sl], color=SERIES[0], label="closed loop")
    if bench is not None:
        ax1.plot(bench["s"], bench["v"], color=SERIES[1], lw=1.5, label="god's-eye OCP")
    ax1.plot(s_lap, log["vN_max"][sl], color=SERIES[2], lw=1, label="terminal cap v_safe(s_N)")
    ax1.set_ylabel("speed [m/s]"); ax1.set_ylim(0, 11); ax1.legend(loc="lower left", ncol=3, fontsize=8)

    ax2 = fig.add_subplot(gs[1, 1], sharex=ax1)
    _shade_patches(ax2, fric, track, t_fly)
    ax2.plot(s_lap, log["mu_true"][sl], color=SERIES[0], label="true μ under car")
    ax2.plot(s_lap, log["mu_stage0"][sl], color=SERIES[1], lw=1.5, label="μ used at stage 0")
    ax2.set_ylabel("friction μ"); ax2.set_ylim(0, 1.1); ax2.legend(loc="lower left", ncol=2, fontsize=8)

    ax3 = fig.add_subplot(gs[2, 1], sharex=ax1)
    _shade_patches(ax3, fric, track, t_fly)
    ap = alpha_peak or 0.3
    ax3.plot(s_lap, np.abs(log["alpha_f"][sl]) / ap, color=SERIES[0], label="front")
    ax3.plot(s_lap, np.abs(log["alpha_r"][sl]) / ap, color=SERIES[1], lw=1.5, label="rear")
    ax3.axhline(1.0, color=TEXT2, lw=1, ls="--")
    ax3.set_ylabel("|slip angle| / peak"); ax3.set_xlabel("arc length s [m]"); ax3.set_ylim(0, 1.5)
    ax3.legend(loc="upper left", ncol=2, fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_sweep(df, path="sweep.png", metric="lap_time", ylabel="flying lap time [s]", bench=None):
    """One panel per terminal formulation; x = visibility; one line per information level.
    Unfinished runs (DNF) are drawn as x markers above the data, offset per level."""
    terms = list(dict.fromkeys(df["terminal"]))
    levels = list(dict.fromkeys(df["level"]))
    vis_order = list(dict.fromkeys(df.sort_values("d_vis")["vis_label"]))
    xpos = {v: i for i, v in enumerate(vis_order)}
    fig, axes = plt.subplots(1, len(terms), figsize=(3.6 * len(terms), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    has_fin = metric == "lap_time" and "finished" in df
    top = np.nanmax(df[metric]) * 1.05 if has_fin else None
    for ax, term in zip(axes, terms):
        for i, lev in enumerate(levels):
            d = df[(df["terminal"] == term) & (df["level"] == lev)].sort_values("d_vis")
            x = d["vis_label"].map(xpos).to_numpy(float)
            ax.plot(x, d[metric], marker="o", ms=5, color=SERIES[i], label=lev)
            if has_fin:
                dn = ~d["finished"].astype(bool).to_numpy()
                if dn.any():
                    ax.scatter(x[dn] + 0.09 * (i - (len(levels) - 1) / 2), np.full(dn.sum(), top),
                               marker="x", s=45, color=SERIES[i], zorder=4)
        if bench is not None:
            ax.axhline(bench, color=TEXT2, ls="--", lw=1, label="god's-eye OCP")
        ax.set_xticks(range(len(vis_order)))
        ax.set_xticklabels(vis_order)
        ax.set_xlim(-0.4, len(vis_order) - 0.6)
        ax.set_title(f"terminal = {term}", loc="left"); ax.set_xlabel("visibility")
    if has_fin:
        axes[0].annotate("× = did not finish", xy=(0, top), xytext=(2, 6), textcoords="offset points",
                         fontsize=7, color=TEXT2)
    axes[0].set_ylabel(ylabel)
    axes[-1].legend(loc="center right", fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_lmpc(res, bench, seed_laps, rain_lap, path, bench_wet=None):
    """Lap time per lap (learning curve) and safe-set slack over time."""
    lt = np.asarray(res["lap_times"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4))
    laps = np.arange(1, len(lt) + 1)
    a1.plot(laps, lt, marker="o", ms=6, color=SERIES[0], label="closed-loop lap time")
    a1.axhline(bench, color=TEXT2, ls="--", lw=1, label="god's-eye OCP (dry)")
    a1.axvspan(0.5, seed_laps + 0.5, color="#ececec", lw=0, label="seed laps (speed-profile NMPC)")
    if rain_lap:
        a1.axvline(rain_lap - 0.5, color=SERIES[7], lw=1.5, label="rain starts")
    if bench_wet is not None:
        a1.axhline(bench_wet, color=TEXT2, ls=":", lw=1.2, label="god's-eye OCP (wet)")
    a1.set_xlabel("lap"); a1.set_ylabel("lap time [s]"); a1.legend(fontsize=8)
    log = res["log"]
    a2.plot(log["t"], log["slack_ss"], color=SERIES[0], lw=1.2)
    a2.set_xlabel("time [s]"); a2.set_ylabel("safe-set slack ‖σ‖∞")
    a2.set_title("terminal state outside the stored safe set", loc="left", fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
