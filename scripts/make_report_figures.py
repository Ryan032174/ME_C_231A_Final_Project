"""Report figures and LaTeX tables from the frozen final rerun (scripts/final_rerun.ps1).

    python scripts/make_report_figures.py --results results/final

Reads   <results>/sweep_*.csv, mc_*/summary.csv, mismatch/mismatch_*.csv, lmpc_*/*.json (+ __nmpc.npz),
        feasibility.csv, runs/run_*.npz
Writes  <results>/figures/*.png and <results>/tables/*.tex (booktabs). Missing inputs are skipped.
Every figure has a table with the same numbers, so the colors never carry information alone.
"""
import argparse
import sys
import glob
import json
import os
import re

import numpy as np
import pandas as pd

LEVELS = ["oracle", "map", "onboard", "prob"]
# Validated categorical slots (light surface): CVD dE >= 11.8 between adjacent slots.
COLORS = dict(oracle="#257de0", map="#f47230", onboard="#00b894", prob="#f2a600")
MARKERS = dict(oracle="o", map="s", onboard="^", prob="D")
TRACK_ORDER = ["synthetic", "Oschersleben", "IMS", "Montreal", "Spielberg", "Zandvoort"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_sweeps(res):
    frames = []
    for p in sorted(glob.glob(os.path.join(res, "sweep_*.csv"))):
        name = os.path.basename(p)[len("sweep_"):-4]
        m = re.match(r"(?:(\w+?)_)?dyn_braking_rain_rain(_vis0|_vis)?$", name)
        if not m:
            continue
        d = pd.read_csv(p)
        d["track"] = m.group(1) or "synthetic"
        frames.append(d)
    if not frames:
        return None
    d = pd.concat(frames, ignore_index=True)
    d["lap"] = np.where(d["finished"], d["lap_time"], np.nan)
    d["gap"] = d["lap"] - d["bench_lap_time"]
    return d


def vis_txt(v):
    return "full" if v > 1e6 else f"{v:g} m"


def cell(row):
    if not row["finished"]:
        return "DNF"
    s = f"{row['lap']:.2f}"
    return s + (f" ({int(row['n_track_exit'])})" if row["n_track_exit"] > 0 else "")


def esc(x):
    x = str(x)
    if "$" in x:  # already LaTeX
        return x
    return x.replace("%", r"\%").replace("_", r"\_")


def tex_table(df, path, caption, label, wide=None):
    cols = "l" * len(df.columns)
    if wide is None:
        wide = len(df.columns) > 4
    env = "table*" if wide else "table"  # wide tables span both columns
    size = r"\footnotesize" if (not wide and len(df.columns) > 4) else r"\small"  # narrow many-column tables
    lines = [rf"\begin{{{env}}}[t]", r"\centering" + size, r"\setlength{\tabcolsep}{3pt}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{cols}}}", r"\toprule", " & ".join(map(esc, df.columns)) + r" \\", r"\midrule"]
    lines += [" & ".join(map(esc, r)) + r" \\" for r in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(path)


def lap_table(d, terminal, vis, path, caption, label):
    sel = d[(d["terminal"] == terminal) & np.isclose(d["d_vis"], vis)]
    if sel.empty:
        return
    rows = []
    for tr in [t for t in TRACK_ORDER if t in set(sel["track"])]:
        s = sel[sel["track"] == tr]
        r = {"Track": tr, "God's-eye": f"{s['bench_lap_time'].iloc[0]:.2f}"}
        for lv in LEVELS:
            x = s[s["level"] == lv]
            r[lv] = cell(x.iloc[0]) if len(x) else "--"
        rows.append(r)
    tex_table(pd.DataFrame(rows), path, caption, label)


HATCH = dict(oracle="", map="////", onboard="....", prob="xxxx")
SHORT = dict(synthetic="Synthetic", Oschersleben="Oschers.", IMS="IMS", Montreal="Montreal",
             Spielberg="Spielberg", Zandvoort="Zandvoort")


def mc_laps(dirs, track, vis):
    """Flying laps of the finished paired rain placements for one track and visibility, per level."""
    tag = f"vis{vis:g}" if track == "synthetic" else f"{track}_vis{vis:g}"
    for root in dirs:
        p = os.path.join(root, f"mc_{tag}", "trials.csv")
        p10 = os.path.join(root, "mc10", f"mc_{track}_vis{vis:g}", "trials.csv")  # overnight run, 10 placements
        p = p10 if os.path.exists(p10) else p
        if os.path.exists(p):
            t = pd.read_csv(p)
            t = t[t["finished"].astype(bool)]
            return {lv: t.loc[t["level"] == lv, "flying_lap_s"].to_numpy() for lv in LEVELS}
    return {}


def fig_gap(d, vis, path, mc_dirs=()):
    """Bars: grid run; whiskers: range of the finished paired rain placements (if available),
    both relative to the nominal god's-eye lap; x: did not finish. Hatches make it readable without colour."""
    import matplotlib.pyplot as plt
    sel = d[(d["terminal"] == "profile") & np.isclose(d["d_vis"], vis)]
    tracks = [t for t in TRACK_ORDER if t in set(sel["track"])]
    if not tracks:
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
    w = 0.8 / len(LEVELS)
    tops, lows = [], [0.0]
    for j, lv in enumerate(LEVELS):
        for i, tr in enumerate(tracks):
            x = sel[(sel["track"] == tr) & (sel["level"] == lv)]
            xpos = i - 0.4 + w * (j + 0.5)
            if x.empty:
                continue
            bench = float(x["bench_lap_time"].iloc[0])
            if x["finished"].iloc[0]:
                exits = x["n_track_exit"].iloc[0] > 0  # finished with exit steps: lighter bar and a star
                ax.bar(xpos, x["gap"].iloc[0], w * 0.9, color=COLORS[lv], hatch=HATCH[lv], edgecolor="white",
                       linewidth=0, alpha=0.4 if exits else 1.0)
                if exits:
                    ax.text(xpos, max(x["gap"].iloc[0], 0) + 0.03, "*", ha="center", va="bottom", fontsize=8, color=INK)
                tops.append(x["gap"].iloc[0] + (0.15 if exits else 0))
            else:
                ax.plot(xpos, 0, marker="x", color=INK, markersize=5, markeredgewidth=1.4, linestyle="none")
            laps = mc_laps(mc_dirs, tr, vis).get(lv, np.array([]))
            if laps.size:
                lo, hi = laps.min() - bench, laps.max() - bench
                ax.plot([xpos, xpos], [lo, hi], color=INK, linewidth=0.9)
                if laps.size == 1:  # one finished placement: a short tick so it stays visible
                    ax.plot([xpos - w * 0.3, xpos + w * 0.3], [lo, lo], color=INK, linewidth=0.9)
                tops.append(hi)
                lows.append(lo)
    for lv in LEVELS:  # legend handles in the normal (no-exit) style
        ax.bar(np.nan, np.nan, color=COLORS[lv], hatch=HATCH[lv], edgecolor="white", linewidth=0, label=lv)
    ax.set_xticks(range(len(tracks)), [SHORT.get(t, t) for t in tracks], fontsize=8, rotation=25)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_ylabel("lap − god's-eye [s]", color=INK, fontsize=8)
    top = max(tops) if tops else 1.0
    ax.set_ylim(min(lows) - 0.12, top * 1.1)
    ax.axhline(0, color=INK2, linewidth=0.8)
    style(ax)
    fig.legend(loc="outside lower center", ncol=4, frameon=False, fontsize=8, handlelength=1.4, columnspacing=0.8)
    fig.savefig(path, dpi=250)
    plt.close(fig)
    print(path)


def fig_vis(d, path):
    import matplotlib.pyplot as plt
    sel = d[d["terminal"] == "profile"]
    tracks = [t for t in ["synthetic", "Oschersleben"] if t in set(sel["track"])]
    if not tracks:
        return
    fig, axes = plt.subplots(1, len(tracks), figsize=(3.5 * len(tracks), 2.6), layout="constrained", squeeze=False)
    for ax, tr in zip(axes[0], tracks):
        s = sel[sel["track"] == tr]
        vis = sorted(set(s["d_vis"]))
        pos = {v: k for k, v in enumerate(vis)}
        ymax = np.nanmax(s["gap"]) if np.isfinite(s["gap"]).any() else 1.0
        for lv in LEVELS:
            x = s[s["level"] == lv].sort_values("d_vis")
            xs = [pos[v] for v in x["d_vis"]]
            ax.plot(xs, x["gap"], marker=MARKERS[lv], color=COLORS[lv], linewidth=2, markersize=6, label=lv)
            for xx, fin in zip(xs, x["finished"]):
                if not fin:
                    ax.plot(xx, ymax * 1.15, marker="x", color=COLORS[lv], markersize=7)
        ax.set_xticks(range(len(vis)), [vis_txt(v) for v in vis])
        ax.set_xlabel("visibility (preview range)", color=INK)
        ax.set_title(tr, fontsize=9, color=INK, loc="left")
        style(ax)
    axes[0][0].set_ylabel("flying lap − god's-eye [s]\n(× = DNF)", color=INK)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(path)


def mc_table(res, tables):
    """Rows: level. Columns: one per Monte Carlo run (track, visibility): finishes and mean lap of finishers."""
    runs = {}
    for p in sorted(glob.glob(os.path.join(res, "mc_*", "summary.csv"))):
        tag = os.path.basename(os.path.dirname(p))[3:]
        if tag.startswith("mixture_stage"):
            continue
        name = (tag.split("_vis")[0] if "_vis" in tag else "synthetic") + ", " + tag.split("vis")[-1] + " m"
        runs[name] = pd.read_csv(p).set_index("level")
    if not runs:
        return
    rows = []
    levels = [lv for lv in LEVELS + ["gaussian"] if any(lv in d.index for d in runs.values())]
    for lv in levels:
        r = {"Level": lv}
        for name, d in runs.items():
            if lv not in d.index:
                r[name] = "--"
                continue
            x = d.loc[lv]
            lap = f"{x.mean_finished_flying_lap_s:.2f}" if np.isfinite(x.mean_finished_flying_lap_s) else "--"
            r[name] = f"{int(x.finishes)}/{int(x.trials)}, {lap}"
        rows.append(r)
    tex_table(pd.DataFrame(rows), os.path.join(tables, "monte_carlo.tex"),
              "Paired rain placements (rain start within $\\pm5\\%$ of a lap, strength 0.45--0.55): runs "
              "finished out of trials, and mean flying lap [s] of the finishers.", "tab:mc")


def mixture_table(res, tables):
    rows = []
    for p in sorted(glob.glob(os.path.join(res, "mc_mixture_stage_vis*", "summary.csv"))):
        vis = p.split("mc_mixture_stage_vis")[1].split(os.sep)[0]
        for r in pd.read_csv(p).itertuples():
            lap = f"{r.mean_finished_flying_lap_s:.2f}" if np.isfinite(r.mean_finished_flying_lap_s) else "--"
            rows.append({"Visibility": f"{vis} m", "Stage friction": "Gaussian" if r.level == "gaussian" else "mixture",
                         "Finished": f"{r.finishes}/{r.trials}", "Mean lap [s]": lap})
    if rows:
        tex_table(pd.DataFrame(rows), os.path.join(tables, "mixture_stage.tex"),
                  "prob with the dry/wet mixture quantile in the stage friction (synthetic, 2 paired trials).",
                  "tab:mixture")


def mismatch_table(res, tables):
    frames = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(res, "mismatch", "mismatch_*.csv")))]
    if not frames:
        return
    d = pd.concat(frames)
    names = {"nominal": "none", "tire_soft": "tire B $-15\\%$", "tire_stiff": "tire B $+15\\%$",
             "mass": "$m$ $+10\\%$", "delay": "50 ms delay", "kin_model": "kinematic NMPC"}
    d["cellv"] = [("DNF" if not f else f"{l:.2f}" + (f" ({int(e)})" if e > 0 else ""))
                  for f, l, e in zip(d["finished"], d["lap_time"], d["n_track_exit"])]
    tracks = [t for t in TRACK_ORDER if t in set(d["track"])]
    rows = []
    for case in [c for c in names if c in set(d["case"])]:
        for lv in ("oracle", "onboard"):
            r = {"Change": names[case] if lv == "oracle" else "", "Level": lv}
            for tr in tracks:
                x = d[(d["case"] == case) & (d["track"] == tr) & (d["level"] == lv)]
                r[tr] = x["cellv"].iloc[0] if len(x) else "--"
            rows.append(r)
    tex_table(pd.DataFrame(rows), os.path.join(tables, "mismatch.tex"),
              "Model mismatch at 3 m visibility with rain, speed-profile set: flying lap [s], exit steps over both laps in brackets. "
              "Tire and mass rows change the plant and the NMPC keeps its nominal model; the delay row adds an "
              "uncompensated one-period actuation delay; the kinematic rows replace the NMPC's model "
              "(using 75\\% of the believed friction).", "tab:mismatch", wide=False)


def lmpc_table(res, tables):
    """Rows: lap. Columns: LMPC and the NMPC on the same laps, per run."""
    cols, bench, order = {}, "", []
    for p in sorted(glob.glob(os.path.join(res, "lmpc_*", "*.json")), key=lambda x: "oracle" not in x):
        j = json.load(open(p))
        run = os.path.basename(os.path.dirname(p))[5:].replace("_vis3", ", 3 m").replace("_", " ")
        order.append(run if "3 m" in run else run + ", full vis.")
        nm = p[:-5] + "__nmpc.npz"
        cols[(run, "LMPC")] = j["lap_times"]
        if os.path.exists(nm):
            cols[(run, "NMPC")] = json.loads(str(np.load(nm, allow_pickle=True)["meta"]))["lap_times"]
        if j.get("bench_dry"):
            bench = f" God's-eye: {j['bench_dry']:.2f} s dry" + (f", {j['bench_wet']:.2f} s wet" if j.get("bench_wet") else "") + "."
    if not cols:
        return
    n = max(len(v) for v in cols.values())
    rows = [[k + 1] + [f"{v[k]:.2f}" if k < len(v) else "--" for v in cols.values()] for k in range(n)]
    df = pd.DataFrame(rows, columns=["Lap"] + [c[1] for c in cols])
    tex_table(df, os.path.join(tables, "lmpc.tex"),
              "Lap times [s] of LMPC and of the speed-profile NMPC on the same laps and friction, rain from lap 5 "
              f"(synthetic track). Column pairs: {'; '.join(order)}." + bench, "tab:lmpc", wide=False)


def terminal_table(d, vis, path):
    """One table: every track x terminal set at one visibility."""
    sel = d[np.isclose(d["d_vis"], vis)]
    if sel.empty:
        return
    rows = []
    for tr in [t for t in TRACK_ORDER if t in set(sel["track"])]:
        for term in ("profile", "none"):
            s = sel[(sel["track"] == tr) & (sel["terminal"] == term)]
            if s.empty:
                continue
            # track name on the first row, its god's-eye lap under it (keeps the column narrow)
            r = {"Track": SHORT.get(tr, tr) if term == "profile" else f"({float(s['bench_lap_time'].iloc[0]):.2f})", "Terminal": term}
            for lv in LEVELS:
                x = s[s["level"] == lv]
                r[lv] = cell(x.iloc[0]) if len(x) else "--"
            rows.append(r)
    tex_table(pd.DataFrame(rows), path,
              f"Flying lap [s] (exit steps over both laps in brackets; DNF: did not finish) with the speed-profile set and with no "
              f"terminal set, {vis_txt(vis).replace(' m', '~m')} visibility; god's-eye lap in brackets under the track. "
              f"Stop within sight is in the text.",
              f"tab:terminals-{vis_txt(vis).replace(' m', '')}", wide=False)


def timing_table(d, path):
    rows = []
    for lv in LEVELS:
        s = d[d["level"] == lv]
        if len(s):
            rows.append({"Level": lv, "Mean [ms]": f"{s['mean_solve_ms'].mean():.0f}",
                         "Worst [ms]": f"{s['max_solve_ms'].max():.0f}",
                         "Failed": int(s["n_solver_fail"].sum())})
    if rows:
        tex_table(pd.DataFrame(rows), path,
                  "IPOPT solve times over all grid runs (control period 50 ms; failed = solves that fell back to the previous plan). Runs were executed several "
                  "at a time on one laptop, so times include CPU contention.", "tab:timing")


def feasibility_summary(res, path):
    p = os.path.join(res, "feasibility.csv")
    if not os.path.exists(p):
        return
    f = pd.read_csv(p)
    fin = f[f["finished"] & (f["terminal"] == "profile")]
    used, steps = int(fin["terminal_slack_steps"].sum()), int(fin["terminal_steps"].sum())
    lm = f[f["terminal"] == "lmpc"]
    text = (f"Over the {len(fin)} finishing speed-profile runs, the terminal slack exceeded $10^{{-3}}$ on "
            f"{used} of {steps} solves ({100 * used / max(steps, 1):.2f}\\%).")
    if len(lm):
        u, n = int(lm["terminal_slack_steps"].sum()), int(lm["terminal_steps"].sum())
        print(f"LMPC used its safe-set slack on {u} of {n} LMPC steps ({100 * u / max(n, 1):.0f}%) (stated in the report text)")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(path)


LINES = dict(oracle="-", map="--", onboard=":", prob="-.")


def fig_speed(res, path, track="Oschersleben", vis="3m"):
    """Speed along the flying lap for oracle, map and onboard on one track, rain zone shaded."""
    import matplotlib.pyplot as plt
    runs = {lv: os.path.join(res, "runs", f"run_{track}_dyn_{lv}_profile_vis{vis}_rain.npz") for lv in ("oracle", "map", "onboard")}
    runs = {k: v for k, v in runs.items() if os.path.exists(v)}
    if not runs:
        print(f"skip {path}: no run files in {os.path.join(res, 'runs')} (rerun with --save-runs)")
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.3), layout="constrained")
    for lv, p in runs.items():
        z = np.load(p, allow_pickle=True)
        L = float(z["track_L"])
        s, v, mu = z["log_s"], z["log_v"], z["log_mu_true"]
        lap2 = (s >= L) & (s < 2 * L)
        if not lap2.any():  # DNF before the flying lap: show where it ended
            lap2 = s >= 0
        ax.plot(s[lap2] % L, v[lap2], color=COLORS[lv], linewidth=1.6, label=lv, linestyle=LINES[lv])
        if not (s >= L).any():  # left the track on the first lap: mark where
            ax.plot(s[-1] % L, v[-1], marker="x", color=INK, markersize=6, markeredgewidth=1.5)
        if lv == "oracle":  # shade friction below 0.7 as merged spans along the lap
            grid = np.linspace(0.0, L, 2000)
            fric_s, fric_mu = s[lap2] % L, mu[lap2]
            order = np.argsort(fric_s)
            low = np.interp(grid, fric_s[order], fric_mu[order]) < 0.7
            edges = np.flatnonzero(np.diff(np.r_[0, low.astype(int), 0]))
            for a0, a1 in zip(edges[::2], edges[1::2]):
                ax.axvspan(grid[a0], grid[min(a1, len(grid) - 1)], color="#9cc3ee", alpha=0.45, linewidth=0)
    ax.set_xlabel("arc length on the lap [m]", color=INK, fontsize=8)
    ax.set_ylabel("speed [m/s]", color=INK, fontsize=8)
    ax.tick_params(labelsize=7)
    style(ax)
    fig.legend(loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(path)


def robustness_tables(rob, final="results/final"):
    """Tables from scripts/robustness_rerun.ps1 (results/robustness), written to <rob>/tables."""
    if not os.path.isdir(rob):
        return
    tables = os.path.join(rob, "tables")
    os.makedirs(tables, exist_ok=True)

    def cellv(f, lap, e):
        return "DNF" if not f else f"{lap:.2f}" + (f" ({int(e)})" if e > 0 else "")

    # R1 + final: paired rain placements, every track
    rows = []
    for p in sorted(glob.glob(os.path.join(rob, "mc_*", "summary.csv")) + glob.glob(os.path.join(final, "mc_*", "summary.csv"))):
        tag = os.path.basename(os.path.dirname(p))[3:]
        if tag.startswith("mixture_stage"):
            continue
        tr, vis = (tag.split("_vis")[0], tag.split("_vis")[1]) if "_vis" in tag and not tag.startswith("vis") else ("synthetic", tag[3:])
        d = pd.read_csv(p).set_index("level")
        r = {"Track": tr, "Vis.": f"{vis} m"}
        for lv in LEVELS:
            if lv in d.index:
                x = d.loc[lv]
                lap = f"{x.mean_finished_flying_lap_s:.2f}" if np.isfinite(x.mean_finished_flying_lap_s) else "--"
                r[lv] = f"{int(x.finishes)}/{int(x.trials)}, {int(x.track_exit_trials)}, {lap}"
        rows.append(r)
    if rows:
        df = pd.DataFrame(rows)
        df["o"] = df["Track"].map({t: i for i, t in enumerate(TRACK_ORDER)})
        df = df.sort_values(["o", "Vis."], ascending=[True, False]).drop(columns="o").drop_duplicates()
        tex_table(df, os.path.join(tables, "mc_all_tracks.tex"),
                  "Paired rain placements on every track (5 per level, speed-profile set): finished, placements with a track exit, mean flying lap [s] of the finishers.", "tab:mc-all", wide=True)

    # R2: sensitivity
    frames = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(rob, "sensitivity_*.csv")))]
    if frames:
        d = pd.concat(frames)
        d["c"] = [cellv(f, l, e) for f, l, e in zip(d["finished"], d["lap_time"], d["n_track_exit"])]
        tracks = [t for t in TRACK_ORDER if t in set(d["track"])]
        rows = []
        for v in dict.fromkeys(d["variant"]):
            r = {"Setting": v.replace("_", " ")}
            for tr in tracks:
                for lv in LEVELS:
                    x = d[(d["variant"] == v) & (d["track"] == tr) & (d["level"] == lv)]
                    r[f"{tr[:4]}. {lv}"] = x["c"].iloc[0] if len(x) else "--"
            rows.append(r)
        tex_table(pd.DataFrame(rows), os.path.join(tables, "sensitivity.tex"),
                  "Sensitivity to the hand-picked controller settings, one change at a time, 3 m visibility, rain, "
                  "speed-profile set: flying lap [s], exit steps over both laps in brackets.", "tab:sensitivity", wide=True)

    # R3: delay
    frames = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(rob, "delay", "mismatch_*.csv")))]
    if frames:
        d = pd.concat(frames)
        d["c"] = [cellv(f, l, e) for f, l, e in zip(d["finished"], d["lap_time"], d["n_track_exit"])]
        names = {"nominal": "no delay", "delay": "50 ms", "delay_comp": "50 ms, compensated",
                 "delay2_comp": "100 ms, compensated"}
        tracks = [t for t in TRACK_ORDER if t in set(d["track"])]
        rows = []
        for case in [c for c in names if c in set(d["case"])]:
            for lv in ("oracle", "onboard"):
                r = {"Delay": names[case] if lv == "oracle" else "", "Level": lv}
                for tr in tracks:
                    x = d[(d["case"] == case) & (d["track"] == tr) & (d["level"] == lv)]
                    r[tr] = x["c"].iloc[0] if len(x) else "--"
                rows.append(r)
        tex_table(pd.DataFrame(rows), os.path.join(tables, "delay.tex"),
                  "Actuation delay with and without compensation (the NMPC solves from the state predicted through "
                  "the queued commands): flying lap [s], exit steps over both laps in brackets.", "tab:delay", wide=False)

    # R4: timing without contention
    frames = [pd.read_csv(p).assign(track=os.path.basename(p)) for p in glob.glob(os.path.join(rob, "timing", "sweep_*.csv"))]
    if frames:
        d = pd.concat(frames)
        rows = [{"Level": lv, "Mean [ms]": f"{s['mean_solve_ms'].mean():.0f}", "Worst [ms]": f"{s['max_solve_ms'].max():.0f}",
                 "Failed": int(s["n_solver_fail"].sum())} for lv in LEVELS for s in [d[d["level"] == lv]] if len(s)]
        tex_table(pd.DataFrame(rows), os.path.join(tables, "timing_single.tex"),
                  "IPOPT solve times with one run at a time (control period 50 ms).", "tab:timing-single", wide=False)
    # R5 + R3: stress tests and delay, one table
    frames = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(rob, "stress_*.csv")))]
    frames += [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(rob, "delay", "mismatch_*.csv")))]
    if frames:
        d = pd.concat(frames, ignore_index=True)
        d = d[~((d["case"] == "nominal"))]  # 'base' row of the stress run is the same configuration
        d["c"] = [cellv(f, l, e) for f, l, e in zip(d["finished"], d["lap_time"], d["n_track_exit"])]
        names = {"base": "none", "rain_0.35": "rain $\\mu$ 0.35", "rain_0.30": "rain $\\mu$ 0.30",
                 "bias_1.15": "sensor +15%",
                 "onboard_floor": "onboard: floor beyond sight", "onboard_floor_bias_1.15": "same, sensor +15%",
                 "prob_mean": "prob: mixture mean in stages", "delay": "50 ms delay",
                 "delay_comp": "50 ms delay, compensated", "delay2_comp": "100 ms delay, compensated",
                 "delay3_comp": "150 ms delay, compensated"}
        tracks = [t for t in TRACK_ORDER if t in set(d["track"])]
        rows = []
        for case in [c for c in names if c in set(d["case"])]:
            r = {"Change": names[case]}
            for tr in tracks:
                for lv in ("oracle", "onboard", "prob"):
                    x = d[(d["case"] == case) & (d["track"] == tr) & (d["level"] == lv)]
                    r[f"{'Syn.' if tr == 'synthetic' else tr[:4] + '.'} {lv}"] = x["c"].iloc[0] if len(x) else "--"
            rows.append(r)
        tex_table(pd.DataFrame(rows), os.path.join(tables, "stress.tex"),
                  "Stress tests at 3~m visibility with rain and the speed-profile set (Syn.: synthetic, Osch.: "
                  "Oschersleben): flying lap [s], exit steps over both laps in brackets. Rain below 0.4 is below the braking floor; the "
                  "sensor rows overstate the friction measured within sight; delays are whole 50~ms control periods; compensated-delay rows from the second machine (Dec 11), whose undelayed laps are Syn. 9.71/9.64 and Osch. 29.56/29.80~s (oracle/onboard).",
                  "tab:stress", wide=True)
    print(tables)


def fig_visibility(final, ov, path):
    """Tracks finished (top) and finished without a track exit (bottom), of six, against visibility:
    grid runs with rain and the speed-profile set (0/3/8 m/full from the final run, 1/2/5/15 m overnight)."""
    import matplotlib.pyplot as plt
    frames = [x for x in (load_sweeps(final), load_sweeps(os.path.join(ov, "vis"))) if x is not None]
    if len(frames) < 2:
        return
    d = pd.concat(frames, ignore_index=True)
    d = d[d["terminal"] == "profile"]
    vis = sorted(set(d["d_vis"]))
    pos = {v: k for k, v in enumerate(vis)}
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.9), layout="constrained", sharex=True)
    for ax, clean, lab in ((axes[0], False, "tracks finished"), (axes[1], True, "finished, no exit")):
        for k, lv in enumerate(LEVELS):
            s = d[d["level"] == lv]
            y = [int((s[np.isclose(s["d_vis"], v)]["finished"].astype(bool)
                      & ((s[np.isclose(s["d_vis"], v)]["n_track_exit"] == 0) | (not clean))).sum()) for v in vis]
            ax.plot([pos[v] + (k - 1.5) * 0.06 for v in vis], y, marker=MARKERS[lv], color=COLORS[lv], linewidth=1.6,
                    markersize=4.5, label=lv)
        ax.set_ylim(-0.3, 6.4)
        ax.set_yticks(range(0, 7, 2))
        ax.set_ylabel(lab, color=INK, fontsize=8)
        ax.tick_params(labelsize=8)
        style(ax)
    axes[1].set_xticks(range(len(vis)), [vis_txt(v).replace(" m", "") for v in vis])
    axes[1].set_xlabel("visibility [m]", color=INK, fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=8,
               handlelength=1.6, columnspacing=0.9)
    fig.savefig(path, dpi=250)
    plt.close(fig)
    print(path)


def robustness_summary(final, rob, ov):
    """Six-track tables from the final, robustness and overnight runs, written to <ov>/tables:
    mc_all_tracks.tex (10 paired rain placements) and robustness.tex (stress, mismatch and delay, counted per track)."""
    tables = os.path.join(ov, "tables")
    os.makedirs(tables, exist_ok=True)
    rows = []
    for tr in TRACK_ORDER:
        for vis in (3, 0):
            p = os.path.join(ov, "mc10", f"mc_{tr}_vis{vis}", "summary.csv")
            if not os.path.exists(p):
                continue
            x = pd.read_csv(p).set_index("level")
            r = {"Track": SHORT.get(tr, tr), "Vis.": f"{vis} m"}
            for lv in LEVELS:
                if lv in x.index:
                    y = x.loc[lv]
                    lap = f"{y.mean_finished_flying_lap_s:.2f}" if np.isfinite(y.mean_finished_flying_lap_s) else "--"
                    r[lv] = f"{int(y.finishes)}/{int(y.trials)}, {int(y.track_exit_trials)}, {lap}"
            rows.append(r)
    if rows:
        tex_table(pd.DataFrame(rows), os.path.join(tables, "mc_all_tracks.tex"),
                  "Paired rain placements (10 per track and level, speed-profile set): finished, placements with a "
                  "track exit, mean flying lap [s] of the finishers.", "tab:mc-all", wide=True)

    def read(pattern, case_ok=None):
        fr = [pd.read_csv(f) for f in sorted(glob.glob(pattern))]
        d = pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()
        return d if case_ok is None or d.empty else d[d["case"].map(case_ok)]
    two = ("synthetic", "Oschersleben")
    stress = pd.concat([read(os.path.join(rob, f"stress_{t}.csv"), lambda c: c != "delay3_comp") for t in two]
                       + [read(os.path.join(ov, "stress", "stress_*.csv"), lambda c: c != "delay3_comp")], ignore_index=True)
    mism = pd.concat([read(os.path.join(final, "mismatch", f"mismatch_{t}.csv"),
                           lambda c: c in ("tire_soft", "tire_stiff", "mass", "kin_model")) for t in two]
                     + [read(os.path.join(ov, "mismatch", "mismatch_*.csv"),
                             lambda c: c in ("tire_soft", "tire_stiff", "mass", "kin_model"))], ignore_index=True)
    delay = pd.concat([read(os.path.join(ov, "delay", "mismatch_*.csv"), lambda c: c != "nominal"),
                       read(os.path.join(ov, "delay3", "stress_*.csv")),
                       read(os.path.join(ov, "stress", "stress_*.csv"), lambda c: c == "delay3_comp")], ignore_index=True)
    allr = pd.concat([stress, mism, delay], ignore_index=True)
    if allr.empty:
        return
    names = [("base", "none"), ("rain_0.35", "rain $\\mu$ 0.35"), ("rain_0.30", "rain $\\mu$ 0.30"),
             ("bias_1.15", "sensor +15%"), ("bias_1.30", "sensor +30%"),
             ("onboard_floor", "onboard: floor beyond sight"), ("onboard_floor_bias_1.15", "same, sensor +15%"),
             ("prob_mean", "prob: mixture mean in stages"), ("tire_soft", "tires 15% softer"),
             ("tire_stiff", "tires 15% stiffer"), ("mass", "mass +10%"), ("kin_model", "kinematic NMPC"),
             ("delay", "50 ms delay"), ("delay_comp", "50 ms delay, compensated"),
             ("delay2_comp", "100 ms delay, compensated"), ("delay3_comp", "150 ms delay, compensated")]
    rows = []
    for case, label in names:
        r = {"Change": label}
        for lv in ("oracle", "onboard", "prob"):
            x = allr[(allr["case"] == case) & (allr["level"] == lv)]
            if x.empty:
                r[lv] = "--"
                continue
            fin = x["finished"].astype(bool)
            ex = int((fin & (x["n_track_exit"] > 0)).sum())
            r[lv] = f"{int(fin.sum())}/{len(x)}" + (f" ({ex})" if ex else "")
        rows.append(r)
    tex_table(pd.DataFrame(rows), os.path.join(tables, "robustness.tex"),
              "Robustness on all six tracks, 3~m visibility with rain, speed-profile set: tracks finished, in brackets "
              "those finished with a track exit. Rain below 0.4 is below the braking floor; the sensor rows overstate "
              "the friction measured within sight; tire rows change the plant's Pacejka stiffness $B$; the kinematic "
              "NMPC plans with 75\\% of the believed friction; delays are whole 50~ms control periods; --: not run.",
              "tab:robust", wide=False)
    print(tables)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results/final")
    ap.add_argument("--robustness", default="results/robustness", help="output of scripts/robustness_rerun.ps1")
    ap.add_argument("--overnight", default="results/overnight", help="output of the overnight run (README, 'Overnight run'; six-track robustness, "
                    "10 Monte Carlo placements, visibility sweep)")
    ap.add_argument("--copy-to", default=None, metavar="DIR",
                    help="also copy the files the report includes into DIR/figures and DIR/tables (e.g. report)")
    ap.add_argument("--strict", action="store_true", help="fail if any file the report includes was not written by this run")
    a = ap.parse_args()
    figs, tables = os.path.join(a.results, "figures"), os.path.join(a.results, "tables")
    report_files = [os.path.join(figs, "gap_vis3.png"), os.path.join(a.overnight, "figures", "visibility.png"),
                    os.path.join(tables, "terminals_vis3.tex"),
                    os.path.join(a.overnight, "tables", "mc_all_tracks.tex"), os.path.join(a.overnight, "tables", "robustness.tex")]
    if a.strict:  # every input the report's figures and tables are built from must be present
        need = [os.path.join(a.results, f"sweep_{t}dyn_braking_rain_rain{v}.csv")
                for t in ("", "IMS_", "Montreal_", "Oschersleben_", "Spielberg_", "Zandvoort_") for v in ("", "_vis0")]
        need += [os.path.join(a.results, d, f) for d in ("mc_vis3", "mc_vis0", "mc_Oschersleben_vis3", "mc_Oschersleben_vis0")
                 for f in ("summary.csv", "trials.csv")]
        tracks6 = ("synthetic", "Oschersleben", "IMS", "Montreal", "Spielberg", "Zandvoort")
        tracks4 = ("IMS", "Montreal", "Spielberg", "Zandvoort")
        need += [os.path.join(a.overnight, "mc10", f"mc_{t}_vis{v}", f) for t in tracks6 for v in (3, 0)
                 for f in ("summary.csv", "trials.csv")]
        need += [os.path.join(a.robustness, f"stress_{t}.csv") for t in ("synthetic", "Oschersleben")]
        need += [os.path.join(a.results, "mismatch", f"mismatch_{t}.csv") for t in ("synthetic", "Oschersleben")]
        need += [os.path.join(a.overnight, d, f"{k}_{t}.csv") for t in tracks4
                 for d, k in (("stress", "stress"), ("mismatch", "mismatch"))]
        need += [os.path.join(a.overnight, "delay", f"mismatch_{t}.csv") for t in tracks6]
        need += [os.path.join(a.overnight, "delay3", f"stress_{t}.csv") for t in ("synthetic", "Oschersleben")]
        need += [os.path.join(a.overnight, "vis", f"sweep_{t}dyn_braking_rain_rain_vis.csv")
                 for t in ("", "IMS_", "Montreal_", "Oschersleben_", "Spielberg_", "Zandvoort_")]
        absent = [f for f in need if not os.path.exists(f)]
        if absent:
            sys.exit("missing inputs (--strict): " + ", ".join(absent))
    for f in report_files:  # so that a stale copy can never pass as this run's output
        if os.path.exists(f):
            os.remove(f)
    os.makedirs(figs, exist_ok=True)
    os.makedirs(tables, exist_ok=True)
    d = load_sweeps(a.results)
    if d is not None:
        d.to_csv(os.path.join(tables, "all_runs.csv"), index=False)
        for vis in (3.0, 0.0):
            fig_gap(d, vis, os.path.join(figs, f"gap_vis{vis:g}.png"), (a.overnight, a.results, a.robustness))
        fig_vis(d, os.path.join(figs, "gap_vs_visibility.png"))
        terminal_table(d, 3.0, os.path.join(tables, "terminals_vis3.tex"))
        timing_table(d, os.path.join(tables, "timing.tex"))
        for term in ("profile", "none", "stop"):
            for vis in (0.0, 3.0, 8.0, 1e9):
                lap_table(d, term, vis, os.path.join(tables, f"laps_{term}_vis{vis_txt(vis).replace(' m', '')}.tex"),
                          f"Flying lap [s] (exit steps over both laps in brackets), terminal set {term}, {vis_txt(vis)} visibility.",
                          f"tab:laps-{term}-{vis_txt(vis).replace(' m', '')}")
    mc_table(a.results, tables)
    mismatch_table(a.results, tables)
    mixture_table(a.results, tables)
    lmpc_table(a.results, tables)
    feasibility_summary(a.results, os.path.join(tables, "feasibility_summary.tex"))
    fig_speed(a.results, os.path.join(figs, "speed_oschersleben_vis3.png"))
    robustness_tables(a.robustness, a.results)
    if os.path.isdir(a.overnight):
        os.makedirs(os.path.join(a.overnight, "figures"), exist_ok=True)
        fig_visibility(a.results, a.overnight, os.path.join(a.overnight, "figures", "visibility.png"))
        robustness_summary(a.results, a.robustness, a.overnight)
    missing = [f for f in report_files if not os.path.exists(f)]
    if missing:
        print("missing report inputs: " + ", ".join(missing))
        if a.strict:
            sys.exit(1)
    if a.copy_to:
        import shutil
        for f in report_files:
            if os.path.exists(f):
                dest = os.path.join(a.copy_to, "figures" if f.endswith(".png") else "tables")
                os.makedirs(dest, exist_ok=True)
                shutil.copy2(f, dest)
                print("copied", f, "->", dest)


if __name__ == "__main__":
    main()
