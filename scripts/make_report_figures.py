"""Report figures and LaTeX tables from the frozen final rerun (scripts/final_rerun.ps1).

    python scripts/make_report_figures.py --results results/final

Reads   <results>/sweep_*.csv, mc_*/summary.csv, mismatch/mismatch_*.csv, lmpc_*/*.json, feasibility.csv
Writes  <results>/figures/*.png and <results>/tables/*.tex (booktabs). Missing inputs are skipped.
Every figure has a table with the same numbers, so the colors never carry information alone.
"""
import argparse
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
        m = re.match(r"(?:(\w+?)_)?dyn_braking_rain_rain(_vis0)?$", name)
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


def tex_table(df, path, caption, label):
    cols = "l" * len(df.columns)
    env = "table*" if len(df.columns) > 4 else "table"  # wide tables span both columns
    lines = [rf"\begin{{{env}}}[t]", r"\centering\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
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


def fig_gap(d, vis, path):
    import matplotlib.pyplot as plt
    sel = d[(d["terminal"] == "profile") & np.isclose(d["d_vis"], vis)]
    tracks = [t for t in TRACK_ORDER if t in set(sel["track"])]
    if not tracks:
        return
    fig, ax = plt.subplots(figsize=(7.0, 2.8), layout="constrained")
    w = 0.8 / len(LEVELS)
    top = np.nanmax(sel["gap"]) if np.isfinite(sel["gap"]).any() else 1.0
    for j, lv in enumerate(LEVELS):
        for i, tr in enumerate(tracks):
            x = sel[(sel["track"] == tr) & (sel["level"] == lv)]
            xpos = i - 0.4 + w * (j + 0.5)
            if x.empty:
                continue
            if x["finished"].iloc[0]:
                ax.bar(xpos, x["gap"].iloc[0], w * 0.9, color=COLORS[lv], label=lv if i == 0 else None)
            else:  # crash: no bar, a labelled marker at the top
                ax.text(xpos, top * 1.05, "DNF", rotation=90, ha="center", va="bottom", fontsize=7, color=INK2)
                if i == 0:
                    ax.bar(np.nan, np.nan, color=COLORS[lv], label=lv)
    ax.set_xticks(range(len(tracks)), tracks)
    ax.set_ylabel("flying lap − god's-eye [s]", color=INK)
    ax.set_ylim(min(0, np.nanmin(sel["gap"])) * 1.1, top * 1.25)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_title(f"Lap-time cost of each information level (speed-profile terminal set, {vis_txt(vis)} visibility)",
                 fontsize=9, color=INK, loc="left")
    style(ax)
    fig.legend(loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.savefig(path, dpi=200)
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
    rows = []
    for p in sorted(glob.glob(os.path.join(res, "mc_*", "summary.csv"))):
        tag = os.path.basename(os.path.dirname(p))[3:]
        for r in pd.read_csv(p).itertuples():
            rows.append({"Run": tag.replace("_", " "), "Level": r.level, "Finishes": f"{r.finishes}/{r.trials}",
                         "Mean lap [s]": f"{r.mean_finished_flying_lap_s:.2f}" if np.isfinite(r.mean_finished_flying_lap_s) else "--",
                         "Exit rate (95% CI)": f"{r.track_exit_rate:.2f} [{r.track_exit_95lo:.2f}, {r.track_exit_95hi:.2f}]",
                         "Friction misses": f"{100 * r.mean_unseen_miss_rate:.1f}%"})
    if rows:
        tex_table(pd.DataFrame(rows), os.path.join(tables, "monte_carlo.tex"),
                  "Paired rain placements (5 trials per level): finishes, mean flying lap of finishers, "
                  "share of trials with a track exit (exact 95\\% interval), and share of hidden stage-friction "
                  "values above the truth.", "tab:mc")


def mismatch_table(res, tables):
    frames = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(res, "mismatch", "mismatch_*.csv")))]
    if not frames:
        return
    d = pd.concat(frames)
    d["cellv"] = [("DNF" if not f else f"{l:.2f}" + (f" ({int(e)})" if e > 0 else ""))
                  for f, l, e in zip(d["finished"], d["lap_time"], d["n_track_exit"])]
    names = {"nominal": "none", "tire_soft": "tire B $-15\\%$", "tire_stiff": "tire B $+15\\%$",
             "mass": "$m, I_z$ $+10\\%$", "delay": "50 ms delay", "kin_model": "kinematic NMPC"}
    t = d.pivot_table(index=["track", "case"], columns="level", values="cellv", aggfunc="first").reset_index()
    t.columns.name = None
    t["order"] = t["case"].map({c: i for i, c in enumerate(names)})
    t = t.sort_values(["track", "order"]).drop(columns="order")
    t["case"] = t["case"].map(names)
    t = t.rename(columns={"track": "Track", "case": "Plant change"})
    t = t[[c for c in ["Track", "Plant change"] + LEVELS if c in t.columns]]
    tex_table(t, os.path.join(tables, "mismatch.tex"),
              "Plant-model mismatch at 3 m visibility with rain (flying lap [s], exit steps in brackets). "
              "The NMPC keeps its nominal model.", "tab:mismatch")


def lmpc_table(res, tables):
    rows = []
    for p in sorted(glob.glob(os.path.join(res, "lmpc_*", "*.json"))):
        j = json.load(open(p))
        rows.append({"Run": os.path.basename(os.path.dirname(p))[5:].replace("_", " "),
                     "Laps [s]": ", ".join(f"{x:.2f}" for x in j["lap_times"]),
                     "God's-eye dry/wet [s]": f"{j['bench_dry']:.2f} / {j['bench_wet']:.2f}" if j.get("bench_wet") else f"{j['bench_dry']:.2f}"})
    if rows:
        tex_table(pd.DataFrame(rows), os.path.join(tables, "lmpc.tex"),
                  "LMPC lap times, rain from lap 5 (synthetic track).", "tab:lmpc")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results/final")
    a = ap.parse_args()
    figs, tables = os.path.join(a.results, "figures"), os.path.join(a.results, "tables")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(tables, exist_ok=True)
    d = load_sweeps(a.results)
    if d is not None:
        d.to_csv(os.path.join(tables, "all_runs.csv"), index=False)
        for vis in (3.0, 0.0):
            fig_gap(d, vis, os.path.join(figs, f"gap_vis{vis:g}.png"))
        fig_vis(d, os.path.join(figs, "gap_vs_visibility.png"))
        for term in ("profile", "none", "stop"):
            for vis in (0.0, 3.0, 8.0, 1e9):
                lap_table(d, term, vis, os.path.join(tables, f"laps_{term}_vis{vis_txt(vis).replace(' m', '')}.tex"),
                          f"Flying lap [s] (exit steps in brackets), terminal set {term}, {vis_txt(vis)} visibility.",
                          f"tab:laps-{term}-{vis_txt(vis).replace(' m', '')}")
    mc_table(a.results, tables)
    mismatch_table(a.results, tables)
    lmpc_table(a.results, tables)


if __name__ == "__main__":
    main()
