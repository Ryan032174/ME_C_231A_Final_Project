"""How often each saved run used the slack of its soft constraints (terminal set, track bounds, slip or friction).

    python scripts/feasibility_check.py                       # every results/run_*.npz and results/lmpc_*.npz
    python scripts/feasibility_check.py results/run_A.npz results/run_B.npz --tol 1e-3 --csv feas.csv

A step counts when the logged slack exceeds --tol. Only steps whose solve succeeded are counted; failed
solves are reported separately (with the largest terminal slack of their last iterate). A terminal count indicates that the solver used the terminal slack at
that step; if the penalty is exact (not verified), that means the hard-constrained problem had no solution there
(see README, "Exact formulation and guarantees"). Runs come from run_demo.py, run_lmpc.py or
run_sweep.py --save-runs.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

RUN = re.compile(r"^run_(?P<track>.+?)_(?P<model>dyn|kin)_(?P<level>oracle|map|onboard|prob)_"
                 r"(?P<term>none|profile|stop|lmpc)_vis(?P<vis>[0-9.e+-]+m|full)(?:_rain)?(?:_[A-Za-z0-9.]+)*\.npz$")
LMPC = re.compile(r"^lmpc_(?P<level>oracle|map|onboard|prob)(?:_vis[0-9.e+-]+m)?_laps(?P<laps>\d+).*?(?P<nmpc>__nmpc)?\.npz$")


def describe(path):
    """(model, level, terminal, visibility, laps expected) from the file name; None if unrecognised"""
    name = os.path.basename(path)
    m = RUN.match(name)
    if m:
        return m["model"], m["level"], m["term"], m["vis"], 2
    m = LMPC.match(name)
    if m:
        return "dyn", m["level"], "profile (LMPC companion)" if m["nmpc"] else "lmpc", "?", int(m["laps"])
    return None


def check(path, tol):
    info = describe(path)
    if info is None:
        raise ValueError("file name not recognised")
    model, level, term, vis, n_laps = info
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if "log_slack_term" not in z.files:
            raise KeyError("no slack log in this file")
        n = len(z["log_slack_term"])

        def get(key, default):
            return np.asarray(z[key], float) if key in z.files else np.full(n, default)

        st, sw, sf, sss = get("log_slack_term", 0.0), get("log_slack_track", 0.0), get("log_slack_fric", 0.0), get("log_slack_ss", 0.0)
        ok = get("log_ok", 1.0) > 0.5
        lm = get("log_lmpc", 0.0) > 0.5
    finished = not meta.get("dnf_reason") and len(meta.get("lap_times", [])) >= n_laps
    # the terminal constraint counted is the one active at each step: the safe set on LMPC steps, the speed cap otherwise
    term_steps = ok & lm if term == "lmpc" else ok
    term_slack = sss if term == "lmpc" else st
    return dict(file=os.path.basename(path), track=meta.get("track", "?"), model=model, level=level, terminal=term,
                visibility=vis, finished=finished,
                outcome="finished" if finished else (meta.get("dnf_reason") or "timeout"),
                steps=n, failed_solves=int(np.sum(~ok)), terminal_steps=int(np.sum(term_steps)),
                terminal_slack_steps=int(np.sum(term_steps & (term_slack > tol))),
                max_terminal_slack=float(term_slack[term_steps].max()) if term_steps.any() else 0.0,
                max_terminal_slack_failed=float(term_slack[~ok].max()) if (~ok).any() else 0.0,
                track_slack_steps=int(np.sum(ok & (sw > tol))),
                slip_or_friction_slack_steps=int(np.sum(ok & (sf > tol))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="*", help="run files (default: results/run_*.npz and results/lmpc_*.npz)")
    ap.add_argument("--results", default="results")
    ap.add_argument("--tol", type=float, default=1e-3, help="slack above this counts")
    ap.add_argument("--csv", default=None, help="also write the table to this CSV file")
    a = ap.parse_args()
    paths = a.runs or sorted(glob.glob(os.path.join(a.results, "run_*.npz")) + glob.glob(os.path.join(a.results, "lmpc_*.npz")))
    if not paths:
        sys.exit(f"no run files found in {a.results}/ (save runs with run_demo.py, run_lmpc.py or run_sweep.py --save-runs)")
    rows, skipped = [], 0
    for p in paths:
        try:
            rows.append(check(p, a.tol))
        except (KeyError, ValueError, OSError) as err:
            skipped += 1
            print(f"skip {os.path.basename(p)}: {err}")
    if not rows:
        sys.exit("no readable run files")
    w = max(len(r["file"]) for r in rows)
    head = f"{'file':{w}s}  {'outcome':9s} {'steps':>6s} {'failed':>6s} {'terminal':>9s} {'track':>6s} {'slip/fric':>9s}"
    print(head)
    print("-" * len(head))
    for r in rows:
        print(f"{r['file']:{w}s}  {r['outcome']:9s} {r['steps']:6d} {r['failed_solves']:6d} "
              f"{r['terminal_slack_steps']:4d}/{r['terminal_steps']:<4d} {r['track_slack_steps']:6d} {r['slip_or_friction_slack_steps']:9d}")
    print(f"\nColumns count successful solves with slack > {a.tol:g}; 'terminal' is slack steps / steps with that constraint active.")
    print("slip/fric: slip-angle slack (dyn) or friction-circle slack (kin).")
    groups = {}
    for r in rows:
        if r["finished"] and r["terminal"] != "none":
            groups.setdefault((r["model"], r["terminal"]), []).append(r)
    print("\nFinished runs, by model and terminal set:")
    for (model, term), sel in sorted(groups.items()):
        n, v = sum(r["terminal_steps"] for r in sel), sum(r["terminal_slack_steps"] for r in sel)
        print(f"  {model} {term:26s} runs: {len(sel):3d}   terminal slack used: {v} of {n} steps ({100 * v / max(n, 1):.2f}%)")
    left_out = sum(1 for r in rows if not r["finished"] or r["terminal"] == "none")
    print(f"Not in the totals: {left_out} run(s) that did not finish or have no terminal set, {skipped} skipped file(s).")
    print("Notes: 'stop' caps nodes past the visibility limit at zero speed, which v >= 1 m/s makes infeasible,"
          " so below 15 m visibility it always uses its slack (see README). The LMPC safe-set slack is the "
          "L-inf norm of the unscaled 6-state slack and has a quadratic-only penalty, so it is nonzero at most LMPC steps.")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"table -> {a.csv}")


if __name__ == "__main__":
    main()
