#!/usr/bin/env bash
# Linux/macOS version of scripts/final_rerun.ps1: the same steps, writing results/final/.
#
#   cd <your clone of the repository>
#   bash scripts/final_rerun.sh [JOBS]
#
# Safe to restart: each step is skipped if its output already exists.
# Needs ../f1tenth_racetracks next to the repo at commit b95c4ef (see README, "Real tracks").
set -euo pipefail
PY="${PYTHON:-python3}"   # override with PYTHON=python if needed
JOBS="${1:-8}"
OUT="results/final"
mkdir -p "$OUT/runs"
TRACKS=("" "Oschersleben" "IMS" "Montreal" "Spielberg" "Zandvoort")

track_arg() { if [ -n "$1" ]; then echo "--track ../f1tenth_racetracks/$1/${1}_centerline.csv"; fi; }
prefix() { if [ -n "$1" ]; then echo "${1}_"; fi; }
step() {  # step <output that marks it done> <label> <command...>
    local done="$1" label="$2"; shift 2
    if compgen -G "$done" >/dev/null; then echo "skip  $label ($done exists)"; return; fi   # $done may be a glob
    echo "run   $label"
    "$@"
}

# E1: visibility x information x terminal set, all tracks
for t in "${TRACKS[@]}"; do
    # shellcheck disable=SC2046
    step "$OUT/sweep_$(prefix "$t")dyn_braking_rain_rain.csv" "E1 grid ${t:-synthetic}" \
        "$PY" scripts/run_sweep.py --rain --vis 3 8 1e9 --jobs "$JOBS" --save-runs "$OUT/runs" --out "$OUT" $(track_arg "$t")
done

# E1b: zero visibility (tires only)
for t in "${TRACKS[@]}"; do
    # shellcheck disable=SC2046
    step "$OUT/sweep_$(prefix "$t")dyn_braking_rain_rain_vis0.csv" "E1 vis-0 ${t:-synthetic}" \
        "$PY" scripts/run_sweep.py --rain --vis 0 --terminals none profile --jobs "$JOBS" --save-runs "$OUT/runs" --out "$OUT" --tag _vis0 $(track_arg "$t")
done

# E2: paired rain placements (5 trials x 4 levels x 2 tracks, 3 m and 0 m)
for t in "" "Oschersleben"; do
    for v in 3 0; do
        dir="$OUT/mc_$(prefix "$t")vis$v"
        # shellcheck disable=SC2046
        step "$dir/summary.csv" "E2 Monte Carlo ${t:-synthetic} vis $v" \
            "$PY" scripts/run_rain_mc.py --trials 5 --seed 231 --jobs "$JOBS" --vis "$v" --levels oracle map onboard prob --out "$dir" $(track_arg "$t")
    done
done

# E2b: mixture prior inside the stage friction (not the default), synthetic, 2 trials
for v in 3 0; do
    dir="$OUT/mc_mixture_stage_vis$v"
    step "$dir/summary.csv" "E2b mixture in stage, vis $v" \
        "$PY" scripts/run_rain_mc.py --trials 2 --seed 231 --jobs "$JOBS" --vis "$v" --levels gaussian prob --mixture-in-stage --out "$dir"
done

# E3: plant-model mismatch (synthetic and Oschersleben)
for t in "" "Oschersleben"; do
    name="${t:-synthetic}"
    # shellcheck disable=SC2046
    step "$OUT/mismatch/mismatch_$name.csv" "E3 mismatch $name" \
        "$PY" scripts/run_mismatch.py --cases nominal tire_soft tire_stiff mass delay kin_model --jobs "$JOBS" --out "$OUT/mismatch" $(track_arg "$t")
done

# LMPC vs NMPC (synthetic, rain from lap 5): oracle at full visibility, onboard at 3 m
step "$OUT/lmpc_oracle/lmpc_oracle_laps8_rain5__nmpc.npz" "LMPC oracle" \
    "$PY" scripts/run_lmpc.py --laps 8 --rain-lap 5 --level oracle --with-nmpc --out "$OUT/lmpc_oracle"
step "$OUT/lmpc_onboard_vis3/lmpc_onboard*_laps8_rain5__nmpc.npz" "LMPC onboard 3 m" \
    "$PY" scripts/run_lmpc.py --laps 8 --rain-lap 5 --level onboard --vis 3 --with-nmpc --out "$OUT/lmpc_onboard_vis3"

# Plant validation
step "$OUT/plant_validation/summary.csv" "plant validation" \
    "$PY" scripts/validate_plant.py --out-dir "$OUT/plant_validation"

# LMPC runs next to the grid runs, so the feasibility check and the replay export see them
for f in "$OUT"/lmpc_*/lmpc_*.npz; do
    [ -e "$f" ] || continue
    dest="$OUT/runs/$(basename "$f")"
    [ -e "$dest" ] || cp "$f" "$dest"
done

# Feasibility statistics and report figures (always regenerated: cheap)
echo "run   feasibility check"
"$PY" scripts/feasibility_check.py --results "$OUT/runs" --csv "$OUT/feasibility.csv"
echo "run   report figures"
"$PY" scripts/make_report_figures.py --results "$OUT"
echo "run   replay export"
"$PY" scripts/export_replay.py --all --runs "$OUT/runs" --tracks synthetic Oschersleben
echo "done: $OUT"
