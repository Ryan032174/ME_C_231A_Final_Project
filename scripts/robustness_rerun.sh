#!/usr/bin/env bash
# Linux/macOS version of scripts/robustness_rerun.ps1: the same steps, writing results/robustness/.
#
#   bash scripts/robustness_rerun.sh [JOBS]
#
# Safe to restart: each step is skipped if its output already exists.
set -euo pipefail
PY="${PYTHON:-python3}"   # override with PYTHON=python if needed
JOBS="${1:-8}"
OUT="results/robustness"
mkdir -p "$OUT"

track_arg() { if [ -n "$1" ]; then echo "--track ../f1tenth_racetracks/$1/${1}_centerline.csv"; fi; }
step() {  # step <output that marks it done> <label> <command...>
    local done="$1" label="$2"; shift 2
    if [ -e "$done" ]; then echo "skip  $label ($done exists)"; return; fi
    echo "run   $label"
    "$@"
}

# R1: paired rain placements on the four tracks not covered by the final rerun
for t in IMS Montreal Spielberg Zandvoort; do
    for v in 3 0; do
        dir="$OUT/mc_${t}_vis$v"
        # shellcheck disable=SC2046
        step "$dir/summary.csv" "R1 Monte Carlo $t vis $v" \
            "$PY" scripts/run_rain_mc.py --trials 5 --seed 231 --jobs "$JOBS" --vis "$v" --levels oracle map onboard prob --out "$dir" $(track_arg "$t")
    done
done

for t in "" "Oschersleben"; do
    name="${t:-synthetic}"
    # R2: sensitivity to the controller settings
    # shellcheck disable=SC2046
    step "$OUT/sensitivity_$name.csv" "R2 sensitivity $name" \
        "$PY" scripts/run_sensitivity.py --jobs "$JOBS" --out "$OUT" $(track_arg "$t")
    # R3: actuation delay with and without compensation
    # shellcheck disable=SC2046
    step "$OUT/delay/mismatch_$name.csv" "R3 delay $name" \
        "$PY" scripts/run_mismatch.py --cases nominal delay delay_comp delay2_comp --jobs "$JOBS" --out "$OUT/delay" $(track_arg "$t")
done

# R4: solve times with one run at a time (no CPU contention)
step "$OUT/timing/sweep_dyn_braking_rain_rain_timing.csv" "R4 timing synthetic" \
    "$PY" scripts/run_sweep.py --rain --vis 3 --levels oracle map onboard prob --terminals profile --jobs 1 --out "$OUT/timing" --tag _timing
# shellcheck disable=SC2046
step "$OUT/timing/sweep_Oschersleben_dyn_braking_rain_rain_timing.csv" "R4 timing Oschersleben" \
    "$PY" scripts/run_sweep.py --rain --vis 3 --levels oracle onboard --terminals profile --jobs 1 --out "$OUT/timing" --tag _timing $(track_arg Oschersleben)

# R5: stress tests
for t in "" "Oschersleben"; do
    name="${t:-synthetic}"
    # shellcheck disable=SC2046
    step "$OUT/stress_$name.csv" "R5 stress $name" \
        "$PY" scripts/run_stress.py --jobs "$JOBS" --out "$OUT" $(track_arg "$t")
done

echo "done: $OUT"
