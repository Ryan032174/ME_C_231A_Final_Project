# Frozen final rerun: every number in the report comes from this script, on one machine.
#
#   cd C:\Users\Admin\Desktop\ME_C_231A_Final_Project
#   powershell -ExecutionPolicy Bypass -File scripts\final_rerun.ps1
#
# Writes everything under results\final\ (a new folder, so nothing older is overwritten).
# Safe to restart: each step is skipped if its output already exists.
# Needs ..\f1tenth_racetracks next to the repo (see README, "Real tracks").
param([int]$Jobs = 8)

$ErrorActionPreference = "Stop"
$out = "results\final"
New-Item -ItemType Directory -Force -Path $out, "$out\runs" | Out-Null
$tracks = @("", "Oschersleben", "IMS", "Montreal", "Spielberg", "Zandvoort")

function TrackArg($t) { if ($t) { @("--track", "..\f1tenth_racetracks\$t\${t}_centerline.csv") } else { @() } }
function Prefix($t) { if ($t) { "${t}_" } else { "" } }
function Step($done, [scriptblock]$cmd, $label) {
    if (Test-Path $done) { Write-Host "skip  $label ($done exists)"; return }
    Write-Host "run   $label"
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "failed: $label" }
}

# E1: visibility x information x terminal set, all tracks (216 runs)
foreach ($t in $tracks) {
    $csv = "$out\sweep_$(Prefix $t)dyn_braking_rain_rain.csv"
    Step $csv { python scripts/run_sweep.py --rain --vis 3 8 1e9 --jobs $Jobs --save-runs "$out\runs" --out $out @(TrackArg $t) } "E1 grid $t"
}

# E1b: zero visibility (tires only); stop-within-sight is degenerate at 0 m (48 runs)
foreach ($t in $tracks) {
    $csv = "$out\sweep_$(Prefix $t)dyn_braking_rain_rain_vis0.csv"
    Step $csv { python scripts/run_sweep.py --rain --vis 0 --terminals none profile --jobs $Jobs --save-runs "$out\runs" --out $out --tag _vis0 @(TrackArg $t) } "E1 vis-0 $t"
}

# E2: error bars, paired rain placements (5 trials x 4 levels x 2 tracks, 3 m and 0 m)
foreach ($t in @("", "Oschersleben")) {
    foreach ($v in @(3, 0)) {
        $dir = "$out\mc_$(Prefix $t)vis$v"
        Step "$dir\summary.csv" { python scripts/run_rain_mc.py --trials 5 --seed 231 --jobs $Jobs --vis $v --levels oracle map onboard prob --out $dir @(TrackArg $t) } "E2 Monte Carlo $t vis $v"
    }
}

# E3: plant-model mismatch (synthetic and Oschersleben)
foreach ($t in @("", "Oschersleben")) {
    $name = if ($t) { $t } else { "synthetic" }
    Step "$out\mismatch\mismatch_$name.csv" { python scripts/run_mismatch.py --jobs $Jobs --out "$out\mismatch" @(TrackArg $t) } "E3 mismatch $name"
}

# LMPC vs NMPC (synthetic, rain from lap 5): oracle at full visibility, onboard at 3 m
Step "$out\lmpc_oracle\lmpc_oracle_laps8_rain5__nmpc.npz" { python scripts/run_lmpc.py --laps 8 --rain-lap 5 --level oracle --with-nmpc --out "$out\lmpc_oracle" } "LMPC oracle"
Step "$out\lmpc_onboard_vis3\lmpc_onboard_laps8_rain5__nmpc.npz" { python scripts/run_lmpc.py --laps 8 --rain-lap 5 --level onboard --vis 3 --with-nmpc --out "$out\lmpc_onboard_vis3" } "LMPC onboard 3 m"

# Feasibility statistics and report figures
Step "$out\feasibility.csv" { python scripts/feasibility_check.py --results "$out\runs" --csv "$out\feasibility.csv" } "feasibility check"
Step "$out\figures" { python scripts/make_report_figures.py --results $out } "report figures"
# 3D replay scenes for the video (regenerated files in results\replays; open viewer\replay.html)
python scripts/export_replay.py --all --runs "$out\runs"
Write-Host "done: $out"
