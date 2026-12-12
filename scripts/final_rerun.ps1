# Frozen final rerun: every number in the report comes from this script, on one machine.
#
#   cd <your clone of the repository>
#   powershell -ExecutionPolicy Bypass -File scripts\final_rerun.ps1
#
# Writes everything under results\final\ (a new folder, so nothing older is overwritten).
# Safe to restart: each step is skipped if its output already exists.
# Run it from a normal PowerShell window without redirecting its output (no "> log.txt", no "2>&1");
# for a log, run Start-Transcript first. Python warnings on stderr do not stop it; a failing step does.
# Needs ..\f1tenth_racetracks next to the repo (see README, "Real tracks").
param([int]$Jobs = 8)

$ErrorActionPreference = "Continue"   # native stderr must not abort; failures are caught via $LASTEXITCODE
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

# E2b: James's mixture prior inside the stage friction (the variant that is not the default), synthetic, 2 trials
foreach ($v in @(3, 0)) {
    $dir = "$out\mc_mixture_stage_vis$v"
    Step "$dir\summary.csv" { python scripts/run_rain_mc.py --trials 2 --seed 231 --jobs $Jobs --vis $v --levels gaussian prob --mixture-in-stage --out $dir } "E2b mixture in stage, vis $v"
}

# E3: plant-model mismatch (synthetic and Oschersleben)
foreach ($t in @("", "Oschersleben")) {
    $name = if ($t) { $t } else { "synthetic" }
    Step "$out\mismatch\mismatch_$name.csv" { python scripts/run_mismatch.py --cases nominal tire_soft tire_stiff mass delay kin_model --jobs $Jobs --out "$out\mismatch" @(TrackArg $t) } "E3 mismatch $name"
}

# LMPC vs NMPC (synthetic, rain from lap 5): oracle at full visibility, onboard at 3 m
Step "$out\lmpc_oracle\lmpc_oracle_laps8_rain5__nmpc.npz" { python scripts/run_lmpc.py --laps 8 --rain-lap 5 --level oracle --with-nmpc --out "$out\lmpc_oracle" } "LMPC oracle"
Step "$out\lmpc_onboard_vis3\lmpc_onboard*_laps8_rain5__nmpc.npz" { python scripts/run_lmpc.py --laps 8 --rain-lap 5 --level onboard --vis 3 --with-nmpc --out "$out\lmpc_onboard_vis3" } "LMPC onboard 3 m"

# Plant validation (Jad's checks)
Step "$out\plant_validation\summary.csv" { python scripts/validate_plant.py --out-dir "$out\plant_validation" } "plant validation"

# LMPC runs next to the grid runs, so the feasibility check and the replay export see them
Get-ChildItem "$out\lmpc_*\lmpc_*.npz" | ForEach-Object {
    $dest = Join-Path "$out\runs" $_.Name
    if (-not (Test-Path $dest)) { Copy-Item $_.FullName $dest }
}

# Feasibility statistics (grid + LMPC runs) and report figures (always regenerated: cheap)
Write-Host "run   feasibility check"
python scripts/feasibility_check.py --results "$out\runs" --csv "$out\feasibility.csv"
if ($LASTEXITCODE -ne 0) { throw "failed: feasibility check" }
Write-Host "run   report figures"
python scripts/make_report_figures.py --results $out
if ($LASTEXITCODE -ne 0) { throw "failed: report figures" }
# 3D replay scenes for the video, synthetic and Oschersleben only (keeps the files small).
# This rewrites results\replays (index.js lists only these scenes); those are generated viewer files, not results.
Write-Host "run   replay export"
python scripts/export_replay.py --all --runs "$out\runs" --tracks synthetic Oschersleben
if ($LASTEXITCODE -ne 0) { throw "failed: replay export" }
Write-Host "done: $out"
