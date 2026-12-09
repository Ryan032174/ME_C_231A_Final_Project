# Robustness runs on top of the final rerun: paired rain placements on every track, sensitivity to
# the hand-picked controller settings, delay compensation, and solve times without CPU contention.
#
#   powershell -ExecutionPolicy Bypass -File scripts\robustness_rerun.ps1
#
# Writes everything under results\robustness (results\final is not touched). Safe to restart: each
# step is skipped if its output already exists. Run it from a normal PowerShell window without
# redirecting its output; for a log, run Start-Transcript first. Pause Windows Update first
# (Settings > Windows Update > Pause updates) so the PC does not restart overnight.
param([int]$Jobs = 8)

$ErrorActionPreference = "Continue"   # native stderr must not abort; failures are caught via $LASTEXITCODE
$out = "results\robustness"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$real = @("Oschersleben", "IMS", "Montreal", "Spielberg", "Zandvoort")

function TrackArg($t) { if ($t) { @("--track", "..\f1tenth_racetracks\$t\${t}_centerline.csv") } else { @() } }
function Step($done, [scriptblock]$cmd, $label) {
    if (Test-Path $done) { Write-Host "skip  $label ($done exists)"; return }
    Write-Host "run   $label"
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "failed: $label" }
}

# R1: paired rain placements on the four tracks not covered by the final rerun (5 trials x 4 levels)
foreach ($t in @("IMS", "Montreal", "Spielberg", "Zandvoort")) {
    foreach ($v in @(3, 0)) {
        $dir = "$out\mc_${t}_vis$v"
        Step "$dir\summary.csv" { python scripts/run_rain_mc.py --trials 5 --seed 231 --jobs $Jobs --vis $v --levels oracle map onboard prob --out $dir @(TrackArg $t) } "R1 Monte Carlo $t vis $v"
    }
}

# R2: sensitivity to the controller settings (synthetic and Oschersleben)
foreach ($t in @("", "Oschersleben")) {
    $name = if ($t) { $t } else { "synthetic" }
    Step "$out\sensitivity_$name.csv" { python scripts/run_sensitivity.py --jobs $Jobs --out $out @(TrackArg $t) } "R2 sensitivity $name"
}

# R3: actuation delay with and without compensation (synthetic and Oschersleben)
foreach ($t in @("", "Oschersleben")) {
    $name = if ($t) { $t } else { "synthetic" }
    Step "$out\delay\mismatch_$name.csv" { python scripts/run_mismatch.py --cases nominal delay delay_comp delay2_comp --jobs $Jobs --out "$out\delay" @(TrackArg $t) } "R3 delay $name"
}

# R4: solve times with one run at a time (no CPU contention)
Step "$out\timing\sweep_dyn_braking_rain_rain_timing.csv" { python scripts/run_sweep.py --rain --vis 3 --levels oracle map onboard prob --terminals profile --jobs 1 --out "$out\timing" --tag _timing } "R4 timing synthetic"
Step "$out\timing\sweep_Oschersleben_dyn_braking_rain_rain_timing.csv" { python scripts/run_sweep.py --rain --vis 3 --levels oracle onboard --terminals profile --jobs 1 --out "$out\timing" --tag _timing @(TrackArg "Oschersleben") } "R4 timing Oschersleben"

# R5: stress tests (rain below the braking floor, biased surface sensor, prob with a best estimate in the
#     tire model, 150 ms compensated delay)
foreach ($t in @("", "Oschersleben")) {
    $name = if ($t) { $t } else { "synthetic" }
    Step "$out\stress_$name.csv" { python scripts/run_stress.py --jobs $Jobs --out $out @(TrackArg $t) } "R5 stress $name"
}

Write-Host "done: $out"
