# What is terrain information worth to a racing MPC?

ME C231A final project (UC Berkeley, Fall 2026). This is a racing NMPC on an F1TENTH-scale car. Friction varies along the track and in time (terrain patches plus a rain front), and fog limits how far ahead the car can see. We compare:

- **friction information levels:** oracle, map, onboard and probabilistic;
- **visibility:** how far ahead the controller sees friction;
- **terminal formulations:** none, stop-within-sight, a speed-profile terminal set, and LMPC (a sampled safe set from stored laps).

Every closed-loop lap is measured against a god's-eye minimum-time OCP.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                                   # 15 tests, ~10 s
python scripts/run_demo.py --level map --terminal profile --vis 3 --rain      # dynamic model, braking-rain scenario
python scripts/run_demo.py --model kin --scenario baseline --rain             # the original kinematic setup
python scripts/run_sweep.py --rain --vis 3 8 1e9 --jobs 4                     # 36 runs -> results/sweep_*.png/.csv
python scripts/run_lmpc.py --laps 8                                           # LMPC learning curve (dry)
python scripts/run_lmpc.py --laps 8 --rain-lap 5 [--filter]                   # LMPC when rain arrives
python scripts/replay.py results/run_<...>.npz --lap 2                        # animate a saved run (MP4/GIF)
```

Working on the repo as a team: see [CONTRIBUTING.md](CONTRIBUTING.md).

Defaults: `--model dyn` and `--scenario braking_rain`. A two-lap run takes about 30–60 s, and solves average 25–80 ms depending on the machine.

## Layout

| File | What it does |
|---|---|
| `racing_mpc/track.py` | Closed track parametrized by arc length (periodic spline): curvature, widths, Frenet ↔ Cartesian. `synthetic_track()` is a 76 m test circuit. `load_f1tenth_csv()` loads f1tenth_racetracks centerlines (GPL-3.0 data, not vendored). |
| `racing_mpc/friction.py` | μ(s,t): static patches (wet 0.55, dirt 0.75, both known to the map) plus a rain front the map doesn't know. `braking_rain` (default): μ × 0.5 over the braking zone at the end of the main straight. `baseline`: μ × 0.6 on a slow section, which barely matters. The same smooth expression is evaluated in NumPy (plant) and CasADi (benchmarks). |
| `racing_mpc/plant.py` | Truth plant: a dynamic bicycle with F1TENTH Gym mass and geometry. It uses a simplified Pacejka tire with peak D = μF_z and a per-axle friction circle ‖[F_x, F_y]‖₂ ≤ μF_z (L2), plus a steering-rate limit. |
| `racing_mpc/info.py` | Information levels. Within visibility, every level sees the true μ. Beyond it, each level uses its own belief, `stage_mu` for the stages and `brake_mu` for the terminal set (see below). |
| `racing_mpc/velocity_profile.py` | Forward-backward friction-limited speed profiles. Used for the terminal set and for warm starts. |
| `racing_mpc/nmpc.py` | Spatial NMPC with the kinematic bicycle (`--model kin`). |
| `racing_mpc/nmpc_dyn.py` | Spatial NMPC with the dynamic single-track model, using the same tire law as the plant (`--model dyn`, default). Also contains LMPC (`terminal="lmpc"`). |
| `racing_mpc/sim.py` | Closed loop: Frenet projection, belief, terminal set, solve, plant step. Also computes the metrics. |
| `racing_mpc/benchmark.py` | God's-eye full-lap minimum-time OCPs, kinematic and dynamic, with time as a state so the rain front is exact. |
| `racing_mpc/plots.py` | Single-run and sweep figures. |
| `racing_mpc/runio.py` | Saves a run (log, predicted plans, track, friction) to `results/run_*.npz` for replay. |
| `scripts/` | `run_demo.py` (one configuration), `run_sweep.py` (grid, parallel), `run_lmpc.py` (LMPC learning runs), `replay.py` (animation of a saved run). |

## Replay visualizer

`run_demo.py` and `run_lmpc.py` save `results/run_*.npz`. `scripts/replay.py` animates one, at 20 fps = real time.

**Map panel:**
- the track surface coloured by friction at that instant (rain visibly spreads);
- the car and a 2 s trail;
- the MPC's predicted path;
- the visibility frontier.

**Side panels**, each with a time cursor:
- speed with the terminal speed cap;
- true μ and the μ the MPC uses;
- slip angle over the tire peak.

**Options:**
- `--lap 2`: the flying lap only.
- `--follow`: the camera follows the car (useful on the real tracks).
- `--frame 412`: one still PNG, for debugging a specific moment.
- `--out x.gif`: GIF instead of MP4.

MP4 output needs `ffmpeg`. On Windows: `winget install ffmpeg`. Without it, use `--out run.gif`.

### 3D replay

```bash
python scripts/fetch_osm.py                 # once: real surroundings of each track from OpenStreetMap (optional)
python scripts/export_replay.py --all       # after new runs: results/run_*.npz -> results/replays/
```

Then open `viewer/replay.html` in a browser (straight from disk; it needs internet for three.js) and pick a scene. Each scene puts one car per information level on the same track.

**Real scenery.** `fetch_osm.py` downloads buildings, woods, water, fields and roads around each circuit into `results/osm/`. The export fits our centerline onto the real circuit and places them at the track's scale. Without these files, or if the fit fails, the viewer uses generic scenery. Map data is not committed, so each person runs `fetch_osm.py` once. If the public servers are busy it retries; run it again later, and finished tracks are skipped. One track: `python scripts/fetch_osm.py Spielberg --radius 1500`. Map data © OpenStreetMap contributors (ODbL), credited in the viewer.

## Why the plant isn't F1TENTH Gym

In the Gym, μ only scales the linear cornering stiffness, and acceleration is clipped at `a_max = 9.51` with no μ term. Low friction therefore never saturates the tires, so the Gym can't show the effect we are studying.

## Controller (what changed after the GSI feedback)

**Cost.** The old cost Σ(−Δs_k + ‖Δu_k‖²_R) maximizes progress over a fixed time horizon. That is only a myopic proxy for minimum time. The NMPC now uses **s as the independent variable** and minimizes the actual time to cover the horizon distance:

$$\min \sum_{k=0}^{N-1} \frac{\Delta s\,(1-\kappa_k e_{y,k})}{v_k\cos e_{\psi,k}} + \sum_k \|\Delta u_k\|_R^2$$

This follows the style of Kloeser et al. 2020. MPCC (contouring control) is the other standard option.

**Model and constraints.**

- Kinematic bicycle in the Frenet frame, with x = [e_y, e_ψ, v] and u = [a, δ], integrated with RK4 in s.
- N = 30 stages with Δs = 0.5 m, so the horizon is 15 m.
- Friction circle, normalized: (a/μ_k g)² + (a_y/μ_k g)² ≤ 1 with a_y = v² tan δ / L.
- Track bounds.
- All constraints are soft, with large exact penalties.

**Terminal options** (`NMPCConfig.terminal`):

| Option | Constraint | Notes |
|---|---|---|
| `none` | — | Baseline with no feasibility guarantee. |
| `stop` | v_k² ≤ 2 μ_b g (F − s_k) at every stage, with F = s_car + visibility | The proposal's stop-within-sight constraint. It caps speed at about √(2 μ_b g · d_vis), which is the GSI's point. |
| `profile` | v_N ≤ v_safe(s_N) | v_safe comes from a backward pass over the next 40 m of known geometry, with braking friction μ_b set by the information level. It is a control-invariant set if μ_b ≤ true μ, so it's recursively feasible under a nominal model without stopping at the horizon end. |

**Information levels** (beyond the visible range):

| Level | Stage friction | Braking friction μ_b |
|---|---|---|
| `oracle` | true μ(s, t_b), broadcast every 1 s | same |
| `map` | static prior map (misses the rain) | same |
| `onboard` | the μ currently felt at the tires | floor μ_min = 0.4 |
| `prob` | Lower 5% quantile of a dry/rain friction mixture, with distance-dependent uncertainty | same |

At an unseen point with mapped friction m, the two Gaussian means are m and 0.5m. The wet mode has prior probability 0.20. Both modes use the original σ = min(0.4, hypot(0.02, 0.10d)), where d is metres beyond sight. We invert the weighted CDF at Φ(−1.645) and apply the 0.4 friction floor. This is the quantile of a distribution censored at 0.4. Within sight, `prob` keeps the measured μ minus 1.645 × 0.02, subject to the same floor. The wet probability and multiplier are modelling assumptions. The historical `prob` tables below used the single Gaussian, reproduced by `p_rain=0`.

### Paired rain experiment

```bash
python scripts/run_rain_mc.py --trials 5 --seed 231 --jobs 4 --out results/mc_synthetic
python scripts/run_rain_mc.py --trials 5 --seed 231 --jobs 4 --track ../f1tenth_racetracks/Oschersleben/Oschersleben_centerline.csv --out results/mc_oschersleben
```

Each trial gives `map`, `gaussian` (old prior) and `prob` identical rain, with a fresh two-lap dynamic NMPC run for each. Defaults are 3 m visibility and a speed-profile terminal set. The rain start varies uniformly within ±5% of a lap around the nominal braking-rain start, conditional on clearing mapped terrain by one smoothing width. The strength multiplier is uniform on [0.45, 0.55]. Length, onset, growth rate and static terrain stay fixed. Use `--jitter-frac 0.5` to sample admissible starts around the entire circuit, or `--factor-range 0.5 0.5` to vary placement alone. `--levels oracle map onboard prob` runs Samuel's four beliefs on the same trial IDs.

`trials.csv` records the sampled conditions, exit steps, maximum excursion, finish status, solver failures, flying lap and hidden-friction checks. A hidden-stage miss occurs when the unscaled friction supplied to the controller exceeds true friction at that midpoint and solve time by more than 1e-9. `summary.csv` averages miss fractions equally across trials. It gives exact 95% binomial intervals across independent placements for any car-edge exit and for simulator-declared DNF. Timeouts are counted separately, and flying-lap means use finishers. The 5% target applies to one friction prediction under the assumed prior. Lap outcomes are measured in closed loop.

**Next formulation:** LMPC. It uses a sampled safe set plus a Q-function terminal cost built from stored laps (Rosolia & Borrelli). Rain breaks LMPC's assumption that conditions are identical every lap, and that is part of what we want to show.

## Known issues / modelling choices (read before trusting numbers)

1. **Kinematic model needs `mu_scale = 0.75`; the dynamic model runs at 0.95.** The kinematic MPC can't see slip build-up or steering lag. At 0.85–0.9 of the believed friction, the plant saturates and spins in the wet hairpin. At 0.75 every lap is clean. This is model mismatch, not a tuning detail. Ways to address it:
   - a dynamic-bicycle MPC model;
   - delay and steering-lag compensation;
   - reporting the margin needed as a result.
2. **IPOPT conditioning.**
   - The friction circle must stay normalized. The unnormalized (a² + a_y² ≤ (μg)²) version caused 200-iteration failures.
   - Don't add a speed cap that duplicates the v ≤ v_max bound. It breaks LICQ and stalls the solver.
3. **Tire parameters are a modelling choice.** B = 10 and C = 1.25 put the peak slip near 0.3 rad. The F1TENTH Gym cornering stiffness (4.718 /rad) has no saturation.
4. **Benchmark scope.** Each benchmark uses the same model and margin as its NMPC, so it is a lower bound for that model. The dynamic one also respects the slip-angle limit.
5. **Metrics.** Metrics other than `lap_time` (which is the flying lap) are computed over both laps, including the standing start.

## First results (kinematic model, `baseline` scenario, rain on, `mu_scale = 0.75`)

Flying lap times [s]. The god's-eye OCP gives 10.56 s. Figures and CSV are in `docs/figures/`.

| terminal | level | 3 m | 8 m | full |
|---|---|---|---|---|
| stop | oracle / map / onboard / prob | 15.3 / 15.4 / 18.2 / 16.6 | 12.6 / 12.3 / 12.9 / 12.8 | 11.9 |
| profile | oracle / map / onboard / prob | 11.9 / 12.1 / 12.2 / 12.0 | 11.9 / 12.0 / 11.9 / 12.0 | 11.9 |
| none | oracle / map / onboard / prob | 11.9 / 12.1 / 12.0 / 12.0 | 11.9 / 12.0 / 12.0 / 12.0 | 11.9 |

- **Stop-within-sight is very costly in fog.** At 3 m visibility it adds 3.4–6.3 s, which confirms the GSI's point. It also produced a few track exits at 3 m and 8 m. The speed-profile terminal set removes almost all of that cost.
- **The information levels barely differ yet (≤ 0.3 s).** The scenario isn't discriminating. With a 25% friction margin, missing the rain (μ = 0.6) never pushes the commanded acceleration past the true limit (max 0.95). Next steps:
  - make the rain harsher or move it onto a fast corner;
  - shrink the margin by fixing the model mismatch.

## Dynamic model + braking-rain scenario (provisional rerun, Nov 27)

`--model dyn` runs at 95% of the believed friction with no slip past the tire peak. Dry, it reached 9.30 s against a 9.21 s benchmark (before the steering-penalty change in 9f523c9).

**Provisional numbers.** All results below were rerun overnight on Nov 26–27 on one machine after the steering-rate penalty change (9f523c9). The controller is not frozen yet, so every table will be regenerated after the Dec 4 freeze. Flying lap times [s] with the rain on. The god's-eye OCP gives 9.48 s. "(n×)" counts steps with the car's edge outside the track. DNF means the car left the track or stalled for 1 s. The figure `docs/figures/sweep_dyn_braking_rain_rain_lap_time.png` predates this rerun.

| terminal | level | 3 m | 8 m | full |
|---|---|---|---|---|
| profile | oracle | 9.60 | 9.98 | 9.79 |
| profile | map (wrong prior) | 10.30 (15×) | 9.61 | 9.98 |
| profile | onboard | 9.65 | 9.95 | 9.98 |
| profile | prob | 10.03 | 9.88 | 10.07 |
| none | oracle / map / onboard / prob | 9.65 / 10.36 (16×) / 9.76 / 10.04 | 9.69 / 9.72 / 9.67 / 10.42 | 10.11 / 9.69 / 9.69 / 9.96 (4×) |
| stop | oracle / map / onboard / prob | 14.47 / 13.94 / 16.23 / 16.49 | 10.19 (2×) / 10.17 (3×) / 10.64 / 10.79 | 9.69 / 9.69 / 9.69 / 9.96 (4×) |

**What this says (synthetic track)**

- **A wrong prior (map) is the dangerous case.** At 3 m it is the only level that leaves the track, with or without the speed-profile terminal set (15× / 16×), and it is about 0.7 s slower than the oracle: it drives at dry-road speed into rain it cannot see.
- **The speed-profile terminal set no longer changes the outcome here.** Since the steering-penalty change, every level finishes without it too, and it does not stop the wrong prior from leaving the track, because the set is built from the same wrong friction.
- **A conservative floor is safe and nearly free.** Onboard-only (braking floor μ_min = 0.4 beyond sight) never leaves the track and stays within noise of the oracle.
- **Stop-within-sight is safe but very slow:** about +4.5 to +6.9 s at 3 m, which is the GSI's point.
- **Noise.** The oracle's lap varies between 9.60 and 10.11 s across visibilities on this track although its information barely changes, so differences under about 0.4 s on the synthetic track are not effects. Repeated runs with perturbed rain are needed for error bars.

**LMPC** (`scripts/run_lmpc.py`; spatial local LMPC: convex hull of stored states at s_N on previous laps, Q = recorded time over the next 30 m)

Provisional rerun, Nov 27, after the steering-penalty fix (9f523c9); rain arrives on lap 5; wet benchmark 9.48 s, dry 9.24 s.

| Level, visibility | Laps 1–4 (dry) [s] | Laps 5–8 (rain) [s] | Exits |
|---|---|---|---|
| oracle, full | 9.84 / 9.75 / 9.46 / 9.52 | 9.59 / 9.50 / 9.61 / 9.54 | 0 |
| oracle, full, `--filter` | 9.84 / 9.75 / 9.46 / 9.52 | 9.61 / 9.52 / 9.74 / 9.78 | 0 |
| onboard, 3 m | 9.76 / 9.43 / 9.34 / 9.52 | 9.68 / 9.68 / 9.75 / 9.68 | 0 |
| map, 3 m | 9.84 / 9.75 / 9.46 / 9.52 | DNF on lap 5 | 24 |

- **Rain no longer breaks LMPC.** Before the fix, lap 5 took 13.1 s with a spin; that divergence came from the same steering instability as the oracle crashes. Now the oracle's rain laps are within about 1.5% of the wet benchmark, and the condition-aware filter is no longer needed (it is slightly slower).
- **Information decides here too.** With map information at 3 m, LMPC crashes on the first rain lap; with the onboard floor it finishes every lap with no exits, about 0.1–0.2 s behind the oracle.
- **Cost of the fix.** Dry LMPC laps are 9.46–9.52 s against the 9.24 s benchmark (they were 9.27–9.30 s before).

## Real tracks (f1tenth_racetracks), provisional rerun Nov 27

```bash
git clone --depth 1 https://github.com/f1tenth/f1tenth_racetracks ../f1tenth_racetracks   # GPL-3.0, not vendored
python scripts/run_sweep.py --rain --vis 3 8 1e9 --jobs 4 --track ../f1tenth_racetracks/Oschersleben/Oschersleben_centerline.csv
```

- **Tracks:** Oschersleben (258 m), IMS, Montreal, Spielberg and Zandvoort, all with 1.1 m half-width. Raw centerlines are smoothed with a 1 m Gaussian (`load_f1tenth_csv(smooth=1.0)`), because the raw points produce spurious curvature spikes (radius down to 0.44 m on some tracks).
- **Rain:** placed automatically over each track's biggest braking zone (`friction.biggest_braking_zone`): μ × 0.5 from 6 m before braking starts to 2 m past the apex. A terrain patch that would overlap the rain is moved, so rain never lands on a wet patch (this changes only Spielberg).
- **Provisional:** same overnight rerun and caveats as the synthetic table above.

**Oschersleben** (god's-eye OCP 28.83 s):

| terminal | level | 3 m | 8 m | full |
|---|---|---|---|---|
| profile | oracle | 29.35 | 29.35 | 29.35 |
| profile | map (wrong prior) | DNF | 30.75 (28×) | 29.35 |
| profile | onboard | 29.66 | 29.56 | 29.35 |
| profile | prob | DNF | 29.70 | 30.54 |
| none | oracle / map / onboard / prob | 29.46 / DNF / 29.49 / 30.45 | 29.46 / 30.57 (30×) / 29.63 / 29.78 | 29.46 / 29.46 / 29.46 / 30.01 |
| stop | oracle / map / onboard / prob | 45.38 / 44.84 / 57.09 / 57.12 | 31.33 / 31.17 / 35.84 / 36.65 | 29.46 / 29.46 / 29.46 / 30.01 |

**All five real tracks at 3 m visibility** (lap time [s]; god's-eye OCP in brackets):

| track (god's-eye) | terminal | oracle | map | onboard | prob |
|---|---|---|---|---|---|
| Oschersleben (28.83) | profile / none / stop | 29.35 / 29.46 / 45.38 | DNF / DNF / 44.84 | 29.66 / 29.49 / 57.09 | DNF / 30.45 / 57.12 |
| IMS (28.69) | profile / none / stop | 28.80 / 28.81 / 48.66 | 28.79 / 28.80 / 48.04 | 28.80 / 28.75 / 66.58 | 28.93 / 28.88 / 66.57 |
| Montreal (30.44) | profile / none / stop | 30.95 / 31.14 / 50.63 | DNF / DNF / 50.27 | 31.03 / 31.34 / 64.68 | 32.65 (11×) / 32.03 (16×) / 64.65 |
| Spielberg (36.32) | profile / none / stop | 37.24 / 36.85 / 59.35 | DNF / DNF / 58.70 | 37.16 / 37.05 / 77.53 | 38.09 / 38.03 / 77.38 |
| Zandvoort (40.82) | profile / none / stop | 41.71 / 41.56 / 66.84 | DNF / DNF / 66.80 | 41.57 / 41.64 / 85.09 | 44.05 (13×) / 43.59 (4×) / 85.06 |

<details><summary>IMS: full table</summary>

| terminal | level | 3 m | 8 m | full |
|---|---|---|---|---|
| profile | oracle | 28.80 | 28.80 | 28.80 |
| profile | map | 28.79 | 28.78 | 28.80 |
| profile | onboard | 28.80 | 28.77 | 28.80 |
| profile | prob | 28.93 | 28.87 | 28.83 |
| none | oracle / map / onboard / prob | 28.81 / 28.80 / 28.75 / 28.88 | 28.81 / 28.77 / 28.79 / 28.85 | 28.81 / 28.81 / 28.81 / 28.81 |
| stop | oracle / map / onboard / prob | 48.66 / 48.04 / 66.58 / 66.57 | 30.39 / 30.45 (2×) / 39.01 / 39.02 | 28.81 / 28.81 / 28.81 / 28.81 |

</details>

<details><summary>Montreal: full table</summary>

| terminal | level | 3 m | 8 m | full |
|---|---|---|---|---|
| profile | oracle | 30.95 | 30.95 | 30.95 |
| profile | map | DNF | DNF | 30.95 |
| profile | onboard | 31.03 | 31.11 | 30.95 |
| profile | prob | 32.65 (11×) | 31.88 (25×) | 31.49 (5×) |
| none | oracle / map / onboard / prob | 31.14 / DNF / 31.34 / 32.03 (16×) | 31.14 / DNF / 30.98 / 32.58 (36×) | 31.14 / 31.14 / 31.14 / 31.82 |
| stop | oracle / map / onboard / prob | 50.63 / 50.27 / 64.68 / 64.65 | 32.56 / 32.62 / 39.56 / 39.92 | 31.14 / 31.14 / 31.14 / 31.82 |

</details>

<details><summary>Spielberg: full table</summary>

| terminal | level | 3 m | 8 m | full |
|---|---|---|---|---|
| profile | oracle | 37.24 | 37.24 | 37.24 |
| profile | map | DNF | DNF | 37.24 |
| profile | onboard | 37.16 | 37.03 | 37.24 |
| profile | prob | 38.09 | 37.96 | 37.35 |
| none | oracle / map / onboard / prob | 36.85 / DNF / 37.05 / 38.03 | 36.85 / 38.12 (50×) / 37.13 / 37.36 | 36.85 / 36.85 / 36.85 / 37.70 |
| stop | oracle / map / onboard / prob | 59.35 / 58.70 / 77.53 / 77.38 | 39.97 (10×) / 39.99 (9×) / 47.40 / 47.80 | 36.85 / 36.85 / 36.85 / 37.70 |

</details>

<details><summary>Zandvoort: full table</summary>

| terminal | level | 3 m | 8 m | full |
|---|---|---|---|---|
| profile | oracle | 41.71 | 41.71 | 41.71 |
| profile | map | DNF | 42.69 (10×) | 41.71 |
| profile | onboard | 41.57 | 41.53 | 41.71 |
| profile | prob | 44.05 (13×) | DNF | 42.59 |
| none | oracle / map / onboard / prob | 41.56 / DNF / 41.64 / 43.59 (4×) | 41.56 / DNF / 41.41 / 42.32 | 41.56 / 41.56 / 41.56 / 42.23 |
| stop | oracle / map / onboard / prob | 66.84 / 66.80 / 85.09 / 85.06 | 45.36 / 44.86 / 52.55 / 52.93 | 41.56 / 41.56 / 41.56 / 42.23 |

</details>

**What this says (real tracks)**

- **The oracle never needs a terminal set.** It finishes every track at every visibility with no exits, with or without the speed-profile set. The earlier finding that "without a terminal set even the oracle crashes on Oschersleben" came from a steering instability, fixed in 9f523c9, not from the short horizon.
- **A wrong prior is what crashes, and the speed-profile set does not save it.** At 3 m the map level fails to finish on Oschersleben, Montreal, Spielberg and Zandvoort, with or without the set, because the set is built from the same wrong friction.
- **Stop-within-sight is the only formulation with which the wrong prior finishes every track** (with a few exits at 8 m on Spielberg and IMS), but it costs 1.5–2.3× the lap time at 3 m.
- **A conservative floor gets most of the oracle's value.** Onboard-only finishes every track with no exits, within about 0.3 s of the oracle.
- **Calibrated uncertainty is not enough when its mean is wrong.** prob (a Gaussian around the map) leaves the track on Montreal at every visibility, and DNFs on Oschersleben (3 m) and Zandvoort (8 m) with the speed-profile set.
- **IMS shows no information effect at all.** Its rain zone is too short to matter; this is a scenario limitation, not a result.

**Controller robustness fixes found on this track** (they also apply to the synthetic results):

- **Infeasible initial state.** The plant can overshoot v_max slightly (10.65 m/s under full throttle). The MPC's initial state then violated its own hard v ≤ v_max bound, making the problem infeasible at corner entry. The measured speed is now clamped into the bounds.
- **Fallback and retry.** On a failed solve, the dynamic controller replays its last plan instead of freezing the steering, and the solve is retried once from a cold start.
- **Result:** 0 failures in 801 solves on an oracle lap, down from 28.
- **Steering-rate penalty (9f523c9).** With the old weight (r_ddelta = 1e-3) the controller flicked the steering in fast S-bends at 10 m/s and slid at 40–48° sideslip on IMS and Zandvoort. Raising it to 0.01 removes the slides; the oracle lap gets about 0.2–0.4 s slower on the synthetic track and Oschersleben.

## Open problems (next steps)

1. **LMPC.** Rain is handled since the steering fix (see above). Still open: recover the dry-lap pace lost to the steering penalty, and test LMPC on the real tracks.
2. **Prob level.** Rerun the paired rain experiment on the frozen controller for the report.
3. **Show the terminal set's value differently.** After the steering fix the oracle no longer needs it, and it does not rescue a wrong prior. Candidates: harsher scenarios (rain beyond sight on a fast corner), a terminal set built from the onboard floor for every level, or the feasibility argument itself.
4. **Error bars.** Lap times vary by up to about 0.4 s between near-identical runs on the synthetic track; repeat runs with perturbed rain placement before comparing small gaps.
5. **Freeze the controller and rerun every grid once** before the report. Every solver or penalty fix so far has shifted the numbers.
