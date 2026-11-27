# What is terrain information worth to a racing MPC?

ME C231A final project (UC Berkeley, Fall 2026). This is a racing NMPC on an F1TENTH-scale car. Friction varies along the track and in time (terrain patches plus a rain front), and fog limits how far ahead the car can see. We compare:

- **friction information levels:** oracle, map, onboard and probabilistic;
- **visibility:** how far ahead the controller sees friction;
- **terminal formulations:** none, stop-within-sight, a speed-profile terminal set, and LMPC (a sampled safe set from stored laps).

Every closed-loop lap is measured against a god's-eye minimum-time OCP.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                                   # 13 tests, ~10 s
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
| `prob` | μ ~ N(μ̂_map, σ²) with σ growing past the frontier. The chance constraint reduces exactly to ‖a‖₂ ≤ (μ̂ − z σ) g, with z = 1.645 (ε = 5%) | same |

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

## Dynamic model + braking-rain scenario (Nov 26 evening): the levels now separate

`--model dyn` runs at 95% of the believed friction with no slip past the tire peak. Dry, it reaches 9.30 s against a 9.21 s benchmark.

Flying lap times [s] with the rain on, final rerun Nov 26 night. Everything is included: the DNF stop, interpolated lap times, the slack ranking, prob σ growing 0.1/m with a 0.4 cap, the x0 clamp, and plan-replay fallback. The god's-eye OCP gives 9.47 s. "(n×)" counts steps with the car's edge outside the track. DNF means the car left the track or stalled for 1 s. Figure: `docs/figures/sweep_dyn_braking_rain_rain_lap_time.png`.

| terminal | level | 3 m | 8 m | full |
|---|---|---|---|---|
| profile | oracle | 9.53 | 9.53 | 9.53 |
| profile | map (wrong prior) | 9.92 (9×) | 9.59 | 9.53 |
| profile | onboard | 9.62 | 9.61 | 9.53 |
| profile | prob | 9.96 | 9.65 | 9.74 |
| none | oracle / map / onboard / prob | 9.57 / 11.19 (30×) / 9.77 / 9.92 | 9.57 / DNF / DNF / 9.73 | 9.57 / 9.57 / 9.57 / 9.73 |
| stop | oracle / map / onboard / prob | 14.24 / 13.67 / 16.11 / 16.35 | 10.12 / 10.08 / 10.58 / 10.70 | 9.57 / 9.57 / 9.57 / 9.73 |

**What this says (synthetic track)**

- **Information matters only when visibility is short.** With full visibility every level is within 0.2 s of the oracle, which is within 0.6% of the god's-eye lap.
- **The speed-profile terminal set is what makes poor information safe and fast.** With it, every level finishes, and onboard-only (floor μ_min = 0.4 beyond sight) is within 0.1 s of the oracle. Without it, map and onboard DNF at 8 m, and the wrong prior racks up 30 exit steps at 3 m.
- **A wrong prior (map) is the dangerous case.** It is the only level that leaves the track even with the terminal set, because the set is built from wrong friction.
- **Calibrated uncertainty (prob) trades speed for safety.** It has no exits, but it is about 0.4 s slower than the oracle at 3 m and about 0.2 s slower with full visibility. The tightening only helps if σ grows fast enough beyond the frontier (`docs/figures/prob_sigma_rate.png`).
- **Stop-within-sight is safe but very slow:** up to +6.9 s at 3 m, which is the GSI's point.

**LMPC** (`scripts/run_lmpc.py`; spatial local LMPC: convex hull of stored states at s_N on previous laps, Q = recorded time over the next 30 m)

- **Dry.** Two seed laps with the speed-profile NMPC, then LMPC: 9.58 → 9.35 → 9.27–9.30 s, which matches the dry benchmark (9.21 s) within about 1%.
- **Rain arrives on lap 5** (safe set holds only dry laps). Lap 5 takes 13.1 s, with a spin and track exits, even at the oracle level. The safe set pulls the terminal state to dry-road speeds. Adding the speed-profile cap on top makes it worse (16.7 s; the constraints conflict).
- **Condition-aware safe set (`--filter`).** It keeps only laps driven on friction ≤ the current belief, and falls back to the speed-profile NMPC when none qualify. The rain lap itself is then fine (9.55 s vs 9.47 s wet benchmark), but later LMPC laps built from one or two wet laps still diverge. This is open; see below.

## Real track: Oschersleben (f1tenth_racetracks), Nov 26 night

```bash
git clone --depth 1 https://github.com/f1tenth/f1tenth_racetracks ../f1tenth_racetracks   # GPL-3.0, not vendored
python scripts/run_sweep.py --rain --vis 3 8 1e9 --jobs 4 --track ../f1tenth_racetracks/Oschersleben/Oschersleben_centerline.csv
```

- **Track:** 258 m with 1.1 m half-width. The raw centerline is smoothed with a 1 m Gaussian (`load_f1tenth_csv(smooth=1.0)`), because the raw points produce spurious curvature spikes (radius down to 0.44 m on some tracks).
- **Rain:** placed automatically over the track's biggest braking zone (`friction.biggest_braking_zone`): μ × 0.5 from 6 m before braking starts to 2 m past the apex. The same rule works for any track.
- **Results:** flying lap times [s]. The god's-eye OCP gives 28.74 s. Figure: `docs/figures/sweep_Oschersleben_dyn_braking_rain_rain_lap_time.png`.

| terminal | level | 3 m | 8 m | full |
|---|---|---|---|---|
| profile | oracle | 29.23 | 29.23 | 29.23 |
| profile | map (wrong prior) | DNF | 30.05 (35×) | 29.23 |
| profile | onboard | 29.31 (5×) | 29.12 | 29.23 |
| profile | prob | DNF | 29.60 | 29.74 |
| none | oracle / map / onboard / prob | DNF / DNF / 29.39 / DNF | DNF / DNF / 29.27 / 29.61 | DNF / DNF / DNF / 29.72 (7×) |
| stop | oracle / map / onboard / prob | 45.13 / 44.63 / 56.76 / 56.84 | 31.11 / 30.71 / 35.71 / 35.99 | DNF / DNF / DNF / 29.72 (7×) |

**The headline result on a real track: without a terminal set, even the oracle crashes, at every visibility.**

- The 15 m horizon is shorter than the braking distance needed for Oschersleben's tight corners at 10 m/s. So `none`, and `stop` with full visibility (where the stop constraint is inactive), drive into corners they can't make.
- This is the recursive-feasibility problem in practice. It's milder on the synthetic track only because that track's corners are gentler.
- The speed-profile terminal set fixes it for every level that has reasonable information. The oracle comes within 1.7% of the god's-eye lap.

**Other findings on this track**

- **Wrong prior.** map, and prob whose mean is the map, DNF at 3 m even with the terminal set: the set is built from the wrong friction.
- **Onboard-only.** Floor-μ braking makes it robust and close to the oracle.
- **Stop-within-sight** is 1.5–2× slower at 3 m.

**Controller robustness fixes found on this track** (they also apply to the synthetic results):

- **Infeasible initial state.** The plant can overshoot v_max slightly (10.65 m/s under full throttle). The MPC's initial state then violated its own hard v ≤ v_max bound, making the problem infeasible at corner entry. The measured speed is now clamped into the bounds.
- **Fallback and retry.** On a failed solve, the dynamic controller replays its last plan instead of freezing the steering, and the solve is retried once from a cold start.
- **Result:** 0 failures in 801 solves on an oracle lap, down from 28.

## Open problems (next steps)

1. **LMPC with changing friction.** With a 1–2 lap wet safe set, the plan copies stored states exactly. Penalty ranking matters: slip and track slacks must dominate the safe-set slack, which is now the case. Still to try:
   - drop vy, r and δ from the terminal hull;
   - enlarge the hull with more offsets;
   - use time-varying weights.
2. **Prob level.** A rain-probability mixture prior instead of a Gaussian around the dry map. Repeat runs with random rain placement to report violation rates (chance constraints only promise 1 − ε).
3. **More real tracks.** BrandsHatch is the next cleanest centerline. Report a cross-track summary (lap-time gap to the god's-eye OCP, DNF count).
4. **Freeze the controller and rerun every grid once** before the report. Every solver or penalty fix so far has shifted the numbers.
