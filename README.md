# What is terrain information worth to a racing MPC?

ME C231A final project (UC Berkeley, Fall 2026). This is a racing NMPC on an F1TENTH-scale car. Friction varies along the track and in time (terrain patches plus a rain front), and fog limits how far ahead the car can see. We compare:

- **friction information levels:** oracle, map, onboard and probabilistic;
- **visibility:** how far ahead the controller sees friction;
- **terminal formulations:** none, stop-within-sight, and a speed-profile terminal set.

Every closed-loop lap is measured against a god's-eye minimum-time OCP.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                                   # ~2 s
python scripts/run_demo.py --level oracle --terminal profile --rain
python scripts/run_demo.py --level onboard --terminal stop --vis 3 --rain
python scripts/run_sweep.py --rain --vis 3 8 1e9 --jobs 4   # 36 runs -> results/sweep*.png, sweep.csv
```

One closed-loop run (two laps) takes about 15–30 s. The solver averages about 25 ms per step with IPOPT.

## Layout

| File | What it does |
|---|---|
| `racing_mpc/track.py` | Closed track parametrized by arc length (periodic spline): curvature, widths, Frenet ↔ Cartesian. `synthetic_track()` is a 76 m test circuit. `load_f1tenth_csv()` loads f1tenth_racetracks centerlines (GPL-3.0 data, not vendored). |
| `racing_mpc/friction.py` | μ(s,t): static patches (wet 0.55, dirt 0.75) and a rain front that grows along s from t = 6 s (μ × 0.6). The same smooth expression is evaluated in NumPy (plant) and CasADi (benchmark). |
| `racing_mpc/plant.py` | Truth plant: a dynamic bicycle with F1TENTH Gym mass and geometry. It uses a simplified Pacejka tire with peak D = μF_z and a per-axle friction circle ‖[F_x, F_y]‖₂ ≤ μF_z (L2), plus a steering-rate limit. |
| `racing_mpc/info.py` | Information levels. Within visibility, every level sees the true μ. Beyond it, each level uses its own belief, `stage_mu` for the stages and `brake_mu` for the terminal set (see below). |
| `racing_mpc/velocity_profile.py` | Forward-backward friction-limited speed profiles. Used for the terminal set and for warm starts. |
| `racing_mpc/nmpc.py` | Spatial-domain NMPC (CasADi Opti + IPOPT). |
| `racing_mpc/sim.py` | Closed loop: Frenet projection, belief, terminal set, solve, plant step. Also computes the metrics. |
| `racing_mpc/benchmark.py` | God's-eye full-lap minimum-time OCP with time as a state, so the rain front is exact. |
| `racing_mpc/plots.py` | Single-run and sweep figures. |
| `scripts/` | `run_demo.py` (one configuration) and `run_sweep.py` (grid, parallel). |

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

1. **Friction margin `mu_scale = 0.75`.** The MPC uses a kinematic model while the plant is dynamic. At 0.85–0.9 of the believed friction, the plant saturates and spins in the wet hairpin. At 0.75 every lap is clean. This is model mismatch, not a tuning detail. Ways to address it:
   - a dynamic-bicycle MPC model;
   - delay and steering-lag compensation;
   - reporting the margin needed as a result.
2. **IPOPT conditioning.**
   - The friction circle must stay normalized. The unnormalized (a² + a_y² ≤ (μg)²) version caused 200-iteration failures.
   - Don't add a speed cap that duplicates the v ≤ v_max bound. It breaks LICQ and stalls the solver.
3. **Tire parameters are a modelling choice.** B = 10 and C = 1.25 put the peak slip near 0.3 rad. The F1TENTH Gym cornering stiffness (4.718 /rad) has no saturation.
4. **Benchmark scope.** The benchmark uses the same kinematic model and margin as the NMPC. It is a lower bound for that model, not for the plant.
5. **Metrics.** Metrics other than `lap_time` (which is the flying lap) are computed over both laps, including the standing start.

## First results (Nov 26, synthetic track, rain on, `mu_scale = 0.75`)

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
