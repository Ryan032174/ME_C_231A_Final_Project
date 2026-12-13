# What is terrain information worth to a racing MPC?

ME C231A final project (UC Berkeley, Fall 2026). This is a racing NMPC on an F1TENTH-scale car. Friction varies along the track and in time (terrain patches plus a rain front), and fog limits how far ahead the car can see. We compare:

- **friction information levels:** oracle, map, onboard and probabilistic;
- **visibility (preview range):** how far ahead the controller knows the true friction, as if a road-surface sensor measured it; 0 m means it only knows what its tires feel;
- **terminal formulations:** none, stop-within-sight, a speed-profile terminal set, and LMPC (a sampled safe set from stored laps).

Every closed-loop lap is measured against a god's-eye minimum-time OCP.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                                   # 44 tests, ~40 s
python scripts/run_demo.py --level map --terminal profile --vis 3 --rain      # dynamic model, braking-rain scenario
python scripts/run_demo.py --model kin --scenario baseline --rain             # the original kinematic setup
python scripts/run_sweep.py --rain --vis 3 8 1e9 --jobs 4                     # 36 runs -> results/sweep_*.png/.csv
python scripts/run_sweep.py --rain --vis 0 --terminals none profile --jobs 4 --tag _vis0  # tires only, no preview (8 runs)
python scripts/run_lmpc.py --laps 8                                           # LMPC learning curve (dry)
python scripts/run_lmpc.py --laps 8 --rain-lap 5 [--filter] [--with-nmpc]     # LMPC when rain arrives (+ NMPC on the same laps)
python scripts/replay.py results/run_<...>.npz --lap 2                        # animate a saved run (MP4/GIF)
python scripts/feasibility_check.py                                           # how often each saved run relaxed its soft constraints
```

Working on the repo as a team: see [CONTRIBUTING.md](CONTRIBUTING.md).

Defaults: `--model dyn` and `--scenario braking_rain`. A two-lap run takes about 40 s on the synthetic track on a fast Linux machine and about 100 s on the report laptop (Oschersleben about three times longer); on the report laptop per-run mean solve times were 22–685 ms depending on the configuration and load (worst single solve 5.6 s). Run every script from the repository root (`python scripts/...`; use `python3` where `python` is not available, as on many Linux/macOS machines). The full reruns are `scripts/final_rerun.ps1` and `scripts/robustness_rerun.ps1` on Windows, or `bash scripts/final_rerun.sh` and `bash scripts/robustness_rerun.sh` on Linux/macOS (same steps). Run files saved from Dec 11 on store their settings, the git commit and the numpy/casadi versions in `meta.config` (the frozen Dec 8–9 runs predate this). Results depend slightly on the machine and library versions: the synthetic oracle lap at 3 m was 9.98 s on the report laptop and 9.71 s on a Linux machine (see the reproducibility section); outcomes reproduced for oracle, map and onboard (prob on Oschersleben flipped), lap times within 0.27 s.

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
| `scripts/` | `run_demo.py` (one configuration), `run_sweep.py` (grid, parallel; `--save-runs` keeps every run for the viewers), `run_lmpc.py` (LMPC learning runs), `replay.py` and `driver_view.py` (2D animations of a saved run), `export_replay.py` (scenes for the 3D viewer), `fetch_osm.py` and `osm_scenery.py` (real surroundings from OpenStreetMap), `feasibility_check.py` (constraint-violation counts from saved runs); experiments for the report: `run_rain_mc.py`, `run_mismatch.py`, `run_sensitivity.py`, `run_stress.py`, `validate_plant.py`, `run_corner_preview.py`; `make_report_figures.py` (report figures and tables). |
| `viewer/replay.html` | 3D replay in the browser (three.js); see "3D replay" below. |

## Replay visualizer

`run_demo.py` (and `run_sweep.py --save-runs`) save `results/run_*.npz`; `run_lmpc.py` saves `results/lmpc_*.npz`. `scripts/replay.py` animates one, at 20 fps = real time.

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

Then open `viewer/replay.html` in a browser (straight from disk; it needs internet for three.js) and pick a scene. Each scene compares runs that differ in exactly one setting, grouped in the scene menu:

- **beliefs:** one car per information level (same track, terminal set, visibility);
- **terminal sets:** same belief and visibility;
- **visibilities:** same belief and terminal set, e.g. 0 m vs 3 m;
- **prediction models:** dynamic vs kinematic NMPC;
- **controllers:** LMPC vs the speed-profile NMPC on the same laps (`run_lmpc.py --with-nmpc`).

Only saved runs can be replayed: `run_demo.py`, `run_lmpc.py`, or `run_sweep.py --save-runs`. `run_sweep.py --save-runs` replaces an earlier run with the same settings; `run_demo.py` and `run_lmpc.py` refuse unless given `--force`. `export_replay.py --all --tracks Oschersleben Montreal` or `--kinds beliefs controllers` limits what is exported, which keeps the viewer files small after a full grid. At 0 m visibility no fog is drawn and the camera label says "tires only".

**Real scenery.** `fetch_osm.py` downloads buildings, woods, water, fields and roads around each circuit into `results/osm/`. The export fits our centerline onto the real circuit (ignoring kart tracks and pit lanes) and places them at the track's scale. Without these files, or if the fit fails, the viewer uses generic scenery. Map data is not committed, so each person runs `fetch_osm.py` once. If the public servers are busy it retries; run it again later, and finished tracks are skipped. One track: `python scripts/fetch_osm.py Spielberg --radius 1500`. Map data © OpenStreetMap contributors (ODbL), credited in the viewer.

## Why the plant isn't F1TENTH Gym

In the Gym, μ only scales the linear cornering stiffness, and acceleration is clipped at `a_max = 9.51` with no μ term. Low friction therefore never saturates the tires, so the Gym can't show the effect we are studying.

## Controller (what changed after the GSI feedback)

**Cost.** The old cost Σ(−Δs_k + ‖Δu_k‖²_R) maximizes progress over a fixed time horizon. That is only a myopic proxy for minimum time. The NMPC now uses **s as the independent variable** and minimizes the actual time to cover the horizon distance. For the dynamic NMPC used for every reported result (trapezoidal time, acceleration change and steering rate penalised, plus slack penalties; full problem under Exact formulation below):

$$\min \sum_{k=0}^{N-1}\left[\frac{\Delta s}{2}\left(\frac{1}{\dot s_k}+\frac{1}{\dot s_{k+1}}\right) + r_a\,(a_k-a_{k-1})^2 + r_{\dot\delta}\,\dot\delta_k^2\right] + \text{slack penalties}$$

The earlier kinematic NMPC (`racing_mpc/nmpc.py`, kept as a baseline and for the mismatch test) uses $\sum_k \Delta s\,(1-\kappa_k e_{y,k})/(v_k\cos e_{\psi,k}) + \sum_k \|\Delta u_k\|_R^2$.

This follows the style of Kloeser et al. 2020. MPCC (contouring control) is the other standard option.

For the dynamic model the denominator is the progress rate ṡ = (v_x cos e_ψ − v_y sin e_ψ)/(1 − κ e_y).

**Model and constraints.**

- **Dynamic single-track model (default, `nmpc_dyn.py`)** in the Frenet frame: x = [e_y, e_ψ, v_x, v_y, r, δ], u = [a, steering rate]. It uses the same simplified Pacejka tire law as the plant, integrated in s with the implicit trapezoidal rule, keeps both slip angles below 80% of the tire peak, and uses 95% of the believed friction.
- **Kinematic bicycle (`--model kin`, `nmpc.py`):** x = [e_y, e_ψ, v], u = [a, δ], integrated with RK4 in s. It needs 75% of the believed friction (Known issues 1).
- N = 30 stages with Δs = 0.5 m, so the horizon is 15 m. Visibility sets where the true friction ends and the belief starts (see Information levels).
- Friction, normalized: kinematic (a/μ_k g)² + (a_y/μ_k g)² ≤ 1 with a_y = v² tan δ / L; dynamic (a/(c_μ μ_k g))² ≤ 0.98 per axle, with the lateral share built into the tire law.
- Track bounds, slip angles and the terminal constraint are soft (slack variables with large penalties); the friction limit (dynamic model; soft for `--model kin`), input limits and state bounds are hard. The exact problem is written out under "Exact formulation and guarantees" below.

**Terminal options** (`DynNMPCConfig.terminal`; `NMPCConfig.terminal` for the kinematic model):

| Option | Constraint | Notes |
|---|---|---|
| `none` | — | Baseline with no feasibility guarantee. |
| `stop` | v_k² ≤ 2 c_μ μ_b g (F − s_k) at every stage, with F = s_car + visibility | The proposal's stop-within-sight constraint. It caps speed at about √(2 μ_b g · d_vis). As implemented it is relaxed beyond the visibility limit; see "Exact formulation and guarantees". |
| `profile` | v_N ≤ v_safe(s_N) | v_safe comes from a backward pass over the next 40 m of known geometry, with braking friction μ_b set by the information level. Under A1–A5 below it keeps the NMPC nominally recursively feasible; a safety argument would also need S (belief ≤ truth). |
| `lmpc` | terminal state in the convex hull of stored states near s_N from previous laps, terminal cost Q = recorded time to cover the next 30 m | Rosolia & Borrelli; `run_lmpc.py`. The first laps are driven with `profile` to fill the safe set. |

**Visibility as a preview range.** Within it, every level knows the true μ, as if a road-surface sensor (for example a camera classifying wet and dry asphalt) measured it, and fog shortens that range. Beyond it, each level uses its belief. At 0 m a level knows only the friction under its tires and uses its belief over the whole 15 m horizon. The perfect estimate inside the range is an idealization; a biased sensor is tested in the stress runs (`seen_bias`). Onboard brakes with max(μ, 0.4) within the range.

**Information levels** (beyond the visible range):

| Level | Stage friction | Braking friction μ_b |
|---|---|---|
| `oracle` | true μ(s, t_b), broadcast every 1 s | same |
| `map` | static prior map (misses the rain) | same |
| `onboard` | the μ currently felt at the tires | floor μ_min = 0.4 |
| `prob` | lower 5% quantile of μ ~ N(μ̂_map, σ²), σ growing with distance past the frontier | lower 5% quantile of a dry/rain mixture (below) |

At an unseen point with mapped friction m, the two Gaussian means are m and 0.5m. The wet mode has prior probability 0.20. Both modes use the original σ = min(0.4, hypot(0.02, 0.10d)), where d is metres beyond sight. We invert the weighted CDF at Φ(−1.645) and apply the 0.4 friction floor. This is the quantile of a distribution censored at 0.4. Within sight, `prob` keeps the measured μ minus 1.645 × 0.02, subject to the same floor. The wet probability and multiplier are modelling assumptions. The historical `prob` tables below used the single Gaussian everywhere, reproduced by `p_rain=0`.

**Why the mixture is not in the stage friction, and what that means for `prob`.** In the dynamic NMPC the stage friction is not only a constraint: it also sets the tire curve (cornering stiffness ∝ μ). Because the wet probability (0.20) exceeds ε = 5%, the mixture's 5% quantile always falls in the wet mode, about 0.49 on dry asphalt right past the frontier. Fed to the stages (`mixture_in_stage=True`, `--mixture-in-stage`), it lowers the modelled tire stiffness rather than adding margin: at 0 m visibility the car left the track on the first corner in both trials (22 exit steps, DNF), while at 3 m it finished 0.78 s slower than the Gaussian (10.62 vs 9.84 s, mean of 2 trials). The default therefore keeps the Gaussian in the stages and uses the mixture only for the terminal braking friction.

Two consequences:
- **The mixture barely matters.** The braking window starts at the horizon end, 15 m ahead. For visibility below about 13 m every window point is more than 1.5 m past sight, where the mixture quantile sits at the 0.4 floor; at full visibility nothing is unseen. So below 13 m `prob` gives the same laps as the old Gaussian (checked at 0 m and 3 m, 2 trials each), and its braking friction equals onboard's floor. Where the mixture is active (overnight run, 15 and 20 m, synthetic and Oschersleben, 5 placements each), it changed the mean lap by at most 0.16 s (synthetic 20 m: 10.11 vs 9.95 s; Oschersleben 15 m: 29.91 vs 30.05 s, 20 m: 30.03 vs 30.15 s) and no finish; at 15 m on the synthetic track `prob` failed every placement with and without it (21 exit steps each).
- **The default Gaussian has the same weakness, further out.** Its stage friction drops from about 0.97 at the frontier to the 0.4 floor about 2–4 m past it, so over most of the unseen horizon `prob` also feeds a low μ into the tire model. That is a likely contributor to `prob`'s exits and DNFs at short visibility (not isolated). A cleaner design would give the stages a best estimate (e.g. the map mean) and keep low quantiles for μ_b only; that changes `prob`'s results, so it is left for after the report.

### Paired rain experiment

```bash
python scripts/run_rain_mc.py --trials 5 --seed 231 --jobs 4 --out results/mc_synthetic
python scripts/run_rain_mc.py --trials 5 --seed 231 --jobs 4 --track ../f1tenth_racetracks/Oschersleben/Oschersleben_centerline.csv --out results/mc_oschersleben
```

Each trial gives `map`, `gaussian` (old prior) and `prob` identical rain, with a fresh two-lap dynamic NMPC run for each. Defaults are 3 m visibility and a speed-profile terminal set. The rain start varies uniformly within ±5% of a lap around the nominal braking-rain start, conditional on clearing mapped terrain by one smoothing width. The strength multiplier is uniform on [0.45, 0.55]. Length, onset, growth rate and static terrain stay fixed. Use `--jitter-frac 0.5` to sample admissible starts around the entire circuit, or `--factor-range 0.5 0.5` to vary placement alone. `--levels oracle map onboard prob` runs Samuel's four beliefs on the same trial IDs.

`trials.csv` records the sampled conditions, exit steps, maximum excursion, finish status, solver failures, flying lap and hidden-friction checks. A hidden-stage miss occurs when the unscaled friction supplied to the controller exceeds true friction at that midpoint and solve time by more than 1e-9. `summary.csv` averages miss fractions equally across trials. It gives exact 95% binomial intervals across independent placements for any car-edge exit and for simulator-declared DNF. Timeouts are counted separately, and flying-lap means use finishers. The 5% target applies to one friction prediction under the assumed prior. Lap outcomes are measured in closed loop.

**LMPC** (`terminal="lmpc"`) is built: a sampled safe set plus a Q-function terminal cost from stored laps (Rosolia & Borrelli). Rain breaks LMPC's assumption that conditions are identical every lap, and that is part of what we want to show; results are below.

## Exact formulation and guarantees

What the controller solves, what each terminal set guarantees, and under which assumptions. File and line references are to this branch.

### The optimization problem (dynamic NMPC, `racing_mpc/nmpc_dyn.py`, lines 107–166)

Variables: states $x_k = [e_{y}, e_{\psi}, v_x, v_y, r, \delta]_k$ for $k = 0..N$, inputs $u_k = [a, \dot\delta]_k$ for $k = 0..N-1$, slacks $S_{w,k}, S_{v,k}, S_{\alpha,k} \ge 0$. $N = 30$, $\Delta s = 0.5$ m, $c_\mu = 0.95$, and $\mu_k$ is the friction the belief gives for node $k$.

$$
\min \sum_{k=0}^{N-1}\left[\frac{\Delta s}{2}\left(\frac{1}{\dot s_k}+\frac{1}{\dot s_{k+1}}\right) + r_a\,(a_k-a_{k-1})^2 + r_{\dot\delta}\,\dot\delta_k^2\right]
+ \sum_{S\in\{S_w, S_v, S_\alpha\}} w_S \left(\textstyle\sum S + \sum S^2\right)
$$

subject to, for every node:

| Constraint | Equation | Hard / soft |
|---|---|---|
| Initial state | $x_0 = $ measured state (speed clamped into $[v_{\min}, v_{\max}]$, $e_\psi$ clipped to $\pm1.15$) | hard |
| Dynamics (trapezoidal in s) | $x_{k+1} = x_k + \frac{\Delta s}{2}\left(f(x_k,u_k)/\dot s_k + f(x_{k+1},u_k)/\dot s_{k+1}\right)$, with $\dot s = (v_x\cos e_\psi - v_y\sin e_\psi)/(1-\kappa e_y)$ | hard |
| Friction, longitudinal share | $\left(a_k / (c_\mu \mu_k g)\right)^2 \le 0.98$; the lateral share is inside the tire law $F_y = \mu F_z\sqrt{1-(a/\mu g)^2}\,\sin(C\arctan B\alpha)$ | hard |
| Slip angles below the tire peak | $\lvert\alpha_{f,k}\rvert,\ \lvert\alpha_{r,k}\rvert \le 0.8\,\alpha_{\text{peak}} + S_{\alpha,k}$ | soft, $w_\alpha = 10^4$ |
| Track bounds (0.2 m margin) | $-w_{r,k} + 0.2 - S_{w,k} \le e_{y,k} \le w_{l,k} - 0.2 + S_{w,k}$ | soft, $w_w = 10^3$ |
| Terminal set (below) | $v_{x,k}^2 \le \bar v_k^2 + S_{v,k}$ | soft, $w_v = 10^2$ |
| Bounds | $1 \le v_x \le 10$ m/s, $\lvert e_\psi\rvert \le 1.2$, $\lvert\delta\rvert \le 0.419$, $-9.51 \le a \le 9.51$, $\lvert\dot\delta\rvert \le 3.2$ | hard |

Weights: $r_a = 10^{-4}$, $r_{\dot\delta} = 0.01$. Solved with IPOPT (max 200 iterations, tol $10^{-4}$; `Solved_To_Acceptable_Level`, acceptable tol $10^{-3}$, also counts as success), warm-started from the shifted previous solution; a failed warm-started solve is retried once from a cold start, and if that also fails the previous plan is replayed. The slacks exist so that a solve never fails because a soft constraint can't be met; the run log records the largest slack of each kind at every step (`slack_term`, `slack_track`, `slack_fric`), which is how violations are counted.

### Terminal sets: exact definitions (`racing_mpc/sim.py`, lines 180–191)

Only the terminal row $\bar v_k^2$ changes between options; nodes without a cap get $(2v_{\max})^2$, which is never active.

**`none`:** no cap.

**`profile` (speed-profile set).** Only the last node is capped, $\bar v_N = v_{\text{safe}}(s_N)$. The window $\sigma_i = s_N + i\Delta$, $i = 0..159$, $\Delta = 0.25$ m, covers 40 m of known track past the horizon. With $\mu_i = c_\mu\,\mu_b(\sigma_i)$ and $\kappa_i = \kappa(\sigma_i)$ (`racing_mpc/velocity_profile.py`, `backward_pass`):

$$
v_{159} = 0,\qquad
v_i = \min\left(\sqrt{\frac{\mu_i g}{\max(\lvert\kappa_i\rvert, 10^{-9})}},\ v_{\max},\ \sqrt{v_{i+1}^2 + 2\Delta\sqrt{\max\left((\mu_{i+1}g)^2 - (v_{i+1}^2\kappa_{i+1})^2,\ 0\right)}}\right),\qquad
v_{\text{safe}}(s_N) = v_0 .
$$

In words: the highest speed at $s_N$ from which the car can still brake to a stop within the 40 m window while following the track's curvature, braking with whatever the friction circle leaves after cornering.

**`stop` (stop within sight).** Every node is capped: $\bar v_k^2 = 2\,(c_\mu \min_j \mu_b(s_j))\,g\,\max(F - s_k, 0)$ with $F = s_{\text{car}} + d_{\text{vis}}$. **Limitation as implemented:** nodes past the visibility limit get $\bar v_k = 0$, but the spatial model needs $v_x \ge v_{\min} = 1$ m/s, so whenever $d_{\text{vis}} < 15$ m those nodes always use their slack. In practice this option is a heavy speed penalty beyond sight, not a hard set. A faithful version would need a horizon truncated at the visibility limit or a time-domain model.

**`lmpc`** (`nmpc_dyn.py`, lines 154–165). $x_N = Z\lambda + S_{ss}$, $\lambda \ge 0$, $\sum\lambda = 1$: the terminal state is a convex combination of 12 stored states (4 previous laps × arc-length offsets −0.5, 0, +0.5 m around $s_N$), with terminal cost $Q^\top\lambda$, where $Q$ is the recorded time each stored lap took to cover the next 30 m. The safe-set slack is penalised with $w_{ss}\lVert\text{diag}(3,3,1,0.3,0.3,1)\,S_{ss}\rVert_2^2$ (squared L2 norm), $w_{ss} = 100$. The first 2 laps are driven with `profile` to fill the set.

### Braking friction $\mu_b$ (`racing_mpc/info.py`, `brake_mu`)

$d$ is the distance past the visibility limit; within visibility every level uses the true $\mu$, except where noted.

| Level | Stage friction $\mu_k$ | Braking friction $\mu_b$ |
|---|---|---|
| oracle | true $\mu(s, t_b)$, $t_b$ = last broadcast (every 1 s) | same |
| map | static map, without the rain | same |
| onboard | the $\mu$ felt at the tires now | $\max(\mu_{\text{true}}, 0.4)$ within visibility, $0.4$ beyond |
| prob | $\max(\hat\mu_{\text{map}} - 1.645\,\sigma(d),\ 0.4)$, $\sigma(d) = \min(\sqrt{0.02^2 + (0.1d)^2},\ 0.4)$ | lower 5% quantile of the dry/rain mixture (means $\hat\mu_{\text{map}}$ and $0.5\hat\mu_{\text{map}}$, wet probability 0.2, same $\sigma(d)$), floored at 0.4 |

### What the speed-profile set guarantees, and when

The terminal set is a speed cap, $\mathcal X_f = \{x : v_{x,N} \le v_{\text{safe}}(s_N)\}$; it does not constrain $e_y$, $e_\psi$, $v_y$, $r$ or $\delta$, and the NMPC has no terminal cost.

**Claim (nominal recursive feasibility, informal).** If the problem is feasible with zero slack at one step, it is feasible with zero slack at the next, as long as:

1. **A1, nominal model:** the plant equals the prediction model, including the friction the model uses ($c_\mu\mu_k$). This never holds exactly here: the plant's tires use μ and it has a steering servo.
2. **A2, consistent braking friction:** where the tail is appended, the braking friction does not exceed the stage friction ($c_\mu\mu_b \le c_\mu\mu_k$; strictly $\sqrt{0.98}$ of it, see the approximations below).
3. **A3, unchanged beliefs:** the stage friction $\mu_k$ on the overlapping horizon is unchanged between steps (it also sets the tire curve, so an upward revision breaks the shifted plan too), and no braking friction $\mu_b$ in the window decreases.
4. **A4, known geometry:** the 40 m of track past the horizon is known; in our setup the track map is exact and only friction is uncertain.
5. **A5, one braking step is followable:** from the predicted terminal state the model can follow one step of the braking profile within all stage constraints. This is not true on all of $\mathcal X_f$ (which leaves $e_y, e_\psi, v_y, r, \delta$ free, so it contains states heading off the track); it is assumed, not enforced.

**Why.** Shift the plan by the distance the car travelled in one control period ($v\,dt$, 0.05–0.5 m, at most one interval; the candidate is exact only when $v\,dt = \Delta s$, otherwise the re-gridded tail is approximate) and append a step along the braking profile: the new terminal node lies on the profile, and its own 40 m window reaches further, so its cap is at least as high. The pass uses the full $c_\mu\mu_b g$ (the stage allows $\sqrt{0.98}$ of it) and evaluates the friction circle at the lower speed of each step; the first is a 1% approximation; the second is locally up to about 10% optimistic on curved braking segments but changes the resulting $v_{\text{safe}}$ by under 1% on our tracks; the statement is approximate.

**Feasibility is not safety.** A1 replaces the true friction by the model's $c_\mu\mu_k$, so the claim says nothing about the real road. A low belief is not automatically conservative either, because $\mu_k$ also sets the predicted tire curve. A safety argument would also need **(S) the belief not to exceed the true friction** ($c_\mu\mu_k \le \mu_{\text{true}}$ on the stages, $c_\mu\mu_b \le \mu_{\text{true}}$ in the window). S is not necessary in practice (onboard violates it in its stages and still finishes the grid runs) and not sufficient here, because A1 fails.

| Level | S (belief ≤ truth) | A3 (beliefs unchanged between steps) | Comment |
|---|---|---|---|
| oracle | yes on flying laps: the rain is static after lap 1, so the broadcast equals the truth at every visibility | yes on flying laps (on lap 1 a broadcast lowers μ as the rain spreads) | full information on the measured laps |
| map | no: dry map in the rain | no once rain comes into sight (the in-sight truth replaces the dry map, 1.0 → 0.5); yes on dry road | terminal slack stays near zero on converged solves while the car crashes; this is an observation, not a consequence of the claim |
| onboard | window: yes for visibility < 15 m (constant floor 0.4, below every friction in our scenarios; rain gives 0.5). Stages: no, unseen stages use the felt friction (1.0 on dry road even with rain ahead) | window: yes beyond sight (constant 0.4); within sight $\max(\mu, 0.4)$, so rain below 0.4 breaks A2 there. Stages: no, they change with the felt friction | safe braking, optimistic stages; a 20 m horizon (more stages under the felt friction) made onboard leave the synthetic track |
| prob | window: yes at every visibility for A2 (the mixture quantile never exceeds the Gaussian stage quantile; within sight both use the truth); for S, the mixture quantile near sight (about 0.46 after $c_\mu$) can exceed rain of 0.45–0.46. Stages: the Gaussian quantile is above the rain value only about 3 m past sight and at the 0.4 floor beyond about 3.6 m, so most of the horizon plans with 0.4 in the tire model on dry road | no: the stage belief jumps from its quantile (the 0.4 floor beyond about 3.6 m) to the in-sight truth as road comes into sight | optimistic band near the frontier, tire-model error beyond it |

**What is not claimed.**

- **No robustness guarantee.** Under model mismatch (A1 fails), recursive feasibility is not proven; we measure it instead. A robust or tube formulation would be the principled way to link belief error to constraint satisfaction.
- **No lateral guarantee.** A5 is assumed, not enforced.
- **No guarantee for `stop` as implemented** (see its limitation above), and none for `none`.
- **LMPC's guarantee** needs identical conditions on every lap (rain breaks that by design), a full cost-to-go (ours is truncated at 30 m) and an invariant safe set (the convex hull is not invariant for the nonlinear model).
- **Zero terminal slack is not safety.** In the final grid every speed-profile run kept terminal slack below 1e-6 on converged solves, including map runs that crashed: it measures consistency with the belief. The 71 failed solves (8 runs) replay the previous plan; their last iterates had terminal slack 0.86–5.5 (`max_terminal_slack_failed` in `feasibility_check.py --csv`).

**How it is measured.** A step counts as a terminal violation when `slack_term` $> 10^{-3}$ in the run log. On Nov 26 (32 runs, before the freeze), the 14 runs that finished had 0 terminal violations in 10,204 solves; failures showed up in the stage constraints instead (track and slip slacks) for optimistic beliefs. This is recomputed after the final rerun with

```bash
python scripts/feasibility_check.py            # every saved run in results/; --csv feas.csv for the table
```

which prints, per saved run, how many successful solves used the terminal, track and slip (dyn) or friction-circle (kin) slack, the number of failed solves, and totals over the finished runs for each model and terminal option. On LMPC steps the terminal count uses the safe-set slack (the L∞ norm of the unscaled 6-state slack); that slack has a quadratic-only penalty, so it is nonzero at most LMPC steps and does not by itself indicate infeasibility. The NMPC companion of an LMPC run (`--with-nmpc`) is counted separately from the 2-lap runs.

### God's-eye benchmark (`racing_mpc/benchmark.py`, `min_time_lap_dyn`)

One offline optimal control problem over a whole lap, solved with IPOPT (tol $10^{-6}$, up to 3000 iterations) and warm-started from the kinematic version.

- **Model:** the same dynamic single-track model, tire law and friction margin $c_\mu = 0.95$ as the NMPC, plus time $t$ as a seventh state, integrated in $s$ with the same trapezoidal rule ($\Delta s \approx 0.5$ m).
- **Friction:** the true $\mu(s, t)$ at each segment's midpoint in $s$ and $t$, so the moving rain front is exact.
- **Cost:** lap time $t_K - t_0$ plus the same input penalties as the NMPC ($r_a$ on the change in $a$, $r_{\dot\delta}$ on the steering rate).
- **Constraints, all hard:** dynamics, friction $\left(a/(c_\mu\mu g)\right)^2 \le 0.98$, slip angles below 80% of the peak, track bounds with the 0.2 m margin, and the NMPC's state and input bounds.
- **Flying lap:** the states other than time are periodic, $x_K = x_0$, so the rain front is met at the same time as in the closed-loop runs. The start time $t_0$ is set by the script: in `run_sweep.py`, the median flying-lap start time of the sweep's runs that completed 2 laps; in `run_demo.py`, that run's own flying-lap start (0 if it did not complete both laps); in `run_lmpc.py`, the start of the rain lap for the wet benchmark and 0 for the dry one.

It is the minimum lap time of the NMPC's own model and friction margin with full friction knowledge, an infinite horizon and hard constraints. Closed-loop lap times are measured on the plant, and the NMPC's track, slip and terminal constraints are soft, so a closed-loop run can be faster than the benchmark. The kinematic NMPC has its own benchmark (`min_time_lap`).

### Metrics (`racing_mpc/sim.py` `metrics`, plus columns added by `scripts/run_sweep.py`; columns of `sweep_*.csv`)

All metrics except the lap times are taken over the whole run, first lap (started at 3 m/s) included.

| Column | Definition |
|---|---|
| `lap_time` | Last completed lap; with 2 laps, the flying lap. NaN if fewer than 2 laps were completed |
| `first_lap_time` | First lap, starting at v0 = 3 m/s (set by the run scripts; `SimConfig` defaults to 2 m/s); NaN if no lap was completed |
| `bench_lap_time` | God's-eye benchmark lap (above) |
| `t_fly` | Time at which the flying lap starts; used to start the benchmark lap |
| `finished`, `dnf_reason` | DNF = car centre more than 0.3 m outside the track edge for 1 s (`off track`), or speed below 0.3 m/s for 1 s after t = 2 s (`stalled`); the two conditions share one 1 s timer. `finished` is also False, with an empty `dnf_reason`, when the run reaches `t_max` = 20 + 2L/3 s before completing 2 laps |
| `n_track_exit` | Number of control steps (0.05 s each) with the car's edge outside the track: $\lvert e_y\rvert > w - 0.155$ m, where $w$ is the half-width on the side the car is on (left if $e_y \ge 0$) and 0.155 m is half the car's width |
| `max_abs_ey` | Largest lateral offset from the centerline [m] |
| `max_abs_beta_deg` | Largest sideslip angle $\lvert\arctan(v_y/v_x)\rvert$ [deg] |
| `frac_past_peak` | Fraction of steps with either slip angle beyond the tire's peak slip angle |
| `frac_axle_sat` | Fraction of steps with either axle above 98% of its friction circle, $\lVert[F_x, F_y]\rVert_2 / (\mu F_z) > 0.98$ (full throttle alone exceeds 0.98 when μ < 0.99) |
| `max_cmd_util` | Largest $\lVert[a, a_y]\rVert_2/(\mu_{\text{true}} g)$, with $a$ the commanded longitudinal acceleration and $a_y$ the commanded lateral acceleration (kin) or the plant's lateral acceleration (dyn); values above 1 exceed the available friction |
| `n_solver_fail` | Control steps whose solve failed. The dyn NMPC first retries a failed warm-started solve from a cold start; the kin NMPC does not retry. The step then uses the last successful plan (dyn: its input at the current position; kin: the same, with at least 0.3 μg braking), or brakes at 0.3 μg if no plan exists yet |
| `mean_solve_ms`, `max_solve_ms` | Solve time per step [ms]; machine-dependent, and higher when several runs share a machine |

### Design notes

- **Horizon length.** The horizon is fixed at 15 m because a visibility-dependent horizon would break the shift-and-append feasibility argument.
- **Soft terminal constraint.** The guarantee is that a zero-slack solution exists; the slack keeps the solver from failing when an assumption is broken. Violations are counted from the logged slack.
- **Window length (40 m).** Long enough that $v_{\text{safe}}$ does not bind on straights at $v_{\max} = 10$ m/s (braking from 10 m/s takes about 5 m dry and 11 m in the rain), and within known track. A longer window would only raise $v_{\text{safe}}$.
- **Standstill at the end of the window.** Standstill is an equilibrium, so the state beyond the window is safe; this is what makes the set invariant. The set requires only that stopping remains possible; the planned trajectory does not stop.
- **Role of the set.** After the steering fix, the oracle also finishes without it. The set provides a nominal guarantee under A1–A5; it does not rescue a wrong belief (map), and for onboard it covers only the braking window.

## Known issues / modelling choices (read before trusting numbers)

1. **Kinematic model needs `mu_scale = 0.75`; the dynamic model runs at 0.95.** The kinematic MPC can't see slip build-up or steering lag. At 0.85–0.9 of the believed friction, the plant saturates and spins in the wet hairpin. At 0.75 every lap was clean in the pre-freeze baseline scenario; with the final braking rain it still has exit steps on the synthetic track (19 oracle, 11 onboard) and does not finish Oschersleben. This is model mismatch, not a tuning detail. Ways to address it:
   - a dynamic-bicycle MPC model;
   - delay and steering-lag compensation;
   - reporting the margin needed as a result.
2. **IPOPT conditioning.**
   - The friction circle must stay normalized. The unnormalized (a² + a_y² ≤ (μg)²) version caused 200-iteration failures.
   - Don't add a speed cap that duplicates the v ≤ v_max bound. It breaks LICQ and stalls the solver.
3. **Tire parameters are a modelling choice.** B = 10 and C = 1.25 put the peak slip near 0.3 rad. The F1TENTH Gym cornering stiffness (4.718 /rad) has no saturation.
4. **Benchmark scope.** Each benchmark uses the same model and margin as its NMPC. It is a reference, not a lower bound: the plant's tires use μ (not $c_\mu\mu$), closed-loop constraints are soft, IPOPT finds a local optimum and its cost includes the input penalties. The dynamic one also respects the slip-angle limit.
5. **Metrics.** Metrics other than `lap_time` (which is the flying lap) are computed over both laps, including the first lap (started at 3 m/s). Definitions are under "Metrics" above.
6. **Plant simplifications** (to be listed in the report):
   - static axle loads: no load transfer under braking or cornering;
   - drive and brake force split between the axles by static load (all-wheel style, not rear-wheel drive);
   - the acceleration command becomes force instantly (no motor or brake dynamics);
   - steering follows its command through a first-order lag (gain 20) with the 3.2 rad/s rate limit;
   - no aerodynamic drag or rolling resistance;
   - friction is read at the centre of gravity, not at each wheel;
   - B and C are chosen by hand, not fitted to data.
   The plant is not yet validated against F1TENTH Gym in the linear tire range (friction-limit unit tests: `tests/test_plant_limits.py`).

## Final results (frozen code, Dec 8–9, plus the overnight run of Dec 11–12; one laptop)

Produced by `scripts/final_rerun.ps1` into `results/final` (not committed; ~4 MB without the run files). `scripts/make_report_figures.py` turns them into `results/final/tables/*.tex` and `figures/*.png`; the report includes the copies committed under `report/figures` and `report/tables`. Below this section, the synthetic-track and LMPC tables of Nov 27 are pre-freeze records; the real-track and 0 m tables were updated to the frozen rerun (each section says which).

Flying lap [s] at 3 m visibility, speed-profile terminal set (exit steps in brackets):

| Track | god's-eye | oracle | map | onboard | prob |
|---|---|---|---|---|---|
| synthetic | 9.48 | 9.98 | 10.30 (15) | 9.65 | 10.03 |
| Oschersleben | 28.83 | 29.35 | DNF | 29.66 | DNF |
| IMS | 28.69 | 28.80 | 28.79 | 28.80 | 28.93 |
| Montreal | 30.44 | 30.95 | DNF | 31.03 | 32.65 (11) |
| Spielberg | 36.32 | 37.24 | DNF | 37.16 | 38.09 |
| Zandvoort | 40.82 | 41.71 | DNF | 41.57 | 44.05 (13) |

- The map does not finish four of six tracks at 3 m with or without the speed-profile set; stop-within-sight gets it round every track at 1.5–1.7× the god's-eye lap.
- At 0 m (tires only) onboard finishes all six tracks (exit steps on Oschersleben and Montreal); the map finishes only IMS; prob finishes two.
- Speed-profile set: terminal slack above 1e-3 on 0 of 93,470 solves in the 79 finishing runs. LMPC uses its safe-set slack on 88% of LMPC steps.
- Paired rain placements: see the overnight run below (10 per track, level and visibility, on all six tracks).
- Mean solve time 87–109 ms per level over the grid runs (8 runs in parallel), above the 50 ms control period on this laptop.

### Overnight run (Dec 11–12, all six tracks, `results/overnight`, same laptop)

Run from `ryan/final-2` at 1b77a57 after checking that the laptop reproduces a saved Monte Carlo run exactly; 948 runs, 6.3 h at 8 jobs. The first five Monte Carlo placements of every track reproduce the earlier runs exactly (240 of 240 rows: lap, exits, rain). `scripts/make_report_figures.py --overnight results/overnight` builds the report's Fig. 3 (`visibility.png`), Table 3 (`mc_all_tracks.tex`) and Table 4 (`robustness.tex`) from it. The steps, each one command per track (`--track ../f1tenth_racetracks/<T>/<T>_centerline.csv`, none for the synthetic track):

```bash
python scripts/run_mismatch.py --cases nominal delay delay_comp delay2_comp --out results/overnight/delay      # all six tracks
python scripts/run_stress.py --cases delay3_comp --out results/overnight/delay3                                # synthetic, Oschersleben
python scripts/run_mismatch.py --cases nominal tire_soft tire_stiff mass delay kin_model --out results/overnight/mismatch   # 4 real tracks
python scripts/run_sensitivity.py --out results/overnight/sensitivity                                          # 4 real tracks
python scripts/run_stress.py --out results/overnight/stress                                                    # 4 real tracks
python scripts/run_sweep.py --rain --vis 1 2 5 15 --levels oracle map onboard prob --terminals profile --tag _vis --out results/overnight/vis   # all six
python scripts/run_rain_mc.py --trials 5 --seed 231 --vis 15 --levels prob gaussian --out results/overnight/mixture/mc_<T>_vis15   # and --vis 20; synthetic, Oschersleben
python scripts/run_rain_mc.py --trials 10 --seed 231 --vis 3 --levels oracle map onboard prob --out results/overnight/mc10/mc_<T>_vis3   # and --vis 0; all six
```

- **Paired rain placements** (10 per track and level, 0 and 3 m, 480 runs): oracle 120/120 finished without exits (its 0 m and 3 m runs are identical, so 60 distinct runs); onboard 113/120 (exits in 21, 14 on Oschersleben); prob 86/120; map 56/120 (20 on IMS). The oracle's lap varies across placements by 0.35 s (synthetic), 0.84 s (Oschersleben) and up to 1.85 s (Zandvoort). Paired onboard minus oracle: at 3 m −0.42 to +0.50 s except Oschersleben (−0.60 to +1.74 s); at 0 m up to 1.07 s (Oschersleben 2.12 s).
- **Visibility sweep** (grid runs at 1, 2, 5, 15 m added to 0, 3, 8 m and full; nominal rain, speed-profile set): the oracle's laps are identical at every visibility. Onboard finishes all six tracks at every visibility, with exits only at 0 m (Oschersleben, Montreal) and 1–2 m (Oschersleben). The map finishes 1, 2, 2, 2, 2, 4, 5, 6 tracks at 0, 1, 2, 3, 5, 8, 15 m and full (it fails Zandvoort at 15 m). Prob finishes 2, 5, 4, 5, 5, 5, 5, 6, cleanly 0, 1, 1, 3, 4, 4, 4, 5.
- **Delay, redone on this laptop**: 50 ms uncompensated → DNF on all six tracks for oracle and onboard. Compensated, both finish every track at 50, 100 and 150 ms. Against the undelayed laps: oracle −0.22 to +0.24 s (50 ms), −0.21 to +0.13 s (100 ms), −0.25 to +1.30 s (150 ms, Zandvoort +1.30), never with exits; onboard −0.17 to +0.42 s up to 100 ms, −0.28 to +0.82 s at 150 ms, with exits on Montreal at 50 ms (34 steps), Oschersleben at 100 ms (14) and both at 150 ms (Oschersleben 10, Montreal 26).
- **Model mismatch** (six tracks): softer tires and +10 % mass change the lap by at most 0.45 s (one onboard run with 4 exit steps, mass on Oschersleben); stiffer tires by at most 0.85 s except on Montreal (oracle +2.65 s with 20 exit steps, onboard +1.84 s with 16). The kinematic NMPC finishes 4 (oracle) / 3 (onboard) of six tracks, always with exits and 2.0–8.5 s slower; it does not finish IMS or Oschersleben with either level.
- **Sensitivity** (six tracks, 9 settings × 4 levels): oracle and onboard each finish 53 of 54 (the two synthetic failures above), with exits in 5 and 6 runs; the map finishes 14 of 54 and never Oschersleben; prob 42 of 54. c_mu = 1 is faster in 11 of 12 oracle/onboard runs (by up to 0.79 s; Montreal onboard 0.15 s slower), never with exits.
- **Stress** (six tracks): rain 0.35 → oracle and onboard both fail Montreal (5/6 each); rain 0.30 → oracle 6/6 (3 with exits), onboard 5/6 (fails Oschersleben); sensor +15 % → onboard fails the synthetic track and has exits on Oschersleben, Montreal and Spielberg; sensor +30 % → oracle finishes 2/6, onboard 0/6. Onboard planning beyond sight at its floor: 6/6 without exits, unbiased and biased; cost against the default unbiased lap 0.05–2.31 s (unbiased; IMS 0.05, synthetic 0.63, Montreal 0.70, Oschersleben 1.60, Spielberg 1.94, Zandvoort 2.31) and 0.08–1.57 s (biased). Prob with the mixture mean in the stages: 2/6.
- **Solve time** over every logged run (final, robustness, overnight): per-run means 22–685 ms, worst single solve 5.6 s (Spielberg stress). Not real-time at 50 ms.

### Robustness (Dec 9, `scripts/robustness_rerun.ps1` → `results/robustness`, same laptop)

Two-track record (paired placements: five per track). Where it overlaps the overnight run above (six tracks, ten placements, delay on this laptop), the overnight numbers are the ones the report uses.

- **Paired rain placements on all six tracks** (5 per level, 0 and 3 m, 240 runs incl. the final rerun's): oracle 60/60 finished without exits (its 0 m and 3 m runs are identical, so 30 distinct runs); onboard 58/60 (exits in 10, 8 on Oschersleben); prob 43/60; map 21/60, ten of them on IMS (small rain zone).
- **Sensitivity** (`scripts/run_sensitivity.py`; one setting at a time on synthetic and Oschersleben at 3 m): the map never finishes Oschersleben; oracle and onboard finish 34 of 36. A 10 or 20 m horizon instead of 15 m gives exits (up to 46 steps); failures: oracle at c_mu = 0.90 and onboard with a 20 m horizon (synthetic). c_mu = 1 made oracle and onboard 0.15–0.76 s faster without exits.
- **Delay** (superseded by the overnight run above, which redid every delay case on the report laptop; kept as a record: compensated runs redone Dec 11 on the second, Linux machine; compare them with that machine's undelayed laps: synthetic oracle 9.71, onboard 9.64; Oschersleben oracle 29.56, onboard 29.80 s): 50 ms uncompensated → all DNF. With `SimConfig.delay_comp` (the state is predicted through the queued commands with the plant's own equations and the NMPC's parameters) both levels finish at 50, 100 and 150 ms: against those laps the oracle is 0.05–0.14 s faster on the synthetic track and 0.14 s faster to 0.02 s slower on Oschersleben, without exits; onboard is up to 0.35 s slower on the synthetic track and 0.18–0.41 s faster on Oschersleben (29.62, 29.47, 29.39 s at 50/100/150 ms vs 29.80 s), without exits except at 150 ms on Oschersleben (14 exit steps). At 150 ms the oracle on Oschersleben used the terminal slack (1.19) with no failed solve.
- **Delay-compensation fix (Dec 11)**: the first version evaluated the friction beliefs from the predicted position, which moved the visibility limit forward by v·delay (up to about 1.5 m at 150 ms) and gave the controller friction it had not yet measured. The beliefs now use the measured position, unwrapped onto the same lap as the predicted one (`sim.car_position`; without that, for a few steps per lap after the prediction crossed the start line every node looked seen; regression test in `tests/test_mismatch.py`). No other result uses delay compensation. The 12 compensated runs were redone into a separate folder and their rows replaced in the robustness CSVs, because the scripts refuse to overwrite an existing CSV and `--force` would replace it with only the rerun rows:

  ```bash
  python scripts/run_mismatch.py --cases delay_comp delay2_comp --out results/delay_fix/delay [--track <Oschersleben csv>]
  python scripts/run_stress.py --cases delay3_comp --out results/delay_fix [--track <Oschersleben csv>]
  # then replace the delay_comp/delay2_comp rows of results/robustness/delay/mismatch_*.csv and the
  # delay3_comp rows of results/robustness/stress_*.csv with these, and rerun make_report_figures.py
  ```
- **Stress** (`scripts/run_stress.py`): rain 0.35 → oracle and onboard finish (exits on Oschersleben); rain 0.30 → onboard DNF on Oschersleben. Sensor overstating in-sight friction by 15% → onboard DNF (synthetic) / 29 exit steps (Oschersleben); onboard planning beyond sight at its floor (`onboard_stage="floor"`) → no exits with that error; nominal cost +0.6 / +1.6 s per lap (without the bias), and 0.3 / 0.7 s above the unbiased lap under the bias. prob with the mixture mean in the stages (`stage_mode="mean"`) is not better (10.29 s with 7 exits; DNF on Oschersleben). Two further cases are not in the report table: `prob_mean_vis0` (the mixture mean in the stages at 0 m) does not finish either track, and `rain_0.30_fast_oracle` (oracle broadcasting every 50 ms) gives the same laps as the 1 s broadcast (10.47 s and 31.01 s), because on flying laps the rain is static.
- **Fix found by the stress tests**: every level clipped its friction at the 0.4 floor, hiding rain below 0.4 even from the oracle. Only prob's quantile and onboard's braking friction (also within sight) are clipped now; over every friction field of the final runs (46,080 comparisons, a one-off check not kept in the repository) the beliefs are unchanged.
- **Solve time** (Dec 9; see the overnight run for all runs): per-run means on the report laptop ranged from 22 to 451 ms (kinematic mismatch runs 22–28 ms; the 20 m-horizon sensitivity runs up to 451 ms; grid runs 36–188 ms, 87–109 ms per level with 8 runs in parallel; one-at-a-time timing runs 206–247 ms), with worst single solves up to 2.6 s; the Dec 11 compensated runs on the second machine averaged 58–74 ms. Mostly above the 50 ms period: not real-time.

### Reproducibility on a second machine (Dec 9)

The 3 m speed-profile runs of the synthetic track and Oschersleben were rerun on a second machine (Linux, different CPU) from the same code. This was a separate check; its CSVs are not part of `results/`, so the numbers below are quoted from that run. Flying lap [s], exit steps in brackets, report laptop vs second machine:

| | oracle | map | onboard | prob |
|---|---|---|---|---|
| synthetic | 9.98 / 9.71 | 10.30 (15) / 10.34 (15) | 9.65 / 9.64 | 10.03 / 10.01 |
| Oschersleben | 29.35 / 29.56 | DNF / DNF | 29.66 / 29.80 | DNF / 31.53 (16) |

Outcomes match for oracle, map and onboard; lap times differ by up to 0.27 s (IPOPT and floating-point differences change the iterates, and closed-loop runs amplify them). Prob on Oschersleben is the one outcome that flips (DNF vs finishing with exits), consistent with it being marginal there. All report numbers come from the report laptop; the Dec 11 delay-compensated runs on this second machine were replaced by the overnight laptop runs.

## First results (pre-freeze; kinematic model, `baseline` scenario, rain on, `mu_scale = 0.75`)

Flying lap times [s]. The god's-eye OCP gives 10.56 s. Figures and CSV are in `docs/figures/`.

| terminal | level | 3 m | 8 m | full |
|---|---|---|---|---|
| stop | oracle / map / onboard / prob | 15.3 / 15.4 / 18.2 / 16.6 | 12.6 / 12.3 / 12.9 / 12.8 | 11.9 |
| profile | oracle / map / onboard / prob | 11.9 / 12.1 / 12.2 / 12.0 | 11.9 / 12.0 / 11.9 / 12.0 | 11.9 |
| none | oracle / map / onboard / prob | 11.9 / 12.1 / 12.0 / 12.0 | 11.9 / 12.0 / 12.0 / 12.0 | 11.9 |

- **Stop-within-sight is very costly in fog.** At 3 m visibility it adds 3.4–6.3 s, as the GSI anticipated. It also produced a few track exits at 3 m and 8 m. The speed-profile terminal set removes almost all of that cost.
- **The information levels barely differ yet (≤ 0.3 s).** The scenario isn't discriminating. With a 25% friction margin, missing the rain (μ = 0.6) never pushes the commanded acceleration past the true limit (max 0.95). Next steps:
  - make the rain harsher or move it onto a fast corner;
  - shrink the margin by fixing the model mismatch.

## Dynamic model + braking-rain scenario (provisional rerun, Nov 27)

`--model dyn` runs at 95% of the believed friction with no slip past the tire peak. Dry, it reached 9.30 s against a 9.21 s benchmark (before the steering-penalty change in 9f523c9).

**Pre-freeze numbers (synthetic track).** All results in this table were rerun overnight on Nov 26–27 on one machine after the steering-rate penalty change (9f523c9). The controller was not frozen yet (it was frozen on Dec 8), the frozen values are in Final results above; this table was not regenerated. Flying lap times [s] with the rain on. The god's-eye OCP gives 9.48 s. "(n×)" counts steps with the car's edge outside the track. DNF means the car left the track or stalled for 1 s. The figure `docs/figures/sweep_dyn_braking_rain_rain_lap_time.png` predates this rerun.

| terminal | level | 3 m | 8 m | full |
|---|---|---|---|---|
| profile | oracle | 9.60 | 9.98 | 9.79 |
| profile | map (dry prior) | 10.30 (15×) | 9.61 | 9.98 |
| profile | onboard | 9.65 | 9.95 | 9.98 |
| profile | prob | 10.03 | 9.88 | 10.07 |
| none | oracle / map / onboard / prob | 9.65 / 10.36 (16×) / 9.76 / 10.04 | 9.69 / 9.72 / 9.67 / 10.42 | 10.11 / 9.69 / 9.69 / 9.96 (4×) |
| stop | oracle / map / onboard / prob | 14.47 / 13.94 / 16.23 / 16.49 | 10.19 (2×) / 10.17 (3×) / 10.64 / 10.79 | 9.69 / 9.69 / 9.69 / 9.96 (4×) |

**What this says (synthetic track, pre-freeze)**

- **The dry-map prior (map) is the dangerous case.** At 3 m it is the only level that leaves the track, with or without the speed-profile terminal set (15× / 16×), and it is about 0.7 s slower than the oracle: it drives at dry-road speed into rain it cannot see.
- **The speed-profile terminal set no longer changes the outcome here.** Since the steering-penalty change, every level finishes without it too, and it does not keep the map level on track, because the set is built from the same dry-map friction.
- **A conservative floor is safe and nearly free.** Onboard-only (braking floor μ_min = 0.4 beyond sight) never leaves the track and stays within noise of the oracle.
- **Stop-within-sight is safe but very slow:** about +4.5 to +6.9 s at 3 m.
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
- **Cost of the fix.** Dry LMPC laps were 9.46–9.52 s against the 9.24 s benchmark (9.27–9.30 s before the fix). The frozen rerun below (Dec 8–9, report laptop) reached 9.32 s.

**LMPC vs NMPC on the same laps** (frozen rerun, Dec 8–9, report laptop; the Dec 6 run gave the same laps; `run_lmpc.py --laps 8 --rain-lap 5 --with-nmpc`; oracle, full visibility; the NMPC drives the same friction, rain included):

| Lap | 1 | 2 | 3 | 4 | 5 (rain) | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| LMPC | 9.87 | 9.52 | 9.35 | 9.32 | 9.60 | 9.52 | 9.62 | 9.56 |
| NMPC (speed profile) | 9.87 | 9.52 | 9.57 | 9.48 | 9.66 | 9.60 | 9.59 | 9.83 |

- Laps 1–2 are identical because LMPC's first laps are driven by the NMPC.
- On the learned dry laps LMPC is about 0.2 s faster than the NMPC and within about 0.1 s of the benchmark. In the rain it is slightly faster on average (9.57 vs 9.67 s), with no exits.

**Onboard, 3 m visibility** (same frozen rerun, `run_lmpc.py --level onboard --vis 3 --laps 8 --rain-lap 5 --with-nmpc`):

| Lap | 1 | 2 | 3 | 4 | 5 (rain) | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| LMPC | 9.76 | 9.44 | 9.44 | 9.32 | 9.76 | 9.78 | 9.80 | 9.77 |
| NMPC (speed profile) | 9.76 | 9.44 | 9.50 | 9.52 | 10.02 | 9.68 | 9.60 | 9.72 |

- In the rain (laps 5–8) onboard LMPC is no better than the NMPC (9.76–9.80 vs 9.60–10.02 s): rain breaks the same-every-lap assumption its safe set relies on. These replace the provisional onboard row above.

## Real tracks (f1tenth_racetracks), frozen rerun Dec 8–9

```bash
git clone https://github.com/f1tenth/f1tenth_racetracks ../f1tenth_racetracks   # GPL-3.0, not vendored
git -C ../f1tenth_racetracks checkout b95c4ef                                  # the commit used for every result
python scripts/run_sweep.py --rain --vis 3 8 1e9 --jobs 4 --track ../f1tenth_racetracks/Oschersleben/Oschersleben_centerline.csv
```

- **Tracks:** Oschersleben (258 m), IMS, Montreal, Spielberg and Zandvoort, all with 1.1 m half-width. Raw centerlines are smoothed with a 1 m Gaussian (`load_f1tenth_csv(smooth=1.0)`), because the raw points produce spurious curvature spikes (radius down to 0.44 m on some tracks).
- **Rain:** placed automatically over each track's biggest braking zone (`friction.biggest_braking_zone`): μ × 0.5 from 6 m before braking starts to 2 m past the apex. Any terrain patch within 2 m of the rain zone is moved (the dirt patch on Montreal and Zandvoort, the wet patch on Spielberg), so rain never overlaps a terrain patch.
- **Frozen numbers:** the tables below were updated to the frozen rerun (Dec 8–9) and match `results/final` exactly, unlike the synthetic table above, which is a pre-freeze record (some cells differ from the frozen grid, e.g. the speed-profile oracle).

**Oschersleben** (god's-eye OCP 28.83 s):

| terminal | level | 3 m | 8 m | full |
|---|---|---|---|---|
| profile | oracle | 29.35 | 29.35 | 29.35 |
| profile | map (dry prior) | DNF | 30.75 (28×) | 29.35 |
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
- **The dry-map prior is what crashes, and the speed-profile set does not prevent it.** At 3 m the map level fails to finish on Oschersleben, Montreal, Spielberg and Zandvoort, with or without the set, because the set is built from the same dry-map friction.
- **Stop-within-sight is the only formulation with which the map level finishes every track** (with a few exits at 8 m on Spielberg and IMS), but at 3 m it costs 1.6–1.7× the god's-eye lap for the map on the real tracks (onboard up to 2.3×).
- **A conservative floor gets most of the oracle's value.** Onboard-only finishes every track with no exits, within about 0.3 s of the oracle (speed-profile and no terminal set).
- **Calibrated uncertainty is not enough when its mean is biased.** prob (a Gaussian around the map), with the speed-profile set, has track exits on Montreal at every visibility (DNF at 0 m) and DNFs on Oschersleben (3 m) and Zandvoort (8 m).
- **IMS shows no information effect at all.** Its rain zone is too short to matter; this is a scenario limitation, not a result.

**Controller robustness fixes found on this track** (they also apply to the synthetic results):

- **Infeasible initial state.** The plant can overshoot v_max slightly (10.65 m/s under full throttle). The MPC's initial state then violated its own hard v ≤ v_max bound, making the problem infeasible at corner entry. The measured speed is now clamped into the bounds.
- **Fallback and retry.** On a failed solve, the dynamic controller replays its last plan instead of freezing the steering, and the solve is retried once from a cold start.
- **Result** (during development, not the frozen rerun): 0 failures in 801 solves on an oracle lap, down from 28.
- **Steering-rate penalty (9f523c9).** With the old weight (r_ddelta = 1e-3) the controller flicked the steering in fast S-bends at 10 m/s and slid at 40–48° sideslip on IMS and Zandvoort. Raising it to 0.01 removes the slides; the oracle lap gets about 0.2–0.4 s slower on the synthetic track and Oschersleben.

## Zero visibility: tires only (frozen rerun Dec 8–9; first run as a pilot on Dec 6)

The tables in this section were updated to the frozen rerun and match `results/final` exactly.

With `--vis 0`, every level knows only the friction under its tires and uses its belief over the whole horizon. Stop-within-sight is skipped (it would have to stop in 0 m). Flying lap [s], no terminal set / speed-profile set, one run per cell, god's-eye OCP in brackets.

| track (god's-eye) | oracle | onboard | map | prob |
|---|---|---|---|---|
| synthetic (9.48) | 9.69 / 9.98 | 10.12 / 10.14 | DNF / DNF | DNF / DNF |
| Oschersleben (28.83) | 29.46 / 29.35 | 30.26 (17×) / 30.27 (16×) | DNF / DNF | DNF / DNF |
| IMS (28.69) | 28.81 / 28.80 | 28.80 / 28.78 | 28.81 / 28.80 | DNF / 29.99 (5×) |
| Montreal (30.44) | 31.14 / 30.95 | 30.92 / 30.98 (4×) | DNF / DNF | 34.57 (51×) / DNF |
| Spielberg (36.32) | 36.85 / 37.24 | 37.48 / 37.74 | DNF / DNF | DNF / 42.92 (4×) |
| Zandvoort (40.82) | 41.56 / 41.71 | 41.69 / 41.75 | DNF / DNF | DNF / DNF |

- **Without preview, the conservative floor is the only belief that survives.** Onboard finishes all six tracks, at most about 0.9 s behind the oracle (and slightly ahead of it on IMS, and on Montreal without a terminal set). On Oschersleben it runs wide a few times (largest lateral error 1.25–1.27 m vs 0.91 m for the oracle).
- **The dry-map prior crashes on every track** where the rain matters (all but IMS).
- **Prob fails on four of six tracks at 0 m, although it finished five at 3 m.** Its Gaussian is centred on the dry map and its σ starts small at the car, so just ahead it still believes the road is nearly dry; a 3 m preview covered that gap.  A dry/wet mixture prior in the stages did not fix it (both 0 m trials left the track; see the Controller section).
- **The terminal set changes little**, as in the tables above.

## Model mismatch: kinematic vs dynamic NMPC (Dec 6, second machine)

Pre-freeze check on a second machine (the dynamic lap below is that machine's 9.71 s; the frozen report-laptop value is 9.98 s); the final values are in the table below.

Same plant, scenario and belief (synthetic, oracle, speed-profile set, 3 m, rain): the dynamic NMPC laps in 9.71 s with no exits; the kinematic NMPC, at 75% of the believed friction, takes 12.02 s with 19 exit steps. The kinematic run reproduced exactly on two machines.

### Model mismatch, final (frozen rerun, Dec 8–9, report laptop; 3 m, rain, speed-profile set)

Moved here from the report for space. Flying lap [s], track-exit steps in brackets. Tire and mass rows change the plant and the NMPC keeps its nominal model; the delay row adds an uncompensated one-period (50 ms) actuation delay; the kinematic rows replace the NMPC's model (at 75% of the believed friction).

| Change | Level | synthetic | Oschersleben |
|---|---|---|---|
| none | oracle | 9.98 | 29.35 |
| | onboard | 9.65 | 29.66 |
| tire B −15% | oracle | 9.75 | 29.23 |
| | onboard | 9.66 | 29.21 |
| tire B +15% | oracle | 9.84 | 29.35 |
| | onboard | 10.08 | 30.04 |
| m +10% | oracle | 9.62 | 29.36 |
| | onboard | 9.66 | 29.44 (4) |
| 50 ms delay | oracle | DNF | DNF |
| | onboard | DNF | DNF |
| kinematic NMPC | oracle | 12.02 (19) | DNF |
| | onboard | 12.01 (11) | DNF |

On these two tracks tire and mass errors change the lap by at most 0.45 s, with exits in one case; over all six tracks see the overnight run above (stiffer tires on Montreal cost up to 2.65 s with exits). With delay compensation (`SimConfig.delay_comp`) every car finishes every track up to 150 ms; onboard has exits on Montreal and Oschersleben (overnight run above).

## Open problems (next steps)

1. **LMPC.** Rain is handled since the steering fix, and the dry pace is mostly back (9.32 s vs the 9.24 s benchmark in the frozen rerun). Still open: LMPC on the real tracks.
2. **Prob level.** Done: paired rain runs on all six tracks, 10 placements each (`results/overnight/mc10`).
3. **Show the terminal set's value differently.** After the steering fix the oracle finishes without it, and it does not keep the map level on track. Candidates: harsher scenarios (rain beyond sight on a fast corner), a terminal set built from the onboard floor for every level, or the feasibility argument itself.
4. **Error bars.** Done: the oracle's lap varies by 0.1–1.9 s across 10 rain placements depending on the track; gaps below that are not claimed as effects.
5. **Done Dec 8–9: freeze the controller and rerun every grid once** before the report, on one machine, with `--save-runs` so every configuration can be replayed. Every solver or penalty fix so far has shifted the numbers.
6. **Plant validation.** `scripts/validate_plant.py` checks braking and a trimmed corner against analytical values. Still open: a comparison with F1TENTH Gym in the linear tire range (friction-limit tests: `tests/test_plant_limits.py`) (Known issues 6).
