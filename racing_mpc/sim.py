"""Closed-loop lap simulation: truth plant + friction field + belief + spatial NMPC."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .friction import FrictionField
from .info import FrictionBelief
from .nmpc import NMPCConfig, SpatialNMPC
from .nmpc_dyn import DynNMPCConfig, SpatialDynNMPC
from .plant import Plant, VehicleParams
from .track import Track
from .velocity_profile import terminal_speed


@dataclass
class SimConfig:
    dt: float = 0.05            # control period [s]
    n_laps: float = 2.0         # lap 1 is a standing start; lap 2 is the flying lap
    t_max: float = 60.0
    # DNF (crash) stop: car centre beyond the track edge by dnf_offtrack metres for dnf_time seconds,
    # or speed below 0.3 m/s for dnf_time seconds after the start
    dnf_offtrack: float = 0.3
    dnf_time: float = 1.0
    v0: float = 2.0
    lookahead: float = 40.0     # terminal backward-pass window [m]
    lookahead_ds: float = 0.25
    verbose: bool = False
    input_delay: int = 0        # control periods between a solve and its actuation (model mismatch; 0 = none)
    delay_comp: bool = False    # predict the state through the commands still in the actuation queue before solving
    nmpc: NMPCConfig | DynNMPCConfig = field(default_factory=NMPCConfig)


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi



def car_position(s_pred: float, s_meas: float, L: float) -> float:
    """The measured arc length expressed on the same lap as the predicted one (both in [0, L)), so that
    s_pred - result is the short way round. Without delay compensation s_pred == s_meas."""
    return s_pred - ((s_pred - s_meas + L / 2) % L - L / 2)

def run(track: Track, fric: FrictionField, belief: FrictionBelief, cfg: SimConfig | None = None,
        vp: VehicleParams | None = None, on_lap=None, plant_vp: VehicleParams | None = None):
    """on_lap(k, t) is called when lap k (1-based count of completed laps) ends, with t the end of the
    control period in which the line was crossed (lap_times use the interpolated crossing time).
    vp: vehicle parameters the NMPC assumes; plant_vp: the true plant's (default vp, i.e. no mismatch)."""
    cfg = cfg or SimConfig()
    c = cfg.nmpc
    vp = vp or VehicleParams()
    plant = Plant(plant_vp or vp)
    pending = []  # commands waiting for actuation (input_delay)
    model_plant = Plant(vp)  # the NMPC's own model, used only for delay compensation
    dyn = isinstance(c, DynNMPCConfig)
    if cfg.delay_comp and not dyn:
        raise ValueError("delay_comp is implemented for the dynamic NMPC only")
    if cfg.delay_comp and c.terminal == "lmpc":
        raise ValueError("delay_comp is not implemented for LMPC (its safe set uses the measured arc length)")
    lmpc = dyn and c.terminal == "lmpc"
    if lmpc:
        from dataclasses import replace
        seed = SpatialDynNMPC(replace(c, terminal="profile"), vp)
        learner = SpatialDynNMPC(c, vp)
    else:
        seed = learner = SpatialDynNMPC(c, vp) if dyn else SpatialNMPC(c)
    hist_s, hist_t, hist_x, hist_mu = [], [], [], []
    dbg = {}

    def safe_set(sN_total, s_car_total, s_car, t, mu_felt):
        """Stored states at s_N on previous laps (local sampled safe set) and their time-to-go.

        With c.ss_filter, a previous lap is used only if the friction it was driven on, over the
        window from the car to s_N + ss_horizon, was <= the friction believed now (+ tol).
        Returns None when no lap qualifies (caller falls back to the speed-profile NMPC)."""
        hs = np.maximum.accumulate(np.asarray(hist_s))
        ht, hx, hm = np.asarray(hist_t), np.asarray(hist_x), np.asarray(hist_mu)
        laps = []
        for m in range(1, int(hs[-1] // track.L) + 1):
            if sN_total - m * track.L + min(c.ss_offsets) < hs[0]:
                break
            if c.ss_filter:
                win = np.linspace(s_car_total, sN_total + c.ss_horizon, 40)
                believed = belief.stage_mu(s_car + (win - s_car_total), s_car, t, fric, mu_felt)
                stored = np.interp(win - m * track.L, hs, hm)
                if np.any(stored > believed + c.ss_mu_tol):
                    continue
            laps.append(m)
            if len(laps) == c.ss_laps:
                break
        if not laps:
            return None
        dbg["laps"] = tuple(laps)
        laps = (laps * c.ss_laps)[:c.ss_laps]  # repeat if fewer valid laps than slots
        Z, Q = [], []
        for off in c.ss_offsets:
            for m in laps:
                sig = sN_total + off - m * track.L
                Z.append([np.interp(sig, hs, hx[:, i]) for i in range(hx.shape[1])])
                Q.append(np.interp(sig + c.ss_horizon, hs, ht) - np.interp(sig, hs, ht))
        return np.array(Z).T, np.array(Q)
    k_steer = 20.0  # plant steering servo gain (plant.py): delta_dot = k (delta_cmd - delta)

    def to_plant(u_mpc, delta_now):
        if not dyn:
            return np.asarray(u_mpc, float)
        return np.array([u_mpc[0], delta_now + u_mpc[1] / k_steer])

    X0, Y0 = track.position(0.0)
    x = np.array([X0, Y0, track.heading(0.0), cfg.v0, 0.0, 0.0, 0.0])
    u_prev = np.zeros(2)
    s_prev, s_total, t = 0.0, 0.0, 0.0
    lap_times, t_lap_start = [], 0.0
    s_last_solve = None
    log = {k: [] for k in ("t", "s", "ey", "epsi", "v", "X", "Y", "a", "delta", "mu_true", "mu_stage0",
                           "vN_max", "util_f", "util_r", "beta", "ok", "t_solve", "slack_fric",
                           "slack_track", "slack_term", "slack_ss", "a_y_cmd", "alpha_f", "alpha_r", "lmpc", "ss_vx_mean", "ss_laps")}
    pred = []
    n_fail = 0
    last_plan, t_plan = None, 0.0
    last_mpc = None
    t_bad, dnf_reason = 0.0, None

    while s_total < cfg.n_laps * track.L and t < cfg.t_max:
        s, ey = track.to_frenet(x[0], x[1], s_prev)
        ds_move = (s - s_prev + track.L / 2) % track.L - track.L / 2
        s_before = s_total
        s_total += ds_move
        s_prev = s
        if s_total >= track.L * (len(lap_times) + 1):
            # interpolate the line crossing inside the last control period
            frac = (track.L * (len(lap_times) + 1) - s_before) / max(s_total - s_before, 1e-9)
            t_cross = t - cfg.dt + frac * cfg.dt
            lap_times.append(t_cross - t_lap_start)
            t_lap_start = t_cross
            if on_lap is not None:
                on_lap(len(lap_times), t)
            if s_total >= cfg.n_laps * track.L:
                break
        # course angle (velocity direction), consistent with the kinematic MPC model under sideslip
        beta = np.arctan2(x[4], max(x[3], 0.1))
        epsi = float(np.clip(wrap_angle(x[2] + beta - track.heading(s)), -1.1, 1.1))
        w_side = track.width_left(s) if ey > 0 else track.width_right(s)
        off = abs(ey) > w_side + cfg.dnf_offtrack
        stalled = t > 2.0 and np.hypot(x[3], x[4]) < 0.3
        t_bad = t_bad + cfg.dt if (off or stalled) else 0.0
        if t_bad >= cfg.dnf_time:
            dnf_reason = "off track" if off else "stalled"
            break
        v = float(np.hypot(x[3], x[4]))
        mu_felt = float(fric.mu(s, t))

        x_true, s_true, ey_true = x, s, ey
        if cfg.delay_comp and pending:
            # Delay compensation: the commands in `pending` will act before this solve's command does,
            # so solve from the state predicted (plant equations with the NMPC's parameters, felt friction) after they have acted.
            # Friction is held at its current value over the prediction (time is not advanced).
            # (During the first input_delay steps the plant applies a hold command that is not in `pending`;
            # this affects only the start-up.)
            for u_q in pending:
                x = model_plant.step(x, u_q, cfg.dt, lambda X, Y, dt_off: mu_felt)
            s, ey = track.to_frenet(x[0], x[1], s)
        nodes = s + c.ds * np.arange(c.N + 1)
        mids = nodes[:-1] + c.ds / 2
        kap = track.kappa(mids)
        # beliefs use the measured position: what the car has seen depends on where it is, not on the
        # predicted state (otherwise delay compensation would move the visibility limit forward by v*delay).
        # It is unwrapped onto the same lap as the nodes, which start at the (wrapped) predicted s.
        s_car = car_position(s, s_true, track.L)
        mu_stage = belief.stage_mu(mids, s_car, t, fric, mu_felt)
        wl, wr = track.width_left(nodes), track.width_right(nodes)

        use_lmpc = lmpc and len(lap_times) >= c.seed_laps
        ss = None
        if use_lmpc:
            ss = safe_set(s_total + c.N * c.ds, s_total, s, t, mu_felt)
            use_lmpc = ss is not None
        mpc = learner if use_lmpc else seed
        term = mpc.cfg.terminal
        vmax2 = np.full(c.N + 1, (2 * c.v_max) ** 2)  # inactive (avoid duplicating the v bound)
        if term == "profile" or (term == "lmpc" and getattr(c, "lmpc_profile_cap", False)):
            look = nodes[-1] + np.arange(0.0, cfg.lookahead, cfg.lookahead_ds)
            mu_b = belief.brake_mu(look, s_car, t, fric, mu_felt) * c.mu_scale
            vN = terminal_speed(track.kappa(look), mu_b, cfg.lookahead_ds, c.v_max)
            vmax2[-1] = vN ** 2
        elif term == "stop":
            F = s_car + belief.d_vis
            mu_b = float(np.min(belief.brake_mu(nodes, s_car, t, fric, mu_felt))) * c.mu_scale
            vmax2 = np.minimum(vmax2, 2 * mu_b * c.g * np.maximum(F - nodes, 0.0))
            vN = float(np.sqrt(vmax2[-1]))
        else:
            vN = c.v_max
        vmax2 = np.minimum(vmax2, (2 * c.v_max) ** 2)

        shift = 0.0 if s_last_solve is None else ((s - s_last_solve) % track.L) / c.ds
        if dyn:
            x_mpc = [ey, wrap_angle(x[2] - track.heading(s)), x[3], x[4], x[5], x[6]]
        else:
            x_mpc = [ey, epsi, v]
        hist_s.append(s_total); hist_t.append(t); hist_x.append(list(x_mpc)); hist_mu.append(mu_felt)
        if mpc is not last_mpc:
            shift = 0.0
        res = mpc.solve(x_mpc, kap, mu_stage, wl, wr, u_prev, vmax2, shift=shift, **({"ss": ss} if use_lmpc else {}))
        last_mpc = mpc
        s_last_solve = s
        delta_solve = x[6]  # steering angle the solve started from (predicted when compensating)
        x, s, ey = x_true, s_true, ey_true  # back to the measured state for actuation, logging and the plant
        if res["ok"]:
            u = res["u"]
            last_plan, t_plan = res["U"], t
        else:  # fallback: next input of the last successful plan (mild braking for the kinematic model only)
            n_fail += 1
            if last_plan is not None:
                k = min(int(v * (t - t_plan) / c.ds), c.N - 1)
                if dyn:  # replay the last successful plan (its steering-rate sequence)
                    u = np.array([last_plan[0, k], last_plan[1, k]])
                else:
                    u = np.array([min(last_plan[0, k], -0.3 * float(mu_stage[0]) * c.g), last_plan[1, k]])
            else:
                u = np.array([-0.3 * float(mu_stage[0]) * c.g, 0.0])
        u_mpc = u
        u = to_plant(u_mpc, delta_solve)
        pending.append(u)
        u = pending.pop(0) if len(pending) > cfg.input_delay else np.array([0.0, x[6]])  # hold until the first command arrives
        pred.append((t, res["X"]))

        F = plant.tire_forces(x, u, mu_felt)
        log["t"].append(t); log["s"].append(s_total); log["ey"].append(ey); log["epsi"].append(epsi)
        log["v"].append(v); log["X"].append(x[0]); log["Y"].append(x[1])
        log["a"].append(u[0]); log["delta"].append(u[1]); log["mu_true"].append(mu_felt)
        log["mu_stage0"].append(float(mu_stage[0])); log["vN_max"].append(vN)
        log["util_f"].append(F["f"]["util"]); log["util_r"].append(F["r"]["util"])
        log["alpha_f"].append(F["f"]["alpha"]); log["alpha_r"].append(F["r"]["alpha"])
        log["beta"].append(float(np.arctan2(x[4], max(x[3], 1e-3))))
        log["ok"].append(res["ok"]); log["t_solve"].append(res["t_solve"])
        log["slack_fric"].append(res["slack"]["fric"]); log["slack_track"].append(res["slack"]["track"])
        log["slack_term"].append(res["slack"]["term"])
        log["slack_ss"].append(res["slack"].get("ss", 0.0)); log["lmpc"].append(bool(use_lmpc))
        log["ss_vx_mean"].append(float(np.mean(ss[0][2])) if use_lmpc else np.nan)
        log["ss_laps"].append(str(dbg.get("laps")) if use_lmpc else "")
        # kinematic: commanded a_y; dynamic: actual a_y = vy_dot + vx r (the MPC commands forces, not a_y)
        log["a_y_cmd"].append(plant.f(x, u, mu_felt)[4] + x[3] * x[5] if dyn else v ** 2 * np.tan(u[1]) / c.L)

        def mu_fn(X, Y, dt_off, _t=t, _s=s):
            return float(fric.mu(_s, _t + dt_off))  # friction under the car, frozen in s over dt

        x = plant.step(x, u, cfg.dt, mu_fn)
        u_prev = u_mpc
        t += cfg.dt
        if cfg.verbose and len(log["t"]) % 20 == 0:
            print(f"t={t:5.2f} s={s_total:6.2f} v={v:4.2f} ey={ey:+.2f} mu={mu_felt:.2f} "
                  f"vN={vN:4.2f} ok={res['ok']} {res['t_solve']*1e3:5.1f}ms")

    log = {k: np.asarray(v) for k, v in log.items()}
    lap_start_times = np.concatenate([[0.0], np.cumsum(lap_times)])[:len(lap_times)]
    return dict(log=log, pred=pred, lap_times=lap_times, lap_start_times=lap_start_times, dnf_reason=dnf_reason,
                metrics=metrics(log, track, lap_times, n_fail, c, plant.peak_slip()),
                finished=(dnf_reason is None) and s_total >= cfg.n_laps * track.L)


def metrics(log, track, lap_times, n_fail, c, alpha_peak):
    # half-width on the side the car is on (e_y > 0 is left), as in scripts/run_rain_mc.py
    w = np.where(log["ey"] >= 0, track.width_left(log["s"]), track.width_right(log["s"]))
    a_cmd = np.hypot(log["a"], log["a_y_cmd"])
    return dict(
        lap_time=lap_times[-1] if len(lap_times) >= 2 else np.nan,   # flying lap
        first_lap_time=lap_times[0] if lap_times else np.nan,
        n_solver_fail=int(n_fail),
        mean_solve_ms=float(1e3 * np.mean(log["t_solve"])),
        max_solve_ms=float(1e3 * np.max(log["t_solve"])),
        max_cmd_util=float(np.max(a_cmd / (log["mu_true"] * c.g))),       # commanded ||a||_2 / (mu_true g)
        frac_axle_sat=float(np.mean(np.maximum(log["util_f"], log["util_r"]) > 0.98)),   # includes full throttle
        frac_past_peak=float(np.mean(np.maximum(np.abs(log["alpha_f"]), np.abs(log["alpha_r"])) > alpha_peak)),
        max_abs_beta_deg=float(np.degrees(np.max(np.abs(log["beta"])))),
        n_track_exit=int(np.sum(np.abs(log["ey"]) > w - VehicleParams().width / 2)),  # car edge past the track edge
        max_abs_ey=float(np.max(np.abs(log["ey"]))),
    )
