"""Spatial-domain NMPC with a dynamic single-track model (same tire law as the plant).

Why: the kinematic NMPC needs ~25 % friction margin on the dynamic plant (it cannot see
slip build-up or steering lag), and that margin hides the value of friction information.
This model shares the plant's structure; only mu is uncertain (it comes from the belief).

State  x = [e_y, e_psi, vx, vy, r, delta]   (e_psi = body heading error)
Input  u = [a, delta_rate]
Integration in s: implicit trapezoidal rule (A-stable; the tire modes are stiff in s at low speed).

    min  sum_k ds/2 (1/sdot_k + 1/sdot_{k+1}) + r_a (a_k - a_{k-1})^2 + r_ddelta delta_rate_k^2  (+ slack penalties)
    s.t. dynamics, track bounds,
         per-axle friction:  (a / (c_mu mu_k g))^2 <= 0.98  (longitudinal share of the L2 circle; the lateral
                             share is built into the tire law Fy = mu Fz sqrt(1-(a/mu g)^2) sin(C atan(B alpha)))
         stability:          |alpha_f|, |alpha_r| <= alpha_lim  (stay below the tire peak)
         terminal (as in nmpc.py): per-node cap on vx^2.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import casadi as ca
import numpy as np

from .plant import VehicleParams
from .velocity_profile import V_MAX


def slip_angles(x, p: VehicleParams):
    vx, vy, r, d = x[2], x[3], x[4], x[5]
    return d - ca.atan((vy + p.lf * r) / vx), -ca.atan((vy - p.lr * r) / vx)


def dyn_rhs(x, u, kap, mu_e, p: VehicleParams):
    """Time derivative of [e_y, e_psi, vx, vy, r, delta] and the progress rate sdot.
    mu_e is the friction the model assumes (belief x margin)."""
    ey, epsi, vx, vy, r, d = x[0], x[1], x[2], x[3], x[4], x[5]
    a, dd = u[0], u[1]
    Fzf = p.m * p.g * p.lr / p.L
    Fzr = p.m * p.g * p.lf / p.L
    af, ar = slip_angles(x, p)
    lon = ca.sqrt(ca.fmax(1 - (a / (mu_e * p.g)) ** 2, 1e-4))
    Fyf = mu_e * Fzf * lon * ca.sin(p.C * ca.atan(p.B * af))
    Fyr = mu_e * Fzr * lon * ca.sin(p.C * ca.atan(p.B * ar))
    Fxf, Fxr = p.m * a * p.lr / p.L, p.m * a * p.lf / p.L
    sdot = (vx * ca.cos(epsi) - vy * ca.sin(epsi)) / (1 - kap * ey)
    return ca.vertcat(
        vx * ca.sin(epsi) + vy * ca.cos(epsi),
        r - kap * sdot,
        (Fxr + Fxf * ca.cos(d) - Fyf * ca.sin(d)) / p.m + vy * r,
        (Fyr + Fxf * ca.sin(d) + Fyf * ca.cos(d)) / p.m - vx * r,
        (p.lf * (Fyf * ca.cos(d) + Fxf * ca.sin(d)) - p.lr * Fyr) / p.Iz,
        dd), sdot


def alpha_limit(c, p: VehicleParams):
    return c.alpha_frac * np.tan(np.pi / (2 * p.C)) / p.B


@dataclass
class DynNMPCConfig:
    N: int = 30
    ds: float = 0.5
    g: float = 9.81
    a_min: float = -9.51
    a_max: float = 9.51
    delta_max: float = 0.4189
    delta_rate_max: float = 3.2
    v_min: float = 1.0
    v_max: float = V_MAX
    alpha_frac: float = 0.8   # slip limit as a fraction of the peak slip angle
    r_a: float = 1e-4
    r_ddelta: float = 0.01    # steering-rate penalty; 1e-3 let the car flick into slides at 10 m/s on IMS and Zandvoort
    w_track: float = 1e3
    w_term: float = 1e2
    w_slip: float = 1e4       # slip and track slacks must dominate the safe-set slack
    margin: float = 0.2
    mu_scale: float = 0.95
    terminal: str = "profile"  # 'none' | 'profile' | 'stop' | 'lmpc'
    max_iter: int = 200
    model: str = "dyn"        # label only (sim.py dispatches on the config class)
    # LMPC (terminal='lmpc'): local sampled safe set from stored laps
    ss_laps: int = 4          # how many previous laps contribute points
    ss_offsets: tuple = (-0.5, 0.0, 0.5)   # arc-length offsets around s_N [m]
    ss_horizon: float = 30.0  # Q = recorded time to cover the next ss_horizon metres
    seed_laps: int = 2        # laps driven with terminal='profile' before LMPC starts
    w_ss: float = 1e2         # penalty on the safe-set slack (scaled per state)
    lmpc_profile_cap: bool = False  # also impose the info-aware terminal speed cap v_N <= v_safe(s_N)
    ss_filter: bool = False   # condition-aware safe set: keep only laps recorded on friction <= current belief
    ss_mu_tol: float = 0.05

    @property
    def L(self):
        return VehicleParams().L


class SpatialDynNMPC:
    nx = 6

    def __init__(self, cfg: DynNMPCConfig | None = None, vp: VehicleParams | None = None):
        self.cfg = c = cfg or DynNMPCConfig()
        self.vp = p = vp or VehicleParams()
        N = c.N
        alpha_lim = alpha_limit(c, p)

        opti = ca.Opti()
        X = opti.variable(6, N + 1)
        U = opti.variable(2, N)
        Sw = opti.variable(N + 1)
        Sv = opti.variable(N + 1)
        Sa = opti.variable(N)

        p_x0 = opti.parameter(6)
        p_kap = opti.parameter(N)
        p_mu = opti.parameter(N)
        p_wl = opti.parameter(N + 1)
        p_wr = opti.parameter(N + 1)
        p_u_prev = opti.parameter(2)
        p_vmax2 = opti.parameter(N + 1)

        def fds(x, u, kap, mu):
            fd, sdot = dyn_rhs(x, u, kap, c.mu_scale * mu, p)
            return fd / sdot, sdot

        J = 0
        opti.subject_to(X[:, 0] == p_x0)
        for k in range(N):
            f0, sd0 = fds(X[:, k], U[:, k], p_kap[k], p_mu[k])
            f1, sd1 = fds(X[:, k + 1], U[:, k], p_kap[k], p_mu[k])
            opti.subject_to(X[:, k + 1] == X[:, k] + c.ds / 2 * (f0 + f1))
            J += c.ds / 2 * (1 / sd0 + 1 / sd1)
            du = U[:, k] - (p_u_prev if k == 0 else U[:, k - 1])
            J += c.r_a * du[0] ** 2 + c.r_ddelta * U[1, k] ** 2
            opti.subject_to((U[0, k] / (c.mu_scale * p_mu[k] * p.g)) ** 2 <= 0.98)
            af, ar = slip_angles(X[:, k + 1], p)
            opti.subject_to(opti.bounded(-alpha_lim - Sa[k], af, alpha_lim + Sa[k]))
            opti.subject_to(opti.bounded(-alpha_lim - Sa[k], ar, alpha_lim + Sa[k]))
        for k in range(N + 1):
            opti.subject_to(X[0, k] <= p_wl[k] - c.margin + Sw[k])
            opti.subject_to(-X[0, k] <= p_wr[k] - c.margin + Sw[k])
            opti.subject_to(X[2, k] ** 2 <= p_vmax2[k] + Sv[k])
        J += c.w_track * (ca.sum1(Sw) + ca.sumsqr(Sw))
        J += c.w_term * (ca.sum1(Sv) + ca.sumsqr(Sv))
        J += c.w_slip * (ca.sum1(Sa) + ca.sumsqr(Sa))
        opti.subject_to(opti.bounded(c.v_min, X[2, :], c.v_max))
        opti.subject_to(opti.bounded(-1.2, X[1, :], 1.2))
        opti.subject_to(opti.bounded(-c.delta_max, X[5, :], c.delta_max))
        opti.subject_to(opti.bounded(c.a_min, U[0, :], c.a_max))
        opti.subject_to(opti.bounded(-c.delta_rate_max, U[1, :], c.delta_rate_max))
        for S in (Sw, Sv, Sa):
            opti.subject_to(S >= 0)
        self.n_ss = 0
        if c.terminal == "lmpc":
            n_ss = self.n_ss = c.ss_laps * len(c.ss_offsets)
            lam = opti.variable(n_ss)
            Sss = opti.variable(6)
            p_Z = opti.parameter(6, n_ss)
            p_Q = opti.parameter(n_ss)
            opti.subject_to(lam >= 0)
            opti.subject_to(ca.sum1(lam) == 1)
            opti.subject_to(X[:, N] == p_Z @ lam + Sss)
            scale = ca.DM([3.0, 3.0, 1.0, 0.3, 0.3, 1.0])  # e_y, e_psi, vx matter most
            J += ca.dot(p_Q, lam) + c.w_ss * ca.sumsqr(scale * Sss)
            self.lam, self.Sss, self.p_Z, self.p_Q = lam, Sss, p_Z, p_Q
        opti.minimize(J)

        base = {"print_level": 0, "sb": "yes", "max_iter": c.max_iter, "tol": 1e-4, "acceptable_tol": 1e-3}
        self._opts = {False: base, True: dict(base, mu_init=1e-2)}
        self._warm_mode = None
        self.opti, self.X, self.U, self.S = opti, X, U, (Sw, Sv, Sa)
        self.p = dict(x0=p_x0, kap=p_kap, mu=p_mu, wl=p_wl, wr=p_wr, u_prev=p_u_prev, vmax2=p_vmax2)
        self._guess = None
        self.alpha_lim = alpha_lim

    def _set_solver(self, warm):
        if warm != self._warm_mode:
            self.opti.solver("ipopt", {"expand": True, "print_time": False, "error_on_fail": False},
                             self._opts[warm])
            self._warm_mode = warm

    @staticmethod
    def _shift(A, k):
        n = A.shape[1]
        q = np.clip(np.arange(n) + k, 0, n - 1)
        return np.vstack([np.interp(q, np.arange(n), row) for row in A])

    def solve(self, x0, kap, mu, wl, wr, u_prev, vmax2, shift=0.0, ss=None):
        """ss = (Z [6 x n_ss], Q [n_ss]) for terminal='lmpc'. A failed warm-started solve is
        retried once from a cold start."""
        warm = self._guess is not None
        res = self._solve(x0, kap, mu, wl, wr, u_prev, vmax2, shift, ss)
        if not res["ok"] and warm:
            self._guess = None
            r2 = self._solve(x0, kap, mu, wl, wr, u_prev, vmax2, shift, ss)
            r2["t_solve"] += res["t_solve"]
            r2["retried"] = True
            res = r2
        return res

    def _solve(self, x0, kap, mu, wl, wr, u_prev, vmax2, shift=0.0, ss=None):
        c, opti = self.cfg, self.opti
        if self.n_ss:
            Z, Q = ss
            opti.set_value(self.p_Z, Z)
            opti.set_value(self.p_Q, Q - np.min(Q))
            opti.set_initial(self.lam, np.full(self.n_ss, 1.0 / self.n_ss))
        x0 = np.array(x0, float)
        x0[2] = min(max(x0[2], c.v_min), c.v_max)  # measured speed can overshoot v_max slightly; keep x0 feasible
        x0[1] = float(np.clip(x0[1], -1.15, 1.15))
        for k, v in dict(x0=x0, kap=kap, mu=mu, wl=wl, wr=wr, u_prev=u_prev, vmax2=vmax2).items():
            opti.set_value(self.p[k], v)
        if self._guess is None:
            self._set_solver(False)
            Xg = np.zeros((6, c.N + 1))
            Xg[:, 0] = x0
            Xg[2, :] = x0[2]
            Ug = np.zeros((2, c.N))
        else:
            self._set_solver(True)
            Xg, Ug = (self._shift(A, shift) for A in self._guess)
            Xg[:, 0] = x0
        opti.set_initial(self.X, Xg)
        opti.set_initial(self.U, Ug)
        for S in self.S:
            opti.set_initial(S, 1e-3)
        t0 = time.perf_counter()
        try:
            sol = opti.solve_limited()
        except RuntimeError:
            sol = opti.debug
        t_solve = time.perf_counter() - t0
        stats = opti.stats()
        ok = bool(stats["success"]) or stats["return_status"] == "Solved_To_Acceptable_Level"
        Xs, Us = sol.value(self.X), sol.value(self.U)
        ok = ok and bool(np.all(np.isfinite(Us)))
        self._guess = (Xs.copy(), Us.copy()) if ok else None
        Sw, Sv, Sa = (float(np.max(sol.value(S))) for S in self.S)
        Sss = float(np.max(np.abs(sol.value(self.Sss)))) if self.n_ss else 0.0
        return dict(u=Us[:, 0] if ok else None, X=Xs, U=Us, ok=ok, t_solve=t_solve,
                    iters=stats.get("iter_count", -1), status=stats["return_status"],
                    slack=dict(fric=Sa, track=Sw, term=Sv, ss=Sss))