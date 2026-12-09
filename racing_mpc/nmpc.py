"""Spatial-domain racing NMPC (CasADi Opti + IPOPT).

Independent variable is arc length s, so the cost is the actual time to cover
the horizon distance (Kloeser et al. 2020 style), not a progress proxy:

    min  sum_k  ds (1 - kappa_k e_y,k) / (v_k cos e_psi,k)   +  sum_k ||Delta u_k||^2_R  (+ slack penalties)
    s.t. x_{k+1} = RK4_s(x_k, u_k, kappa_k)                       spatial kinematic bicycle
         ||[a_k, v_k^2 tan(delta_k)/L]||_2 <= mu_k g  (squared, normalized)  L2 friction circle
         -w_r + m <= e_y,k <= w_l - m                               track bounds
         terminal (selectable):
           'none'    : nothing
           'profile' : v_N <= v_safe(s_N), backward pass with braking friction mu_b
           'stop'    : v_k^2 <= 2 mu_b g (F - s_k) at every stage (stop within sight F)

State x = [e_y, e_psi, v], input u = [a, delta].
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import casadi as ca
import numpy as np

from .velocity_profile import V_MAX

TERMINALS = ("none", "profile", "stop")


@dataclass
class NMPCConfig:
    N: int = 30
    ds: float = 0.5
    L: float = 0.3302
    g: float = 9.81
    a_min: float = -9.51
    a_max: float = 9.51
    delta_max: float = 0.4189
    v_min: float = 0.5
    v_max: float = V_MAX
    r_a: float = 1e-4        # weight on (Delta a)^2
    r_delta: float = 1.0     # weight on (Delta delta)^2
    w_fric: float = 100.0    # penalties on slacks (exact-penalty, linear + quadratic)
    w_track: float = 1e3
    w_term: float = 1e2
    margin: float = 0.2      # half car width + buffer [m]
    mu_scale: float = 0.75   # use 75 % of believed friction: kinematic-model mismatch margin (see README)
    terminal: str = "profile"
    max_iter: int = 200


class SpatialNMPC:
    def __init__(self, cfg: NMPCConfig | None = None):
        self.cfg = c = cfg or NMPCConfig()
        assert c.terminal in TERMINALS
        N = c.N
        opti = ca.Opti()
        X = opti.variable(3, N + 1)
        U = opti.variable(2, N)
        Sf = opti.variable(N)
        Sw = opti.variable(N + 1)
        Sv = opti.variable(N + 1)

        p_x0 = opti.parameter(3)
        p_kap = opti.parameter(N)
        p_mu = opti.parameter(N)
        p_wl = opti.parameter(N + 1)
        p_wr = opti.parameter(N + 1)
        p_u_prev = opti.parameter(2)
        p_vmax2 = opti.parameter(N + 1)   # per-node bound on v^2 (terminal / stop sets)

        def f(x, u, kap):
            ey, epsi, v = x[0], x[1], x[2]
            a, d = u[0], u[1]
            sig = 1 - kap * ey
            sdot = v * ca.cos(epsi) / sig
            return ca.vertcat(sig * ca.tan(epsi),
                              v * ca.tan(d) / c.L / sdot - kap,
                              a / sdot)

        def rk4(x, u, kap, h):
            k1 = f(x, u, kap)
            k2 = f(x + h / 2 * k1, u, kap)
            k3 = f(x + h / 2 * k2, u, kap)
            k4 = f(x + h * k3, u, kap)
            return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        def dt(x, kap):
            return c.ds * (1 - kap * x[0]) / (x[2] * ca.cos(x[1]))

        J = 0
        opti.subject_to(X[:, 0] == p_x0)
        for k in range(N):
            opti.subject_to(X[:, k + 1] == rk4(X[:, k], U[:, k], p_kap[k], c.ds))
            J += 0.5 * (dt(X[:, k], p_kap[k]) + dt(X[:, k + 1], p_kap[k]))
            du = U[:, k] - (p_u_prev if k == 0 else U[:, k - 1])
            J += c.r_a * du[0] ** 2 + c.r_delta * du[1] ** 2
            ay = X[2, k] ** 2 * ca.tan(U[1, k]) / c.L
            amax = c.mu_scale * p_mu[k] * c.g
            opti.subject_to((U[0, k] / amax) ** 2 + (ay / amax) ** 2 <= 1 + Sf[k])
        for k in range(N + 1):
            opti.subject_to(X[0, k] <= p_wl[k] - c.margin + Sw[k])
            opti.subject_to(-X[0, k] <= p_wr[k] - c.margin + Sw[k])
            opti.subject_to(X[2, k] ** 2 <= p_vmax2[k] + Sv[k])
        J += c.w_fric * (ca.sum1(Sf) + ca.sumsqr(Sf))
        J += c.w_track * (ca.sum1(Sw) + ca.sumsqr(Sw))
        J += c.w_term * (ca.sum1(Sv) + ca.sumsqr(Sv))

        opti.subject_to(opti.bounded(c.v_min, X[2, :], c.v_max))
        opti.subject_to(opti.bounded(-1.2, X[1, :], 1.2))
        opti.subject_to(opti.bounded(c.a_min, U[0, :], c.a_max))
        opti.subject_to(opti.bounded(-c.delta_max, U[1, :], c.delta_max))
        opti.subject_to(Sf >= 0)
        opti.subject_to(Sw >= 0)
        opti.subject_to(Sv >= 0)
        opti.minimize(J)
        base = {"print_level": 0, "sb": "yes", "max_iter": c.max_iter, "tol": 1e-4, "acceptable_tol": 1e-3}
        self._opts_cold = base
        # primal warm start + small initial barrier (dual warm start was tested and was not better)
        self._opts_warm = dict(base, mu_init=1e-2)
        self._warm_mode = None

        self.opti, self.X, self.U, self.Sf, self.Sw, self.Sv = opti, X, U, Sf, Sw, Sv
        self.p = dict(x0=p_x0, kap=p_kap, mu=p_mu, wl=p_wl, wr=p_wr, u_prev=p_u_prev, vmax2=p_vmax2)
        self._guess = None
        self._set_solver(False)

    # ------------------------------------------------------------------
    def _set_solver(self, warm):
        if warm == self._warm_mode:
            return
        self.opti.solver("ipopt", {"expand": True, "print_time": False, "error_on_fail": False},
                         self._opts_warm if warm else self._opts_cold)
        self._warm_mode = warm

    @staticmethod
    def _shift(A, k):
        """Shift columns of A by a fractional number of stages k (>= 0), holding the end."""
        n = A.shape[1]
        q = np.clip(np.arange(n) + k, 0, n - 1)
        return np.vstack([np.interp(q, np.arange(n), row) for row in A])

    def solve(self, x0, kap, mu, wl, wr, u_prev, vmax2, shift=0.0):
        """shift: distance travelled since the last solve, in stages (ds units)."""
        c, opti = self.cfg, self.opti
        x0 = np.array(x0, float)
        x0[2] = min(max(x0[2], c.v_min), c.v_max)  # measured speed can overshoot v_max slightly; keep x0 feasible
        x0[1] = float(np.clip(x0[1], -1.15, 1.15))
        for k, v in dict(x0=x0, kap=kap, mu=mu, wl=wl, wr=wr, u_prev=u_prev, vmax2=vmax2).items():
            opti.set_value(self.p[k], v)

        if self._guess is None:
            self._set_solver(False)
            Xg = np.tile(x0[:, None], (1, c.N + 1))
            Xg[0:2, :] = 0.0
            Xg[0, 0], Xg[1, 0] = x0[0], x0[1]
            Ug = np.zeros((2, c.N))
            opti.set_initial(self.X, Xg)
            opti.set_initial(self.U, Ug)
            for S in (self.Sf, self.Sw, self.Sv):
                opti.set_initial(S, 1e-3)
        else:
            self._set_solver(True)
            Xg, Ug = (self._shift(A, shift) for A in self._guess)
            Xg[:, 0] = x0
            opti.set_initial(self.X, Xg)
            opti.set_initial(self.U, Ug)
            for S in (self.Sf, self.Sw, self.Sv):
                opti.set_initial(S, 1e-3)

        t0 = time.perf_counter()
        try:
            sol = opti.solve_limited()
        except RuntimeError:
            sol = opti.debug
        t_solve = time.perf_counter() - t0
        stats = opti.stats()
        ok = bool(stats["success"]) or stats["return_status"] in ("Solved_To_Acceptable_Level",)
        Xs, Us = sol.value(self.X), sol.value(self.U)
        if not np.all(np.isfinite(Us)):
            ok = False
        if ok:
            self._guess = (Xs.copy(), Us.copy())
        else:
            self._guess = None
        slack = dict(fric=float(np.max(sol.value(self.Sf))), track=float(np.max(sol.value(self.Sw))),
                     term=float(np.max(sol.value(self.Sv))))
        return dict(u=Us[:, 0] if ok else None, X=Xs, U=Us, ok=ok, t_solve=t_solve,
                    iters=stats.get("iter_count", -1), status=stats["return_status"], slack=slack)
