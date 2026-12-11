"""God's-eye benchmark: offline full-lap minimum-time OCP with perfect friction knowledge.

Same prediction model (kinematic or dynamic), friction margin and hard constraints as the NMPC, over the whole
lap, with time t as a state so a moving rain front mu(s, t) is handled exactly.
Flying lap: the states (except time) are periodic.  The lap time is a reference, not a strict lower
bound for closed-loop runs: the plant's tires use mu (not mu_scale*mu), closed-loop constraints are
soft, IPOPT returns a local optimum and the cost includes the input penalties.
"""
from __future__ import annotations

import casadi as ca
import numpy as np

from .friction import FrictionField
from .nmpc import NMPCConfig
from .track import Track
from .velocity_profile import lap_profile


def min_time_lap(track: Track, fric: FrictionField, cfg: NMPCConfig | None = None,
                 ds: float = 0.5, t_start: float = 0.0, verbose: bool = False):
    c = cfg or NMPCConfig()
    K = int(round(track.L / ds))
    h = track.L / K
    s_nodes = np.arange(K + 1) * h
    kap = track.kappa(s_nodes[:-1] + h / 2)
    wl, wr = track.width_left(s_nodes), track.width_right(s_nodes)

    opti = ca.Opti()
    X = opti.variable(4, K + 1)  # e_y, e_psi, v, t
    U = opti.variable(2, K)

    def f(x, u, k_, s_mid):
        ey, epsi, v = x[0], x[1], x[2]
        sig = 1 - k_ * ey
        sdot = v * ca.cos(epsi) / sig
        return ca.vertcat(sig * ca.tan(epsi), v * ca.tan(u[1]) / c.L / sdot - k_, u[0] / sdot, 1 / sdot)

    J = 0
    for k in range(K):
        x, u = X[:, k], U[:, k]
        sm = s_nodes[k] + h / 2
        k1 = f(x, u, kap[k], sm)
        k2 = f(x + h / 2 * k1, u, kap[k], sm)
        k3 = f(x + h / 2 * k2, u, kap[k], sm)
        k4 = f(x + h * k3, u, kap[k], sm)
        opti.subject_to(X[:, k + 1] == x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
        mu = fric.mu_casadi(sm, X[3, k])
        amax = c.mu_scale * mu * c.g
        ay = X[2, k] ** 2 * ca.tan(U[1, k]) / c.L
        opti.subject_to((U[0, k] / amax) ** 2 + (ay / amax) ** 2 <= 1)
        kn = (k + 1) % K
        J += c.r_a * (U[0, kn] - U[0, k]) ** 2 + c.r_delta * (U[1, kn] - U[1, k]) ** 2
    J += X[3, K] - X[3, 0]

    opti.subject_to(X[3, 0] == t_start)
    opti.subject_to(X[0:3, K] == X[0:3, 0])
    opti.subject_to(opti.bounded(-(wr - c.margin), X[0, :].T, wl - c.margin))
    opti.subject_to(opti.bounded(c.v_min, X[2, :], c.v_max))
    opti.subject_to(opti.bounded(-1.2, X[1, :], 1.2))
    opti.subject_to(opti.bounded(c.a_min, U[0, :], c.a_max))
    opti.subject_to(opti.bounded(-c.delta_max, U[1, :], c.delta_max))
    opti.minimize(J)

    # warm start from the friction-limited centerline profile
    v0 = lap_profile(kap, c.mu_scale * fric.mu_static(s_nodes[:-1]), h, v_max=c.v_max)
    v0 = np.append(v0, v0[0])
    opti.set_initial(X[2, :], np.maximum(v0, c.v_min))
    opti.set_initial(X[3, :], t_start + np.concatenate([[0], np.cumsum(h / np.maximum(v0[:-1], c.v_min))]))
    opti.set_initial(U[1, :], np.arctan(c.L * kap))
    opti.solver("ipopt", {"expand": True, "print_time": False},
                {"print_level": 5 if verbose else 0, "sb": "yes", "max_iter": 3000, "tol": 1e-6})
    sol = opti.solve()
    Xs, Us = sol.value(X), sol.value(U)
    return dict(lap_time=float(Xs[3, -1] - Xs[3, 0]), s=s_nodes, ey=Xs[0], epsi=Xs[1], v=Xs[2],
                t=Xs[3], a=Us[0], delta=Us[1], profile_centerline_time=float(np.sum(h / v0[:-1])))


def min_time_lap_dyn(track: Track, fric: FrictionField, cfg=None, vp=None, ds: float = 0.5,
                     t_start: float = 0.0, verbose: bool = False):
    """Same OCP with the dynamic single-track model of nmpc_dyn.py (trapezoidal in s).
    Warm-started from the kinematic benchmark."""
    from .nmpc_dyn import DynNMPCConfig, alpha_limit, dyn_rhs, slip_angles
    from .plant import VehicleParams

    c = cfg or DynNMPCConfig()
    p = vp or VehicleParams()
    kin = min_time_lap(track, fric, NMPCConfig(mu_scale=c.mu_scale), ds=ds, t_start=t_start)
    K = len(kin["s"]) - 1
    h = track.L / K
    s_nodes = kin["s"]
    kap = track.kappa(s_nodes[:-1] + h / 2)
    wl, wr = track.width_left(s_nodes), track.width_right(s_nodes)
    alim = alpha_limit(c, p)

    opti = ca.Opti()
    X = opti.variable(7, K + 1)  # e_y, e_psi, vx, vy, r, delta, t
    U = opti.variable(2, K)

    def g(x, u, k_, mu):
        fd, sdot = dyn_rhs(x[:6], u, k_, c.mu_scale * mu, p)
        return ca.vertcat(fd, 1) / sdot

    J = 0
    for k in range(K):
        sm = s_nodes[k] + h / 2
        mu = fric.mu_casadi(sm, 0.5 * (X[6, k] + X[6, k + 1]))
        f0 = g(X[:, k], U[:, k], kap[k], mu)
        f1 = g(X[:, k + 1], U[:, k], kap[k], mu)
        opti.subject_to(X[:, k + 1] == X[:, k] + h / 2 * (f0 + f1))
        opti.subject_to((U[0, k] / (c.mu_scale * mu * p.g)) ** 2 <= 0.98)
        af, ar = slip_angles(X[:, k + 1], p)
        opti.subject_to(opti.bounded(-alim, af, alim))
        opti.subject_to(opti.bounded(-alim, ar, alim))
        kn = (k + 1) % K
        J += c.r_a * (U[0, kn] - U[0, k]) ** 2 + c.r_ddelta * U[1, k] ** 2
    J += X[6, K] - X[6, 0]
    opti.subject_to(X[6, 0] == t_start)
    opti.subject_to(X[0:6, K] == X[0:6, 0])
    opti.subject_to(opti.bounded(-(wr - c.margin), X[0, :].T, wl - c.margin))
    opti.subject_to(opti.bounded(c.v_min, X[2, :], c.v_max))
    opti.subject_to(opti.bounded(-1.2, X[1, :], 1.2))
    opti.subject_to(opti.bounded(-c.delta_max, X[5, :], c.delta_max))
    opti.subject_to(opti.bounded(c.a_min, U[0, :], c.a_max))
    opti.subject_to(opti.bounded(-c.delta_rate_max, U[1, :], c.delta_rate_max))
    opti.minimize(J)

    v = kin["v"]
    opti.set_initial(X[0, :], kin["ey"])
    opti.set_initial(X[1, :], kin["epsi"])
    opti.set_initial(X[2, :], v)
    opti.set_initial(X[4, :], v * np.append(kap, kap[0]))
    opti.set_initial(X[5, :], np.append(kin["delta"], kin["delta"][0]))
    opti.set_initial(X[6, :], kin["t"])
    opti.set_initial(U[0, :], kin["a"])
    opti.solver("ipopt", {"expand": True, "print_time": False},
                {"print_level": 5 if verbose else 0, "sb": "yes", "max_iter": 3000, "tol": 1e-6})
    sol = opti.solve()
    Xs, Us = sol.value(X), sol.value(U)
    return dict(lap_time=float(Xs[6, -1] - Xs[6, 0]), s=s_nodes, ey=Xs[0], epsi=Xs[1], v=Xs[2],
                vy=Xs[3], r=Xs[4], delta=Xs[5], t=Xs[6], a=Us[0], ddelta=Us[1],
                kin_lap_time=kin["lap_time"])
