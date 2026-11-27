"""Truth plant: dynamic single-track (bicycle) model with saturating tires.

Why not F1TENTH Gym: in the Gym, mu only scales the linear cornering stiffness and
the acceleration limit has no mu term, so low friction never saturates the tires.
Here each axle uses a simplified Pacejka lateral curve with peak D = mu * Fz and
a per-axle friction circle  ||[Fx_i, Fy_i]||_2 <= mu * Fz_i  (L2 norm).

State  x = [X, Y, psi, vx, vy, r, delta]
Input  u = [a_cmd, delta_cmd]   (longitudinal acceleration command, steering command)
Parameters default to the F1TENTH Gym vehicle (m, Iz, lf, lr, steering limits).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class VehicleParams:
    m: float = 3.74
    Iz: float = 0.04712
    lf: float = 0.15875
    lr: float = 0.17145
    g: float = 9.81
    B: float = 10.0         # Pacejka stiffness factor (modelling choice, see README)
    C: float = 1.25         # Pacejka shape factor
    delta_max: float = 0.4189
    delta_rate_max: float = 3.2
    a_max: float = 9.51
    width: float = 0.31
    v_floor: float = 0.5    # avoids the 1/vx singularity in slip angles

    @property
    def L(self):
        return self.lf + self.lr


class Plant:
    def __init__(self, params: VehicleParams | None = None, h: float = 0.002):
        self.p = params or VehicleParams()
        self.h = h

    def tire_forces(self, x, u, mu):
        p = self.p
        _, _, _, vx, vy, r, delta = x
        a_cmd = np.clip(u[0], -p.a_max, p.a_max)
        Fz_f = p.m * p.g * p.lr / p.L
        Fz_r = p.m * p.g * p.lf / p.L
        Fx = p.m * a_cmd
        Fx_f, Fx_r = Fx * p.lr / p.L, Fx * p.lf / p.L  # split by static load
        vxs = max(vx, p.v_floor)
        a_f = delta - np.arctan2(vy + p.lf * r, vxs)
        a_r = -np.arctan2(vy - p.lr * r, vxs)
        out = {}
        for name, Fx_i, Fz, alpha in (("f", Fx_f, Fz_f, a_f), ("r", Fx_r, Fz_r, a_r)):
            Fmax = mu * Fz
            Fx_i = float(np.clip(Fx_i, -Fmax, Fmax))
            avail = np.sqrt(max(Fmax ** 2 - Fx_i ** 2, 0.0))
            Fy_i = avail * np.sin(p.C * np.arctan(p.B * alpha))  # scaled Pacejka
            out[name] = dict(Fx=Fx_i, Fy=Fy_i, Fz=Fz, alpha=alpha,
                             util=np.hypot(Fx_i, Fy_i) / Fmax)
        return out

    def f(self, x, u, mu):
        p = self.p
        X, Y, psi, vx, vy, r, delta = x
        F = self.tire_forces(x, u, mu)
        Fxf, Fyf, Fxr, Fyr = F["f"]["Fx"], F["f"]["Fy"], F["r"]["Fx"], F["r"]["Fy"]
        cd, sd = np.cos(delta), np.sin(delta)
        ddelta = np.clip(20.0 * (np.clip(u[1], -p.delta_max, p.delta_max) - delta),
                         -p.delta_rate_max, p.delta_rate_max)
        return np.array([
            vx * np.cos(psi) - vy * np.sin(psi),
            vx * np.sin(psi) + vy * np.cos(psi),
            r,
            (Fxr + Fxf * cd - Fyf * sd) / p.m + vy * r,
            (Fyr + Fxf * sd + Fyf * cd) / p.m - vx * r,
            (p.lf * (Fyf * cd + Fxf * sd) - p.lr * Fyr) / p.Iz,
            ddelta,
        ])

    def step(self, x, u, dt, mu_fn):
        """Integrate for dt with RK4 sub-steps. mu_fn(X, Y, t_offset) -> friction."""
        n = max(1, int(np.ceil(dt / self.h)))
        h = dt / n
        for i in range(n):
            mu = mu_fn(x[0], x[1], i * h)
            k1 = self.f(x, u, mu)
            k2 = self.f(x + 0.5 * h * k1, u, mu)
            k3 = self.f(x + 0.5 * h * k2, u, mu)
            k4 = self.f(x + h * k3, u, mu)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            x[3] = max(x[3], 0.05)  # no reversing
        return x

    def peak_slip(self):
        return np.tan(np.pi / (2 * self.p.C)) / self.p.B
