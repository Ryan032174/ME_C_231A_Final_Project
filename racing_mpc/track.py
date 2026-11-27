"""Closed race track parametrized by arc length s, with Frenet-frame utilities.

Conventions
-----------
* s in [0, L) is arc length along the centerline (wrapped modulo L).
* e_y is the signed lateral offset, positive to the LEFT of the direction of travel.
* kappa > 0 for a left turn.
* w_left / w_right are the (positive) distances from the centerline to the
  left / right track edges.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


class Track:
    def __init__(self, x, y, w_left, w_right, ds: float = 0.05, name: str = "track"):
        x, y = np.asarray(x, float), np.asarray(y, float)
        wl = np.broadcast_to(np.asarray(w_left, float), x.shape).copy()
        wr = np.broadcast_to(np.asarray(w_right, float), x.shape).copy()
        # drop a duplicated closing point
        if np.hypot(x[0] - x[-1], y[0] - y[-1]) < 1e-6:
            x, y, wl, wr = x[:-1], y[:-1], wl[:-1], wr[:-1]
        self.name = name

        xc, yc = np.append(x, x[0]), np.append(y, y[0])
        wlc, wrc = np.append(wl, wl[0]), np.append(wr, wr[0])
        t = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xc), np.diff(yc)))])
        sx = CubicSpline(t, xc, bc_type="periodic")
        sy = CubicSpline(t, yc, bc_type="periodic")

        # true arc length of the spline
        tt = np.linspace(0.0, t[-1], 50 * len(t) + 1)
        sp = np.hypot(sx(tt, 1), sy(tt, 1))
        s_of_t = np.concatenate([[0.0], np.cumsum(0.5 * (sp[1:] + sp[:-1]) * np.diff(tt))])
        self.L = float(s_of_t[-1])

        n = int(np.ceil(self.L / ds))
        self.ds = self.L / n
        self.s = np.arange(n) * self.ds
        tq = np.interp(self.s, s_of_t, tt)
        self.x, self.y = sx(tq), sy(tq)
        dx, dy = sx(tq, 1), sy(tq, 1)
        ddx, ddy = sx(tq, 2), sy(tq, 2)
        self.psi = np.arctan2(dy, dx)
        self.kap = (dx * ddy - dy * ddx) / np.hypot(dx, dy) ** 3
        self.wl = np.interp(tq, t, wlc)
        self.wr = np.interp(tq, t, wrc)

        # extended copies for periodic interpolation
        self._s_ext = np.append(self.s, self.L)
        self._ext = {k: np.append(v, v[0]) for k, v in dict(
            x=self.x, y=self.y, kap=self.kap, wl=self.wl, wr=self.wr,
            c=np.cos(self.psi), sn=np.sin(self.psi)).items()}

    # ------------------------------------------------------------------ lookups
    def wrap(self, s):
        return np.mod(s, self.L)

    def _interp(self, key, s):
        return np.interp(self.wrap(s), self._s_ext, self._ext[key])

    def kappa(self, s):
        return self._interp("kap", s)

    def heading(self, s):
        return np.arctan2(self._interp("sn", s), self._interp("c", s))

    def width_left(self, s):
        return self._interp("wl", s)

    def width_right(self, s):
        return self._interp("wr", s)

    def position(self, s):
        return self._interp("x", s), self._interp("y", s)

    def from_frenet(self, s, ey):
        x, y = self.position(s)
        psi = self.heading(s)
        return x - ey * np.sin(psi), y + ey * np.cos(psi)

    def to_frenet(self, X, Y, s_guess=None, window: float = 3.0):
        """Project a point onto the centerline. Returns (s, e_y)."""
        if s_guess is None:
            idx = np.arange(len(self.s))
        else:
            k0 = int(round(self.wrap(s_guess) / self.ds))
            m = int(np.ceil(window / self.ds))
            idx = np.arange(k0 - m, k0 + m + 1) % len(self.s)
        d2 = (self.x[idx] - X) ** 2 + (self.y[idx] - Y) ** 2
        i = idx[np.argmin(d2)]
        s = self.s[i]
        for _ in range(3):  # Newton-like refinement along the tangent
            px, py = self.position(s)
            psi = self.heading(s)
            s = s + (X - px) * np.cos(psi) + (Y - py) * np.sin(psi)
        px, py = self.position(s)
        psi = self.heading(s)
        ey = -(X - px) * np.sin(psi) + (Y - py) * np.cos(psi)
        return float(self.wrap(s)), float(ey)

    def edges(self):
        lx, ly = self.from_frenet(self.s, self.wl)
        rx, ry = self.from_frenet(self.s, -self.wr)
        return (lx, ly), (rx, ry)


# ---------------------------------------------------------------------- tracks
def synthetic_track(half_width: float = 1.1, scale: float = 1.0) -> Track:
    """A ~75 m F1TENTH-scale circuit with a hairpin, an S-section and two straights."""
    pts = np.array([
        [0, 0], [8, 0], [16, 0], [21, 1.0], [23.5, 4.5], [22, 8.5],
        [17.5, 9.5], [14, 7.5], [10.5, 6.5], [7.5, 9.0], [5.5, 13.0],
        [1.5, 14.5], [-3.0, 12.5], [-5.0, 8.0], [-4.5, 3.0], [-2.5, 0.6],
    ], float) * scale
    return Track(pts[:, 0], pts[:, 1], half_width, half_width, name="synthetic")


def load_f1tenth_csv(path: str, name: str | None = None, smooth: float = 1.0) -> Track:
    """Load a centerline CSV from f1tenth_racetracks: x_m, y_m, w_tr_right_m, w_tr_left_m.

    smooth: Gaussian smoothing length [m] applied (periodically) to the raw points before the
    spline fit; the raw centerlines are noisy enough to create spurious curvature spikes.
    The f1tenth_racetracks data is GPL-3.0; it is not vendored in this repo.
    """
    from scipy.ndimage import gaussian_filter1d
    d = np.loadtxt(path, delimiter=",", comments="#")
    x, y = d[:, 0], d[:, 1]
    if smooth > 0:
        step = np.mean(np.hypot(np.diff(x), np.diff(y)))
        sig = smooth / step
        x = gaussian_filter1d(x, sig, mode="wrap")
        y = gaussian_filter1d(y, sig, mode="wrap")
    return Track(x, y, w_left=d[:, 3], w_right=d[:, 2], name=name or path)
