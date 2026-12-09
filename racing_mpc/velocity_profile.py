"""Friction-limited speed profiles over a known path (forward-backward pass).

Used for (i) the terminal set v_N <= v_safe(s_N) of the NMPC and
(ii) a quick reference profile / warm start.  All friction circles are L2:
a_x^2 + (v^2 kappa)^2 <= (mu g)^2.
"""
from __future__ import annotations

import numpy as np

G = 9.81
V_MAX = 10.0  # [m/s] design top speed (F1TENTH scale); the single source for every v_max default


def _lat_cap(kappa, mu, v_max):
    with np.errstate(divide="ignore"):
        v = np.sqrt(mu * G / np.maximum(np.abs(kappa), 1e-9))
    return np.minimum(v, v_max)


def _ax_avail(v, kappa, mu):
    return np.sqrt(np.maximum((mu * G) ** 2 - (v ** 2 * kappa) ** 2, 0.0))


def backward_pass(kappa, mu, ds, v_end=0.0, v_max=V_MAX):
    """Max speed at each node such that the car can still follow the path to the end
    (and reach v_end there) using braking within the friction circle."""
    kappa, mu = np.asarray(kappa, float), np.asarray(mu, float)
    v = _lat_cap(kappa, mu, v_max)
    v[-1] = min(v[-1], v_end)
    for i in range(len(v) - 2, -1, -1):
        ab = _ax_avail(v[i + 1], kappa[i + 1], mu[i + 1])
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * ab * ds))
    return v


def terminal_speed(kappa, mu_b, ds, v_max=V_MAX):
    """v_safe at the first node of a look-ahead window ending at standstill."""
    return float(backward_pass(kappa, mu_b, ds, v_end=0.0, v_max=v_max)[0])


def lap_profile(kappa, mu, ds, a_acc=9.51, v_max=V_MAX, n_iter=3):
    """Closed-lap forward-backward profile (periodic). Returns v at each node."""
    kappa, mu = np.asarray(kappa, float), np.asarray(mu, float)
    n = len(kappa)
    v = _lat_cap(kappa, mu, v_max)
    for _ in range(n_iter):
        for i in range(2 * n):  # forward (acceleration)
            j, k = i % n, (i + 1) % n
            a = min(a_acc, _ax_avail(v[j], kappa[j], mu[j]))
            v[k] = min(v[k], np.sqrt(v[j] ** 2 + 2 * a * ds))
        for i in range(2 * n, 0, -1):  # backward (braking)
            j, k = i % n, (i - 1) % n
            a = _ax_avail(v[j], kappa[j], mu[j])
            v[k] = min(v[k], np.sqrt(v[j] ** 2 + 2 * a * ds))
    return v
