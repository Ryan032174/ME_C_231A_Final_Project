"""Friction information levels: what the controller believes about mu ahead.

Within the visible range [s_car, s_car + d_vis] every level sees the true current
friction (perception).  Beyond the frontier the level decides:

  oracle   : true mu(s, t_b) from the last broadcast, t_b = floor(t / period) * period
  map      : prior static map (terrain patches, no rain)
  onboard  : stages assume the friction felt at the tires now; the terminal
             braking set uses mu_floor (the only value that is always safe)
  prob     : mu ~ N(mu_map, sigma^2), sigma grows with distance past the frontier;
             the chance constraint P(||a||_2 <= mu g) >= 1 - eps reduces exactly to
             ||a||_2 <= (mu_hat - z_{1-eps} sigma) g, floored at mu_floor

Two outputs per call:
  stage_mu : friction radius for the stage constraints of the NMPC
  brake_mu : friction used for the terminal speed-profile set (mu_b)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .friction import FrictionField

LEVELS = ("oracle", "map", "onboard", "prob")


@dataclass
class FrictionBelief:
    level: str
    d_vis: float = 1e9           # visibility distance [m] (fog)
    mu_floor: float = 0.4
    oracle_period: float = 1.0   # [s]
    sigma_seen: float = 0.02
    sigma_rate: float = 0.10     # sigma growth per metre beyond the frontier (0.02 was too slow: see README)
    sigma_max: float = 0.40
    z: float = 1.645             # eps = 5 %

    def __post_init__(self):
        assert self.level in LEVELS, self.level

    def _beyond(self, s, s_car):
        return np.maximum(np.asarray(s) - s_car - self.d_vis, 0.0)

    def _mean_beyond(self, s, t, field: FrictionField, mu_felt):
        if self.level == "oracle":
            tb = np.floor(t / self.oracle_period) * self.oracle_period
            return field.mu(s, tb)
        if self.level in ("map", "prob"):
            return field.mu_static(s)
        return np.full(np.shape(s), mu_felt)  # onboard

    def stage_mu(self, s, s_car, t, field, mu_felt):
        s = np.asarray(s, float)
        seen = self._beyond(s, s_car) <= 0
        mu = np.where(seen, field.mu(s, t), self._mean_beyond(s, t, field, mu_felt))
        if self.level == "prob":
            sig = np.where(seen, self.sigma_seen,
                           np.minimum(np.hypot(self.sigma_seen, self.sigma_rate * self._beyond(s, s_car)),
                                      self.sigma_max))
            mu = mu - self.z * sig
        return np.maximum(mu, self.mu_floor)

    def brake_mu(self, s, s_car, t, field, mu_felt):
        if self.level == "onboard":
            s = np.asarray(s, float)
            seen = self._beyond(s, s_car) <= 0
            return np.where(seen, np.maximum(field.mu(s, t), self.mu_floor), self.mu_floor)
        return self.stage_mu(s, s_car, t, field, mu_felt)
