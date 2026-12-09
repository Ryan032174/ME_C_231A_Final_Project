"""Friction information levels: what the controller believes about mu ahead.

Within the visible range [s_car, s_car + d_vis] every level sees the true current
friction (perception).  Beyond the frontier the level decides:

  oracle   : true mu(s, t_b) from the last broadcast, t_b = floor(t / period) * period
  map      : prior static map (terrain patches, no rain)
  onboard  : stages assume the friction felt at the tires now; the terminal
             braking set uses mu_floor (the only value that is always safe)
  prob     : beyond sight, mu ~ N(mu_map, sigma^2) with sigma growing with distance;
             stages use its lower 5% quantile. Terminal braking uses the lower 5%
             quantile of a dry/rain mixture (James's prior), so possible rain beyond
             sight only lowers the speed cap, not the tire model. Within sight keep
             the measured friction and its one-sided error margin.

Two outputs per call:
  stage_mu : friction radius for the stage constraints of the NMPC
  brake_mu : friction used for the terminal speed-profile set (mu_b)
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import ndtr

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
    p_rain: float = 0.20         # prior wet probability at an unseen location
    wet_factor: float = 0.50     # wet-mode mean as a fraction of the static map
    mixture_in_stage: bool = False  # True: also feed the mixture quantile to the stage (tire-model) friction
    stage_mode: str = "quantile"  # prob only: 'mean' gives the stages the mixture mean beyond sight (best
                                  # estimate in the tire model); braking keeps the quantile
    onboard_stage: str = "felt"   # onboard only: 'floor' plans the stages beyond sight with the braking floor too
    seen_bias: float = 1.0        # stress test: measured friction within sight is multiplied by this (>1 = sensor overestimates)

    def __post_init__(self):
        assert self.level in LEVELS, self.level
        if not 0 <= self.p_rain <= 1 or not 0 < self.wet_factor <= 1:
            raise ValueError("Require 0 <= p_rain <= 1 and 0 < wet_factor <= 1")
        if not all(np.isfinite(x) and x >= 0 for x in (self.sigma_seen, self.sigma_rate, self.sigma_max)):
            raise ValueError("Friction standard deviations and growth rate must be finite and nonnegative")

    def _beyond(self, s, s_car):
        return np.maximum(np.asarray(s) - s_car - self.d_vis, 0.0)

    def _rain_quantile(self, dry, sigma):
        """Lower Phi(-z) quantile before censoring friction at the physical floor."""
        wet = self.wet_factor * dry
        lo, hi = wet - self.z * sigma, dry - self.z * sigma
        if self.p_rain == 0 or self.wet_factor == 1:
            return hi
        if self.p_rain == 1:
            return lo

        eps = ndtr(-self.z)
        # A mixture CDF is monotone, and its quantile lies between the two
        # component quantiles. Bisect all queried positions together.
        scale = np.where(sigma > 0, sigma, 1.0)
        for _ in range(32):
            mid = (lo + hi) / 2
            cdf = ((1 - self.p_rain) * ndtr((mid - dry) / scale)
                   + self.p_rain * ndtr((mid - wet) / scale))
            below = cdf < eps
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        # With zero variance the distribution has two atoms.
        return np.where(sigma > 0, lo, wet if eps <= self.p_rain else dry)

    def _unseen_mu(self, s, beyond, t, field: FrictionField, mu_felt):
        if self.level == "oracle":
            tb = np.floor(t / self.oracle_period) * self.oracle_period
            return field.mu(s, tb)
        if self.level == "onboard":
            return self.mu_floor if self.onboard_stage == "floor" else mu_felt
        dry = field.mu_static(s)
        if self.level == "map":
            return dry
        sigma = np.minimum(np.hypot(self.sigma_seen, self.sigma_rate * beyond), self.sigma_max)
        return self._rain_quantile(dry, sigma)

    def stage_mu(self, s, s_car, t, field, mu_felt):
        """Friction for the NMPC stages. In the dynamic NMPC this value also sets the tire
        curve (cornering stiffness scales with mu), so a low quantile on dry asphalt is a
        model error, not a safety margin. By default `prob` therefore uses the single
        Gaussian here and keeps the rain mixture for the terminal braking friction."""
        if self.level == "prob" and self.stage_mode == "mean":
            s = np.asarray(s, float)
            beyond = self._beyond(s, s_car)
            mu = self.quantile_mu(s, s_car, t, field, mu_felt)
            unseen = beyond > 0
            dry = field.mu_static(s[unseen])
            mu[unseen] = np.maximum((1 - self.p_rain) * dry + self.p_rain * self.wet_factor * dry, self.mu_floor)
            return mu
        if self.level == "prob" and not self.mixture_in_stage and self.p_rain > 0:
            return replace(self, p_rain=0.0).quantile_mu(s, s_car, t, field, mu_felt)
        return self.quantile_mu(s, s_car, t, field, mu_felt)

    def quantile_mu(self, s, s_car, t, field, mu_felt):
        """Belief friction: measured within sight, the level's model beyond it (prob: the
        lower quantile of the dry/rain mixture)."""
        s = np.asarray(s, float)
        beyond = self._beyond(s, s_car)
        seen = beyond == 0
        mu = np.empty_like(s)
        if np.any(seen):
            mu[seen] = field.mu(s[seen], t) * self.seen_bias
            if self.level == "prob":
                mu[seen] -= self.z * self.sigma_seen
        if np.any(~seen):
            mu[~seen] = self._unseen_mu(s[~seen], beyond[~seen], t, field, mu_felt)
        if self.level == "prob":
            return np.maximum(mu, self.mu_floor)  # the quantile is censored at the floor
        # oracle, map and onboard report measured or mapped friction as is: clipping it at the floor would
        # hide any friction below 0.4 from every level (found by the rain-0.30 stress test)
        return mu

    def brake_mu(self, s, s_car, t, field, mu_felt):
        if self.level == "onboard":
            s = np.asarray(s, float)
            seen = self._beyond(s, s_car) <= 0
            return np.where(seen, np.maximum(field.mu(s, t) * self.seen_bias, self.mu_floor), self.mu_floor)
        return self.quantile_mu(s, s_car, t, field, mu_felt)
