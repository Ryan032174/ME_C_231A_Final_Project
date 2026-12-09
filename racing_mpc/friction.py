"""Friction field mu(s, t): static terrain patches plus a time-varying rain front.

The same expression is evaluated with numpy (plant, estimators) and with
CasADi (the god's-eye benchmark), so the benchmark and the plant agree exactly.
Patch edges are smoothed with tanh so the CasADi version is differentiable.

    mu(s, t) = mu_dry * prod_i (1 - (1 - f_i) * box_i(s)) * (1 - (1 - f_r) * rain(s, t))
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import casadi as ca
import numpy as np

from .velocity_profile import V_MAX

NP = SimpleNamespace(tanh=np.tanh, fmin=np.fmin, fmax=np.fmax)
CA = SimpleNamespace(tanh=ca.tanh, fmin=ca.fmin, fmax=ca.fmax)


@dataclass
class Patch:
    s0: float
    s1: float
    factor: float  # mu multiplier inside the patch, e.g. 0.6 for a wet patch
    label: str = "patch"


@dataclass
class RainFront:
    t_start: float      # time the rain starts [s]
    s_start: float      # where it starts along the track [m]
    speed: float        # how fast the wet region grows along s [m/s]
    length: float       # maximum wet length [m]
    factor: float = 0.6


@dataclass
class FrictionField:
    L: float
    mu_dry: float = 1.0
    patches: list[Patch] = field(default_factory=list)
    rain: RainFront | None = None
    edge: float = 0.3   # tanh edge width [m]

    def _box(self, s, a, b, lib):
        w = self.edge
        out = 0
        for sh in (-self.L, 0.0, self.L):  # periodic copies
            out = out + 0.25 * (1 + lib.tanh((s - a + sh) / w)) * (1 + lib.tanh((b - s - sh) / w))
        return out

    def _mu(self, s, t, lib, with_rain=True):
        mu = self.mu_dry
        for p in self.patches:
            mu = mu * (1 - (1 - p.factor) * self._box(s, p.s0, p.s1, lib))
        r = self.rain
        if with_rain and r is not None:
            ell = lib.fmin(lib.fmax(r.speed * (t - r.t_start), 0.0), r.length)
            ramp = lib.fmin(ell / self.edge, 1.0)
            mu = mu * (1 - (1 - r.factor) * ramp * self._box(s, r.s_start, r.s_start + ell, lib))
        return mu

    # numpy API -------------------------------------------------------------
    def mu(self, s, t):
        """True friction at arc length s and time t."""
        return self._mu(np.mod(np.asarray(s, float), self.L), float(t), NP)

    def mu_static(self, s):
        """Prior map: terrain patches only, no rain."""
        return self._mu(np.mod(np.asarray(s, float), self.L), 0.0, NP, with_rain=False)

    # casadi API ------------------------------------------------------------
    def mu_casadi(self, s, t):
        return self._mu(s, t, CA)


SCENARIOS = ("baseline", "braking_rain")


def biggest_braking_zone(track, v_max: float = V_MAX, window: float = 25.0):
    """(s_brake_start, s_apex) of the largest speed drop in the dry friction-limited profile."""
    from .velocity_profile import lap_profile
    v = lap_profile(track.kap, np.ones_like(track.kap), track.ds, v_max=v_max)
    n = int(window / track.ds)
    vv = np.concatenate([v, v[:n]])
    drop = np.array([v[i] - vv[i:i + n].min() for i in range(len(v))])
    i0 = int(np.argmax(drop))
    i_apex = i0 + int(np.argmin(vv[i0:i0 + n]))
    return track.s[i0], track.s[i0] + (i_apex - i0) * track.ds


def default_field(L: float, rain: bool = True, scenario: str = "braking_rain", track=None) -> FrictionField:
    """Static terrain (known to the 'map' level) plus an optional rain front (unknown to it).

    baseline     : rain (x0.6) on a slow section from s = 0.80 L; it barely changes the optimal lap.
    braking_rain : rain (x0.5) over the braking zone at the end of the main straight
                   (s ~ 0.12 L .. 0.29 L on the synthetic track), fully developed by t ~ 6.5 s,
                   i.e. before the flying lap. Missing it means braking at dry-road rates.
    """
    assert scenario in SCENARIOS, scenario
    patches = [
        Patch(0.30 * L, 0.38 * L, 0.55, "wet"),
        Patch(0.62 * L, 0.70 * L, 0.75, "dirt"),
    ]
    rf = None
    if rain and scenario == "baseline":
        rf = RainFront(t_start=6.0, s_start=0.80 * L, speed=3.0, length=0.15 * L, factor=0.6)
    elif rain and track is None or (rain and getattr(track, "name", "") == "synthetic"):
        rf = RainFront(t_start=3.0, s_start=0.12 * L, speed=4.0, length=0.17 * L, factor=0.5)
    elif rain:  # any other track: rain over its biggest braking zone, developed before lap 2
        s0, s_apex = biggest_braking_zone(track)
        start, length = s0 - 6.0, (s_apex - s0) + 8.0
        rf = RainFront(t_start=3.0, s_start=start % L, speed=8.0, length=length, factor=0.5)
        patches = _clear_of_rain(patches, rf, L)
    return FrictionField(L=L, mu_dry=1.0, patches=patches, rain=rf)


def _overlap(a0, a1, b0, b1, L, gap=2.0):
    """Do the circular intervals [a0, a1] and [b0, b1] (arc length, period L) come within gap metres?"""
    for shift in (-L, 0.0, L):
        if a0 < b1 + shift + gap and b0 + shift < a1 + gap:
            return True
    return False


def _clear_of_rain(patches, rf, L):
    """Move a terrain patch that overlaps the rain zone (rain on a wet patch would multiply to
    0.5 x 0.55 = 0.28, a much harsher scenario than intended). Patches that do not overlap stay put,
    so tracks where the rain lands elsewhere (e.g. Oschersleben) keep their original scenario."""
    r0, r1 = rf.s_start, rf.s_start + rf.length
    out = []
    for p in patches:
        w = p.s1 - p.s0
        s0 = p.s0
        for _ in range(8):
            clash = _overlap(s0, s0 + w, r0, r1, L) or any(_overlap(s0, s0 + w, q.s0, q.s1, L) for q in out)
            if not clash:
                break
            s0 = (s0 + 0.125 * L) % L
        out.append(Patch(s0, s0 + w, p.factor, p.label))
    return out