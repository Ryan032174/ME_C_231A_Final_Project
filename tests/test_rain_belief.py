from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import norm

from racing_mpc.friction import FrictionField, default_field
from racing_mpc.info import FrictionBelief


def test_mixture_inverts_weighted_cdf_at_each_unseen_point():
    field = default_field(100.0)
    s = np.array([3.5, 32.0, 65.0])
    # Keep the quantiles above the floor to check the continuous part of the CDF.
    belief = FrictionBelief("prob", d_vis=3, mu_floor=0.01, sigma_max=0.13)
    dry = field.mu_static(s)
    sigma = np.minimum(np.hypot(belief.sigma_seen, belief.sigma_rate * (s - 3)), belief.sigma_max)
    q = belief.quantile_mu(s, 0, 20, field, 1)
    cdf = (0.8 * norm.cdf(q, loc=dry, scale=sigma)
           + 0.2 * norm.cdf(q, loc=0.5 * dry, scale=sigma))
    np.testing.assert_allclose(cdf, norm.cdf(-belief.z), atol=1e-9, rtol=0)
    np.testing.assert_array_equal(belief.brake_mu(s, 0, 20, field, 1), q)


def test_visible_measurement_at_frontier_and_no_hidden_truth_access(monkeypatch):
    # The car can see through the start/finish line. Unwrapped s keeps distances continuous.
    field = FrictionField(L=100)
    def measured(s, t):
        assert np.all(s <= 102.0)
        return 0.7
    monkeypatch.setattr(field, "mu", measured)
    belief = FrictionBelief("prob", d_vis=3)
    s = np.array([99.0, 102.0, 103.0])
    q = belief.quantile_mu(s, 99, 10, field, 1.0)
    np.testing.assert_allclose(q[:2], 0.7 - belief.z * belief.sigma_seen)
    assert q[2] == belief.quantile_mu(103, 99, 10, field, 0.1)
    assert belief.mu_floor <= q[2] < 0.6


def test_dry_only_recovers_original_gaussian_and_wet_only_uses_wet_mean():
    field = default_field(100)
    s = np.array([8.0, 11.0, 13.0, 20.0, 34.0])
    belief = FrictionBelief("prob", d_vis=3, p_rain=0)
    d = np.maximum(s - 8 - 3, 0)
    sigma = np.minimum(np.hypot(belief.sigma_seen, belief.sigma_rate * d), belief.sigma_max)
    for p, factor in [(0, 1.0), (1, belief.wet_factor)]:
        mean = np.where(d == 0, field.mu(s, 20), factor * field.mu_static(s))
        expected = np.maximum(belief.mu_floor, mean - belief.z * sigma)
        np.testing.assert_allclose(replace(belief, p_rain=p).quantile_mu(s, 8, 20, field, 1), expected)


def test_zero_spread_uses_discrete_quantile_and_respects_floor():
    field = FrictionField(L=100)
    belief = FrictionBelief("prob", d_vis=0, sigma_seen=0, sigma_rate=0)
    assert belief.quantile_mu(2, 0, 20, field, 1) == 0.5
    assert replace(belief, p_rain=0.01).quantile_mu(2, 0, 20, field, 1) == 1
    assert replace(belief, wet_factor=0.2).quantile_mu(2, 0, 20, field, 1) == belief.mu_floor


@pytest.mark.parametrize("params", [{"p_rain": -0.1}, {"p_rain": 1.1}, {"wet_factor": 0}, {"sigma_rate": -0.1}])
def test_invalid_prior_parameters(params):
    with pytest.raises(ValueError):
        FrictionBelief("prob", **params)


def test_stage_uses_gaussian_and_braking_uses_mixture_by_default():
    field = default_field(100)
    s = np.array([8.0, 11.0, 13.0, 20.0, 34.0])
    belief = FrictionBelief("prob", d_vis=3)
    gauss = replace(belief, p_rain=0)
    np.testing.assert_array_equal(belief.stage_mu(s, 8, 20, field, 1), gauss.quantile_mu(s, 8, 20, field, 1))
    np.testing.assert_array_equal(belief.brake_mu(s, 8, 20, field, 1), belief.quantile_mu(s, 8, 20, field, 1))
    assert np.all(belief.brake_mu(s, 8, 20, field, 1) <= belief.stage_mu(s, 8, 20, field, 1))
    mixed = replace(belief, mixture_in_stage=True)
    np.testing.assert_array_equal(mixed.stage_mu(s, 8, 20, field, 1), belief.quantile_mu(s, 8, 20, field, 1))


def test_other_levels_ignore_the_mixture():
    field = default_field(100)
    s = np.linspace(0, 99, 50)
    for level in ("oracle", "map", "onboard"):
        a = FrictionBelief(level, d_vis=3)
        b = replace(a, p_rain=0)
        np.testing.assert_array_equal(a.stage_mu(s, 8, 20, field, 1), b.stage_mu(s, 8, 20, field, 1))
        np.testing.assert_array_equal(a.brake_mu(s, 8, 20, field, 1), b.brake_mu(s, 8, 20, field, 1))


def test_stress_options_default_off():
    b = FrictionBelief("prob", d_vis=3)
    assert b.stage_mode == "quantile" and b.seen_bias == 1.0
    field = default_field(100)
    s = np.linspace(0, 99, 40)
    m = replace(b, stage_mode="mean")
    beyond = m._beyond(s, 8)
    # the mean is above the quantile beyond sight, equal within sight
    assert np.all(m.stage_mu(s, 8, 20, field, 1)[beyond > 0] >= b.stage_mu(s, 8, 20, field, 1)[beyond > 0])
    np.testing.assert_array_equal(m.stage_mu(s, 8, 20, field, 1)[beyond == 0], b.stage_mu(s, 8, 20, field, 1)[beyond == 0])
    # braking is unchanged by stage_mode
    np.testing.assert_array_equal(m.brake_mu(s, 8, 20, field, 1), b.brake_mu(s, 8, 20, field, 1))


def test_friction_below_the_floor_is_not_hidden():
    from dataclasses import replace as rp
    field = default_field(100)
    field = rp(field, rain=rp(field.rain, factor=0.2))
    s = np.linspace(0, 99, 200)
    t = 60.0
    truth = field.mu(s, t)
    assert truth.min() < 0.4
    for lv in ("oracle", "onboard"):
        b = FrictionBelief(lv, d_vis=1e9)  # everything in sight: the measured friction must come through
        np.testing.assert_allclose(b.stage_mu(s, 0, t, field, 1.0), truth)
    np.testing.assert_allclose(FrictionBelief("oracle", d_vis=0).stage_mu(s, 0, t, field, 1.0), truth)
