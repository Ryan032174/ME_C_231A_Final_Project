import numpy as np

from racing_mpc.friction import default_field
from racing_mpc.info import FrictionBelief
from racing_mpc.plant import Plant
from racing_mpc.track import synthetic_track
from racing_mpc.velocity_profile import backward_pass, lap_profile

TRACK = synthetic_track()


def test_frenet_roundtrip():
    for s, ey in [(0.3, 0.0), (12.3, 0.4), (40.0, -0.7), (TRACK.L - 0.1, 0.2)]:
        X, Y = TRACK.from_frenet(s, ey)
        s2, ey2 = TRACK.to_frenet(X, Y, s)
        assert abs((s2 - s + TRACK.L / 2) % TRACK.L - TRACK.L / 2) < 1e-3
        assert abs(ey2 - ey) < 1e-3


def test_friction_field_numpy_matches_casadi():
    import casadi as ca
    f = default_field(TRACK.L, rain=True)
    s, t = ca.MX.sym("s"), ca.MX.sym("t")
    F = ca.Function("mu", [s, t], [f.mu_casadi(s, t)])
    for sv in np.linspace(0, TRACK.L - 0.01, 37):
        for tv in (0.0, 7.0, 20.0):
            assert abs(float(F(sv, tv)) - float(f.mu(sv, tv))) < 1e-9


def test_rain_grows_and_static_map_ignores_it():
    f = default_field(TRACK.L, rain=True)
    s_mid = f.rain.s_start + 3.0
    assert f.mu(s_mid, 0.0) > 0.99
    assert f.mu(s_mid, 20.0) < 0.65
    assert f.mu_static(s_mid) > 0.99


def test_plant_respects_axle_friction_circle():
    p = Plant()
    x = np.array([0, 0, 0, 6.0, 0, 0, 0.0])
    for u in ([9.5, 0.4], [-9.5, -0.4], [3.0, 0.2]):
        for mu in (1.0, 0.5):
            F = p.tire_forces(x + np.array([0, 0, 0, 0, 0.3, 1.0, u[1]]), u, mu)
            for ax in ("f", "r"):
                assert np.hypot(F[ax]["Fx"], F[ax]["Fy"]) <= mu * F[ax]["Fz"] + 1e-9


def test_backward_pass_can_stop():
    v = backward_pass(np.zeros(101), np.full(101, 0.5), 0.1, v_end=0.0, v_max=50)
    # v(0)^2 = 2 * mu * g * 10 m
    assert abs(v[0] - np.sqrt(2 * 0.5 * 9.81 * 10.0)) < 0.05


def test_lap_profile_respects_lateral_limit():
    mu = np.ones_like(TRACK.kap)
    v = lap_profile(TRACK.kap, mu, TRACK.ds)
    assert np.all(v ** 2 * np.abs(TRACK.kap) <= 9.81 * 1.0 + 1e-6)


def test_belief_levels_agree_inside_visibility_and_order_beyond():
    f = default_field(TRACK.L, rain=True)
    s_car, t = f.rain.s_start - 2.0, 20.0
    s = s_car + np.array([1.0, 6.0])  # inside / beyond a 4 m visibility
    mus = {lv: FrictionBelief(lv, d_vis=4.0).stage_mu(s, s_car, t, f, 1.0) for lv in
           ("oracle", "map", "onboard", "prob")}
    assert np.allclose(mus["oracle"][0], mus["map"][0])        # all levels see the visible range
    assert mus["map"][1] > mus["oracle"][1]                    # static map misses the rain
    assert mus["prob"][1] < mus["map"][1]                      # chance constraint tightens
    assert FrictionBelief("onboard", d_vis=4.0).brake_mu(s, s_car, t, f, 1.0)[1] == 0.4


def test_patches_are_moved_out_of_the_rain_zone():
    from racing_mpc.friction import Patch, RainFront, _clear_of_rain
    L = 300.0
    rain = RainFront(t_start=3.0, s_start=80.0, speed=8.0, length=35.0, factor=0.5)
    clash, clear = Patch(90.0, 114.0, 0.55, "wet"), Patch(200.0, 224.0, 0.75, "dirt")
    out = _clear_of_rain([clash, clear], rain, L)
    assert (out[1].s0, out[1].s1) == (clear.s0, clear.s1)          # untouched when not overlapping
    s = np.linspace(0.0, L, 3001)
    from racing_mpc.friction import FrictionField
    f = FrictionField(L=L, mu_dry=1.0, patches=out, rain=rain)
    assert f.mu(s, 60.0).min() > 0.49                               # never rain on top of a wet patch