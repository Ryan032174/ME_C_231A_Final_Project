"""Plant at and beyond the friction limit (validate_plant.py stays below it)."""
import numpy as np

from racing_mpc.plant import Plant, VehicleParams


def test_friction_circle_never_exceeded():
    plant = Plant(VehicleParams())
    rng = np.random.default_rng(0)
    for _ in range(5000):
        x = np.array([0, 0, 0, rng.uniform(0.5, 12), rng.uniform(-4, 4), rng.uniform(-6, 6), rng.uniform(-0.42, 0.42)])
        u = np.array([rng.uniform(-15, 15), 0.0])
        mu = rng.uniform(0.2, 1.0)
        for ax in plant.tire_forces(x, u, mu).values():
            assert np.hypot(ax["Fx"], ax["Fy"]) <= mu * ax["Fz"] * (1 + 1e-12)


def test_lateral_force_saturates_at_the_peak_slip():
    p = VehicleParams()
    plant = Plant(p)
    alpha_peak = np.tan(np.pi / (2 * p.C)) / p.B
    mu = 0.5
    # front axle at its peak slip, no longitudinal force: the whole circle is used laterally
    x = np.array([0, 0, 0, 8.0, 0.0, 0.0, alpha_peak])
    f = plant.tire_forces(x, np.array([0.0, 0.0]), mu)["f"]
    assert abs(f["util"] - 1.0) < 1e-9
    # past the peak the force falls off (simplified Pacejka), it never exceeds mu Fz
    x[6] = 0.42
    assert plant.tire_forces(x, np.array([0.0, 0.0]), mu)["f"]["util"] < 1.0


def test_combined_slip_shares_the_circle():
    p = VehicleParams()
    plant = Plant(p)
    mu = 0.6
    alpha_peak = np.tan(np.pi / (2 * p.C)) / p.B
    x = np.array([0, 0, 0, 8.0, 0.0, 0.0, alpha_peak])
    a = -0.6 * mu * p.g  # braking uses 60% of the circle on each axle (split by static load)
    f = plant.tire_forces(x, np.array([a, 0.0]), mu)["f"]
    np.testing.assert_allclose(abs(f["Fx"]), 0.6 * mu * f["Fz"], rtol=1e-9)
    np.testing.assert_allclose(abs(f["Fy"]), 0.8 * mu * f["Fz"], rtol=1e-9)


def test_braking_on_low_friction_is_limited_by_mu():
    plant = Plant(VehicleParams())
    x = np.array([0, 0, 0, 8.0, 0.0, 0.0, 0.0])
    mu = 0.3
    xdot = plant.f(x, np.array([-9.51, 0.0]), mu)
    np.testing.assert_allclose(xdot[3], -mu * 9.81, rtol=1e-6)
