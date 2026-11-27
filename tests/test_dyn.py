import casadi as ca
import numpy as np

from racing_mpc.benchmark import min_time_lap_dyn
from racing_mpc.friction import default_field
from racing_mpc.nmpc_dyn import DynNMPCConfig, SpatialDynNMPC, dyn_rhs
from racing_mpc.plant import Plant, VehicleParams
from racing_mpc.track import synthetic_track

TRACK = synthetic_track()


def test_mpc_model_matches_plant_forces():
    """With e_y = e_psi = kappa = 0 the MPC's vx, vy, r derivatives equal the plant's."""
    p = VehicleParams()
    plant = Plant(p)
    rng = np.random.default_rng(0)
    for _ in range(20):
        vx, vy, r, d = rng.uniform(2, 9), rng.uniform(-0.3, 0.3), rng.uniform(-1.5, 1.5), rng.uniform(-0.3, 0.3)
        a, mu = rng.uniform(-6, 6), rng.uniform(0.6, 1.0)
        xp = np.array([0, 0, 0, vx, vy, r, d])
        fp = plant.f(xp, [a, d], mu)  # steering command = current angle -> no steering motion
        fd, _ = dyn_rhs(ca.DM([0, 0, vx, vy, r, d]), ca.DM([a, 0.0]), 0.0, mu, p)
        assert np.allclose(np.array(fd).ravel()[2:5], fp[3:6], rtol=1e-6, atol=1e-6)


def test_dyn_nmpc_solves():
    cfg = DynNMPCConfig()
    m = SpatialDynNMPC(cfg)
    nodes = cfg.ds * np.arange(cfg.N + 1)
    mids = nodes[:-1] + cfg.ds / 2
    r = m.solve([0, 0, 4.0, 0, 0, 0], TRACK.kappa(mids), np.ones(cfg.N), TRACK.width_left(nodes),
                TRACK.width_right(nodes), [0, 0], np.full(cfg.N + 1, 400.0))
    assert r["ok"]
    assert np.max(np.abs(r["X"][5])) <= cfg.delta_max + 1e-6


def test_dyn_benchmark_solves_and_is_close_to_kinematic():
    b = min_time_lap_dyn(TRACK, default_field(TRACK.L, rain=False))
    assert 0.95 * b["kin_lap_time"] < b["lap_time"] < 1.10 * b["kin_lap_time"]
