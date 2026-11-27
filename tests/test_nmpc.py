import numpy as np

from racing_mpc.benchmark import min_time_lap
from racing_mpc.friction import default_field
from racing_mpc.nmpc import NMPCConfig, SpatialNMPC
from racing_mpc.track import synthetic_track

TRACK = synthetic_track()


def _solve(cfg, vmax2=None, x0=(0.0, 0.0, 3.0)):
    m = SpatialNMPC(cfg)
    nodes = cfg.ds * np.arange(cfg.N + 1)
    mids = nodes[:-1] + cfg.ds / 2
    if vmax2 is None:
        vmax2 = np.full(cfg.N + 1, (2 * cfg.v_max) ** 2)
    return m.solve(list(x0), TRACK.kappa(mids), np.ones(cfg.N), TRACK.width_left(nodes),
                   TRACK.width_right(nodes), [0, 0], vmax2)


def test_nmpc_solves_and_respects_friction_circle():
    cfg = NMPCConfig()
    r = _solve(cfg)
    assert r["ok"]
    a, d, v = r["U"][0], r["U"][1], r["X"][2, :-1]
    ay = v ** 2 * np.tan(d) / cfg.L
    assert np.all(np.hypot(a, ay) <= cfg.mu_scale * cfg.g * 1.0 * (1 + 1e-3))


def test_terminal_speed_constraint_is_enforced():
    cfg = NMPCConfig()
    vmax2 = np.full(cfg.N + 1, (2 * cfg.v_max) ** 2)
    vmax2[-1] = 2.0 ** 2
    r = _solve(cfg, vmax2)
    assert r["ok"] and r["X"][2, -1] <= 2.0 + 1e-3


def test_benchmark_beats_centerline_profile():
    f = default_field(TRACK.L, rain=False)
    b = min_time_lap(TRACK, f)
    assert b["lap_time"] < b["profile_centerline_time"]
