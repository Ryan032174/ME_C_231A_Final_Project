import numpy as np

from racing_mpc.friction import default_field
from racing_mpc.info import FrictionBelief
from racing_mpc.nmpc_dyn import DynNMPCConfig
from racing_mpc.plant import VehicleParams
from racing_mpc.sim import SimConfig, run
from racing_mpc.track import synthetic_track


def _run(**kw):
    track = synthetic_track()
    field = default_field(track.L, rain=True, scenario="braking_rain", track=track)
    sim = SimConfig(nmpc=DynNMPCConfig(terminal="profile"), v0=3.0, t_max=0.5, input_delay=kw.pop("delay", 0))
    return run(track, field, FrictionBelief("oracle", d_vis=3.0), sim, **kw)["log"]


def test_default_plant_and_zero_delay_change_nothing():
    a, b = _run(), _run(plant_vp=VehicleParams())
    for key in ("s", "ey", "v", "a", "delta"):
        np.testing.assert_array_equal(a[key], b[key])


def test_one_step_delay_holds_the_first_command():
    a, d = _run(), _run(delay=1)
    assert d["a"][0] == 0.0 and a["a"][0] != 0.0
    np.testing.assert_allclose(d["a"][1], a["a"][0], atol=0.5)  # same plan, applied one period later


def test_delay_compensation_runs_and_is_off_by_default():
    from racing_mpc.sim import SimConfig as SC
    assert SC().delay_comp is False
    log = _run_comp()
    assert len(log["t"]) > 5


def _run_comp():
    track = synthetic_track()
    field = default_field(track.L, rain=True, scenario="braking_rain", track=track)
    sim = SimConfig(nmpc=DynNMPCConfig(terminal="profile"), v0=3.0, t_max=0.5, input_delay=2, delay_comp=True)
    return run(track, field, FrictionBelief("oracle", d_vis=3.0), sim)["log"]


def test_delay_comp_belief_position_across_start_line():
    """With delay compensation the nodes start at the predicted (wrapped) s while the beliefs use the
    measured position; across the start line the two must stay on the same lap, otherwise every node
    looks 'seen' (true friction over the whole horizon)."""
    import numpy as np
    from racing_mpc.info import FrictionBelief
    from racing_mpc.sim import car_position
    L = 100.0
    s_pred, s_meas = 0.2, L - 0.3   # prediction has crossed the line, measurement has not
    s_car = car_position(s_pred, s_meas, L)
    assert abs(s_car - (-0.3)) < 1e-12
    assert car_position(42.0, 42.0, L) == 42.0   # no delay: unchanged
    b = FrictionBelief("onboard", d_vis=3.0)
    nodes = s_pred + 0.5 * np.arange(31)
    beyond = b._beyond(nodes, s_car)
    assert np.all(beyond[nodes > s_car + 3.0 + 1e-9] > 0)   # nodes past the visibility limit stay unseen
    assert np.all(b._beyond(nodes, s_meas) == 0)             # the bug this guards against


def test_car_position_reverse_edge_and_identity():
    from racing_mpc.sim import car_position
    L = 100.0
    assert abs(car_position(L - 0.2, 0.3, L) - (L + 0.3)) < 1e-12   # measurement crossed, prediction not
    for s in (0.0, 0.1, 37.5, 50.0, 99.9):
        assert car_position(s, s, L) == s
