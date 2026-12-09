from dataclasses import replace

import pytest

from scripts.run_corner_preview import compare, corner_scenario


def test_preview_binds_before_rain_edge_enters_the_mpc_horizon():
    track, field, belief, config = corner_scenario()
    none, profile = compare(track, field, belief, replace(config, t_max=config.dt))

    assert none["solve_ok"] and profile["solve_ok"]
    assert none["position_m"] == profile["position_m"] == 0.
    assert none["speed_mps"] == profile["speed_mps"] == config.v0
    assert profile["visibility_end_m"] < profile["horizon_end_m"]
    assert profile["horizon_end_m"] < field.rain.s_start < profile["preview_last_node_m"]
    assert field.rain.factor * field.mu_dry >= belief.mu_floor
    assert profile["terminal_slack"] < 1e-3
    cap = profile["terminal_cap_mps"]
    assert profile["predicted_terminal_vx_mps"] == pytest.approx(cap, abs=0.03)
    assert none["predicted_terminal_vx_mps"] > cap + 0.1
