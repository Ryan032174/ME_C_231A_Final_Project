import pytest

from racing_mpc.plant import Plant
from scripts.validate_plant import validate


def test_open_loop_braking_and_cornering():
    rows, _ = validate(Plant())
    measurements = {
        (row["surface"], row["maneuver"], row["metric"]): row["measured"]
        for row in rows
    }
    for row in rows:
        measured, expected = row["measured"], row["expected"]
        if row["metric"].endswith("(upper bound)"):
            assert measured <= expected + 1e-9, row
        elif expected is not None:
            assert measured == pytest.approx(expected, abs=1e-3), row

    stopping_distance = ("straight braking", "distance to 0.5 m/s [m]")
    assert measurements["wet", *stopping_distance] > measurements["dry", *stopping_distance]
    for surface in ("dry", "wet"):
        for axle in ("f", "r"):
            metric = f"{axle} initial lateral force [N]"
            # The checked analytical ratio predicts less lateral force under
            # braking. Both axles should still produce nonzero lateral force.
            assert measurements[surface, "braking in corner", metric] > 0
