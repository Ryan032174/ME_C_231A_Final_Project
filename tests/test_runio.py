import numpy as np

from racing_mpc.friction import default_field
from racing_mpc.runio import load_run, save_run
from racing_mpc.track import synthetic_track


def test_save_load_roundtrip(tmp_path):
    tr = synthetic_track()
    fric = default_field(tr.L, rain=True)
    n, N1 = 5, 31
    log = {k: np.linspace(0, 1, n) for k in ("t", "s", "ey", "v", "X", "Y", "mu_true", "mu_stage0", "vN_max")}
    log["ok"] = np.ones(n, bool)
    pred = [(float(t), np.zeros((6, N1))) for t in log["t"]]
    res = dict(log=log, pred=pred, lap_times=[9.5], dnf_reason=None)
    p = save_run(tmp_path / "r.npz", res, tr, fric, d_vis=3.0, ds=0.5, title="t")
    run = load_run(p)
    assert run["pred_xy"].shape == (n, 2, N1)
    assert np.allclose(run["log"]["v"], log["v"])
    for s in (5.0, 15.0, 40.0):
        assert abs(run["fric"].mu(s, 20.0) - fric.mu(s, 20.0)) < 1e-12
    # predicted path with e_y = 0 lies on the centreline
    x0, y0 = tr.position(log["s"][0])
    assert np.hypot(run["pred_xy"][0, 0, 0] - x0, run["pred_xy"][0, 1, 0] - y0) < 1e-4
