from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from racing_mpc.friction import FrictionField, Patch, RainFront, default_field
from racing_mpc.info import FrictionBelief
from racing_mpc.nmpc_dyn import DynNMPCConfig
from racing_mpc.track import synthetic_track
from scripts.run_rain_mc import sample_field, summarize, trial_metrics, unseen_counts


def test_seed_replays_field_and_preserves_static_map_and_growth():
    base = default_field(100)
    def draw(trial):
        return sample_field(base, 231, trial, 0.05, (0.45, 0.55))
    sampled = draw(2)
    assert sampled == draw(2) and sampled.rain.s_start != draw(3).rain.s_start
    assert 0.45 <= sampled.rain.factor <= 0.55
    assert abs(sampled.rain.s_start - base.rain.s_start) <= 0.05 * base.L
    assert replace(sampled.rain, factor=base.rain.factor, s_start=base.rain.s_start) == base.rain
    np.testing.assert_array_equal(sampled.mu_static(np.arange(100)), base.mu_static(np.arange(100)))
    assert base.rain.factor == 0.5


def test_sample_rejects_terrain_overlap_across_lap_seam():
    field = FrictionField(100, patches=[Patch(2, 6, 0.55)], rain=RainFront(3, 97, 4, 10))
    with pytest.raises(ValueError, match="admissible"):
        sample_field(field, 1, 0, 0, (0.5, 0.5))
    sampled = sample_field(field, 1, 0, 0.5, (0.5, 0.5))
    assert sampled.mu(np.arange(100), 100).min() >= 0.5 - 1e-9


def test_unseen_misses_use_hidden_midpoints_and_solve_time():
    field = FrictionField(100, rain=RainFront(0, 2, 1, 1, 0.5), edge=0.01)
    log = dict(s=np.zeros(2), t=np.array([0, 10]), mu_true=np.ones(2))
    cfg = DynNMPCConfig(N=3, ds=1)
    belief = FrictionBelief("map", d_vis=1.5)
    assert unseen_counts(log, cfg, belief, field) == (1, 2)
    assert unseen_counts(log, cfg, replace(belief, d_vis=5), field) == (0, 0)


def test_exit_events_use_the_correct_side_and_all_trials_enter_rates():
    track = synthetic_track()
    track.width_left = lambda s: np.full_like(s, 1.4)
    track.width_right = lambda s: np.full_like(s, 1.0)
    log = dict(s=np.arange(2.0), ey=np.array([1.0, -0.9]))
    result = dict(log=log, dnf_reason="stalled", finished=False, lap_times=[20],
                  metrics={"n_solver_fail": 2})
    failure = trial_metrics(result, track, vehicle_width=0.31)
    assert failure["exit_steps"] == 1 and failure["max_excursion_m"] == pytest.approx(0.055)
    assert failure["dnf"] and not failure["timeout"] and np.isnan(failure["flying_lap_s"])
    result.update(log=dict(s=np.zeros(1), ey=np.zeros(1)), dnf_reason=None, lap_times=[15, 10], finished=True)
    finish = trial_metrics(result, track, vehicle_width=0.31)
    timeout = trial_metrics(dict(result, finished=False, lap_times=[15]), track, vehicle_width=0.31)
    records = [dict(failure, unseen_queries=2, unseen_misses=1),
               dict(finish, unseen_queries=5, unseen_misses=0),
               dict(timeout, unseen_queries=3, unseen_misses=0)]
    rows = pd.DataFrame(records).assign(track="synthetic", level="prob")
    summary = summarize(rows).iloc[0]
    assert summary.finishes == 1 and summary.timeouts == 1
    assert summary.track_exit_rate == summary.dnf_rate == pytest.approx(1 / 3)
    assert summary.dnf_95lo < summary.dnf_rate < summary.dnf_95hi
    assert summary.mean_finished_flying_lap_s == 10
    assert summary.mean_unseen_miss_rate == pytest.approx(1 / 6)
    assert np.isnan(summarize(rows.assign(unseen_queries=0, unseen_misses=0)).iloc[0].mean_unseen_miss_rate)
