"""Splits, alarm rules and threshold matching."""
from types import SimpleNamespace

import numpy as np
import pytest

from residual_flight.detectors import WARM
from residual_flight.evaluate import (
    HORIZON,
    Outcomes,
    alarm_starts,
    bootstrap_weights,
    calibration_groups,
    first_detection,
    folds,
)
from residual_flight.prep import load


@pytest.fixture(scope="module")
def seqs():
    return load()


@pytest.mark.parametrize("split", ["strict", "expanded"])
def test_fitting_data_shares_no_recording_and_no_fault_with_the_test(seqs, split):
    tested = []
    by_name = {s.name: s for s in seqs}
    for test, fit in folds(seqs, split):
        tested += [s.name for s in test]
        assert len({s.recording for s in test}) == 1
        assert not {s.recording for s in test} & {s.recording for s in fit}
        for s in fit:
            assert s.fault != "unknown"
            original = by_name[s.name]
            if original.is_fault:
                assert split == "expanded"
                assert s.t[-1] < original.onset - original.label_period
                assert s.cmd_t[-1] < original.onset - original.label_period
        groups = calibration_groups(fit, split)
        assert sorted(r for g in groups for r in g) == sorted({s.recording for s in fit})
    assert sorted(tested) == sorted(s.name for s in seqs if s.is_fault)
    assert len(tested) == 36


def test_alarm_ends_only_after_staying_clear():
    t = np.arange(0, 30, 1.0)
    s = np.zeros(30)
    s[[3, 4, 7, 15]] = 2  # 7 is within 5 s of 4, 15 is not within 5 s of 7
    np.testing.assert_array_equal(alarm_starts(t, s, 1.0), [3, 15])
    assert len(alarm_starts(t, s, 2.0)) == 0


def test_an_alarm_already_on_at_onset_is_not_a_detection():
    t = np.arange(0, 30, 1.0)
    on = np.where(t >= 8, 2.0, 0.0)
    assert np.isinf(first_detection(alarm_starts(t, on, 1.0), onset=10, label_period=0.5))
    assert first_detection(alarm_starts(t, on, 1.0), onset=7.2, label_period=0.5) == pytest.approx(0.8)
    assert first_detection(alarm_starts(t, on, 1.0), onset=8.2, label_period=0.5) == 0
    assert np.isinf(first_detection(alarm_starts(t, on, 1.0), onset=8 - HORIZON - 0.1, label_period=0.5))


def fake(name, n=400):
    t = np.arange(n) * 0.4
    return SimpleNamespace(name=name, recording=name, fault="engine", replanned=False, t=t, is_fault=True,
                           onset=120.0, label_period=0.2, end=t[-1])


def test_matching_never_picks_an_always_on_detector():
    """At a low threshold an unbroken alarm counts once, which looks like a low false-alarm rate."""
    seq = fake("a")
    rng = np.random.default_rng(0)
    out = Outcomes([seq], {"a": 1 + rng.random(len(seq.t))}, np.geomspace(0.5, 4, 60))
    always_on = out.false[0, 0] / out.hours[0]
    busy = out.false.max() / out.hours[0]
    assert always_on < busy
    i = out.matched(target=always_on)[0]
    assert out.multipliers[i] > 1.5
    assert (out.false[i:].sum(1) / out.hours[0] <= always_on).all()


def test_a_perfect_detector_and_a_useless_one():
    seq = fake("a")
    out = Outcomes([seq], {"a": np.where(seq.t > seq.onset, 2.0, 0.5)}, np.array([1.0]))
    assert out.false[0, 0] == 0 and out.delay[0, 0] < 0.5 and out.chance[0, 0] == 0
    early = Outcomes([seq], {"a": np.where((seq.t > 40) & (seq.t < 60), 2.0, 0.5)}, np.array([1.0]))
    assert early.false[0, 0] == 1 and np.isinf(early.delay[0, 0]) and early.chance[0, 0] > 0
    assert out.hours[0] == pytest.approx((120 - 0.2 - WARM) / 3600)


def test_bootstrap_keeps_a_recording_together(seqs):
    fault = [s for s in seqs if s.is_fault]
    w = bootstrap_weights(fault, n=50)
    for rec in {s.recording for s in fault}:
        columns = w[:, [s.recording == rec for s in fault]]
        assert (columns == columns[:, :1]).all()
    assert w.std() > 0
