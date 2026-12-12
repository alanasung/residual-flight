"""A detector that runs online must give the same answer whether or not the rest of the flight exists."""
import numpy as np
import pytest

from residual_flight.detectors import DETECTORS, score
from residual_flight.prep import latest, load


@pytest.fixture(scope="module")
def flights():
    seqs = {s.name: s for s in load()}
    nominal = [s for s in seqs.values() if s.fault == "none"]
    return nominal, seqs["2018-09-11-14-41-51_elevator_failure"]


@pytest.mark.parametrize("name", DETECTORS)
def test_scores_do_not_change_when_the_future_arrives(flights, name):
    nominal, seq = flights
    model = DETECTORS[name]().fit(nominal[:4])
    whole = score(model, seq)
    for until in (20.0, seq.onset, seq.onset + 3):
        so_far = score(model, seq.cut(until))
        assert len(so_far) < len(whole)
        np.testing.assert_allclose(so_far, whole[:len(so_far)], rtol=1e-5, atol=1e-6)


def test_the_future_does_matter_to_later_scores(flights):
    """Guards the test above: the cut must remove something the detector would have reacted to."""
    nominal, seq = flights
    s = score(DETECTORS["physics"]().fit(nominal[:4]), seq)
    assert s[seq.t > seq.onset].max() > 2 * np.median(s[seq.t < seq.onset])


def test_latest_uses_only_messages_that_have_arrived():
    t, v = np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])
    got = latest(t, v, np.array([0.5, 1.0, 1.99, 2.5, 9.0]))
    np.testing.assert_array_equal(got, [np.nan, 10, 10, 20, 30])
