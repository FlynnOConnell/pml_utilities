"""pulse_trains: the rising edges of a digital line, their period and the trains they come in."""

import numpy as np

from mbo_utilities.analysis.pulses import pulse_trains


def test_a_long_wait_ends_a_train():
    starts = np.concatenate([np.arange(100, 1100, 10), np.arange(3000, 3500, 10)])
    level = np.zeros(5000)
    level[starts[:, None] + np.arange(3)] = 1
    found = pulse_trains(level, fs=1000.0)
    assert np.array_equal(found["edges"], starts)
    assert found["period_s"] == 0.01
    assert found["trains"].tolist() == [[0, 99], [100, 149]]


def test_a_line_high_from_the_start_rises_only_after_it_fell():
    found = pulse_trains(np.array([1, 1, 0, 0, 1, 0]), fs=10.0)
    assert found["edges"].tolist() == [4]
    assert np.isnan(found["period_s"])
    assert found["trains"].tolist() == [[0, 0]]


def test_a_flat_line_has_no_train():
    found = pulse_trains(np.zeros(100), fs=10.0)
    assert len(found["edges"]) == 0 and found["trains"].shape == (0, 2)
