"""pulse_trains: the rising edges of a digital line, their period and the trains they come in; the train a recording's frames clocked."""

import numpy as np

from mbo_utilities.analysis.pulses import pulse_trains, recording_train, train_spans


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


def test_the_train_as_long_as_a_recording_is_its_frame_clock():
    level = np.zeros(6000)
    starts = np.concatenate([np.arange(500, 1500, 10), np.arange(3000, 4000, 10), np.arange(5000, 5300, 10)])
    level[starts[:, None] + np.arange(3)] = 1
    lines = {"clock": pulse_trains(level, fs=1000.0), "flat": pulse_trains(np.zeros(6000), fs=1000.0)}
    assert train_spans(lines["clock"], 1000.0).tolist() == [[0.5, 1.5], [3.0, 4.0], [5.0, 5.3]]
    assert recording_train(lines, 1000.0, 0.3) == ("clock", 5.0, 5.3)
    # two trains are 1 s long: the one nearest the expected start, and none without one
    assert recording_train(lines, 1000.0, 1.0, near=2.6) == ("clock", 3.0, 4.0)
    assert recording_train(lines, 1000.0, 1.0, near=0.0) == ("clock", 0.5, 1.5)
    assert recording_train(lines, 1000.0, 1.0) is None
    assert recording_train(lines, 1000.0, 2.0, near=0.0) is None
    # a train as long that starts further from the expected start than the clocks can differ is another recording's
    assert recording_train(lines, 1000.0, 0.3, near=4.0, slack=2.0) == ("clock", 5.0, 5.3)
    assert recording_train(lines, 1000.0, 0.3, near=1.0, slack=2.0) is None
