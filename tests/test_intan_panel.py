"""IntanPanel: the recordings of a folder, the channels read off the draw thread and the pulses counted. No window is opened."""

import time

import numpy as np
import pytest

from mbo_utilities.gui.intan_panel import FIRST_AMPLIFIERS, IntanPanel

from tests.intan_rhd import write_rhd

FS = 20000.0


@pytest.fixture
def folder(tmp_path):
    """A recording in two files with a 100 Hz square wave on its digital input, then a second recording."""
    n = 128 * 40
    amplifier = np.random.default_rng(0).integers(30000, 35000, (10, n)).astype(np.uint16)
    digital = ((np.arange(n) // 100) % 2).astype(np.uint16)
    write_rhd(tmp_path / "s_261207_100000.rhd", amplifier[:, : n // 2], digital[: n // 2], fs=FS, digital_bits=(0,))
    write_rhd(tmp_path / "s_261207_100100.rhd", amplifier[:, n // 2 :], digital[n // 2 :], fs=FS, first=n // 2, digital_bits=(0,))
    write_rhd(tmp_path / "s_261207_110000.rhd", amplifier[:, :256], digital[:256], fs=FS, digital_bits=(0,))
    return tmp_path


def read_ticked(panel: IntanPanel) -> None:
    """Poll until every ticked channel is read."""
    for _ in range(500):
        panel.poll()
        if len(panel._loaded) == sum(panel.shown.values()):
            return
        time.sleep(0.01)
    raise TimeoutError("the panel did not finish reading")


def test_the_panel_reads_the_ticked_channels(folder):
    panel = IntanPanel(folder)
    assert [(r["path"].name, r["files"]) for r in panel.recordings] == [
        ("s_261207_100000.rhd", 2),
        ("s_261207_110000.rhd", 1),
    ]
    assert panel.recordings[0]["seconds"] == 128 * 40 / FS
    # the first amplifier channels and the digital input are ticked
    assert list(panel.shown.values()) == [True] * FIRST_AMPLIFIERS + [False, False, True]
    read_ticked(panel)
    assert sorted(panel._loaded) == [*range(FIRST_AMPLIFIERS), 10]
    pyramid, trains = panel._loaded[10]
    assert trains["period_s"] == 0.01 and len(trains["edges"]) == 26
    assert np.array_equal(pyramid.y, panel.arr[:, 10, 0, 0, 0])
    assert panel._loaded[0][1] is None
    # ticking a channel reads it
    panel.shown[9] = True
    read_ticked(panel)
    assert 9 in panel._loaded
    panel.close()


def test_a_digital_input_is_read_whether_ticked_or_not(folder):
    panel = IntanPanel()
    panel.open(folder)
    panel.shown = dict.fromkeys(panel.shown, False)
    assert panel.digital_trains() is None
    for _ in range(500):
        panel.poll()
        if panel.digital_trains() is not None:
            break
        time.sleep(0.01)
    assert sorted(panel._loaded) == [10]
    assert len(panel.digital_trains()["DIGITAL-IN-00"]["edges"]) == 26
    panel.close()


def test_opening_another_recording_replaces_the_first(folder):
    panel = IntanPanel(folder)
    read_ticked(panel)
    panel.open(folder / "s_261207_110000.rhd")
    assert panel.arr.nt == 256 and panel._loaded == {}
    assert "1 file " in panel.summary()
    panel.close()


def test_a_file_that_does_not_open_leaves_the_recording_and_says_why(folder, tmp_path_factory):
    panel = IntanPanel(folder)
    bad = tmp_path_factory.mktemp("bad") / "empty.rhd"
    bad.write_bytes(b"")
    panel.open(bad)
    assert panel.arr.nt == 128 * 40 and panel.error.startswith("empty.rhd")
    panel.close()
