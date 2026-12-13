"""The Intan window told a recording by the Studio: the Intan recording found beside it and the frame-clock train that puts it on the playhead. No window is opened."""

import time

import numpy as np
import pytest

import mbo_utilities as mbo
from mbo_utilities.gui.intan_app import IntanWindow
from mbo_utilities.gui.intan_view import scan_message

from tests.intan_rhd import write_rhd

FS = 20000.0
# two trains of 50 frames at 100 Hz, from 0.2 s and from 1.5 s
TRAIN_STARTS = (4000, 30000)


@pytest.fixture
def session(tmp_path):
    """A session folder with ``intan/<recording>/``: the frame clock of two scans on digital input 1, a slower line on input 0."""
    n = 128 * 400
    level = np.zeros(n, np.uint16)
    for start in TRAIN_STARTS:
        level[start + 200 * np.arange(50)[:, None] + np.arange(100)] |= 2
    level |= ((np.arange(n) // 1000) % 2).astype(np.uint16)
    amplifier = np.random.default_rng(0).integers(30000, 35000, (2, n)).astype(np.uint16)
    folder = tmp_path / "intan" / "s_261207_100000"
    folder.mkdir(parents=True)
    write_rhd(folder / "s_261207_100000.rhd", amplifier, level, fs=FS)
    write_rhd(tmp_path / "other_261207_090000.rhd", amplifier[:, :1280], level[:1280], fs=FS)
    return tmp_path


def scan(folder, name: str, start_time: str, frames: int = 50):
    """A movie of ``frames`` frames at 100 Hz in ``folder/imaging_<name>`` that says when it started."""
    out = folder / f"imaging_{name}"
    mbo.imwrite(
        mbo.imread(np.zeros((frames, 4, 4), np.int16)),
        out,
        ext=".h5",
        metadata={"fs": 100.0, "start_time": start_time},
        show_progress=False,
    )
    return mbo.imread(next(out.glob("*.h5")))


def linked(window: IntanWindow, arr, seconds: float = 0.0) -> IntanWindow:
    """``window`` told ``arr`` is on screen with the playhead at ``seconds``, updated until it has looked for the clock."""
    window.show_scan({**scan_message(arr), "time": seconds})
    for _ in range(500):
        window.panel.poll()
        window.update_link()
        if window._linked:
            return window
        time.sleep(0.01)
    raise TimeoutError("the window did not look for the clock")


def test_a_scan_is_put_on_the_train_nearest_its_start(session):
    first = scan(session, "first", "2026-12-07T10:00:00")
    window = linked(IntanWindow(), first)
    assert window.panel.arr.filenames[0].name == "s_261207_100000.rhd"
    assert window.panel.span == pytest.approx((0.2, 0.7))
    assert window.note.startswith("frame clock on DIGITAL-IN-01")
    window.show_scan({**scan_message(first), "time": 0.25})
    window.update_link()
    assert window.panel.cursor == pytest.approx(0.45)
    assert window.axis.seconds(0.6) == pytest.approx(0.4)
    window.panel.close()
    # the second scan started 1.4 s after the Intan software did
    window = linked(IntanWindow(), scan(session, "second", "2026-12-07T10:00:01.400000"))
    assert window.panel.span == pytest.approx((1.5, 2.0))
    window.panel.close()


def test_another_scan_on_screen_is_linked_again(session):
    window = linked(IntanWindow(), scan(session, "first", "2026-12-07T10:00:00"))
    opened = window.panel.arr
    linked(window, scan(session, "second", "2026-12-07T10:00:01.400000"))
    # the same Intan recording stays open and its channels are not read again
    assert window.panel.arr is opened and window.panel.span == pytest.approx((1.5, 2.0))
    window.panel.close()


def test_a_scan_no_train_is_as_long_as_is_not_linked(session):
    window = linked(IntanWindow(), scan(session, "long", "2026-12-07T10:00:00", frames=80))
    assert window.axis is None and window.panel.cursor is None
    assert window.note == "no digital input holds a train of 0.8 s within 60 s of the recording's start"
    window.panel.close()


def test_a_recording_opened_by_hand_stays(session):
    first = scan(session, "first", "2026-12-07T10:00:00")
    window = linked(IntanWindow(), first)
    window.panel.open(session / "other_261207_090000.rhd")
    linked(window, first)
    assert window.panel.arr.filenames[0].name == "other_261207_090000.rhd"
    assert window.axis is None and window.note.startswith("no digital input holds a train of 0.5 s")
    window.panel.close()


def test_a_recording_with_no_start_time_names_no_intan_recording():
    told = scan_message(mbo.imread(np.zeros((50, 4, 4), np.int16)))
    assert told["intan"] is None and told["started"] is None
