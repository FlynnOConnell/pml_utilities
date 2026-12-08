"""IntanView: the Intan recording found beside the recording on screen and the frame-clock train that puts it on the playhead. No window is opened."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

import mbo_utilities as mbo
from mbo_utilities.gui.intan_view import IntanView
from mbo_utilities.gui.playhead import Playhead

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


def linked(arr) -> IntanView:
    """A view on ``arr``, updated until it has looked for the clock."""
    parent = SimpleNamespace(image_widget=SimpleNamespace(data=[arr]), playhead=Playhead())
    view = IntanView(parent)
    for _ in range(500):
        view.update()
        if view._linked:
            return view
        time.sleep(0.01)
    raise TimeoutError("the view did not look for the clock")


def test_a_scan_is_put_on_the_train_nearest_its_start(session):
    view = linked(scan(session, "first", "2026-12-07T10:00:00-05:00"))
    assert view.panel.arr.filenames[0].name == "s_261207_100000.rhd"
    assert view.panel.span == pytest.approx((0.2, 0.7))
    assert view.note.startswith("frame clock on DIGITAL-IN-01")
    view.parent.playhead.seek(0.25)
    view.update()
    assert view.panel.cursor == pytest.approx(0.45)
    assert view.axis.seconds(0.6) == pytest.approx(0.4)
    view.close()
    # the second scan started 1.4 s after the Intan software did
    view = linked(scan(session, "second", "2026-12-07T10:00:01.400000-05:00"))
    assert view.panel.span == pytest.approx((1.5, 2.0))
    view.close()


def test_another_scan_on_screen_is_linked_again(session):
    view = linked(scan(session, "first", "2026-12-07T10:00:00-05:00"))
    opened = view.panel.arr
    view.parent.image_widget.data[0] = scan(session, "second", "2026-12-07T10:00:01.400000-05:00")
    view.update()
    # the same Intan recording stays open and its channels are not read again
    assert view.panel.arr is opened and view.panel.span == pytest.approx((1.5, 2.0))
    view.close()


def test_a_scan_no_train_is_as_long_as_is_not_linked(session):
    view = linked(scan(session, "long", "2026-12-07T10:00:00-05:00", frames=80))
    assert view.axis is None and view.panel.cursor is None
    assert view.note == "no digital input holds a train of 0.8 s within 60 s of the recording's start"
    view.close()


def test_a_recording_opened_by_hand_stays(session):
    view = linked(scan(session, "first", "2026-12-07T10:00:00-05:00"))
    view.open(session / "other_261207_090000.rhd")
    for _ in range(500):
        view.update()
        if view._linked:
            break
        time.sleep(0.01)
    assert view.panel.arr.filenames[0].name == "other_261207_090000.rhd"
    assert view.axis is None and view.note.startswith("no digital input holds a train of 0.5 s")
    view.close()


def test_a_recording_with_no_start_time_gets_no_window(session):
    parent = SimpleNamespace(
        image_widget=SimpleNamespace(data=[mbo.imread(np.zeros((50, 4, 4), np.int16))]),
        playhead=Playhead(),
    )
    view = IntanView(parent)
    view.update()
    assert view.panel.arr is None and view.note == ""
    view.close()
