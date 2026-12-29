"""masknmf rigid registration as a read-time view: the files, ``imread(registration=...)``, and the viewer, traces and pipelines that read through it."""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from mbo_utilities.annotation.paths import roi_folder

pytest.importorskip("fastophys")

N_FRAMES = 300
SHIFTS_X = np.round(3 * np.sin(np.arange(N_FRAMES) / 7)).astype(int)
UNIT = "MSession_0/MUnit_0"
SPAWNED: list[dict] = []


def moving_movie() -> np.ndarray:
    """A blob on a dark field, moved along x by ``SHIFTS_X``: (T, Y, X) uint16."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[:32, :48]
    blob = 2000 * np.exp(-((y - 16) ** 2 + (x - 24) ** 2) / 18) + 200 * np.exp(-((y - 8) ** 2 + (x - 10) ** 2) / 6)
    frames = np.stack([np.roll(blob, shift, axis=1) for shift in SHIFTS_X])
    return (frames + rng.normal(100, 5, frames.shape)).astype(np.uint16)


class FakeProcessManager:
    """Records what a widget spawns and reports each as the status it is given."""

    def __init__(self, status="running"):
        self.status = status

    def spawn(self, **kwargs):
        SPAWNED.append(kwargs)
        return 4242

    def get_running(self):
        return [
            SimpleNamespace(
                pid=4242, task_type=s["task_type"], args=s["args"], status=self.status, progress=0.4, status_message=""
            )
            for s in SPAWNED
        ]


class Files:
    """Stands in for ``registration_files``: the files it holds, whatever the recording."""

    def __init__(self, files):
        self.files = list(files)

    def __call__(self, arr, root=None):
        return list(self.files)


class Rows:
    """Stands in for a scan's line rows on the host: only knows whether it was closed."""

    closed = False

    def close(self):
        self.closed = True


class CountedRecording:
    """A (T, 1, 1, Y, X) recording that remembers the most frames one read asked for."""

    def __init__(self, movie):
        self.movie = movie
        self.shape = (len(movie), 1, 1, *movie.shape[1:])
        self.ndim = 5
        self.dtype = movie.dtype
        self.most = 0

    def __getitem__(self, key):
        t, _, _, y, x = key
        frames = np.atleast_1d(np.arange(len(self.movie))[t])
        self.most = max(self.most, len(frames))
        return self.movie[frames][:, y, x]


def pump(widget, seconds: float = 60.0):
    """Poll the ROI widget's background work until it finishes."""
    deadline = time.time() + seconds
    while widget.busy and time.time() < deadline:
        widget._poll_jobs()
        time.sleep(0.02)
    widget._poll_jobs()


def running_manager():
    return FakeProcessManager("running")


def finished_manager():
    return FakeProcessManager("completed")


@pytest.fixture(scope="module")
def moving_mesc(tmp_path_factory):
    """A ``.mesc`` with one two-channel unit: both channels move together, channel 1 upside down."""
    path = tmp_path_factory.mktemp("registration") / "moving.mesc"
    movie = moving_movie()
    with h5py.File(path, "w") as f:
        unit = f.create_group("MSession_0").create_group("MUnit_0")
        unit.attrs.update({"MethodType": 1, "VecChannelsSize": 2, "TStepInMs": 10.0, "MeasurementDatePosix": 1_700_000_000})
        unit.create_dataset("Channel_0", data=movie)
        unit.create_dataset("Channel_1", data=movie[:, ::-1].copy())
    return path


@pytest.fixture(scope="module")
def registered(moving_mesc):
    """The unit as recorded, and the registration file of its one plane, estimated on channel 1."""
    from mbo_utilities.arrays.mesc import MescArray
    from mbo_utilities.masknmf import register_plane, registration_path

    arr = MescArray(moving_mesc, unit=0)
    path = register_plane(arr, registration_path(moving_mesc, "MSession_0_MUnit_0"), reference_frames=1, device="cpu")
    yield arr, path
    arr.close()


@pytest.fixture
def own_mesc(moving_mesc, tmp_path):
    """A copy of the recording a test may register and run pipelines beside, with its unit and its file."""
    from mbo_utilities.arrays.mesc import MescArray
    from mbo_utilities.masknmf import register_plane, registration_path

    path = Path(shutil.copy(moving_mesc, tmp_path / "own.mesc"))
    arr = MescArray(path, unit=0)
    file = register_plane(arr, registration_path(path, "MSession_0_MUnit_0"), reference_frames=1, device="cpu")
    yield path, arr, file
    arr.close()


@pytest.fixture
def two_planes(tmp_path):
    """A (T, Z, Y, X) ``.npy`` recording of two planes, the second still."""
    movie = moving_movie()
    still = np.repeat(movie[:1], N_FRAMES, axis=0)
    path = tmp_path / "volume.npy"
    np.save(path, np.stack([movie, still], axis=1))
    return path


ROI_BOXES = ((0, 20, 0, 30), (20, 32, 0, 20), (32, 52, 0, 30))  ## (row0, row1, col0, col1) on the page
ROI_MOTION = (1, 1, -1)


@pytest.fixture(scope="module")
def roi_unit(tmp_path_factory):
    """A ``.mesc`` ribbon unit of three ROIs on Z with a registration file each: ROI 1 and the smaller ROI 2 move by ``SHIFTS_X``, ROI 3 the other way."""
    from mbo_utilities.arrays.mesc import MescArray
    from mbo_utilities.masknmf import register_plane, registration_path

    path = tmp_path_factory.mktemp("registration_rois") / "rois.mesc"
    rng = np.random.default_rng(0)
    page = rng.normal(100, 3, (N_FRAMES, 52, 30))
    for (r0, r1, c0, c1), sign in zip(ROI_BOXES, ROI_MOTION):
        y, x = np.mgrid[: r1 - r0, : c1 - c0]
        blob = 1500 * np.exp(-((y - (r1 - r0) / 2) ** 2 + (x - (c1 - c0) / 2) ** 2) / 8)
        page[:, r0:r1, c0:c1] += np.stack([np.roll(blob, sign * shift, axis=1) for shift in SHIFTS_X])
    boxes = [{"lowerLeftFramePix": [c0 + 1, r0 + 1], "upperRightFramePix": [c1, r1]} for r0, r1, c0, c1 in ROI_BOXES]
    protocol = {
        "protocol": {"scanners": {"mainPatternIndex": 1}},
        "scanPatterns": {"patterns": [{"guideLine": [[[0, 1], [0, 0], [0, 0]], [[0, 1], [1, 1], [0, 0]]], "pixelSizeL": 1.5}]},
    }
    with h5py.File(path, "w") as f:
        unit = f.create_group("MSession_0").create_group("MUnit_0")
        unit.attrs.update({"MethodType": 9, "VecChannelsSize": 1, "TStepInMs": 25.0, "MeasurementDatePosix": 1_700_000_200})
        unit.attrs["BreakViewJSON"] = json.dumps({"measurementROIMaps": boxes})
        unit.attrs["MultiROIProtocolJSON"] = json.dumps(protocol)
        unit.create_dataset("Channel_0", data=page.astype(np.uint16))
    arr = MescArray(path, unit=0)
    files = [
        register_plane(arr, registration_path(path, "MSession_0_MUnit_0", plane), plane=plane, reference_frames=1, device="cpu")
        for plane in (1, 2, 3)
    ]
    arr.close()
    return path, files


@pytest.fixture
def viewer(registered):
    """The Studio's viewer and host on the unit as recorded."""
    pytest.importorskip("fastplotlib.widgets.nd_widget")
    from mbo_utilities.gui.run_gui import _create_image_widget
    from mbo_utilities.gui.widgets.preview_data import PreviewDataWidget

    arr, _ = registered
    iw = _create_image_widget(arr, widget="preview", figure_kwargs_override={"size": (640, 480)})
    yield iw, next(w for w in iw.figure.imgui_windows.values() if isinstance(w, PreviewDataWidget))
    iw.close()


def test_the_file_is_named_after_the_unit_and_the_plane(tmp_path):
    from mbo_utilities.masknmf import registration_path

    mesc = tmp_path / "scan.mesc"
    assert registration_path(mesc).name == "scan_zplane01.registration.hdf5"
    assert registration_path(mesc, "MSession_0_MUnit_3", 2) == (
        tmp_path / "scan_processed" / "MSession_0_MUnit_3" / "scan_MSession_0_MUnit_3_zplane02.registration.hdf5"
    )


def test_the_reference_window_is_20_ms_of_frames():
    from mbo_utilities.masknmf.registration import reference_frames_at

    assert [reference_frames_at(fs) for fs in (444.44, 30.0, None)] == [9, 1, 1]


def test_the_running_mean_is_uniform_filter1d_read_in_pieces():
    import scipy.ndimage

    from mbo_utilities.masknmf.registration import _RunningMean

    movie = np.random.default_rng(0).normal(100, 20, (60, 4, 5)).astype(np.float32)
    for size in (2, 5, 9, 61):
        whole = scipy.ndimage.uniform_filter1d(movie, size=size, axis=0)
        mean = _RunningMean(movie, size)
        assert mean.shape == movie.shape and mean.dtype == np.float32
        for key in (slice(None), slice(0, 7), slice(20, 41), slice(55, None), [3, 30], (slice(10, 20), slice(1, 3))):
            assert np.allclose(mean[key], whole[key], atol=1e-3)
        assert np.allclose(mean[59], whole[59], atol=1e-3)


@pytest.mark.slow
def test_a_running_mean_estimate_never_reads_the_whole_plane(tmp_path):
    from mbo_utilities.arrays import with_registration
    from mbo_utilities.masknmf import register_plane

    movie = np.tile(moving_movie(), (5, 1, 1))
    recording = CountedRecording(movie)
    file = register_plane(recording, tmp_path / "long_zplane01.registration.hdf5", reference_frames=9, device="cpu")
    assert 0 < recording.most < len(movie)
    shifts = with_registration(movie[:, None, None], [file]).registration[(0, 0)].shifts.cpu().numpy()[:, 1]
    assert abs(np.corrcoef(shifts, np.tile(SHIFTS_X, 5))[0, 1]) > 0.95


def test_the_shifts_follow_the_motion_and_undo_it_on_every_channel(registered):
    from mbo_utilities.arrays import with_registration

    arr, path = registered
    view = with_registration(arr, [path])
    assert sorted(view.registration) == [(0, 0), (1, 0)]
    shifts = view.registration[(0, 0)].shifts.cpu().numpy()
    assert shifts.shape == (N_FRAMES, 2)
    assert abs(np.corrcoef(shifts[:, 1], SHIFTS_X)[0, 1]) > 0.95
    for c in (0, 1):
        raw = np.asarray(arr[:, c, 0], np.float32)
        assert view[:, c, 0].std(axis=0).mean() < 0.5 * raw.std(axis=0).mean()


def test_the_views_temporal_mean_is_of_the_registered_frames(registered):
    from mbo_utilities.arrays import with_registration
    from mbo_utilities.arrays._base import temporal_mean

    arr, path = registered
    view = with_registration(arr, [path])
    mean = temporal_mean(view)
    assert np.allclose(mean, view[:].mean(axis=0), atol=1e-2)
    assert not np.allclose(mean, temporal_mean(arr), atol=1.0)


def test_a_file_for_another_frame_count_is_refused(registered):
    from mbo_utilities.arrays import with_registration

    arr, path = registered
    with pytest.raises(ValueError, match="300 frames"):
        with_registration(np.asarray(arr[:100]), [path])


def test_a_file_of_another_dataset_of_the_same_file_is_refused(tmp_path):
    from mbo_utilities import imread
    from mbo_utilities.masknmf import register_plane, registration_path

    movie = moving_movie()
    path = tmp_path / "two.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("mov", data=movie)
        f.create_dataset("other", data=np.repeat(movie[:1], N_FRAMES, axis=0))
    file = register_plane(imread(path, dataset="mov"), registration_path(path), reference_frames=1, device="cpu")
    assert imread(path, dataset="mov", registration=True).registration_files == {0: file}
    with pytest.raises(ValueError, match="holds shifts of dataset='mov'; this recording is dataset='other'"):
        imread(path, dataset="other", registration=True)


def test_one_roi_of_a_unit_reads_through_the_file_of_its_plane(roi_unit):
    from mbo_utilities import imread
    from mbo_utilities.arrays import with_registration
    from mbo_utilities.arrays.mesc import MescArray
    from mbo_utilities.masknmf import registration_files

    path, files = roi_unit
    whole = imread(path, unit=0, registration=True)
    assert whole.registration_files == dict(enumerate(files))
    third = MescArray(path, unit=0, roi=3)
    assert third.shape[2] == 1 and third.planes == [3] and registration_files(third) == [files[2]]
    one = imread(path, unit=0, roi=3, registration=True)
    assert one.registration_files == {0: files[2]} and list(one.motion_correction.traces) == ["Y", "X"]
    assert np.array_equal(one[:40, 0, 0], whole[:40, 0, 2])
    assert one[:, 0, 0].std(axis=0).mean() < 0.5 * np.asarray(third[:, 0, 0], np.float32).std(axis=0).mean()
    with pytest.raises(ValueError, match="shifts for 300 frames of plane 1; the recording has 300 frames and plane\\(s\\) 3"):
        with_registration(third, [files[0]])


def test_a_split_write_moves_each_roi_by_the_shifts_of_its_plane(roi_unit, tmp_path):
    from mbo_utilities import imread, imwrite
    from mbo_utilities.arrays import with_registration
    from mbo_utilities.arrays.mesc import MescArray

    path, files = roi_unit
    recorded = np.asarray(MescArray(path, unit=0)[:40], np.float32)
    registered_frames = with_registration(MescArray(path, unit=0), [files[0], files[2]])[:40]
    view = with_registration(MescArray(path, unit=0), [files[0], files[2]])
    imwrite(view, tmp_path / "out", ext=".zarr", roi=[2, 3], roi_mode="separate", num_timepoints=40)
    second = imread(next((tmp_path / "out" / "roi02").rglob("*.zarr")))
    third = imread(next((tmp_path / "out" / "roi03").rglob("*.zarr")))
    assert np.allclose(np.asarray(third[:, 0, 0], np.float32), registered_frames[:, 0, 2], atol=0.5)
    assert third.metadata["registration"] == [files[2].name]
    assert np.allclose(np.asarray(second[:, 0, 0], np.float32), recorded[:, 0, 1], atol=0.5)
    assert "registration" not in second.metadata


def test_a_roi_smaller_than_its_frame_is_registered_on_its_own_pixels(roi_unit):
    from mbo_utilities.arrays import with_registration
    from mbo_utilities.arrays._registered_view import PROVENANCE_ATTR
    from mbo_utilities.arrays.mesc import MescArray

    path, files = roi_unit
    arr = MescArray(path, unit=0)
    assert arr.shape[3:] == (20, 30)
    with h5py.File(files[1], "r") as f:
        provenance = json.loads(f.attrs[PROVENANCE_ATTR])
    assert (provenance["z"], provenance["extent"]) == (1, [12, 20])
    view = with_registration(arr, files)
    shifts = view.registration[(0, 1)].shifts.cpu().numpy()[:, 1]
    assert abs(np.corrcoef(shifts, SHIFTS_X)[0, 1]) > 0.95 and np.ptp(shifts) > 4
    assert view[:, 0, 1, :12, :20].std(axis=0).mean() < 0.5 * np.asarray(arr[:, 0, 1, :12, :20], np.float32).std(axis=0).mean()


def test_the_view_is_5d_float32_and_indexes_like_its_source(registered):
    from mbo_utilities.arrays import RegisteredView, average_frames, with_registration
    from mbo_utilities.gui.run_gui import _squeeze_for_viewer
    from mbo_utilities.lazy_array import base_array, registered_view

    arr, path = registered
    view = with_registration(arr, [path])
    assert isinstance(view, RegisteredView)
    assert view.shape == arr.shape and view.dtype == np.float32 and view.fs == arr.fs
    expected = view.registration[(0, 0)][[40]].cpu().numpy()[0]
    assert np.array_equal(view[40, 0, 0], expected)
    assert view[40:43, 0, 0, 2:10, 4:9].shape == (3, 8, 5)
    assert view[40:42].shape == (2, 2, 1, 32, 48) and view[40].shape == (2, 1, 32, 48)
    assert view[[1, 5, 9], 1].shape == (3, 1, 32, 48) and view[5, 1, 0, 3, 4].shape == ()
    shown = _squeeze_for_viewer(average_frames(view, 3))
    assert base_array(shown) is arr and registered_view(shown) is view
    assert registered_view(_squeeze_for_viewer(arr)) is None and arr.registration is None
    assert with_registration(view, []) is arr and with_registration(view, [path]).source is arr


def test_the_views_motion_correction_is_the_files_shifts(registered):
    from mbo_utilities.arrays import with_registration

    arr, path = registered
    motion = with_registration(arr, [path]).motion_correction
    assert (motion.source, motion.unit, list(motion.traces), motion.planes) == ("masknmf", "px", ["Y", "X"], {})
    t, shift = motion.traces["X"]
    assert len(t) == N_FRAMES and t[1] == pytest.approx(1 / arr.fs)
    assert abs(np.corrcoef(shift, SHIFTS_X)[0, 1]) > 0.95


def test_imread_reads_through_the_files_and_round_trips_them(moving_mesc, registered):
    from mbo_utilities import imread
    from mbo_utilities.arrays import FrameAveragedView, RegisteredView

    arr, path = registered
    view = imread(moving_mesc, unit=0, registration=True)
    assert isinstance(view, RegisteredView)
    assert view.reader_kwargs == {"unit": UNIT, "registration": [str(path)]}
    assert view.metadata["processing_history"][-1] == {"step": "registration", "files": [str(path)], "reference_channel": [0]}
    again = imread(moving_mesc, **view.reader_kwargs, frame_average=3)
    assert isinstance(again, FrameAveragedView) and isinstance(again.source, RegisteredView)
    assert again.shape[0] == N_FRAMES // 3 and again.reader_kwargs == {**view.reader_kwargs, "frame_average": 3}
    assert np.allclose(again[10, 0, 0], view[30:33, 0, 0].mean(axis=0), atol=1e-3)


def test_imread_refuses_a_recording_with_no_registration_file(two_planes):
    from mbo_utilities import imread

    with pytest.raises(FileNotFoundError, match="no registration file"):
        imread(two_planes, registration=True)


def test_each_plane_has_its_file_and_one_without_reads_as_recorded(two_planes):
    from mbo_utilities import imread
    from mbo_utilities.masknmf import register_plane, registration_files, registration_path

    arr = imread(two_planes)
    assert arr.shape == (N_FRAMES, 1, 2, 32, 48)
    first = register_plane(arr, registration_path(two_planes, plane=1), plane=1, device="cpu")
    assert registration_files(arr) == [first]
    view = imread(two_planes, registration=True)
    # the one registered plane is named, so its shifts are not drawn over the other
    assert view.motion_correction.planes == {"Y zplane01": 0, "X zplane01": 0}
    assert np.array_equal(view[7, 0, 1], np.asarray(arr[7, 0, 1], np.float32))
    assert not np.array_equal(view[7, 0, 0], np.asarray(arr[7, 0, 0], np.float32))
    second = register_plane(arr, registration_path(two_planes, plane=2), plane=2, device="cpu")
    motion = imread(two_planes, registration=[first, second]).motion_correction
    assert motion.planes == {"Y zplane01": 0, "X zplane01": 0, "Y zplane02": 1, "X zplane02": 1}


def test_a_written_file_holds_the_registered_frames(registered, tmp_path):
    from mbo_utilities import imread, imwrite
    from mbo_utilities.arrays import with_registration

    arr, path = registered
    view = with_registration(arr, [path])
    imwrite(view, tmp_path / "out", ext=".zarr", num_timepoints=20, overwrite=True)
    back = imread(next((tmp_path / "out").rglob("*.zarr")))
    assert np.allclose(np.asarray(back[5, 1, 0], np.float32), view[5, 1, 0], atol=0.5)
    assert back.metadata["registration"] == [path.name] and "registration" not in arr.metadata


def test_the_task_registers_every_plane_it_is_given(two_planes):
    from mbo_utilities import imread
    from mbo_utilities.gui.tasks import task_register
    from mbo_utilities.masknmf import registration_files, registration_path

    outputs = {str(plane): str(registration_path(two_planes, plane=plane)) for plane in (1, 2)}
    task_register(
        {"input_path": str(two_planes), "outputs": outputs, "channel": 1, "max_shifts": [15, 15], "device": "cpu"},
        logging.getLogger("test"),
    )
    assert [str(file) for file in registration_files(imread(two_planes))] == list(outputs.values())


def test_the_host_reads_registered_under_frame_averaging_and_back(registered, viewer):
    from mbo_utilities.arrays import FrameAveragedView
    from mbo_utilities.lazy_array import base_array, registered_view

    arr, path = registered
    iw, gui = viewer
    shown = base_array(iw.data[0])
    assert not gui.registered
    iw.indices = [40, 0]
    gui.registered = True
    view = registered_view(iw.data[0])
    assert gui.registered and view.registration_files == {0: path} and base_array(iw.data[0]) is shown
    assert list(iw.indices) == [40, 0]
    assert np.array_equal(np.asarray(iw.data[0][40, 0]), view[40, 0, 0])
    assert np.array_equal(np.asarray(iw.data[0][40, 1]), view[40, 1, 0])
    gui.frame_average = 3
    assert gui.registered and gui.shape[0] == N_FRAMES // 3
    assert np.allclose(np.asarray(iw.data[0][10, 0]), view[30:33, 0, 0].mean(axis=0), atol=1.0)
    gui.registered = False
    assert not gui.registered and isinstance(iw.data[0]._wrapped._arr, FrameAveragedView) and gui.frame_average == 3
    gui.frame_average = 1
    assert np.array_equal(np.asarray(iw.data[0][40, 0]), np.asarray(arr[40, 0, 0]))


def test_a_recording_with_files_comes_on_screen_registered_until_unticked(registered, viewer):
    from mbo_utilities.gui._dialogs import _reset_per_data_state

    iw, gui = viewer
    assert gui._registration_pending and gui._registered_wanted
    gui.registered = gui._registered_wanted
    assert gui.registered and not gui._registration_pending
    gui.registered = False
    _reset_per_data_state(gui)
    assert gui._registration_pending and not gui._registered_wanted


def test_a_file_the_recording_refuses_leaves_what_is_on_screen(registered, viewer, two_planes, monkeypatch):
    from mbo_utilities import imread
    from mbo_utilities.gui.widgets import preview_data
    from mbo_utilities.masknmf import register_plane, registration_path

    arr, _ = registered
    iw, gui = viewer
    other = register_plane(imread(two_planes), registration_path(two_planes, plane=2), plane=2, device="cpu")
    monkeypatch.setattr(preview_data, "registration_files", Files([other]))
    gui.linescan_traces = rows = Rows()
    with pytest.raises(ValueError, match="plane 2"):
        gui.registered = True
    assert not gui.registered and gui.linescan_traces is rows and not rows.closed
    assert np.array_equal(np.asarray(iw.data[0][40, 0]), np.asarray(arr[40, 0, 0]))
    gui.linescan_traces = None


def test_the_roi_tools_motion_panel_and_traces_follow_the_registration(registered, viewer):
    from mbo_utilities.gui.manual_roi import attach_roi_widget

    arr, _ = registered
    iw, gui = viewer
    attach_roi_widget(gui)
    assert gui.manual_roi.motion.motion is None
    gui.registered = True
    widget = gui.manual_roi
    assert widget.motion.motion.source == "masknmf"
    moved = np.asarray(widget.movie()[:, 14:18, 22:26], np.float32).mean(axis=(1, 2))
    recorded = np.asarray(arr[:, 0, 0, 14:18, 22:26], np.float32).mean(axis=(1, 2))
    assert moved.std() < 0.5 * recorded.std()


def test_the_mesc_tab_lists_the_file_and_reads_the_unit_through_the_host(registered, viewer):
    from mbo_utilities.gui.widgets.mesc_units import MescTabWidget, unit_row

    arr, _ = registered
    iw, gui = viewer
    tab = MescTabWidget(gui)
    tab._poll()
    assert tab._registered == {UNIT} and tab._progress == {}
    tab._show_registered(True)
    assert gui.registered and tab._note is None
    tab._show_registered(False)
    assert not gui.registered
    assert unit_row(arr.units[0], registered=True)[0][7] == "yes"


def test_the_window_registers_the_recording_on_screen_and_then_shows_it(registered, viewer, monkeypatch):
    from mbo_utilities.gui.widgets.mesc_units import MescTabWidget
    from mbo_utilities.gui.widgets.pipelines import get_available_pipelines
    from mbo_utilities.gui.widgets.pipelines.registration import RegistrationPipelineWidget, open_registration

    arr, path = registered
    iw, gui = viewer
    assert RegistrationPipelineWidget.applies_to(iw.data[0])
    assert not RegistrationPipelineWidget.applies_to(np.zeros((4, 4)))
    monkeypatch.setattr("mbo_utilities.gui.widgets.process_manager.get_process_manager", running_manager)
    SPAWNED.clear()
    assert not gui._registration_open
    widget = open_registration(gui)
    assert gui._registration_open and widget.reference_frames == 2
    assert RegistrationPipelineWidget not in get_available_pipelines()
    widget.start(widget._recorded())
    args = SPAWNED[0]["args"]
    assert SPAWNED[0]["task_type"] == "register" and args["input_path"] == str(arr.source_path)
    assert args["reader_kwargs"] == {"unit": UNIT} and args["outputs"] == {"1": str(path)}
    assert (args["channel"], args["reference_frames"], args["device"]) == (1, 2, "auto")
    assert widget.running(arr)
    tab = MescTabWidget(gui)
    tab._poll()
    assert tab._progress == {UNIT: 0.4}
    monkeypatch.setattr("mbo_utilities.gui.widgets.process_manager.get_process_manager", finished_manager)
    widget.poll()
    assert gui.registered and not widget.running(arr)


def test_file_registration_is_offered_for_a_recording_that_can_be_registered(viewer):
    from mbo_utilities.gui.widgets.pipelines.registration import can_register

    _, gui = viewer
    assert can_register(gui)
    assert not can_register(SimpleNamespace(image_widget=None))
    assert not can_register(SimpleNamespace(image_widget=SimpleNamespace(data=[np.zeros((4, 1, 1, 8, 8))])))


def test_a_quick_trace_says_how_it_was_read(registered, viewer):
    from mbo_utilities.gui.manual_roi import attach_roi_widget

    iw, gui = viewer
    widget = attach_roi_widget(gui)
    widget.add_roi([(20.0, 12.0), (28.0, 12.0), (28.0, 20.0), (20.0, 20.0)])
    widget.quick_trace(0)
    pump(widget)
    (recorded,) = widget.traces.for_roi(widget.store.rois[0].uid)
    assert "registered" not in recorded.extra and widget._binning_tag(recorded.key) == ""
    gui.registered = True
    widget = gui.manual_roi
    assert widget._binning_tag(recorded.key) == " as recorded"
    widget.quick_trace(0)
    pump(widget)
    (again,) = widget.traces.for_roi(widget.store.rois[0].uid)
    assert again.extra["registered"] is True and widget._binning_tag(again.key) == ""
    assert again.F.std() < 0.5 * recorded.F.std()


def test_a_trace_on_a_plane_without_a_file_is_not_stamped(two_planes):
    pytest.importorskip("fastplotlib.widgets.nd_widget")
    from mbo_utilities import imread
    from mbo_utilities.gui.manual_roi import attach_roi_widget
    from mbo_utilities.gui.run_gui import _create_image_widget
    from mbo_utilities.gui.widgets.preview_data import PreviewDataWidget
    from mbo_utilities.masknmf import register_plane, registration_path

    arr = imread(two_planes)
    register_plane(arr, registration_path(two_planes, plane=1), plane=1, device="cpu")
    iw = _create_image_widget(arr, widget="preview", figure_kwargs_override={"size": (640, 480)})
    gui = next(w for w in iw.figure.imgui_windows.values() if isinstance(w, PreviewDataWidget))
    gui.registered = True
    widget = attach_roi_widget(gui)
    widget.add_roi([(20.0, 12.0), (28.0, 12.0), (28.0, 20.0), (20.0, 20.0)])
    for z in (0, 1):
        widget.trace_rois([0], z=z)
        pump(widget)
    rows = {row.z: row for row in widget.traces.for_roi(widget.store.rois[0].uid)}
    assert rows[0].extra == {"registered": True} and rows[1].extra == {}
    assert widget._binning_tag(rows[0].key) == widget._binning_tag(rows[1].key) == ""
    assert np.allclose(rows[1].F, np.asarray(arr[:, 0, 1], np.float32)[:, widget.store.mask(0)].mean(axis=1), atol=1e-2)
    iw.close()


def test_signal_quality_stats_of_a_registered_read_stay_out_of_the_recordings_store(registered, tmp_path):
    from mbo_utilities import imread, imwrite
    from mbo_utilities.arrays import average_frames, with_registration
    from mbo_utilities.gui._stats import _base_array
    from mbo_utilities.gui.run_gui import _squeeze_for_viewer

    arr, path = registered
    imwrite(arr, tmp_path / "out", ext=".zarr")
    store = imread(next((tmp_path / "out").rglob("*.zarr")))
    assert store._summary_stats_store_path() is not None
    view = with_registration(store, [path])
    assert _base_array(_squeeze_for_viewer(view)) is view and _base_array(_squeeze_for_viewer(average_frames(view, 3))) is view
    assert not view.save_summary_stats({"stats": []}) and view.load_summary_stats() is None


def test_a_killed_registration_frees_the_run_button(registered, viewer, monkeypatch):
    from mbo_utilities.gui.widgets.pipelines.registration import open_registration

    arr, _ = registered
    _, gui = viewer
    monkeypatch.setattr("mbo_utilities.gui.widgets.process_manager.get_process_manager", running_manager)
    SPAWNED.clear()
    widget = open_registration(gui)
    widget.start(widget._recorded())
    assert widget.running(arr)
    # the Process Console forgets a killed worker at once
    SPAWNED.clear()
    widget.poll()
    assert not widget.running(arr) and widget.note == "Registration stopped."


@pytest.mark.slow
def test_a_results_file_whose_registration_file_is_gone_shows_the_recording_as_recorded(own_mesc):
    pytest.importorskip("vnoiser")
    from mbo_utilities import imread
    from mbo_utilities.results import newest_results
    from mbo_utilities.vnoiser.params import VnoiserSettings
    from mbo_utilities.vnoiser.pipeline import run_vnoiser_pipeline

    path, arr, file = own_mesc
    settings = VnoiserSettings()
    settings.runtime.denoise = False
    run_vnoiser_pipeline(path, domains={"frame": [0]}, settings=settings, registered=True)
    file.rename(file.with_name("gone.hdf5"))
    shown = imread(newest_results(roi_folder(path) / "vnoiser", "vnoiser", source=path))
    assert shown.shape == arr.shape
    assert np.array_equal(np.asarray(shown[7, 0, 0]), np.asarray(arr[7, 0, 0]))


@pytest.mark.slow
def test_a_registered_vnoiser_run_names_its_files_and_its_means_fit_only_that_read(own_mesc):
    pytest.importorskip("vnoiser")
    from mbo_utilities import imread
    from mbo_utilities.arrays import with_registration
    from mbo_utilities.gui.linescan_viewer import saved_roi_traces
    from mbo_utilities.results import Results, newest_results
    from mbo_utilities.vnoiser.params import VnoiserSettings
    from mbo_utilities.vnoiser.pipeline import run_vnoiser_pipeline

    path, arr, file = own_mesc
    view = with_registration(arr, [file])
    settings = VnoiserSettings()
    settings.runtime.denoise = False
    run_vnoiser_pipeline(path, domains={"frame": [0]}, settings=settings, registered=True)
    run_path = newest_results(roi_folder(path) / "vnoiser", "vnoiser", source=path)
    assert Results.open(run_path).source["registration"] == {"0": [str(file)]}
    assert np.array_equal(np.asarray(imread(run_path)[7, 0, 0]), view[7, 0, 0])
    assert saved_roi_traces(arr, channel=0) is None
    means, _ = saved_roi_traces(view, channel=0)
    assert np.allclose(means[0], view[:, 0, 0].mean(axis=(1, 2)), rtol=1e-4)
    time.sleep(1.1)  # a run is named to the second
    run_vnoiser_pipeline(path, domains={"frame": [0]}, settings=settings)
    assert "registration" not in Results.open(newest_results(roi_folder(path) / "vnoiser", "vnoiser", source=path)).source
    assert saved_roi_traces(view, channel=0) is None and saved_roi_traces(arr, channel=0) is not None


def test_the_dashboard_reads_a_unit_through_its_files_and_caches_each_read(own_mesc, tmp_path, monkeypatch):
    from mbo_utilities.arrays import with_registration
    from mbo_utilities.dashboard import load_rows

    monkeypatch.setenv("MBO_DIR", str(tmp_path / "mbo"))
    path, arr, file = own_mesc
    view = with_registration(arr, [file])
    recorded = load_rows(path, UNIT)[0]
    moved = load_rows(path, UNIT, registered=True)[0]
    assert np.allclose(recorded.F, np.asarray(arr[:, 0, 0], np.float32).mean(axis=(1, 2)), rtol=1e-4)
    assert np.allclose(moved.F, view[:, 0, 0].mean(axis=(1, 2)), rtol=1e-4)
    assert len(list((tmp_path / "mbo" / "cache" / "dashboard").glob("own_*.npz"))) == 2


def test_a_vnoiser_run_reads_registered_whatever_scan_is_on_screen(own_mesc, monkeypatch):
    pytest.importorskip("imgui_bundle")
    from mbo_utilities.gui.widgets import process_manager
    from mbo_utilities.gui.widgets.pipelines.vnoiser import VnoiserPipelineWidget

    path, _, _ = own_mesc
    # a scan with no registration file on screen
    shown = SimpleNamespace(unit_key="MSession_0/MUnit_9", filenames=[path], metadata={})
    iw = SimpleNamespace(data=[shown], dim_names=("Timepoint",), indices={"Timepoint": 0})
    host = SimpleNamespace(
        fpath=path, image_widget=iw, invert_deflection=False, manual_roi=None, _custom_metadata={}
    )
    widget = VnoiserPipelineWidget(host)
    assert widget._registered() is False
    host._registered_wanted = True
    assert widget._registered() is True
    SPAWNED.clear()
    monkeypatch.setattr(process_manager, "get_process_manager", running_manager)
    widget._submit(path, [UNIT], {"frame": [0]}, None)
    assert SPAWNED[-1]["args"]["registered"] is True and "registration" not in SPAWNED[-1]["args"]["reader_kwargs"]
