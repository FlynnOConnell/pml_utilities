"""The Save As dialog on a real viewer, and the worker task its options reach."""

import logging
import os
import stat
import subprocess
import sys
import time

import numpy as np
import pytest

pytest.importorskip("fastplotlib")

from mbo_utilities import imread
from mbo_utilities.gui import _save_as
from mbo_utilities.gui.run_gui import _create_image_widget
from mbo_utilities.gui.tasks import task_save_as
from mbo_utilities.gui.widgets.process_manager import ProcessInfo, ProcessManager
from mbo_utilities.preferences import get_last_dir

SHAPE = (12, 2, 3, 32, 40)


@pytest.fixture
def panel(tmp_path, monkeypatch):
    monkeypatch.setenv("MBO_DIR", str(tmp_path / "mbo"))
    monkeypatch.setattr(ProcessManager, "spawn", record_spawn)
    record_spawn.calls = []
    np.save(tmp_path / "movie.npy", np.random.default_rng(0).integers(0, 900, SHAPE, dtype=np.int16))
    iw = _create_image_widget(
        imread(tmp_path / "movie.npy"), widget=True, figure_kwargs_override={"size": (900, 600)}
    )
    panel = iw.figure.imgui_windows["right"]
    panel._saveas_popup_open = True
    draw(panel)
    draw(panel)
    yield panel
    iw.close()


def record_spawn(self, task_type, args, description, output_path=None):
    record_spawn.calls.append((task_type, args))
    return 1


def press_save(label, *args):
    return label == "Save"


def draw(panel):
    panel.image_widget.figure.canvas.draw()


def save(panel, monkeypatch):
    """One frame of the open dialog with Save pressed."""
    with monkeypatch.context() as m:
        m.setattr(_save_as.imgui, "button", press_save)
        draw(panel)
    draw(panel)


def test_an_untouched_folder_is_the_recordings_output_folder(panel, tmp_path):
    assert panel._saveas_outdir == str(tmp_path / "movie_processed")
    assert not (tmp_path / "movie_processed").exists()


def test_every_option_reaches_the_worker(panel, tmp_path, monkeypatch):
    panel._saveas_outdir = str(tmp_path / "out")
    panel._overwrite = False
    panel._saveas_chunk_mb = 7
    save(panel, monkeypatch)
    ((task_type, args),) = record_spawn.calls
    assert task_type == "save_as"
    assert (args["overwrite"], args["target_chunk_mb"]) == (False, 7)
    assert args["output_path"] == str(tmp_path / "out")
    assert get_last_dir("save_as") == tmp_path / "out"
    assert not panel._saveas_modal_open


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="folder modes do not refuse")
def test_a_refused_folder_is_told_in_the_dialog(panel, tmp_path, monkeypatch):
    refused = tmp_path / "refused"
    refused.mkdir()
    refused.chmod(stat.S_IRUSR | stat.S_IXUSR)
    for folder in (refused, refused / "inside"):
        panel._saveas_outdir = str(folder)
        save(panel, monkeypatch)
        assert panel._saveas_error == f"no permission to write in {folder}"
        assert panel._saveas_modal_open
    assert not record_spawn.calls


def test_a_failed_foreground_save_clears_its_progress(panel, tmp_path, monkeypatch):
    panel._saveas_background = False
    panel._saveas_outdir = str(tmp_path / "out")
    panel.fpath = str(tmp_path / "gone.npy")
    save(panel, monkeypatch)
    deadline = time.time() + 30
    while panel._saveas_running and time.time() < deadline:
        time.sleep(0.02)
    assert not panel._saveas_running
    assert not panel._saveas_done


@pytest.mark.parametrize(("overwrite", "kept"), [(False, True), (True, False)])
def test_the_worker_replaces_files_only_when_asked(tmp_path, overwrite, kept):
    np.save(tmp_path / "movie.npy", np.ones(SHAPE, np.int16))
    args = {
        "input_path": str(tmp_path / "movie.npy"),
        "output_path": str(tmp_path / "out"),
        "ext": ".tiff",
    }
    logger = logging.getLogger("test")
    task_save_as(dict(args), logger)
    (written,) = (tmp_path / "out").glob("*.tif")
    written.write_bytes(b"mine")
    task_save_as({**args, "overwrite": overwrite}, logger)
    assert (written.read_bytes() == b"mine") is kept


@pytest.mark.parametrize(("level", "compressor"), [(0, "none"), (3, "gzip")])
def test_the_zarr_compression_level_reaches_the_file(panel, tmp_path, monkeypatch, level, compressor):
    panel._ext = ".zarr"
    panel._ext_idx = _save_as.MBO_AVAILABLE_FTYPES.index(".zarr")
    panel._zarr_compression_level = level
    panel._saveas_outdir = str(tmp_path / "out")
    save(panel, monkeypatch)
    ((_, args),) = record_spawn.calls
    assert (args["kwargs"]["compressor"], args["kwargs"]["compression_level"]) == (compressor, level)
    task_save_as(args, logging.getLogger("test"))
    (written,) = (tmp_path / "out").glob("*.zarr")
    assert ('"gzip"' in "".join(p.read_text() for p in written.rglob("zarr.json"))) is (level > 0)
    assert np.array_equal(np.asarray(imread(written)[:]), np.load(tmp_path / "movie.npy"))


@pytest.mark.skipif(sys.platform == "win32", reason="windows has no zombies")
def test_a_worker_that_ended_is_not_running():
    worker = subprocess.Popen([sys.executable, "-c", ""])
    os.waitid(os.P_PID, worker.pid, os.WEXITED | os.WNOWAIT)
    info = ProcessInfo(pid=worker.pid, description="", start_time=0.0, task_type="save_as")
    assert not info.is_alive()
    worker.wait()
    assert ProcessInfo(pid=os.getpid(), description="", start_time=0.0, task_type="save_as").is_alive()
