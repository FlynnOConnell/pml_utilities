"""The MESc tab: a table of every measurement unit in the open file."""

from __future__ import annotations

import json
import time

import h5py
import numpy as np
import pytest
from mbo_utilities import preferences
from imgui_bundle import imgui

ROWS = []
TEXTS = []
DISABLED = []
REAL_SELECTABLE = imgui.selectable
REAL_TEXT = imgui.text
REAL_TEXT_DISABLED = imgui.text_disabled


def spy_selectable(label, selected, *a, **k):
    ROWS.append((label.split("##")[0], selected))
    return REAL_SELECTABLE(label, selected, *a, **k)


def spy_text(text):
    TEXTS.append(text)
    return REAL_TEXT(text)


def spy_text_disabled(text):
    DISABLED.append(text)
    return REAL_TEXT_DISABLED(text)


@pytest.fixture(scope="module")
def mesc_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("mesc_tab") / "two_units.mesc"
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        s = f.create_group("MSession_0")
        for i, (step, comment) in enumerate(
            ((50.0, "baseline\nsecond line"), (25.0, "drug on"))
        ):
            u = s.create_group(f"MUnit_{i}")
            u.attrs.update(
                {
                    "MethodType": 1,
                    "VecChannelsSize": 1,
                    "TStepInMs": step,
                    "MeasurementDatePosix": 1_700_000_000 + 100 * i,
                    "Comment": comment,
                }
            )
            u.create_dataset(
                "Channel_0",
                data=rng.integers(0, 4000, (8 * (i + 1), 16, 24)).astype(np.uint16),
            )
    return path


class FakeImageWidget:
    def __init__(self, data, dim_names=(), z=0):
        self.data = data
        self.dim_names = tuple(dim_names)
        self.indices = dict.fromkeys(self.dim_names, z)


class FakeParent:
    def __init__(self, data, dim_names=(), z=0):
        self.image_widget = FakeImageWidget(data, dim_names, z)
        self._pipeline_applies_cache = None


def draw_frames(widget, n=2):
    """Draw ``widget`` for ``n`` frames on a bare imgui context."""
    ctx = imgui.create_context()
    io = imgui.get_io()
    # wide enough for every column: a clipped column draws nothing
    io.display_size = imgui.ImVec2(2400, 700)
    # imgui 1.92 builds fonts lazily once a renderer claims texture support
    io.backend_flags |= imgui.BackendFlags_.renderer_has_textures
    try:
        for _ in range(n):
            imgui.new_frame()
            imgui.set_next_window_size(imgui.ImVec2(2300, 600))
            imgui.begin("host")
            widget.draw()
            imgui.end()
            imgui.end_frame()
    finally:
        imgui.destroy_context(ctx)


def test_unit_row_reports_shape_rate_and_comment(mesc_path):
    from mbo_utilities.arrays.mesc import list_mesc_units
    from mbo_utilities.gui.widgets.mesc_units import UNIT_COLUMNS, unit_row

    first, second = list_mesc_units(mesc_path)
    cells, keys = unit_row(first)
    assert len(cells) == len(keys) == len(UNIT_COLUMNS)
    assert cells[:2] == ("MSession_0", "MUnit_0")
    assert cells[2] == "timeseries"
    # no outlines and no picture: those columns stay empty; RTMC is off
    assert cells[4:7] == ("-", "-", "no")
    assert cells[7] == "-" and unit_row(first, registered=True)[0][7] == "yes"
    assert cells[8:13] == ("8", "1", "1", "16", "24")
    assert cells[13] == "20.0 Hz"
    assert cells[14] == "0 s"
    assert cells[15] == "0" and unit_row(first, 1.5)[0][15] == "1.5"
    assert cells[16].startswith("2023-11-14 ") and "T" not in cells[16]
    assert cells[17] == "baseline / second line"
    # numeric columns sort as numbers, not strings
    assert keys[4] == 0 and keys[6] == 0
    assert keys[8] == 8 and keys[13] == 20.0
    assert unit_row(second)[1][8] == 16


@pytest.fixture(scope="module")
def linked_mesc_path(tmp_path_factory):
    """A line scan in MSession_0 whose snapshot and RTMC stream sit in MSession_1."""
    path = tmp_path_factory.mktemp("mesc_tab") / "linked.mesc"
    with h5py.File(path, "w") as f:
        scan = f.create_group("MSession_0").create_group("MUnit_0")
        scan.attrs.update(
            {
                "MethodType": 6,
                "VecChannelsSize": 1,
                "TStepInMs": 2.0,
                "MeasurementDatePosix": 1,
                "BackgroundImagePath": "/MSession_1/MUnit_0",
                "MotionCorrectionImagePath": "/MSession_1/MUnit_1",
            }
        )
        boxes = [
            {"lowerLeftFramePix": [2 * i + 1, 1], "upperRightFramePix": [2 * i + 2, 1]}
            for i in range(4)
        ]
        lines = [[[110, 130], [210, 210], [-54, -54]]] * 4
        scan.attrs["CoordinateMapJSON"] = json.dumps(
            {"maps": [{"measurementROIs": boxes, "driftEndPoints": lines}]}
        )
        scan.create_dataset("Channel_0", data=np.zeros((1, 8, 8), np.uint16))
        refs = f.create_group("MSession_1")
        for i, role in enumerate(("background", "motionCorrection")):
            u = refs.create_group(f"MUnit_{i}")
            u.attrs.update(
                {
                    "MethodType": 1,
                    "VecChannelsSize": 1,
                    "TStepInMs": 10.0,
                    "MeasurementDatePosix": 1,
                    "ImageRoleDebugString": role,
                }
            )
            u.create_dataset("Channel_0", data=np.zeros((1, 8, 8), np.uint16))
    return path


def spy_small_button(label):
    BUTTONS.append(label.split("##")[0] + "##" + label.split("##")[1].split("_")[0])
    return False


def spy_begin_popup(str_id, flags=0):
    # pretend every cell popup is open so its options draw in the host window
    return str_id.startswith(("##pic_", "##rtmc_", "##stack_"))


def spy_end_popup():
    return None


BUTTONS = []
REAL_SMALL_BUTTON = imgui.small_button
REAL_BEGIN_POPUP = imgui.begin_popup
REAL_END_POPUP = imgui.end_popup


def test_companions_fold_into_the_scans_row(linked_mesc_path):
    """The scan's picture and RTMC reference unit are cells of its row, not
    rows of their own: the picture cell is a button naming the picture, the
    RTMC cell says no (a reference unit, no curves). With the popups forced
    open their options go through the real ``selectable``; the checkbox
    gives the companions rows again.
    """
    from mbo_utilities.arrays.mesc import MescArray
    from mbo_utilities.gui.widgets.mesc_units import (
        IMAGE_ICON,
        MescTabWidget,
    )
    from mbo_utilities.gui.run_gui import _squeeze_for_viewer

    arr = MescArray(linked_mesc_path, unit=0)
    widget = MescTabWidget(FakeParent([_squeeze_for_viewer(arr)]))
    BUTTONS.clear()
    ROWS.clear()
    imgui.small_button = spy_small_button
    imgui.begin_popup, imgui.end_popup = spy_begin_popup, spy_end_popup
    imgui.selectable = spy_selectable
    try:
        draw_frames(widget)
        folded = [r for r in ROWS]
        widget._show_companions = True
        ROWS.clear()
        draw_frames(widget)
        unfolded = [r for r in ROWS]
    finally:
        imgui.small_button = REAL_SMALL_BUTTON
        imgui.begin_popup, imgui.end_popup = REAL_BEGIN_POPUP, REAL_END_POPUP
        imgui.selectable = REAL_SELECTABLE
        arr.close()
    # the picture cell is one button, which opens the reference image. No
    # popup, and RTMC is plain text, never a button
    assert f"{IMAGE_ICON} MUnit_0##pic" in BUTTONS and "?##mesc" not in BUTTONS
    assert not any(
        b.endswith(("##rtmc", "##picimg", "##stack", "##stackimg")) for b in BUTTONS
    )
    assert folded[-1:] == [("MSession_0", True)]
    assert [r[0] for r in unfolded[-3:]] == ["MSession_0", "MSession_1", "MSession_1"]


def press_rois_button(label):
    return "##rois_" in label


def enter_soma(label, text, *a, **k):
    return True, "soma"


def always_edited():
    return True


def test_the_rois_cell_names_a_scans_lines(linked_mesc_path, monkeypatch):
    """The ROIs count is a button onto one name per line; a name entered there
    lands in the domain file, where lines given one name are one domain.
    """
    from mbo_utilities.annotation.domains import DomainFile, domains_path
    from mbo_utilities.arrays.mesc import MescArray
    from mbo_utilities.gui.widgets import mesc_units
    from mbo_utilities.gui.widgets.mesc_units import MescTabWidget
    from mbo_utilities.gui.run_gui import _squeeze_for_viewer

    monkeypatch.setattr(preferences, "get_roi_folder", lambda: "")
    monkeypatch.setattr(imgui, "small_button", press_rois_button)
    monkeypatch.setattr(imgui, "input_text", enter_soma)
    monkeypatch.setattr(imgui, "is_item_deactivated_after_edit", always_edited)
    arr = MescArray(linked_mesc_path, unit=0)
    widget = MescTabWidget(FakeParent([_squeeze_for_viewer(arr)]))
    scan = next(u for u in arr.units if u.get("n_outlines"))
    path = domains_path(linked_mesc_path)
    try:
        draw_frames(widget)
        (layout,) = DomainFile.read(path).layouts
    finally:
        arr.close()
        path.unlink(missing_ok=True)
    assert layout.domains == {"soma": list(range(scan["n_outlines"]))}
    assert scan["key"].rsplit("_", 1)[-1] in layout.scans


def press_group_button(label, *a, **k):
    return label == "Group##roi_names_group"


def keep_text(label, text, *a, **k):
    return False, text


def test_the_names_popup_groups_consecutive_lines(linked_mesc_path, monkeypatch):
    """Group names the lines d1, d2, ... in groups of the size asked, three by default."""
    from mbo_utilities.annotation.domains import DomainFile, domains_path
    from mbo_utilities.arrays.mesc import MescArray
    from mbo_utilities.gui.widgets.mesc_units import MescTabWidget
    from mbo_utilities.gui.run_gui import _squeeze_for_viewer

    monkeypatch.setattr(preferences, "get_roi_folder", lambda: "")
    monkeypatch.setattr(imgui, "small_button", press_rois_button)
    monkeypatch.setattr(imgui, "button", press_group_button)
    monkeypatch.setattr(imgui, "input_text", keep_text)
    arr = MescArray(linked_mesc_path, unit=0)
    widget = MescTabWidget(FakeParent([_squeeze_for_viewer(arr)]))
    scan = next(u for u in arr.units if u.get("n_outlines"))
    path = domains_path(linked_mesc_path)
    try:
        draw_frames(widget)
        (layout,) = DomainFile.read(path).layouts
    finally:
        arr.close()
        path.unlink(missing_ok=True)
    n = scan["n_outlines"]
    want = {}
    for k in range(n):
        want.setdefault(f"d{k // 3 + 1}", []).append(k)
    assert layout.domains == want


def test_unit_row_names_the_companions(linked_mesc_path):
    from mbo_utilities.arrays.mesc import list_mesc_units
    from mbo_utilities.gui.widgets.mesc_units import (
        COLUMN,
        companions,
        describe_unit,
        rtmc_on,
        unit_row,
    )

    scan, snap, stream = list_mesc_units(linked_mesc_path)
    assert companions([scan, snap, stream]) == {
        snap["key"]: scan["key"],
        stream["key"]: scan["key"],
    }
    # a reference unit alone is not RTMC on; curves are, with or without samples
    assert rtmc_on(scan) is False and rtmc_on(snap) is False
    assert rtmc_on({"rtmc": ["X total", "Z total"], "rtmc_armed": True}) is True
    assert rtmc_on({"rtmc": [], "rtmc_armed": True}) is True
    cells, keys = unit_row(scan)
    assert cells[:2] == ("MSession_0", "MUnit_0")
    assert (
        cells[4] == "4 lines"
        and cells[COLUMN["picture"]] == "MUnit_0"
        and cells[COLUMN["RTMC"]] == "no"
    )
    assert keys[4] == 4 and keys[COLUMN["RTMC"]] == 0
    moved = unit_row({**scan, "rtmc": ["X total"], "rtmc_armed": True})
    assert moved[0][COLUMN["RTMC"]] == "yes" and moved[1][COLUMN["RTMC"]] == 1
    assert unit_row(snap)[0][:2] == ("MSession_1", "MUnit_0")
    assert unit_row(snap)[0][COLUMN["picture"]] == "-"
    by_key = {u["key"]: u for u in (scan, snap, stream)}
    text = describe_unit(scan, by_key)
    assert text.startswith(
        "MSession_0/MUnit_0\nLine scan: 4 lines x 2 samples, 500 Hz"
    )
    assert "Picture: MSession_1/MUnit_0" in text
    assert "RTMC off; reference scan MSession_1/MUnit_1" in text
    assert "RTMC on; reference scan MSession_1/MUnit_1" in describe_unit(
        {**scan, "rtmc": [], "rtmc_armed": True}, by_key
    )
    assert (
        describe_unit(snap, by_key)
        .splitlines()[1]
        .startswith("Picture: 1 raster frame")
    )
    assert "Picture of MSession_0/MUnit_0" in describe_unit(snap, by_key)
    assert "RTMC reference scan of MSession_0/MUnit_0" in describe_unit(
        stream, by_key
    )


def test_tab_appears_first_and_only_for_mesc_data(mesc_path):
    """The MESc tab is a .mesc file's first tab, ahead of Image, and is
    supported only for a viewer showing a MescArray.
    """
    from mbo_utilities.arrays.mesc import MescArray
    from mbo_utilities.gui.widgets import get_tab_widgets
    from mbo_utilities.gui.widgets.mesc_units import MescTabWidget
    from mbo_utilities.gui.run_gui import _squeeze_for_viewer

    arr = MescArray(mesc_path, unit=0)
    try:
        names = [
            type(w).__name__ for w in get_tab_widgets(FakeParent([_squeeze_for_viewer(arr)]))
        ]
        assert "MescTabWidget" in names
        assert names.index("MescTabWidget") < names.index("PreviewTabWidget")
        assert MescTabWidget.is_supported(FakeParent([_squeeze_for_viewer(arr)]))
        assert not MescTabWidget.is_supported(FakeParent([np.zeros((2, 4, 4))]))
        assert not MescTabWidget.is_supported(FakeParent([]))
        assert not MescTabWidget.is_supported(FakeParent(None))
    finally:
        arr.close()


def test_table_draws_every_unit_and_highlights_the_open_one(mesc_path):
    """One frame on a bare imgui context: a row per unit, the open one
    selected, the comment in the last column.
    """
    from mbo_utilities.arrays.mesc import MescArray
    from mbo_utilities.gui.widgets.mesc_units import MescTabWidget
    from mbo_utilities.gui.run_gui import _squeeze_for_viewer

    arr = MescArray(mesc_path, unit=1)
    widget = MescTabWidget(FakeParent([_squeeze_for_viewer(arr)]))
    ROWS.clear()
    TEXTS.clear()
    DISABLED.clear()
    imgui.selectable, imgui.text = spy_selectable, spy_text
    imgui.text_disabled = spy_text_disabled
    try:
        draw_frames(widget)
    finally:
        imgui.selectable, imgui.text = REAL_SELECTABLE, REAL_TEXT
        imgui.text_disabled = REAL_TEXT_DISABLED
        arr.close()
    # the session cell carries the row's selectable; the unit is the next cell
    assert ROWS[-2:] == [("MSession_0", False), ("MSession_0", True)]
    assert "MUnit_0" in TEXTS and "MUnit_1" in TEXTS
    assert "baseline / second line" in TEXTS
    assert "drug on" in TEXTS
    assert "Split ROIs: reopen without --roi to switch units." not in DISABLED


def test_split_roi_views_stand_down(mesc_path):
    """`--roi 0` fans one unit's ROIs across subplots; swapping would strand
    all but one, so the tab says so instead of offering to switch.
    """
    from mbo_utilities.arrays.mesc import MescArray
    from mbo_utilities.gui.widgets.mesc_units import MescTabWidget
    from mbo_utilities.gui.run_gui import _squeeze_for_viewer

    arr = MescArray(mesc_path, unit=0)
    widget = MescTabWidget(FakeParent([_squeeze_for_viewer(arr), _squeeze_for_viewer(arr)]))
    DISABLED.clear()
    imgui.text_disabled = spy_text_disabled
    try:
        draw_frames(widget)
    finally:
        imgui.text_disabled = REAL_TEXT_DISABLED
        arr.close()
    assert "Split ROIs: reopen without --roi to switch units." in DISABLED


@pytest.fixture(scope="module")
def stack_mesc_path(tmp_path_factory):
    """A Z-stack (11 slices, 2 um apart, FOV corner at z = -50 um) and a line
    scan with four lines: two on slice 3, one on slice 7, one below the stack.
    """
    path = tmp_path_factory.mktemp("mesc_tab") / "stack.mesc"
    with h5py.File(path, "w") as f:
        s = f.create_group("MSession_0")
        z = s.create_group("MUnit_0")
        z.attrs.update(
            {
                "MethodType": 2,
                "VecChannelsSize": 1,
                "TStepInMs": 1.0,
                "MeasurementDatePosix": 0,
                "Comment": "zstack",
                "MinZ": -10.0,
                "MaxZ": 10.0,
                "ZDim": 11,
            }
        )
        z.attrs["ReferenceViewportJSON"] = json.dumps(
            {
                "viewports": [
                    {
                        "geomTransTransl": [100.0, 200.0, -50.0],
                        "width": 40.0,
                        "height": 32.0,
                    }
                ]
            }
        )
        z.create_dataset("Channel_0", data=np.zeros((11, 64, 80), np.uint16))
        ls = s.create_group("MUnit_1")
        ls.attrs.update(
            {
                "MethodType": 6,
                "VecChannelsSize": 1,
                "TStepInMs": 2.0,
                "MeasurementDatePosix": 1,
                "Comment": "linescan",
            }
        )
        boxes = [
            {"lowerLeftFramePix": [2 * i + 1, 1], "upperRightFramePix": [2 * i + 2, 1]}
            for i in range(4)
        ]
        lines = [
            [[110, 130], [210, 210], [-54, -54]],
            [[120, 120], [204, 228], [-46, -46]],
            [[105, 135], [220, 230], [-53.9, -53.9]],
            [[112, 118], [212, 212], [-70, -70]],
        ]
        ls.attrs["CoordinateMapJSON"] = json.dumps(
            {"maps": [{"measurementROIs": boxes, "driftEndPoints": lines}]}
        )
        ls.create_dataset("Channel_0", data=np.zeros((1, 8, 8), np.uint16))
    return path


def test_the_table_says_nothing_about_z_stacks(stack_mesc_path):
    """A scan's row names only the picture its lines were drawn on. Where the
    stack around them is, and which slice they sit on, belongs to the
    reference image, next to the lines themselves.
    """
    from mbo_utilities.arrays.mesc import MescArray
    from mbo_utilities.gui.widgets.mesc_units import (
        UNIT_COLUMNS,
        MescTabWidget,
    )
    from mbo_utilities.gui.run_gui import _squeeze_for_viewer

    assert "Z-stack" not in [name for name, _hidden in UNIT_COLUMNS]
    arr = MescArray(stack_mesc_path, unit=1)
    parent = FakeParent([_squeeze_for_viewer(arr)], arr.slider_dim_labels)
    widget = MescTabWidget(parent)
    BUTTONS.clear()
    imgui.small_button = spy_small_button
    try:
        draw_frames(widget)
    finally:
        imgui.small_button = REAL_SMALL_BUTTON
        arr.close()
    # this file's scan has no picture, so it has no button either
    assert not any("##stack" in b or "##pic" in b for b in BUTTONS)



def press_annotate_button(label):
    return label.startswith("Annotate in 3D")


def test_annotate_in_3d_opens_the_stack_with_the_scan_on_screen_drawn_on_it(stack_mesc_path, monkeypatch):
    """The button launches `mbo stack-annotate` in its own process: a Z-stack on screen as it is, a scan on screen as `--scan` on the file's one Z-stack."""
    from mbo_utilities.arrays.mesc import MescArray
    from mbo_utilities.gui.run_gui import _squeeze_for_viewer
    from mbo_utilities.gui.widgets import mesc_units

    launched = []
    monkeypatch.setattr(mesc_units, "HAS_SKAN", True)
    monkeypatch.setattr(mesc_units, "launch_window", lambda module, args, log_name: launched.append((module, args)))
    monkeypatch.setattr(imgui, "button", press_annotate_button)
    stack = ["stack-annotate", str(stack_mesc_path), "--unit", "MSession_0/MUnit_0"]
    scan = ["--scan", "MSession_0/MUnit_1", "--scan-file", str(stack_mesc_path)]
    for unit, args in ((1, stack + scan), (0, stack)):
        arr = MescArray(stack_mesc_path, unit=unit)
        try:
            draw_frames(mesc_units.MescTabWidget(FakeParent([_squeeze_for_viewer(arr)], arr.slider_dim_labels)))
        finally:
            arr.close()
        assert launched[-1] == ("mbo_utilities.cli", args)

def pump(widget, seconds: float = 60.0):
    """Poll the ROI widget's background work until it finishes."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        widget._poll_jobs()
        if not widget.busy:
            widget._poll_jobs()
            return
        time.sleep(0.02)
    raise TimeoutError("background work did not finish")


def test_sidecars_are_named_after_the_unit(tmp_path):
    from mbo_utilities.annotation.paths import labels_path

    mesc = tmp_path / "scan.mesc"
    assert labels_path(mesc).name == "scan.rois.zarr"
    assert (
        labels_path(mesc, "MSession_0_MUnit_3").name
        == "scan_MSession_0_MUnit_3.rois.zarr"
    )
    assert labels_path(mesc, "MSession_0_MUnit_3").parent == tmp_path / "scan_processed" / "MSession_0_MUnit_3"


def test_one_folder_holds_what_a_recording_makes(tmp_path, monkeypatch):
    """A file's outputs go to ``<stem>_processed``, a unit's to its folder inside; a file written beside the data before that is still found."""
    from mbo_utilities.annotation.domains import domains_path
    from mbo_utilities.annotation.paths import labels_path, roi_folder, saved_file
    from mbo_utilities.gui.widgets.pipelines._base import default_output_dir
    from mbo_utilities.lazy_array import LazyArray
    from mbo_utilities.masknmf import registration_path

    monkeypatch.setattr(preferences, "get_roi_folder", lambda: "")
    mesc = tmp_path / "scan.mesc"
    out = tmp_path / "scan_processed"
    tag = "MSession_0_MUnit_3"
    assert roi_folder(mesc) == out and roi_folder(mesc, tag=tag) == out / tag
    assert domains_path(mesc).parent == out
    assert registration_path(mesc, tag).parent == labels_path(mesc, tag).parent == out / tag
    assert roi_folder(tmp_path / "plane0") == tmp_path / "plane0"

    arr = LazyArray.__new__(LazyArray)
    arr.filenames, arr.unit_key = [str(mesc)], "MSession_0/MUnit_3"
    assert arr.output_dir == out / tag
    assert default_output_dir(arr, "masknmf") == str(out / tag / "masknmf")
    assert default_output_dir(None, "masknmf") == ""

    new = registration_path(mesc, tag)
    assert saved_file(new, mesc) is None
    beside = tmp_path / new.name
    beside.touch()
    assert saved_file(new, mesc) == beside
    new.parent.mkdir(parents=True)
    new.touch()
    assert saved_file(new, mesc) == new

    monkeypatch.setattr(preferences, "get_roi_folder", lambda: str(tmp_path / "picked"))
    assert roi_folder(mesc, tag=tag).parent.parent == tmp_path / "picked"
    # work saved beside the data is found until the picked folder has its own
    picked = registration_path(mesc, tag)
    assert picked.is_relative_to(tmp_path / "picked") and saved_file(picked, mesc) == new
    picked.parent.mkdir(parents=True)
    picked.touch()
    assert saved_file(picked, mesc) == picked


def test_switching_units_keeps_rois_and_traces_per_unit(mesc_path, options):
    """Each unit is its own recording: its ROIs and traces leave the screen
    with it and come back when it is shown again, and with autosave on each
    saves under its own name beside the file.
    """
    options["roi_autosave"] = True
    pytest.importorskip("fastplotlib.widgets.nd_widget")
    from mbo_utilities.arrays.mesc import MescArray
    from mbo_utilities.gui.run_gui import _create_image_widget
    from mbo_utilities.gui.widgets.mesc_units import MescTabWidget
    from mbo_utilities.gui.widgets.preview_data import PreviewDataWidget
    from mbo_utilities.gui.widgets.widget_toggles import (
        set_widget_enabled,
        widget_enabled,
    )

    was = widget_enabled("manual_roi")
    set_widget_enabled("manual_roi", True, persist=False)
    arr = MescArray(mesc_path, unit=0)
    iw = _create_image_widget(
        arr, widget="preview", figure_kwargs_override={"size": (640, 480)}
    )
    try:
        gui = next(
            w
            for w in iw.figure.imgui_windows.values()
            if isinstance(w, PreviewDataWidget)
        )
        gui.sync_manual_roi(True)
        first = gui.manual_roi
        assert first is not None and first.unit == "MUnit_0"
        assert first.tag == "MSession_0_MUnit_0"
        assert first._save_target().name == "two_units_MSession_0_MUnit_0.rois.zarr"
        first.auto_trace = False
        first.add_roi([(2.0, 2.0), (9.0, 2.0), (9.0, 9.0), (2.0, 9.0)])
        first.quick_trace(0)
        pump(first)
        assert first.n_rois == 1 and first.has_traces()

        tab = MescTabWidget(gui)
        tab._switch(arr.units[1])
        second = gui.manual_roi
        assert second is not None and second is not first and second.unit == "MUnit_1"
        assert second.n_rois == 0 and not second.has_traces()
        assert second._save_target().name == "two_units_MSession_0_MUnit_1.rois.zarr"
        second.add_roi([(3.0, 3.0), (8.0, 3.0), (8.0, 8.0), (3.0, 8.0)])
        second.add_roi([(12.0, 3.0), (18.0, 3.0), (18.0, 9.0), (12.0, 9.0)])
        assert second.n_rois == 2

        tab._switch(arr.units[0])
        back = gui.manual_roi
        assert back.unit == "MUnit_0" and back.n_rois == 1 and back.has_traces()
        assert back.store is first.store
        tab._switch(arr.units[1])
        assert gui.manual_roi.unit == "MUnit_1" and gui.manual_roi.n_rois == 2
        out = mesc_path.parent / "two_units_processed"
        assert (out / "MSession_0_MUnit_0" / "two_units_MSession_0_MUnit_0.rois.zarr").exists()
        assert (out / "MSession_0_MUnit_1" / "two_units_MSession_0_MUnit_1.rois.zarr").exists()
        assert not (out / "two_units.rois.zarr").exists()
    finally:
        iw.close()
        set_widget_enabled("manual_roi", was, persist=False)


ROW_WIDTHS = []
REAL_TABLE_HEADER = imgui.table_header


def hide_session_header(label):
    # what unticking "session" in the header's right-click menu does
    if label == "session":
        imgui.table_set_column_enabled(0, False)
    return REAL_TABLE_HEADER(label)


def measure_selectable(label, selected, *a, **k):
    out = REAL_SELECTABLE(label, selected, *a, **k)
    ROW_WIDTHS.append(imgui.get_item_rect_size().x)
    return out


def test_a_row_stays_clickable_when_the_session_column_is_hidden(mesc_path):
    """The row's selectable sits in the session column; hiding that column
    must not leave the row without a click target.
    """
    from mbo_utilities.arrays.mesc import MescArray
    from mbo_utilities.gui.widgets.mesc_units import MescTabWidget
    from mbo_utilities.gui.run_gui import _squeeze_for_viewer

    arr = MescArray(mesc_path, unit=0)
    widget = MescTabWidget(FakeParent([_squeeze_for_viewer(arr)]))
    imgui.table_header = hide_session_header
    imgui.selectable = measure_selectable
    try:
        ROW_WIDTHS.clear()
        draw_frames(widget, n=3)
    finally:
        imgui.table_header = REAL_TABLE_HEADER
        imgui.selectable = REAL_SELECTABLE
        arr.close()
    assert ROW_WIDTHS and min(ROW_WIDTHS[-2:]) > 100


def test_no_header_tip_is_a_paragraph():
    from mbo_utilities.gui.widgets.mesc_units import COLUMN_HELP, MODALITY_HELP

    tips = [*COLUMN_HELP.values(), *MODALITY_HELP.values()]
    assert max(len(tip) for tip in tips) <= 160
    assert not any("\n" in tip for tip in tips)
