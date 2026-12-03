"""The Registration window.

Run spawns the "register" worker task, which estimates the rigid shifts of
each picked z-plane on one channel with masknmf and writes one shifts file per
plane to the recording's ROI folder (``mbo_utilities.masknmf.registration``).
When the worker finishes, the host shows the recording through the files
(``PreviewDataWidget.registered``), so the traces, the pipelines and Save As
read the registered frames.

The widget is a ``PipelineWidget`` the host polls like any other, drawn in a
window of the host's (``draw_registration_popup``) and left out of the Process
tab's list; ``open_registration`` opens it, from File > Registration and the
MESc tab.
"""

import time
from typing import Any

from imgui_bundle import imgui

from mbo_utilities.gui._availability import HAS_MASKNMF
from mbo_utilities.gui._imgui_helpers import set_tooltip
from mbo_utilities.arrays._registered_view import recording_planes
from mbo_utilities.gui._selection_ui import (
    draw_selection_table,
    resolve_dim_labels,
    set_selection,
)
from mbo_utilities.gui.widgets.pipelines import pipeline_instance, shown_name
from mbo_utilities.gui.widgets.pipelines._base import PipelineWidget
from mbo_utilities.install import MASKNMF_HINT
from mbo_utilities.lazy_array import base_array, registered_view
from mbo_utilities.masknmf.registration import (
    MAX_SHIFTS,
    reference_frames_at,
    registration_files,
    registration_path,
    unit_tag,
)
from mbo_utilities.preferences import get_roi_folder
from mbo_utilities.reader import source_reader_kwargs

DEVICES = ("auto", "cuda", "cpu")
INPUT_WIDTH_EM = 9.0
WINDOW_WIDTH_EM = 34.0
_DIM_COLOR = imgui.ImVec4(0.6, 0.6, 0.6, 1.0)
_ERROR_COLOR = imgui.ImVec4(1.0, 0.4, 0.4, 1.0)


def recording_id(arr) -> tuple[str, str]:
    """A recording as a worker names it: its path and its key in a file holding several."""
    arr = base_array(arr)
    return str(getattr(arr, "source_path", None) or ""), str(getattr(arr, "unit_key", None) or "")


class RegistrationPipelineWidget(PipelineWidget):
    """Rigid registration of the recording on screen: the reference channel, the z-planes and masknmf's settings."""

    name = "Registration"
    is_available = HAS_MASKNMF
    install_command = MASKNMF_HINT
    axes_consumed = {"T": "all", "Z": "range", "C": "select-one"}

    @classmethod
    def applies_to(cls, arr: Any) -> bool:
        """True for a 5D recording with a path, more than one timepoint and frames of more than one row."""
        arr = base_array(arr)
        shape = tuple(getattr(arr, "shape", ()))
        if len(shape) != 5 or getattr(arr, "source_path", None) is None:
            return False
        return shape[0] > 1 and min(shape[3:]) > 1

    def __init__(self, parent: Any):
        super().__init__(parent)
        self.reference_frames = 1
        self.max_shifts = list(MAX_SHIFTS)
        self.device = 0
        self.note = ""
        self._recording: tuple[str, str] | None = None
        self._jobs: dict[int, tuple[str, str]] = {}
        # the workers this widget started, pid to the recording each registers
        self._polled = 0.0
        self._files: tuple[float, list] = (0.0, [])
        # the registration files of the recording on screen, re-read once a second

    def _recorded(self):
        """The 5D array on screen as recorded: under frame averaging and registration."""
        from mbo_utilities.gui.widgets.preview_data import _base_5d

        iw = self.parent.image_widget
        if iw is None or not iw.data:
            return None
        shown = _base_5d(iw.data[0])
        view = registered_view(shown)
        return shown if view is None else view.source

    def _ensure_state(self, arr) -> None:
        """Seed the selection and the reference window when another recording comes on screen."""
        recording = recording_id(arr)
        if recording == self._recording:
            return
        self._recording = recording
        nt, nc, nz = (int(n) for n in arr.shape[:3])
        set_selection(self, "_reg_tp", nt)
        set_selection(self, "_reg_z", nz)
        set_selection(self, "_reg_c", nc, "1")
        self.reference_frames = reference_frames_at(getattr(arr, "fs", None))
        self.note = ""
        self._files = (0.0, [])

    def seed_from_view(self) -> None:
        arr = self._recorded()
        if arr is None:
            return
        self._ensure_state(arr)
        view = getattr(self.parent, "slice", None)
        channel = int(getattr(view, "c", None) or 0)
        set_selection(self, "_reg_c", int(arr.shape[1]), str(channel + 1))

    def running(self, arr) -> bool:
        """True while a worker this widget started is registering ``arr``'s recording."""
        return recording_id(arr) in self._jobs.values()

    def start(self, arr) -> None:
        """Start the worker that registers the picked z-planes of ``arr`` on the picked channel."""
        from mbo_utilities.gui.widgets.process_manager import get_process_manager

        self._ensure_state(arr)
        source, key = recording_id(arr)
        root = get_roi_folder() or None
        # the worker opens the recording without the ROI picked here, so its planes are the recording's
        on_axis = recording_planes(arr)
        planes = [on_axis[z] + 1 for z in self._reg_z_parsed.final_indices]
        outputs = {
            str(plane): str(registration_path(source, unit_tag(key), plane, root))
            for plane in planes
        }
        name = key.rsplit("/", 1)[-1] or source.rsplit("/", 1)[-1]
        pid = get_process_manager().spawn(
            task_type="register",
            args={
                "input_path": source,
                "reader_kwargs": source_reader_kwargs(arr),
                "outputs": outputs,
                "channel": self._reg_c_parsed.final_indices[0] + 1,
                "reference_frames": int(self.reference_frames),
                "max_shifts": [int(shift) for shift in self.max_shifts],
                "device": DEVICES[self.device],
            },
            description=f"Register {name}: {len(planes)} plane(s)",
            output_path=str(registration_path(source, unit_tag(key), 1, root).parent),
        )
        if pid:
            self._jobs[pid] = (source, key)
            self.note = ""
        else:
            self.note = "The registration worker did not start."

    def poll(self) -> None:
        """Once a second, whatever tab is showing: a finished worker's recording is shown registered when it is the one on screen, a failed or killed one is named in the status row."""
        if not self._jobs or time.monotonic() - self._polled < 1.0:
            return
        self._polled = time.monotonic()
        from mbo_utilities.gui.widgets.process_manager import get_process_manager

        listed = {info.pid: info for info in get_process_manager().get_running()}
        for pid, recording in list(self._jobs.items()):
            info = listed.get(pid)
            if info is not None and info.status == "running":
                continue
            del self._jobs[pid]
            if info is None:
                # killed in the Process Console, which forgets the worker at once
                self.note = "Registration stopped."
            elif info.status != "completed":
                self.note = f"Registration failed: {info.status_message or info.status}"
            elif recording == recording_id(self._recorded()):
                self._show(True)

    def _show(self, on: bool) -> None:
        """Read the recording on screen through its registration files, or as recorded; a file it refuses is named in the status row."""
        try:
            self.parent.registered = on
        except (ImportError, OSError, KeyError, ValueError) as e:
            self.note = f"Registration files not applied: {e}"

    def draw_config(self) -> None:
        arr = self._recorded()
        if arr is None:
            imgui.text_colored(_DIM_COLOR, "No recording loaded.")
            return
        self._ensure_state(arr)
        nt, nc, nz = (int(n) for n in arr.shape[:3])
        tp_label, z_label, c_label = resolve_dim_labels(self.parent)
        draw_selection_table(
            self,
            nt,
            nz,
            tp_attr="_reg_tp",
            z_attr="_reg_z",
            id_suffix="_registration",
            num_channels=nc,
            c_attr="_reg_c",
            tp_label=tp_label,
            z_label=z_label,
            c_label=c_label,
            axes=self.axes_consumed,
        )
        width = imgui.get_font_size() * INPUT_WIDTH_EM
        imgui.set_next_item_width(width)
        _, frames = imgui.input_int("reference frames", self.reference_frames)
        self.reference_frames = max(frames, 1)
        set_tooltip(
            "Frames averaged before a shift is estimated; raise it for a dim movie.",
            show_mark=False,
        )
        imgui.set_next_item_width(width)
        _, shifts = imgui.input_int2("max shift (px)", self.max_shifts)
        self.max_shifts = [max(int(shift), 1) for shift in shifts]
        set_tooltip("Largest shift searched on each axis.", show_mark=False)
        imgui.set_next_item_width(width)
        _, self.device = imgui.combo("device", self.device, list(DEVICES))

        running = self.running(arr)
        imgui.begin_disabled(
            running or self._reg_z_parsed is None or self._reg_c_parsed is None
        )
        if imgui.button("Run##register_run"):
            self.start(arr)
        imgui.end_disabled()
        set_tooltip("Estimate and save the shifts. Progress is in the Process Console.", show_mark=False)
        if running:
            imgui.same_line()
            imgui.text_colored(_DIM_COLOR, "registering ...")

        if time.monotonic() - self._files[0] >= 1.0:
            self._files = (time.monotonic(), registration_files(arr, get_roi_folder() or None))
        files = self._files[1]
        imgui.begin_disabled(not files)
        changed, on = imgui.checkbox("Registered##registration_shown", self.parent.registered)
        imgui.end_disabled()
        set_tooltip("Viewer, traces, pipelines and Save As read the registered frames.", show_mark=False)
        if changed:
            self._show(on)
        imgui.same_line()
        imgui.text_colored(_DIM_COLOR, f"{len(files)} of {nz} plane(s) registered")
        if self.note:
            imgui.text_colored(_ERROR_COLOR, self.note)


def can_register(parent: Any) -> bool:
    """True when masknmf is installed and the recording on screen can be registered."""
    iw = parent.image_widget
    return HAS_MASKNMF and bool(iw is not None and iw.data) and RegistrationPipelineWidget.applies_to(iw.data[0])


def open_registration(parent: Any) -> RegistrationPipelineWidget:
    """Open the Registration window set to the recording, ROI and channel on screen."""
    widget = pipeline_instance(parent, RegistrationPipelineWidget)
    widget.seed_from_view()
    parent._registration_open = True
    return widget


def draw_registration_popup(parent: Any) -> None:
    """The Registration window, until its title bar closes it."""
    if not parent._registration_open:
        return
    imgui.set_next_window_pos(
        imgui.get_main_viewport().get_center(), imgui.Cond_.appearing, imgui.ImVec2(0.5, 0.5)
    )
    imgui.set_next_window_size(
        imgui.ImVec2(imgui.get_font_size() * WINDOW_WIDTH_EM, 0), imgui.Cond_.appearing
    )
    visible, parent._registration_open = imgui.begin(
        f"Registration: {shown_name(parent)}###registration", True
    )
    if visible:
        pipeline_instance(parent, RegistrationPipelineWidget).draw()
    imgui.end()
