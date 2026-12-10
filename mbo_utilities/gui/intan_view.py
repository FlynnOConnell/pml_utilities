"""The Studio's Intan window: the Intan recording made with the recording on screen, on the Studio's playhead.

:class:`IntanView` finds that recording (``arrays.intan.find_intan``) and draws
an :class:`~mbo_utilities.gui.intan_panel.IntanPanel` in one window. Once a
digital input holds a frame-clock train as long as the recording on screen
(``analysis.pulses.recording_train``) it shades that stretch, keeps a cursor
on the playhead's time and seeks the playhead when the cursor is dragged.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from imgui_bundle import imgui, imgui_ctx

from mbo_utilities.analysis.pulses import recording_train
from mbo_utilities.arrays.intan import CLOCK_SLACK_S, find_intan, intan_clock, rhd_started
from mbo_utilities.gui.imgui.summary import GpuImage
from mbo_utilities.gui.intan_panel import ERROR, IntanPanel
from mbo_utilities.gui.launch import launch_window
from mbo_utilities.gui.playhead import TimeAxis
from mbo_utilities.gui.widgets.widget_toggles import set_widget_enabled, widget_enabled
from mbo_utilities.lazy_array import base_array
from mbo_utilities.preferences import get_intan_zone

__all__ = ["IntanView", "draw_intan_window", "open_intan_view"]

WINDOW_EM = (90, 36)
LEFT_RATIO = 0.32
RECORDINGS_RATIO = 0.12
CAMERA_RATIO = 0.33
# the share of the recording on screen the traces show on either side of it
MARGIN = 0.1


def wall_start(arr) -> datetime | None:
    """When ``arr`` started (``start_time``), as the Intan computer's clock read it."""
    started = arr.metadata.get("start_time")
    return intan_clock(started, get_intan_zone()) if started else None


class IntanView:
    """One Intan recording beside the recording on screen: the panel, and the clock that ties the two."""

    def __init__(self, parent: Any):
        self.parent = parent
        self.panel = IntanPanel()
        self.panel.texture = self._texture
        self._frame: GpuImage | None = None
        # intan seconds against the playhead's clock, once the frame-clock train is found
        self.axis: TimeAxis | None = None
        self.note = ""
        # the recording on screen and the Intan recording the clock was last looked for between
        self._shown = None
        self._intan = None
        self._linked = False

    def _texture(self, pixels):
        """``pixels`` (Y, X) uint8 as this window's one camera texture, on the Studio's imgui backend."""
        if self._frame is None:
            backend = self.parent.image_widget.figure.imgui_renderer.backend
            self._frame = GpuImage(backend, pixels, "gray", 0.0, 255.0)
        else:
            self._frame.ensure(pixels, "gray", 0.0, 255.0)
        return self._frame.ref

    def close(self) -> None:
        self.panel.close()
        if self._frame is not None:
            self._frame.destroy()
            self._frame = None

    def open(self, path) -> None:
        """Show the Intan recording ``path`` is part of, in place of the one found beside the recording on screen."""
        self._shown = base_array(self.parent.image_widget.data[0])
        self.panel.open(path)

    def _unlink(self) -> None:
        self.axis, self.note, self._linked = None, "", False
        self.panel.cursor = self.panel.span = None

    def update(self) -> None:
        """Once a frame: the Intan recording of the recording on screen, its channels read, the clock found."""
        arr = base_array(self.parent.image_widget.data[0])
        if arr is not self._shown:
            self._shown = arr
            self._unlink()
            started = wall_start(arr)
            if started is not None and arr.source_path is not None:
                found = find_intan(arr.source_path, started)
                held = () if self.panel.arr is None else self.panel.arr.filenames
                if found is not None and found not in held:
                    self.panel.open(found)
        if self.panel.arr is not self._intan:
            self._intan = self.panel.arr
            self._unlink()
        self.panel.poll()
        if self.panel.arr is not None and not self._linked:
            self._link()
        if self.axis is not None:
            self.panel.cursor = self.axis.units(self.parent.playhead.time)

    def _link(self) -> None:
        """Find the frame-clock train of the recording on screen on the Intan recording's digital inputs."""
        arr, intan = self._shown, self.panel.arr
        lines = self.panel.digital_trains()
        if lines is None:
            return
        self._linked = True
        if not arr.fs:
            self.note = "the recording on screen has no frame rate"
            return
        seconds = arr.nt / arr.fs
        started, began = wall_start(arr), rhd_started(intan.filenames[0])
        near = (started - began).total_seconds() if started and began else None
        found = recording_train(lines, intan.fs, seconds, near, CLOCK_SLACK_S)
        if found is None:
            self.note = f"no digital input holds a train of {seconds:.1f} s within {CLOCK_SLACK_S:.0f} s of the recording's start"
            return
        line, start, stop = found
        self.axis = TimeAxis(1.0, -start)
        self.panel.span = (start, stop)
        margin = MARGIN * (stop - start)
        self.panel.show(start - margin, stop + margin)
        self.note = f"frame clock on {line}: {start:.3f} to {stop:.3f} s"

    def draw(self) -> None:
        """The window, while there is a recording or an error to show; its close button turns the Widgets menu's Intan off."""
        try:
            self.update()
        except (OSError, ValueError) as e:
            self.note = str(e)
        intan = self.panel.arr
        if intan is None and not self.panel.error and not self.note:
            return
        em = imgui.get_font_size()
        imgui.set_next_window_size(
            imgui.ImVec2(em * WINDOW_EM[0], em * WINDOW_EM[1]), imgui.Cond_.first_use_ever
        )
        name = "" if intan is None else f": {intan.filenames[0].stem}"
        visible, opened = imgui.begin(f"Intan{name}###intan", True)
        if visible:
            if intan is not None:
                if imgui.small_button("pop out"):
                    launch_window(
                        "mbo_utilities.gui.intan_app", [str(intan.filenames[0])], "intan"
                    )
                imgui.set_item_tooltip("open this recording in a window of its own, off the playhead")
                imgui.same_line()
            imgui.text_disabled(self.panel.summary())
            imgui.same_line()
            if self.panel.error:
                imgui.text_colored(ERROR, self.panel.error)
            else:
                imgui.text(self.note)
            avail = imgui.get_content_region_avail()
            with imgui_ctx.begin_child("##left", imgui.ImVec2(avail.x * LEFT_RATIO, 0)):
                with imgui_ctx.begin_child("##recordings", imgui.ImVec2(0, avail.y * RECORDINGS_RATIO)):
                    self.panel.draw_recordings()
                if self.panel.video is not None:
                    with imgui_ctx.begin_child("##camera", imgui.ImVec2(0, avail.y * CAMERA_RATIO)):
                        self.panel.draw_video()
                self.panel.draw_channels()
            imgui.same_line()
            with imgui_ctx.begin_child("##traces"):
                moved = self.panel.draw_traces()
            if moved is not None and self.axis is not None:
                self.parent.playhead.seek(self.axis.seconds(moved), source=self)
        imgui.end()
        if not opened:
            set_widget_enabled("intan", False)


def intan_view(parent: Any) -> IntanView:
    """The host's Intan view, made on first use."""
    if parent._intan_view is None:
        parent._intan_view = IntanView(parent)
    return parent._intan_view


def open_intan_view(parent: Any, path) -> None:
    """Show the Intan recording ``path`` is part of in the host's Intan window."""
    set_widget_enabled("intan", True)
    intan_view(parent).open(path)


def draw_intan_window(parent: Any) -> None:
    """The Intan window while the Widgets menu's Intan is on; off, its recording is dropped."""
    if widget_enabled("intan"):
        intan_view(parent).draw()
    elif parent._intan_view is not None:
        parent._intan_view.close()
        parent._intan_view = None
