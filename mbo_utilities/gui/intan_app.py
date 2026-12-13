"""The Intan window: an :class:`~mbo_utilities.gui.intan_panel.IntanPanel` docked in a hello_imgui window of its own.

``mbo intan [file.rhd | folder]`` opens it, and so does ``mbo view`` on a
``.rhd`` file or a folder of them (``python -m mbo_utilities.gui.intan_app``).
The Studio opens it with ``--studio <port>`` (``gui/intan_view.py``): the
window then shows the Intan recording of the recording on the Studio's screen,
shades that recording's stretch once a digital input holds a frame-clock train
as long (``analysis.pulses.recording_train``), keeps its cursor on the Studio's
playhead and seeks the playhead when the cursor is dragged.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
from imgui_bundle import hello_imgui, imgui, immapp
from imgui_bundle import portable_file_dialogs as pfd

from mbo_utilities.analysis.pulses import recording_train
from mbo_utilities.arrays.intan import CLOCK_SLACK_S, rhd_started
from mbo_utilities.gui import _setup
from mbo_utilities.gui.intan_panel import ERROR, IntanPanel
from mbo_utilities.gui.playhead import TimeAxis

__all__ = ["IntanWindow", "open_intan"]

TITLE = "Intan"
WINDOW_SIZE = (1500, 900)
LEFT_RATIO = 0.26
CHANNELS_RATIO = 0.85
CAMERA_RATIO = 0.4
# the share of the recording on the Studio's screen the traces show on either side of it
MARGIN = 0.1


class IntanWindow:
    """The window around one panel: its dock layout, File > Open, the status line and, opened by a Studio, the clock that ties the two."""

    def __init__(self, path=None, studio: int | None = None):
        self.panel = IntanPanel(path)
        self.panel.texture = self._texture
        self._frame = None
        self.frames = 0
        self.max_frames: int | None = None
        self._dialog = None
        self.studio = None if studio is None else Client(("127.0.0.1", studio))
        # off, another recording on the Studio's screen leaves the Intan recording shown here
        self.follow = True
        # the recording on the Studio's screen (its Intan recording, start, seconds) and the playhead's time
        self.scan: tuple | None = None
        self.time = 0.0
        # intan seconds against the playhead's clock, once the frame-clock train is found
        self.axis: TimeAxis | None = None
        self.note = ""
        self._intan = None
        self._linked = False

    def _texture(self, pixels: np.ndarray) -> imgui.ImTextureRef:
        """``pixels`` (Y, X) uint8 as this window's one camera texture."""
        rgba = np.dstack([pixels, pixels, pixels, np.full_like(pixels, 255)])
        self._frame = hello_imgui.create_texture_gpu_from_rgba_data(np.ascontiguousarray(rgba))
        return imgui.ImTextureRef(self._frame.texture_id())

    def _drop_texture(self) -> None:
        # a texture collected after the GL context is gone segfaults
        self.panel._frame = self._frame = None

    def _draw_traces(self) -> None:
        """The traces; the cursor is moved by a drag or a shift+click, and on a Studio's clock it seeks the playhead."""
        moved = self.panel.draw_traces()
        if moved is not None:
            self.panel.cursor = moved
            if self.axis is not None and self.studio is not None:
                self.time = self.axis.seconds(moved)
                self.studio.send_bytes(json.dumps(self.time).encode())

    def _unlink(self) -> None:
        self.axis, self.note, self._linked = None, "", False
        self.panel.cursor = self.panel.span = None

    def show_scan(self, message: dict) -> None:
        """Take the Studio's word on the recording on its screen and its playhead; another recording is linked again."""
        scan = (message["intan"], message["started"], message["seconds"])
        if scan != self.scan:
            self.scan = scan
            self._unlink()
            held = () if self.panel.arr is None else self.panel.arr.filenames
            if self.follow and scan[0] is not None and Path(scan[0]) not in held:
                self.panel.open(scan[0])
        self.time = message["time"]

    def _link(self) -> None:
        """Find the frame-clock train of the recording on the Studio's screen on the Intan recording's digital inputs."""
        lines = self.panel.digital_trains()
        if lines is None:
            return
        self._linked = True
        intan, (_, started, seconds) = self.panel.arr, self.scan
        if seconds is None:
            self.note = "the recording on screen has no frame rate"
            return
        began = rhd_started(intan.filenames[0])
        near = (datetime.fromisoformat(started) - began).total_seconds() if started and began else None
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

    def update_link(self) -> None:
        """Once a frame, told a recording by a Studio: its clock found once the digital inputs are read, the cursor on the playhead's time."""
        if self.panel.arr is not self._intan:
            self._intan = self.panel.arr
            self._unlink()
        if self.panel.arr is not None and not self._linked:
            self._link()
        if self.axis is not None:
            self.panel.cursor = self.axis.units(self.time)

    def _listen(self) -> None:
        """Take what the Studio sent since the last frame; a Studio that is gone closes the window."""
        try:
            while self.studio.poll():
                self.show_scan(json.loads(self.studio.recv_bytes()))
        except (EOFError, OSError):
            self.studio = None
            hello_imgui.get_runner_params().app_shall_exit = True

    def update(self) -> None:
        if self.studio is not None:
            self._listen()
        if self.panel.cursor is None and self.panel.arr is not None:
            self.panel.cursor = 0.0
        self.frames += 1
        if self.max_frames is not None and self.frames >= self.max_frames:
            hello_imgui.get_runner_params().app_shall_exit = True
        if self._dialog is not None and self._dialog.ready():
            picked = self._dialog.result()
            self._dialog = None
            if picked:
                self.panel.open(picked[0])
        self.panel.poll()
        if self.scan is not None:
            self.update_link()

    def _draw_app_menu(self) -> None:
        if imgui.menu_item("Open .rhd", "", False)[0]:
            arr = self.panel.arr
            folder = arr.filenames[0].parent if arr is not None else Path.home()
            self._dialog = pfd.open_file("Open a .rhd", str(folder), ["Intan RHD", "*.rhd"])
        if self.studio is not None:
            _, self.follow = imgui.menu_item("Follow the Studio", "", self.follow)
            imgui.set_item_tooltip("open the Intan recording of each recording the Studio shows")

    def _draw_status(self) -> None:
        if self.panel.error:
            imgui.text_colored(ERROR, self.panel.error)
        else:
            imgui.text_disabled(self.panel.summary())
            imgui.same_line()
            imgui.text(self.note)

    def draw_page(self) -> None:
        """One frame with no hello_imgui runner (a served canvas): the status line over the three panels in fixed columns."""
        self.update()
        self._draw_status()
        width, height = imgui.get_content_region_avail()
        imgui.begin_child("left", imgui.ImVec2(width * LEFT_RATIO, height))
        imgui.begin_child("recordings", imgui.ImVec2(0, height * (1 - CHANNELS_RATIO)))
        self.panel.draw_recordings()
        imgui.end_child()
        imgui.begin_child("channels", imgui.ImVec2(0, 0))
        self.panel.draw_channels()
        imgui.end_child()
        imgui.end_child()
        imgui.same_line()
        imgui.begin_child("traces", imgui.ImVec2(0, height))
        self._draw_traces()
        imgui.end_child()

    def docking_params(self) -> hello_imgui.DockingParams:
        """Recordings, the camera and Channels in a left column, the traces in the rest."""
        left = hello_imgui.DockingSplit()
        left.initial_dock = "MainDockSpace"
        left.new_dock = "Left"
        left.direction = imgui.Dir.left
        left.ratio = LEFT_RATIO
        lower = hello_imgui.DockingSplit()
        lower.initial_dock = "Left"
        lower.new_dock = "LeftLower"
        lower.direction = imgui.Dir.down
        lower.ratio = CHANNELS_RATIO
        middle = hello_imgui.DockingSplit()
        middle.initial_dock = "LeftLower"
        middle.new_dock = "LeftMiddle"
        middle.direction = imgui.Dir.up
        middle.ratio = CAMERA_RATIO
        windows = []
        for label, dock, draw in (
            ("Recordings", "Left", self.panel.draw_recordings),
            ("Camera", "LeftMiddle", self.panel.draw_video),
            ("Channels", "LeftLower", self.panel.draw_channels),
            ("Traces", "MainDockSpace", self._draw_traces),
        ):
            window = hello_imgui.DockableWindow()
            window.label = label
            window.dock_space_name = dock
            window.gui_function = draw
            windows.append(window)
        docking = hello_imgui.DockingParams()
        docking.docking_splits = [left, lower, middle]
        docking.dockable_windows = windows
        return docking

    def runner_params(self) -> hello_imgui.RunnerParams:
        params = hello_imgui.RunnerParams()
        params.app_window_params.window_title = TITLE
        params.app_window_params.window_geometry.size = WINDOW_SIZE
        params.app_window_params.window_geometry.size_auto = False
        params.app_window_params.resizable = True
        params.ini_filename = _setup.get_default_ini_path("intan")
        params.imgui_window_params.default_imgui_window_type = (
            hello_imgui.DefaultImGuiWindowType.provide_full_screen_dock_space
        )
        params.imgui_window_params.show_menu_bar = True
        params.imgui_window_params.menu_app_title = "File"
        params.imgui_window_params.show_status_bar = True
        params.imgui_window_params.show_status_fps = False
        params.imgui_window_params.tweaked_theme.theme = hello_imgui.ImGuiTheme_.darcula_darker
        params.docking_params = self.docking_params()
        params.callbacks.show_app_menu_items = self._draw_app_menu
        params.callbacks.show_status = self._draw_status
        params.callbacks.show_gui = self.update
        params.callbacks.before_exit = self._drop_texture
        return params

    def run(self, frames: int | None = None, screenshot=None) -> None:
        """Run the window until it is closed, or for ``frames`` frames; ``screenshot`` then saves the last one."""
        self.max_frames = frames
        params = self.runner_params()
        # a scripted run stays off the desktop
        params.app_window_params.hidden = screenshot is not None
        addons = immapp.AddOnsParams()
        addons.with_implot = True
        try:
            immapp.run(runner_params=params, add_ons_params=addons)
            if screenshot is not None:
                import imageio.v3 as iio

                iio.imwrite(str(screenshot), np.asarray(hello_imgui.final_app_window_screenshot()))
        finally:
            self.panel.close()


def open_intan(path=None, frames: int | None = None, screenshot=None, studio: int | None = None) -> IntanWindow:
    """Run the Intan window on ``path`` (a ``.rhd`` file or a folder of them; None opens empty) until it is closed; ``studio`` is the port of the Studio it follows."""
    window = IntanWindow(path, studio)
    window.run(frames=frames, screenshot=screenshot)
    return window


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("path", nargs="?", type=Path, help="a .rhd file or a folder of them")
    ap.add_argument("--frames", type=int, default=None, help="exit after this many frames")
    ap.add_argument("--screenshot", type=Path, default=None, help="with --frames: save the last frame")
    ap.add_argument("--studio", type=int, default=None, help="the port of the Studio whose recording and playhead the window follows")
    args = ap.parse_args(argv)
    open_intan(args.path, args.frames, args.screenshot, args.studio)


if __name__ == "__main__":
    main()
