"""The Intan window: an :class:`~mbo_utilities.gui.intan_panel.IntanPanel` docked in a hello_imgui window of its own.

``mbo intan [file.rhd | folder]`` opens it, and so does ``mbo view`` on a
``.rhd`` file or a folder of them (``python -m mbo_utilities.gui.intan_app``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from imgui_bundle import hello_imgui, imgui, immapp
from imgui_bundle import portable_file_dialogs as pfd

from mbo_utilities.gui import _setup
from mbo_utilities.gui.intan_panel import ERROR, IntanPanel

__all__ = ["IntanWindow", "open_intan"]

TITLE = "Intan"
WINDOW_SIZE = (1500, 900)
LEFT_RATIO = 0.26
CHANNELS_RATIO = 0.85
CAMERA_RATIO = 0.4


class IntanWindow:
    """The window around one panel: its dock layout, File > Open and the status line."""

    def __init__(self, path=None):
        self.panel = IntanPanel(path)
        self.panel.texture = self._texture
        self._frame = None
        self.frames = 0
        self.max_frames: int | None = None
        self._dialog = None

    def _texture(self, pixels: np.ndarray) -> imgui.ImTextureRef:
        """``pixels`` (Y, X) uint8 as this window's one camera texture."""
        rgba = np.dstack([pixels, pixels, pixels, np.full_like(pixels, 255)])
        self._frame = hello_imgui.create_texture_gpu_from_rgba_data(np.ascontiguousarray(rgba))
        return imgui.ImTextureRef(self._frame.texture_id())

    def _drop_texture(self) -> None:
        # a texture collected after the GL context is gone segfaults
        self.panel._frame = self._frame = None

    def _draw_traces(self) -> None:
        """The traces; with no host clock the cursor is the window's own, moved by a drag or a shift+click."""
        moved = self.panel.draw_traces()
        if moved is not None:
            self.panel.cursor = moved

    def update(self) -> None:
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

    def _draw_app_menu(self) -> None:
        if imgui.menu_item("Open .rhd", "", False)[0]:
            arr = self.panel.arr
            folder = arr.filenames[0].parent if arr is not None else Path.home()
            self._dialog = pfd.open_file("Open a .rhd", str(folder), ["Intan RHD", "*.rhd"])

    def _draw_status(self) -> None:
        if self.panel.error:
            imgui.text_colored(ERROR, self.panel.error)
        else:
            imgui.text_disabled(self.panel.summary())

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


def open_intan(path=None, frames: int | None = None, screenshot=None) -> IntanWindow:
    """Run the Intan window on ``path`` (a ``.rhd`` file or a folder of them; None opens empty) until it is closed."""
    window = IntanWindow(path)
    window.run(frames=frames, screenshot=screenshot)
    return window


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("path", nargs="?", type=Path, help="a .rhd file or a folder of them")
    ap.add_argument("--frames", type=int, default=None, help="exit after this many frames")
    ap.add_argument("--screenshot", type=Path, default=None, help="with --frames: save the last frame")
    args = ap.parse_args(argv)
    open_intan(args.path, args.frames, args.screenshot)


if __name__ == "__main__":
    main()
