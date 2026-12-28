"""Serve one window other than the Studio to browsers over HTTP.

The Intan window and the dashboard are draw functions with no figure behind
them: :class:`CanvasWindow` draws one into a rendercanvas the way fastplotlib
draws its imgui, so the same function fills a desktop canvas or the ``http``
one a browser shows. The stack annotator is a fastplotlib figure. ``gateway``
runs one process per session, as it does for the Studio.

Usage:
    mbo serve PATH --widget intan          # through the gateway (the usual way)
    python -m mbo_utilities.gui.window_server intan PATH [--host ..] [--port ..]
    python -m mbo_utilities.gui.window_server dashboard PATH [--unit MUnit_28]
    python -m mbo_utilities.gui.window_server stack-annotate PATH [--unit MUnit_1]
"""

from __future__ import annotations

import argparse
import os
import threading
from pathlib import Path
from types import SimpleNamespace

from mbo_utilities.gui.canvas_server import (
    SESSION_KEY_ENV,
    BrowserCanvas,
    CanvasServer,
    select_http_backend,
)
from mbo_utilities.gui.studio_server import DEFAULT_HOST, DEFAULT_SIZE, _size, _stop_with

__all__ = ["WINDOWS", "CanvasWindow", "main", "serve_window"]

DEFAULT_PORT = 60651
# a browser reports its size only after it connects; the canvas is 1 x 1 until then
MIN_CANVAS = (64, 64)


def intan_window(path, unit, canvas):
    from mbo_utilities.gui.intan_app import TITLE, IntanWindow

    if unit is not None:
        raise ValueError(f"an Intan recording has no units, got {unit!r}")
    window = IntanWindow(path)
    return TITLE, CanvasWindow(canvas, window.draw_page, window.panel.close)


def dashboard_window(path, unit, canvas):
    from mbo_utilities.gui.dashboard_app import TITLE, DashboardApp

    app = DashboardApp(path, unit=unit, served=True)
    return TITLE, CanvasWindow(canvas, app.draw_page, app.close, app.attach)


def stack_window(path, unit, canvas):
    from mbo_utilities.gui.stack_annotate import build

    return "Stack annotation", build(filepath_stack=str(path), unit=unit, canvas=canvas).viewer


# name -> a function of the path, the .mesc unit or None, and the canvas that
# returns the title and what CanvasServer serves
WINDOWS = {
    "intan": intan_window,
    "dashboard": dashboard_window,
    "stack-annotate": stack_window,
}


class CanvasWindow:
    """One imgui window covering a rendercanvas, in the shape ``CanvasServer`` serves.

    ``draw`` is called once a frame inside a borderless window the size of
    the canvas; ``close`` releases what it holds. ``attach`` is given the
    imgui backend before the first frame, to make textures with.
    """

    def __init__(self, canvas, draw, close, attach=None):
        # CanvasServer reads the canvas from figure.canvas, as on a fastplotlib figure
        self.figure = SimpleNamespace(canvas=canvas)
        self.draw = draw
        self.close = close
        self.attach = attach
        self.renderer = None

    def show(self) -> None:
        import wgpu
        from imgui_bundle import implot
        from wgpu.utils.imgui import ImguiRenderer

        canvas = self.figure.canvas
        self.renderer = ImguiRenderer(wgpu.utils.get_default_device(), canvas)
        implot.create_context()
        if self.attach is not None:
            self.attach(self.renderer.backend)
        self.renderer.set_gui(self._frame)
        canvas.request_draw(self._render)

    def _render(self) -> None:
        canvas = self.figure.canvas
        try:
            width, height = canvas.get_logical_size()
            if width >= MIN_CANVAS[0] and height >= MIN_CANVAS[1]:
                self.renderer.render()
        finally:
            # one frame that raised must not end the stream
            canvas.request_draw()

    def _frame(self) -> None:
        from imgui_bundle import imgui

        viewport = imgui.get_main_viewport()
        imgui.set_next_window_pos(viewport.pos)
        imgui.set_next_window_size(viewport.size)
        flags = (
            imgui.WindowFlags_.no_decoration
            | imgui.WindowFlags_.no_move
            | imgui.WindowFlags_.no_saved_settings
            | imgui.WindowFlags_.no_bring_to_front_on_focus
        )
        imgui.begin("##window", None, flags)
        try:
            self.draw()
        finally:
            imgui.end()


def serve_window(
    name: str,
    path,
    *,
    unit: str | None = None,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    size=DEFAULT_SIZE,
    key: str | None = None,
    quality: int = 80,
    bitrate: float = 8.0,
    parent_pid: int | None = None,
) -> None:
    """Serves the window ``name`` on ``path`` until interrupted or its canvas closes."""
    select_http_backend()
    canvas = BrowserCanvas(
        size=tuple(size), max_fps=60.0, quality=quality, bitrate=bitrate
    )
    title, vis = WINDOWS[name](path, unit, canvas)
    file = Path(str(path)).name
    server = CanvasServer(
        vis,
        title=f"{file} - {title}",
        waiting=f"Opening {file} ...",
        host=host,
        port=port,
        key=key,
    )
    if parent_pid is not None:
        threading.Thread(target=_stop_with, args=(parent_pid, server), daemon=True).start()
    server.serve()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("window", choices=sorted(WINDOWS))
    ap.add_argument("path", type=Path, help="what the window opens")
    ap.add_argument("--unit", default=None, help="the .mesc unit to open")
    ap.add_argument("--host", default=DEFAULT_HOST, help="interface to listen on")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--size", type=_size, default=DEFAULT_SIZE, metavar="WxH")
    ap.add_argument("--quality", type=int, default=80, help="jpeg quality without H.264")
    ap.add_argument("--bitrate", type=float, default=8.0, help="H.264 Mbit/s while it changes")
    ap.add_argument("--parent-pid", type=int, default=None, help="stop once this process is gone")
    args = ap.parse_args(argv)
    print(f"{args.window}: http://{args.host}:{args.port}/", flush=True)
    serve_window(
        args.window,
        args.path,
        unit=args.unit,
        host=args.host,
        port=args.port,
        size=args.size,
        key=os.environ.get(SESSION_KEY_ENV) or None,
        quality=args.quality,
        bitrate=args.bitrate,
        parent_pid=args.parent_pid,
    )


if __name__ == "__main__":
    main()
