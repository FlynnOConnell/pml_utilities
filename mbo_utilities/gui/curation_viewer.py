"""Standalone vnoiser event curation window.

The curation notebook's dashboard (``vnoiser/notebooks/curation.ipynb``) on
its own, nothing else: no image panels, no Z-stack, no ROI table. The
dashboard is :class:`mbo_utilities.gui.event_curation.EventCurationWidget`
with the recordings table, mode and source controls in a column beside it.
Two hosts draw the same layout:

- :class:`CurationApp`: a hello_imgui desktop window (``mbo scan.mesc``);
- :class:`CurationVis`: a fastplotlib figure whose top edge window is the
  whole canvas. In a notebook the figure is a jupyter_rfb canvas, so the
  dashboard streams to the browser from wherever the kernel runs (a cluster
  node, as the plotly notebook did); offscreen it is what the tests draw.
  ``open_curation_viewer`` picks it in a notebook and displays the canvas.
  On rendercanvas's ``http`` canvas it is what
  :class:`mbo_utilities.gui.curation_server.CurationServer` streams to
  browsers over the network (``mbo curate <path> --serve``).

What opens:

- a ``PF`` folder the vnoiser pipeline wrote (the folder, its traces file,
  or the experiment folder holding it): every scan / domain trace in it is
  listed and loaded; the source line scan named in its ``pipeline.json``
  (or laid out beside it) brings the scan's RTMC traces;
- a raw line-scan ``.mesc`` with a ``PF`` folder beside it: that folder;
- a raw AOD ``.mesc`` without one: every ROI of every line-scan, chessboard
  or ribbon unit as a raw recording; clicking one runs vnoiser's wavelet denoiser on its
  trace (minutes the first time, cached under ``.curation/cache`` beside the
  file) and curates the result - the full pipeline vnoiser offers.

Usage:
    mbo curate <expt>/PF                a PF folder, or the folder holding it
    mbo curate scan.mesc                a line scan, with or without a PF folder
    python -m mbo_utilities.gui.curation_viewer [path] [--channel 0]
        [--frames N --screenshot out.png]
    vis = open_curation_viewer(path)    in a notebook cell: the canvas shows
                                        in the cell; vis.widget is the dashboard

The image viewer (``mbo scan.mesc``, ``mbo <expt>/PF``) has no curation of
its own: its Curate button (the vnoiser pipeline, or the MESc tab once a run is beside the file) runs
:func:`launch_curation_window`, this window in a second process, since one
imgui loop cannot host a second hello_imgui runner. The MESc tab's reference
image (``gui/mesc_reference.py``) draws the lines on the stack.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from imgui_bundle import hello_imgui, imgui, imgui_ctx, immapp

from mbo_utilities.gui import _setup
from mbo_utilities.gui._edge_window import EdgeWindow
from mbo_utilities.gui._theme import em

__all__ = [
    "CurationApp",
    "CurationVis",
    "PanelHost",
    "curation_target",
    "launch_curation_window",
    "open_curation_viewer",
    "main",
]

# the controls column beside the dashboard
CONTROLS_EM = 26.0
WINDOW_SIZE = (1700, 1000)
PANEL_CURATION = "Curation"
PANEL_RECORDINGS = "Recordings"
PANEL_DECISION = "Decision"
DOCKED_PANELS = (PANEL_CURATION, PANEL_RECORDINGS, PANEL_DECISION)
SIDE_RATIO = 0.24
DECISION_RATIO = 0.62
# pixels of the figure left to pygfx under the dashboard window: nothing is
# drawn there, but the empty subplot's fixed insets (title row, padding,
# ~37 px) come off it and the renderer needs a positive viewport after that
FIGURE_MARGIN = 48
# the smallest canvas the dashboard renders on: under it the window cannot
# leave pygfx a positive viewport (a browser tab shrunk to nothing, or one
# that has not reported its size yet)
MIN_CANVAS = (320, 200)


class PanelHost:
    """Stands in for a figure's ``TopStrip`` when there is no figure.

    The curation widget registers its panel and a frame hook here exactly as
    it would on the strip; the app draws the panel itself, so the tab bar
    and resizing the strip does are not needed.
    """

    def __init__(self) -> None:
        self.panels: list = []
        self.hooks: list[Callable[[], None]] = []
        self.active: str | None = None

    def register(self, panel) -> None:
        self.panels = [p for p in self.panels if p.key != panel.key] + [panel]
        if self.active is None:
            self.active = panel.key

    def unregister(self, key: str) -> None:
        self.panels = [p for p in self.panels if p.key != key]
        if self.active == key:
            self.active = self.panels[0].key if self.panels else None

    def has(self, key: str) -> bool:
        return any(p.key == key for p in self.panels)

    def add_hook(self, fn: Callable[[], None]) -> None:
        if fn not in self.hooks:
            self.hooks.append(fn)

    def remove_hook(self, fn: Callable[[], None]) -> None:
        if fn in self.hooks:
            self.hooks.remove(fn)

    def focus(self, key: str) -> None:
        if self.has(key):
            self.active = key

    def close(self) -> None:
        self.panels = []
        self.hooks = []
        self.active = None

    def panel(self, key: str):
        return next((p for p in self.panels if p.key == key), None)


def draw_dashboard(widget, host: PanelHost) -> None:
    """One frame of the layout both hosts share: the widget's frame hook,
    the dashboard panel on the left, the controls column on the right.
    """
    for hook in list(host.hooks):
        hook()
    panel = host.panel("curation")
    avail = imgui.get_content_region_avail()
    controls_w = em(CONTROLS_EM)
    gap = em(0.6)
    with imgui_ctx.begin_child(
        "##curation_dashboard",
        imgui.ImVec2(max(avail.x - controls_w - gap, em(20)), 0),
    ):
        if panel is not None:
            panel.draw()
    imgui.same_line(0, gap)
    with imgui_ctx.begin_child("##curation_controls", imgui.ImVec2(0, 0)):
        widget.draw_tab()


class _Dashboard:
    """What both hosts share: the widget on a :class:`PanelHost` and the
    ways to point it at data.
    """

    def __init__(
        self,
        path=None,
        *,
        channel: int = 0,
        logger: logging.Logger | None = None,
        figure=None,
    ):
        from mbo_utilities.gui.event_curation import EventCurationWidget

        self.logger = logger or logging.getLogger("curation_viewer")
        self.channel = int(channel)
        self.host = PanelHost()
        parent = SimpleNamespace(
            image_widget=SimpleNamespace(figure=figure),
            logger=self.logger,
            fpath=None if path is None else str(path),
        )
        # data_path "" defers opening to `open`, which knows about raw .mesc
        self.widget = EventCurationWidget(
            parent, strip=self.host, data_path="" if path is not None else None
        )
        self.source = None if path is None else Path(path)
        if path is not None:
            self.open(path)

    @property
    def title(self) -> str:
        where = self.source.name if self.source is not None else "vnoiser"
        return f"Event curation - {where}"

    def open(self, path) -> None:
        """Point the dashboard at ``path``."""
        from mbo_utilities.results import vnoiser_run_for_mesc

        path = Path(path).expanduser()
        self.source = path
        if (
            path.is_file()
            and path.suffix.lower() == ".mesc"
            and vnoiser_run_for_mesc(path) is None
        ):
            self.open_raw_mesc(path)
        else:
            # a PF folder (or the folder holding it), and a .mesc with one beside it
            self.widget.scan(str(path))

    def open_raw_mesc(self, mesc_path) -> int:
        """Every ROI of every AOD ROI unit as a raw recording the
        denoiser runs on when clicked. Returns how many.
        """
        return self.widget.scan_raw_mesc(mesc_path, self.channel)


class CurationApp(_Dashboard):
    """The curation dashboard in its own hello_imgui desktop window.

    Parameters
    ----------
    path : optional
        What to open (see the module docstring); None reopens the last
        data path the widget remembers.
    channel : int
        Channel averaged into a raw line scan's traces.
    """

    def __init__(
        self, path=None, *, channel: int = 0, logger: logging.Logger | None = None
    ):
        _setup.setup_imgui()
        self.frames = 0
        self.max_frames: int | None = None
        super().__init__(path, channel=channel, logger=logger)

    def draw(self) -> None:
        """One frame of the window: the widget's frame hooks; the panels draw as docked windows."""
        self.frames += 1
        if self.max_frames is not None and self.frames >= self.max_frames:
            hello_imgui.get_runner_params().app_shall_exit = True
        for hook in list(self.host.hooks):
            hook()

    def _draw_curation(self) -> None:
        panel = self.host.panel("curation")
        if panel is not None:
            panel.draw()

    def _draw_app_menu(self) -> None:
        if imgui.menu_item("Open", "", False)[0]:
            self.widget.prompt.start(self.widget.data_path or str(Path.home()))

    def _draw_menu_bar(self) -> None:
        docking = hello_imgui.get_runner_params().docking_params
        if imgui.begin_menu("View"):
            for label in DOCKED_PANELS:
                window = docking.dockable_window_of_name(label)
                _, window.is_visible = imgui.menu_item(label, "", window.is_visible)
            imgui.separator()
            if imgui.menu_item("Restore default layout", "", False)[0]:
                docking.layout_reset = True
                for label in DOCKED_PANELS:
                    docking.dockable_window_of_name(label).is_visible = True
            imgui.end_menu()
        if self.widget.data_path:
            imgui.text_disabled(Path(self.widget.data_path).name)

    def _draw_status(self) -> None:
        widget = self.widget
        imgui.text_disabled(widget.loading_line() if widget.loading else widget.status)

    def docking_params(self) -> hello_imgui.DockingParams:
        """Recordings over Decision in a left column, the dashboard in the rest, as `mbo dashboard` lays out."""
        left = hello_imgui.DockingSplit()
        left.initial_dock = "MainDockSpace"
        left.new_dock = "Left"
        left.direction = imgui.Dir.left
        left.ratio = SIDE_RATIO
        lower = hello_imgui.DockingSplit()
        lower.initial_dock = "Left"
        lower.new_dock = "LeftLower"
        lower.direction = imgui.Dir.down
        lower.ratio = DECISION_RATIO
        windows = []
        for label, dock, draw in (
            (PANEL_RECORDINGS, "Left", self.widget.draw_recordings),
            (PANEL_DECISION, "LeftLower", self.widget.draw_decision),
            (PANEL_CURATION, "MainDockSpace", self._draw_curation),
        ):
            window = hello_imgui.DockableWindow()
            window.label = label
            window.dock_space_name = dock
            window.gui_function = draw
            windows.append(window)
        docking = hello_imgui.DockingParams()
        docking.docking_splits = [left, lower]
        docking.dockable_windows = windows
        return docking

    def runner_params(self) -> hello_imgui.RunnerParams:
        params = hello_imgui.RunnerParams()
        params.app_window_params.window_title = self.title
        params.app_window_params.window_geometry.size = WINDOW_SIZE
        params.app_window_params.window_geometry.size_auto = False
        params.app_window_params.resizable = True
        params.ini_filename = _setup.get_default_ini_path("curation")
        params.imgui_window_params.default_imgui_window_type = (
            hello_imgui.DefaultImGuiWindowType.provide_full_screen_dock_space
        )
        params.imgui_window_params.show_menu_bar = True
        params.imgui_window_params.menu_app_title = "File"
        params.imgui_window_params.show_menu_view = False
        params.imgui_window_params.show_status_bar = True
        params.imgui_window_params.show_status_fps = False
        params.docking_params = self.docking_params()
        params.callbacks.show_app_menu_items = self._draw_app_menu
        params.callbacks.show_menus = self._draw_menu_bar
        params.callbacks.show_status = self._draw_status
        params.imgui_window_params.tweaked_theme.theme = (
            hello_imgui.ImGuiTheme_.darcula_darker
        )
        # the vnoiser guide's icons
        params.callbacks.default_icon_font = hello_imgui.DefaultIconFont.font_awesome6
        params.callbacks.show_gui = self.draw
        return params

    def run(self, frames: int | None = None, screenshot=None) -> None:
        """Run the window until it is closed (or ``frames`` frames, for a
        smoke test; ``screenshot`` then saves the last frame).
        """
        self.max_frames = frames
        addons = immapp.AddOnsParams()
        addons.with_implot = True
        addons.with_markdown = False
        try:
            immapp.run(runner_params=self.runner_params(), add_ons_params=addons)
            if screenshot is not None:
                import imageio.v3 as iio

                image = hello_imgui.final_app_window_screenshot()
                iio.imwrite(str(screenshot), np.asarray(image))
                print(f"screenshot -> {screenshot}", flush=True)
        finally:
            self.widget.close()


class _DashboardWindow(EdgeWindow):
    """The figure's top edge window, grown to the whole canvas."""

    def __init__(self, figure, vis: CurationVis):
        self.vis = vis
        super().__init__(figure, size=self._want(figure), location="top", title=None)

    @staticmethod
    def _want(figure) -> int:
        try:
            height = float(figure.canvas.get_logical_size()[1])
        except Exception:
            height = 0.0
        return max(int(height) - FIGURE_MARGIN, 100)

    def update(self) -> None:
        want = self._want(self.vis.figure)
        if self.size != want:
            self.size = want
        draw_dashboard(self.vis.widget, self.vis.host)


class CurationVis(_Dashboard):
    """The curation dashboard on a fastplotlib figure: the notebook route.

    ``show()`` returns the canvas; in a notebook that is the jupyter_rfb
    widget the cell displays, streamed from the kernel's machine. The same
    ``show`` / ``close`` contract as ``DataVis``.

    Parameters
    ----------
    path : optional
        What to open (see the module docstring).
    channel : int
        Channel averaged into a raw line scan's traces.
    size : (int, int), optional
        Canvas size in pixels; the notebook default otherwise.
    canvas : optional
        Passed to the figure (``"offscreen"`` for tests); wherever this
        runs decides otherwise.
    """

    def __init__(
        self,
        path=None,
        *,
        channel: int = 0,
        size=None,
        canvas=None,
        logger: logging.Logger | None = None,
    ):
        import fastplotlib as fpl

        from mbo_utilities.gui.run_gui import _figure_kwargs_for_here

        kwargs = _figure_kwargs_for_here(size)
        if canvas is not None:
            # an explicit canvas takes none of the desktop branch's Qt
            # kwargs (present_method="screen" is not a bitmap method)
            kwargs["canvas"] = canvas
            kwargs.pop("canvas_kwargs", None)
        self.figure = fpl.Figure(**kwargs)
        # the one subplot is empty and sits behind the dashboard window: no
        # axes (their update needs a graphic to intersect)
        subplot = self.figure[0, 0]
        subplot.axes.visible = False
        # its "(0, 0)" title would show in the strip left under the dashboard
        subplot.title.visible = False
        self._output = None
        self._shown = False
        self._closed = False
        super().__init__(path, channel=channel, logger=logger, figure=self.figure)
        self.window = _DashboardWindow(self.figure, self)

    def show(self):
        """Show the figure; returns the canvas widget in a notebook."""
        if not self._shown:
            self._output = self.figure.show()
            # the figure's own draw function, guarded (see _draw)
            self.figure.canvas.request_draw(self._draw)
            self._shown = True
        return self._output

    def _draw(self) -> None:
        """The canvas's draw function: the figure's render with two guards a
        streamed canvas needs. A browser reports its size only after it
        connects (the canvas is 1 x 1 until then) and can shrink by hundreds
        of pixels in one step, so the dashboard window is sized to the
        canvas *before* pygfx renders (the window's own update runs after,
        inside the imgui pass) and a canvas under MIN_CANVAS draws nothing.
        The next frame is requested whatever happened: the imgui figure
        only asks for one after a successful render, so one bad frame would
        otherwise end the stream.
        """
        canvas = self.figure.canvas
        try:
            w, h = canvas.get_logical_size()
            if w < MIN_CANVAS[0] or h < MIN_CANVAS[1]:
                return
            want = self.window._want(self.figure)
            if self.window.size != want:
                self.window.size = want  # resets the figure's layout
            self.figure._render()
        finally:
            canvas.request_draw()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.widget.close()
        try:
            self.figure.close()
        except AttributeError:
            # an offscreen figure has no output widget to close
            self.figure.canvas.close()


def open_curation_viewer(
    path=None,
    *,
    channel: int = 0,
    run: bool = True,
    frames=None,
    screenshot=None,
    figure: bool | None = None,
    canvas=None,
    size=None,
):
    """Open the curation dashboard on ``path``.

    In a notebook (or with ``figure=True``) it is a :class:`CurationVis` on
    a fastplotlib figure, shown and displayed in the cell; returned so the
    cell can reach ``vis.widget``. Otherwise a :class:`CurationApp` desktop
    window, run until closed (``run=False`` only builds it).
    """
    from mbo_utilities.gui._notebook import display_widget, in_notebook

    if figure is None:
        figure = in_notebook()
    if figure:
        vis = CurationVis(path, channel=channel, canvas=canvas, size=size)
        if run:
            display_widget(vis.show())
        return vis
    app = CurationApp(path, channel=channel)
    if run:
        app.run(frames=frames, screenshot=screenshot)
    return app


def curation_target(path) -> Path | None:
    """What of a viewer's open path the curation window can take: a ``.mesc``
    itself, or the ``PF`` folder a path names (the folder, its traces
    pickle, or the experiment holding it); None for anything else.
    """
    from mbo_utilities.results import results_dir_of

    if isinstance(path, (list, tuple)):
        path = path[0] if path else None
    if not path:
        return None
    path = Path(str(path))
    if path.is_file() and path.suffix.lower() == ".mesc":
        return path
    return results_dir_of(path)


def launch_curation_window(path, channel: int = 0) -> int:
    """Open the curation window on ``path`` in its own process, what
    ``mbo curate PATH`` does, and return its pid. The window outlives the
    viewer that opened it; its output goes to ``~/.mbo/logs``.
    """
    from mbo_utilities.gui.launch import launch_window

    return launch_window(
        "mbo_utilities.gui.curation_viewer",
        [str(path), "--channel", str(int(channel))],
        f"curate_{Path(str(path)).stem}",
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="a PF folder (or the experiment folder holding it), or a line-scan .mesc "
        "(default: the last data path)",
    )
    ap.add_argument(
        "--channel", type=int, default=0, help="channel averaged for raw line scans"
    )
    ap.add_argument(
        "--frames", type=int, default=None, help="exit after this many frames"
    )
    ap.add_argument(
        "--screenshot",
        type=Path,
        default=None,
        help="with --frames: save the last frame",
    )
    args = ap.parse_args(argv)
    open_curation_viewer(
        args.path, channel=args.channel, frames=args.frames, screenshot=args.screenshot
    )


if __name__ == "__main__":
    main()
