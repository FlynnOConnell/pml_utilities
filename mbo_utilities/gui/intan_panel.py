"""An Intan recording's panels: the recordings of its folder, its channels and their traces.

:class:`IntanPanel` draws each into whatever imgui window is open and opens
none of its own, so a host docks them as tabs or floats them:
``gui/intan_app.py`` is a window of its own and ``gui/intan_view.py`` the
Studio's, which puts the panel on the Studio's playhead.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import matplotlib.colors
from imgui_bundle import imgui, imgui_ctx, implot

from mbo_utilities.analysis.pulses import pulse_trains
from mbo_utilities.arrays.intan import IntanArray, rhd_recordings, rhd_started
from mbo_utilities.dashboard import COLORS, MinMaxPyramid
from mbo_utilities.gui.imgui.lines import (
    X_AXIS_HIDDEN,
    bands,
    drag_vline,
    line,
    plot_style,
    subplots,
    vec4,
)
from mbo_utilities.gui.imgui.motion import CURSOR_COLOR

__all__ = ["IntanPanel", "load_channel"]

ROW_HEIGHT = 120
# a digital input's row against an analog channel's, and what the time axis adds to the bottom row
DIGITAL_SHARE = 0.4
AXIS_SHARE = 0.35
# amplifier channels ticked when a recording opens; a probe has more than fit a screen
FIRST_AMPLIFIERS = 8
TRAIN_STARTS_LISTED = 8
SPAN_COLOR = (1.0, 1.0, 1.0)
SPAN_ALPHA = 0.08
ERROR = imgui.ImVec4(1.0, 0.45, 0.45, 1.0)
READING = imgui.ImVec4(0.95, 0.85, 0.35, 1.0)


def load_channel(arr, c: int, digital: bool) -> tuple[MinMaxPyramid, dict | None]:
    """Channel ``c`` over the whole recording, with its pulse trains when it is a digital input."""
    y = arr[:, c, 0, 0, 0]
    return MinMaxPyramid(0.0, 1.0 / arr.fs, y), pulse_trains(y, arr.fs) if digital else None


def channel_rgb(c: int) -> tuple[float, float, float]:
    return matplotlib.colors.to_rgb(COLORS["dark"][c % len(COLORS["dark"])])


class IntanPanel:
    """One Intan recording on screen: the recordings of its folder, its channels, the ticked ones' traces."""

    def __init__(self, path=None):
        self.arr: IntanArray | None = None
        self.recordings: list[dict] = []
        self.shown: list[bool] = []
        self.error = ""
        self._loaded: dict[int, tuple[MinMaxPyramid, dict | None]] = {}
        self._pending: dict[int, Future] = {}
        self._failed: set[int] = set()
        self._reader = ThreadPoolExecutor(max_workers=1)
        # a host's time on this recording and the stretch of it another recording covers, in seconds
        self.cursor: float | None = None
        self.span: tuple[float, float] | None = None
        self._x_range: tuple[float, float] | None = None
        if path is not None:
            self.open(path)

    def open(self, path) -> None:
        """Show the recording ``path`` (a ``.rhd`` file, or a folder of them) is part of."""
        path = Path(path)
        try:
            arr = IntanArray(path)
            recordings = rhd_recordings(arr.filenames[0].parent.glob("*.rhd"))
        except (OSError, ValueError) as e:
            self.error = f"{path.name}: {e}"
            return
        for future in self._pending.values():
            future.cancel()
        self._pending, self._loaded, self._failed = {}, {}, set()
        self.arr, self.error = arr, ""
        self.recordings = [
            {
                "path": files[0]["path"],
                "started": rhd_started(files[0]["path"]),
                "seconds": sum(f["n_samples"] for f in files) / files[0]["header"]["fs"],
                "files": len(files),
            }
            for files in recordings
        ]
        kinds = arr.metadata["channel_kinds"]
        amplifiers = [c for c, kind in enumerate(kinds) if kind == "amplifier"]
        self.shown = [
            kind != "amplifier" or c in amplifiers[:FIRST_AMPLIFIERS]
            for c, kind in enumerate(kinds)
        ]
        self.cursor = self.span = None
        self._x_range = (0.0, arr.nt / arr.fs)

    def close(self) -> None:
        self._reader.shutdown(wait=False, cancel_futures=True)

    def poll(self) -> None:
        """Read the ticked channels and every digital input not read yet, one at a time off the draw thread; once a frame."""
        if self.arr is None:
            return
        for c, future in list(self._pending.items()):
            if not future.done():
                continue
            del self._pending[c]
            if future.exception() is not None:
                self.error = f"{self.arr.metadata['channel_names'][c]}: {future.exception()}"
                self.shown[c] = False
                self._failed.add(c)
            else:
                self._loaded[c] = future.result()
        kinds = self.arr.metadata["channel_kinds"]
        for c, on in enumerate(self.shown):
            digital = kinds[c] == "digital_in"
            # a read that failed unticked its channel; ticking it again reads it again
            wanted = on or (digital and c not in self._failed)
            if wanted and c not in self._loaded and c not in self._pending:
                self._pending[c] = self._reader.submit(load_channel, self.arr, c, digital)

    def digital_trains(self) -> dict | None:
        """Each digital input's pulse trains by channel name; None until every one is read."""
        md = self.arr.metadata
        inputs = [c for c, kind in enumerate(md["channel_kinds"]) if kind == "digital_in"]
        if any(c not in self._loaded for c in inputs):
            return None
        return {md["channel_names"][c]: self._loaded[c][1] for c in inputs}

    def show(self, start: float, stop: float) -> None:
        """Put the traces' time axis on ``start`` to ``stop`` seconds."""
        self._x_range = (float(start), float(stop))

    def summary(self) -> str:
        """The open recording in one line."""
        if self.arr is None:
            return "no recording open"
        arr = self.arr
        return (
            f"{arr.filenames[0].name}   {len(arr.filenames)} file{'s'[: len(arr.filenames) != 1]}   "
            f"{arr.nt / arr.fs:.1f} s   {arr.fs:g} Hz   {arr.nc} channels"
        )

    def draw_recordings(self) -> None:
        """One row per recording of the folder; a click opens it."""
        if self.arr is None:
            imgui.text_disabled("no recording open")
            return
        flags = imgui.TableFlags_.row_bg | imgui.TableFlags_.scroll_y
        if not imgui.begin_table("##recordings", 3, flags):
            return
        imgui.table_setup_scroll_freeze(0, 1)
        imgui.table_setup_column("started", imgui.TableColumnFlags_.width_stretch)
        imgui.table_setup_column("seconds", imgui.TableColumnFlags_.width_fixed)
        imgui.table_setup_column("files", imgui.TableColumnFlags_.width_fixed)
        imgui.table_headers_row()
        picked = None
        for row in self.recordings:
            imgui.table_next_row()
            imgui.table_next_column()
            started = row["started"]
            label = f"{started:%Y-%m-%d %H:%M:%S}" if started else row["path"].stem
            clicked, _ = imgui.selectable(
                f"{label}##{row['path'].name}",
                row["path"] == self.arr.filenames[0],
                imgui.SelectableFlags_.span_all_columns,
            )
            if clicked:
                picked = row["path"]
            imgui.set_item_tooltip(row["path"].name)
            imgui.table_next_column()
            imgui.text(f"{row['seconds']:.1f}")
            imgui.table_next_column()
            imgui.text(str(row["files"]))
        imgui.end_table()
        if picked is not None and picked != self.arr.filenames[0]:
            self.open(picked)

    def draw_channels(self) -> None:
        """One row per channel; a tick plots it, and a digital input lists its pulses."""
        if self.arr is None:
            imgui.text_disabled("no recording open")
            return
        md = self.arr.metadata
        flags = imgui.TableFlags_.row_bg | imgui.TableFlags_.scroll_y
        if not imgui.begin_table("##channels", 5, flags):
            return
        imgui.table_setup_scroll_freeze(0, 1)
        imgui.table_setup_column("channel", imgui.TableColumnFlags_.width_stretch)
        for name in ("unit", "pulses", "period (ms)", "trains"):
            imgui.table_setup_column(name, imgui.TableColumnFlags_.width_fixed)
        imgui.table_headers_row()
        swatch = imgui.get_font_size()
        for c, name in enumerate(md["channel_names"]):
            imgui.table_next_row()
            imgui.table_next_column()
            imgui.color_button(
                f"##color{c}",
                vec4(channel_rgb(c)),
                imgui.ColorEditFlags_.no_tooltip,
                imgui.ImVec2(swatch, swatch),
            )
            imgui.same_line()
            _, self.shown[c] = imgui.checkbox(f"{name}##{c}", self.shown[c])
            imgui.table_next_column()
            imgui.text_disabled(md["channel_units"][c])
            trains = self._loaded[c][1] if c in self._loaded else None
            if trains is None:
                continue
            imgui.table_next_column()
            imgui.text(str(len(trains["edges"])))
            imgui.table_next_column()
            imgui.text(f"{trains['period_s'] * 1e3:.2f}")
            imgui.table_next_column()
            imgui.text(str(len(trains["trains"])))
            starts = trains["edges"][trains["trains"][:TRAIN_STARTS_LISTED, 0]] / self.arr.fs
            imgui.set_item_tooltip("start at " + ", ".join(f"{s:.3f} s" for s in starts))
        imgui.end_table()

    def draw_traces(self) -> float | None:
        """The ticked channels stacked on one time axis, digital inputs in shorter rows.

        ``span`` is shaded and ``cursor`` is a line the user can drag; returns
        the time it was dragged to this frame, else None.
        """
        if self.arr is None:
            imgui.text_disabled("File > Open .rhd shows a recording's channels.")
            return None
        rows = [c for c, on in enumerate(self.shown) if on]
        if not rows:
            imgui.text_disabled("no channel ticked")
            return None
        moved = None
        kinds = self.arr.metadata["channel_kinds"]
        shares = [DIGITAL_SHARE if kinds[c] == "digital_in" else 1.0 for c in rows]
        shares[-1] += AXIS_SHARE
        flags = implot.SubplotFlags_.link_all_x | implot.SubplotFlags_.no_title
        flags |= implot.SubplotFlags_.no_legend | implot.SubplotFlags_.no_resize
        with plot_style(grid=True), imgui_ctx.begin_child("##rows"):
            avail = imgui.get_content_region_avail()
            ratios = implot.SubplotsRowColRatios(
                row_ratios=[share / sum(shares) for share in shares]
            )
            height = max(ROW_HEIGHT * sum(shares), avail.y)
            with subplots("##traces", len(rows), 1, height=height, flags=flags, ratios=ratios) as ok:
                if ok:
                    for c in rows:
                        dragged = self._draw_row(c, c == rows[-1], int(avail.x))
                        moved = dragged if dragged is not None else moved
        self._x_range = None
        return moved

    def _draw_row(self, c: int, last: bool, columns: int) -> float | None:
        if not implot.begin_plot(f"##row{c}", imgui.ImVec2(-1, 0), implot.Flags_.no_title):
            return None
        md = self.arr.metadata
        seconds = self.arr.nt / self.arr.fs
        digital = md["channel_kinds"][c] == "digital_in"
        implot.setup_axes(
            "time (s)" if last else "",
            md["channel_units"][c],
            implot.AxisFlags_.none if last else X_AXIS_HIDDEN,
            implot.AxisFlags_.lock | implot.AxisFlags_.no_tick_labels
            if digital
            else implot.AxisFlags_.auto_fit | implot.AxisFlags_.range_fit,
        )
        if digital:
            implot.setup_axis_limits(implot.ImAxis_.y1, -0.2, 1.6, implot.Cond_.always)
        if self._x_range is not None:
            implot.setup_axis_limits(implot.ImAxis_.x1, *self._x_range, implot.Cond_.always)
        implot.setup_axis_limits_constraints(implot.ImAxis_.x1, 0.0, seconds)
        limits = implot.get_plot_limits()
        if self.span is not None:
            bands([self.span[0]], [self.span[1]], SPAN_COLOR, SPAN_ALPHA)
        loaded = self._loaded.get(c)
        if loaded is not None:
            x, y = loaded[0].view(limits.x.min, limits.x.max, columns)
            line(f"##line{c}", y, x=x, color=channel_rgb(c), legend=False)
        implot.annotation(
            limits.x.min,
            limits.y.max,
            vec4(channel_rgb(c)) if loaded is not None else READING,
            imgui.ImVec2(4, 4),
            True,
            md["channel_names"][c] if loaded is not None else "reading",
        )
        dragged = None
        if self.cursor is not None:
            at, _ = drag_vline(0, self.cursor, CURSOR_COLOR, tag=last)
            dragged = at if at != self.cursor else None
        implot.end_plot()
        return dragged
