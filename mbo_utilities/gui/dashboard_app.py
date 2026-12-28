"""The dashboard: a ``.mesc`` unit's ROI traces, processed, windowed and
exported for slides, in a hello_imgui window of its own.

Open a ``.mesc``, pick a unit with ROIs (:func:`~mbo_utilities.dashboard.trace_units`),
and its line or patch means load with any ROIs drawn on it in the ROI tool
(:func:`~mbo_utilities.dashboard.load_rows`, cached after the first read).
The window is a hello_imgui dock space: the ROI table over the settings
(processing, read-outs, windows, export) in a left column, and in the rest an
overview of the whole recording over one plot per ROI on a shared time axis, or
a read-out of them (``gui/dashboard_readouts.py``). The ROIs on their tissue
(``gui/dashboard_morphology.py``, ``m``) and the figure preview open floating;
every panel drags to another dock or out of it, and the View menu restores the
layout.
Every trace is processed on a worker thread
and drawn from a min/max pyramid, so the window never waits on a computation
and draws about two points per pixel column at any zoom.

``mbo dashboard [file.mesc] [--unit MUnit_28]``, the launcher's Dashboard
entry and the MESc tab's Dashboard button open it
(``python -m mbo_utilities.gui.dashboard_app``). ``--summary`` runs it hidden
and writes each unit's summary sheet instead.
"""

from __future__ import annotations

import argparse
import copy
import csv
import re
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import matplotlib.colors
import numpy as np
from imgui_bundle import hello_imgui, imgui, imgui_ctx, immapp, immvision, implot
from imgui_bundle import portable_file_dialogs as pfd

import mbo_utilities
from mbo_utilities import log
from mbo_utilities.analysis.dff import NOISE_ESTIMATES
from mbo_utilities.analysis.filters import FILTERS, describe
from mbo_utilities.annotation.display import DFF_METHODS, denoised_source
from mbo_utilities.annotation.domains import (
    DomainFile,
    find_domains,
    scan_of,
    trim_seconds,
    write_membership,
    write_pair,
    write_rejected,
    write_role,
    write_trim,
)
from mbo_utilities.dashboard import (
    COLORS,
    DOMAIN_SOURCE,
    KIND_UNITS,
    KINDS,
    PALETTES,
    ROLES,
    SCALES,
    THEMES,
    FigureSettings,
    FigureTrace,
    MinMaxPyramid,
    ReadoutSettings,
    TraceView,
    export_figure,
    figure_rgba,
    load_rows,
    process,
    row_times,
    trace_figure,
    trace_units,
    drawn_label,
    edit_drawn,
    pair_spines,
    vnoiser_domains,
)
from mbo_utilities.dashboard_sheet import ROLE_COLORS, SummarySheet, export_summary_sheet
from mbo_utilities.gui import _setup
from mbo_utilities.gui.dashboard_morphology import (
    PANEL_WIDTH,
    MorphologyMixin,
    grey_rgba,
    um_per_px,
    write_morphology,
)
from mbo_utilities.gui.dashboard_readouts import PAGES, ReadoutsMixin
from mbo_utilities.gui.imgui.lines import (
    X_AXIS_HIDDEN,
    line,
    plot_style,
    subplots,
    vec4,
)
from mbo_utilities.gui.dashboard_scan import ScanMixin
from mbo_utilities.gui.imgui.rgba_texture import RgbaTexture
from mbo_utilities.gui.launch import launch_window
from mbo_utilities.gui._availability import HAS_VNOISER
from mbo_utilities.analysis.soma_distance import MAX_GAP_UM, along_between
from mbo_utilities.annotation.paths import roi_folder, unit_tag

logger = log.get("gui.dashboard_app")

__all__ = ["DashboardApp", "launch_dashboard", "open_dashboard"]

TITLE = "Dashboard"
WINDOW_SIZE = (1700, 1000)
PANEL_ROIS = "ROIs"
PANEL_SETTINGS = "Settings"
PANEL_PLOTS = "Plots"
PANEL_IMAGE = "Image"
PANEL_SCAN = "Scan"
PANEL_PREVIEW = "Figure preview"
DOCKED_PANELS = (PANEL_ROIS, PANEL_SETTINGS, PANEL_PLOTS)
SIDE_PANELS = (PANEL_ROIS, PANEL_SETTINGS)
LEFT_RATIO = 0.23
SETTINGS_RATIO = 0.55
PICTURES_RATIO = 0.4  ## of what the left column leaves, the served window's scan and picture
SCAN_RATIO = 0.5
IMAGE_SIZE = (PANEL_WIDTH, PANEL_WIDTH + 100)
SCAN_SIZE = (760, 420)
CLICK_PX = 4.0  ## a press that moves less is a click, not a drag
PREVIEW_SIZE = (900, 600)
FLOAT_MARGIN = 40
LABEL_EM = 8.0
OVERVIEW_HEIGHT = 110
ROW_HEIGHT = 140
MIN_ROW_HEIGHT = 40
ROW_HANDLE = 6
PREVIEW_DPI = 100
ZOOM_S = 1.0  ## the summary sheet's zoom, around the first global event
ZOOM_MAX_S = 2.0  ## a Traces view this short is the zoom itself
SUMMARY_KIND = "denoised (vnoiser)"  ## a --summary sheet's kind, when every row has it
SUMMARY_COMPLETE = 0.98  ## a unit that ran less of its planned length stopped early: --summary skips it
UNDER_RGB = (0.45, 0.45, 0.45)
WINDOW_RGB = (0.95, 0.85, 0.35)
ERROR = imgui.ImVec4(1.0, 0.45, 0.45, 1.0)
FILTER_LABELS = {
    "none": "none",
    "lowpass": "low-pass",
    "highpass": "high-pass",
    "bandpass": "band-pass",
    "notch": "notch",
    "gaussian": "Gaussian",
    "mean": "moving mean",
}


@dataclass
class RowResult:
    """One row as ``view`` showed it: its samples and their pyramids."""

    view: str
    t: np.ndarray
    shown: np.ndarray
    under: np.ndarray | None
    pyramid: MinMaxPyramid
    pyramid_under: MinMaxPyramid | None


def compute_row(row, view: TraceView, view_key: str) -> RowResult:
    """Process one row on the worker thread and build its pyramids; the
    unfiltered trace is kept only when a filter is on.
    """
    t, shown, raw = process(row, view)
    dt = float(t[1] - t[0]) if len(t) > 1 else 1.0
    under = None if shown is raw else raw.astype(np.float32)
    shown = shown.astype(np.float32)
    return RowResult(
        view_key,
        t,
        shown,
        under,
        MinMaxPyramid(float(t[0]), dt, shown),
        None if under is None else MinMaxPyramid(float(t[0]), dt, under),
    )


def natural_key(row) -> list:
    """A row's name with its digit runs as numbers, so ROI 10 sorts after ROI 2."""
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", row.name)]


def row_length(row) -> float:
    return (row.extra or {}).get("length_um", 0.0)


def row_source(row) -> str:
    """The kind of row without the unit it came from: lines, drawn, domains."""
    return str(row.source).rsplit(" ", 1)[-1]


def role_key(row) -> str:
    """The name a row's role, pair and rejected events are saved under: ``roi<k>`` for a line or patch, as the domain file names it, ``uid<uid>`` for a drawn ROI, as vnoiser runs it, else its name."""
    extra = row.extra or {}
    if row.source == "drawn":
        return f"uid{row.uid}"
    return f"roi{extra['line']}" if "line" in extra else row.name


def rgb(color: str) -> tuple[float, float, float]:
    return matplotlib.colors.to_rgb(color)


def render_preview(traces: list[FigureTrace], settings: FigureSettings) -> np.ndarray:
    """The figure as its PNG would look, ``(height, width, 3)`` uint8 at ``PREVIEW_DPI``."""
    fig = trace_figure(traces, settings)
    return np.ascontiguousarray(figure_rgba(fig, settings, PREVIEW_DPI)[..., :3])


def write_summary(sheet: SummarySheet, stem: Path, info: dict) -> str:
    written = export_summary_sheet(sheet, stem, info)
    return f"wrote {len(written)} files to {written[0].parent}"


def write_exports(jobs: list[tuple]) -> str:
    """Write each ``(traces, settings, stem, info)`` job's figure files."""
    written = [
        path
        for traces, settings, stem, info in jobs
        for path in export_figure(traces, settings, stem, info=info)
    ]
    folder = written[0].parent if written else ""
    return f"wrote {len(written)} files to {folder}"


class DashboardApp(MorphologyMixin, ReadoutsMixin, ScanMixin):
    """One window's state: the file, the unit and its rows, how they are
    shown, the windows and the export settings.

    ``served`` draws it with :meth:`draw_page` on a canvas a browser shows:
    fixed panels in place of docks, and nothing that opens on this machine's
    own screen (file dialogs, the export folder).
    """

    def __init__(
        self,
        path=None,
        unit: str | None = None,
        channel: int = 0,
        registered: bool = False,
        summary: bool = False,
        served: bool = False,
    ):
        _setup.setup_imgui()
        self.served = bool(served)
        self._side = True  ## the served window's left column
        self._preview_texture = None
        self.make_texture = hello_imgui.create_texture_gpu_from_rgba_data
        self.path: Path | None = None
        self.units: list[dict] = []
        self.unit = unit
        self.channel = int(channel)
        self.registered = bool(registered)
        self.summary = bool(summary)
        self.summary_done: list[tuple[str, str]] = []  ## (unit, what --summary wrote or why it did not)
        self._summary_todo: list[str] | None = None
        self._summary_unit: str | None = None
        self.rows: list = []
        self.picked: set[tuple] = set()
        self.roles: dict[str, str] = {}
        self.pairs: dict[str, str] = {}  ## spine row id: the shaft picked for it
        self.rejected: dict[str, list[int]] = {}  ## row id: recording frames of its rejected events
        self.cursor: float | None = None  ## s, on every trace and in the movie
        self.event_row: tuple | None = None  ## the row whose events are stepped through
        self.hovered_row: tuple | None = None
        self._hovered_next: tuple | None = None
        self.color_by_role = True
        self.show_scan = False
        self._pictures_shown = False  ## the served window's right column was there last frame
        self.scan_movie = False
        self.scan_average_ms = 50.0
        self.scan_role = ROLES[0]
        self._menu_open = False
        self._pick_uids: set[int] = set()  ## ROIs just drawn, plotted once their rows are read
        self._vnoiser_pid: int | None = None
        self._vnoiser_polled = 0.0
        self.view = TraceView()
        self.show_under = True
        self.figure = FigureSettings()
        self.windows: list[dict] = []
        self.active = -1
        self.folder = ""
        self.status = ""
        self.block = ""
        self.error = ""
        self.row_height = ROW_HEIGHT
        self.show_image = False
        self.show_preview = False
        self.roi_filter = ""
        self.roi_sort: tuple[int, bool] | None = None
        self.frames = 0
        self.max_frames: int | None = None
        self.progress = (0, 0)
        self.x_view = (0.0, 1.0)
        self.duration = (0.0, 1.0)
        self.trim_s = 0.0
        self._kept: tuple | None = None
        self._kept_view: tuple[float, float] | None = None
        self._set_x: tuple[float, float] | None = None
        self._rows_drawn = 0
        self.playing = False
        self.play_speed = 1.0  ## seconds of recording per second
        self._played_at = 0.0
        self.hold_y = False
        self._held: set[tuple] = set()  ## (row, view) whose y range hold_y has set
        # the unit's lines under the mouse, in the ROI table or on the image: last frame's, and this frame's so far
        self.hovered_lines: frozenset = frozenset()
        self._hovering: set = set()
        self._new_group = ""
        self._loader = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="dashboard-load"
        )
        self._worker = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="dashboard-work"
        )
        self._listing: Future | None = None
        self._loading: Future | None = None
        self._results: dict[tuple, RowResult] = {}
        self._pending: dict[tuple, Future] = {}
        self._view_key = ""
        self._exporting: Future | None = None
        self._previewing: Future | None = None
        self._preview: np.ndarray | None = None
        self._preview_new = False
        self._dialog = None
        self.process_error = ""
        self.page = PAGES[0]
        self._set_page: str | None = None
        self.readout = ReadoutSettings()
        self.readouts = None
        self.readout_rows = None
        self.readout_error = ""
        self.trigger: tuple | None = None
        self.show_events = False
        self._reading: Future | None = None
        self._reading_rows: list = []
        self._readouts_key: tuple | None = None
        self.morph_picked_only = False
        self.morph_pad = 0
        self.morph_view = (0.0, 1.0, 0.0, 1.0)
        self.stack_files: list[str] = []
        self.motion = None
        self._morpher = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="dashboard-morphology"
        )
        self._viewer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dashboard-scan")
        self._morph_on: tuple | None = None
        self._morph_scale = 1.0
        self._morph_textures: dict = {}
        self._stack_dialog = None
        self._reset_morphology()
        self._reset_scan()
        if path is not None:
            self.open(path)

    def open(self, path) -> None:
        """List the units of ``path`` with ROIs; a unit given at start opens."""
        self.path = Path(path)
        self.units, self.rows, self._results = [], [], {}
        self.status = f"reading {self.path.name}"
        self._listing = self._loader.submit(trace_units, self.path)

    def choose(self, unit: str, channel: int | None = None) -> None:
        """Load ``unit``'s ROI traces from ``channel`` on the loader thread."""
        self.unit = unit
        if channel is not None:
            self.channel = int(channel)
        self.rows, self._results, self._pending = [], {}, {}
        self.readouts, self._readouts_key, self._reading = None, None, None
        self._reset_morphology()
        self._reset_scan()
        self.cursor = self.event_row = None
        self.progress = (0, 0)
        self.status = f"loading {unit.rsplit('/', 1)[-1]}"
        self._read_rows()

    def reload(self) -> None:
        """Read the rows again after an ROI was drawn or a run finished; the plots, the picture and the time in view stay until they land."""
        self._kept = (self.picked, self.windows, self.active)
        self._kept_view = self.x_view
        self._read_rows()

    def _read_rows(self) -> None:
        self._loading = self._loader.submit(
            load_rows,
            self.path,
            self.unit,
            self.channel,
            self._on_progress,
            registered=self.registered,
        )

    def _on_progress(self, i, k, seconds) -> None:
        self.progress = (i + 1, k)

    def _unit_info(self) -> dict:
        return next((u for u in self.units if u["key"] == self.unit), {})

    def _poll(self) -> None:
        """Take what the loader and the worker have finished."""
        if self._listing is not None and self._listing.done():
            listing, self._listing = self._listing, None
            if listing.exception() is not None:
                self.error = f"could not read {self.path.name}: {listing.exception()}"
            else:
                self.units = listing.result()
                self.status = f"{len(self.units)} units with ROIs"
                keys = [u["key"] for u in self.units]
                if self.unit is not None:
                    match = [
                        k for k in keys if k == self.unit or k.endswith("/" + self.unit)
                    ]
                    if match:
                        self.choose(match[0])
                    else:
                        self.error = (
                            f"{self.unit} has no ROIs to trace in {self.path.name}"
                        )
                        self.unit = None
        if self._loading is not None and self._loading.done():
            loading, self._loading = self._loading, None
            if loading.exception() is not None:
                self.error = f"loading {self.unit} failed: {loading.exception()!r}"
                logger.error(self.error)
            else:
                self._loaded(loading.result())
        for key, future in list(self._pending.items()):
            if not future.done():
                continue
            del self._pending[key]
            if future.exception() is not None:
                self.process_error = str(future.exception())
            else:
                self._results[key] = future.result()
        if self._exporting is not None and self._exporting.done():
            exporting, self._exporting = self._exporting, None
            if exporting.exception() is not None:
                self.error = f"export failed: {exporting.exception()}"
            else:
                self.error = ""
                self.status = exporting.result()
        if self._previewing is not None and self._previewing.done():
            previewing, self._previewing = self._previewing, None
            if previewing.exception() is not None:
                self.error = f"preview failed: {previewing.exception()}"
            else:
                self._preview, self._preview_new = previewing.result(), True
        self._poll_morphology()
        self._poll_readouts()
        self._poll_scan()
        self._poll_vnoiser()

    def _loaded(self, rows) -> None:
        self.rows = rows
        self._results, self._pending = {}, {}
        self._pending_outline = None
        self.error = ""
        n = max((r.n_frames for r in rows), default=0)
        fs = float(rows[0].fs or 1.0) if rows else 1.0
        first = rows[0].frames[0] if rows and rows[0].frames else 0
        self.duration = (first / fs, (first + max(n - 1, 1)) / fs)
        self.trim_s = trim_seconds(self.path, self.unit)
        found = find_domains(self.path)
        book, scan = DomainFile() if found is None else DomainFile.read(found), scan_of(self.unit)
        self.roles, self.pairs = dict(book.roles.get(scan, {})), dict(book.pairs.get(scan, {}))
        self.rejected = {row: list(frames) for row, frames in book.rejected.get(scan, {}).items()}
        self.x_view = self._set_x = self._kept_view or self.duration
        self._kept_view = None
        if self._kept is None:
            self.picked = {r.key for r in rows[:4]}
            self.windows, self.active = [], -1
        else:
            self.picked, self.windows, self.active = self._kept
            self._kept = None
        self.picked |= {r.key for r in rows if r.source == "drawn" and r.uid in self._pick_uids}
        self._pick_uids.clear()
        self.folder = str(roi_folder(self.path, tag=unit_tag(self.unit)) / "figures")
        if self.summary:
            self._summary_rows()
        drawn = sum(r.source == "drawn" for r in rows)
        domains = sum(r.source == DOMAIN_SOURCE for r in rows)
        self.status = (
            f"{self.unit.rsplit('/', 1)[-1]}: {len(rows) - drawn - domains} ROIs"
            + (f", {domains} domains" if domains else "")
            + (f", {drawn} drawn" if drawn else "")
            + f" at {fs:.0f} Hz, {self.duration[1]:.0f} s"
            + (f", first {self.trim_s:g} s trimmed" if first else "")
            # trimmed_window leaves a scan whole when the trim reaches its end
            + (
                f", trim {self.trim_s:g} s not applied: the scan is {n / fs:.3g} s"
                if not first and round(self.trim_s * fs) >= n
                else ""
            )
        )
        self.block = self._block_line()

    def write(self, function, *args, **kwargs) -> None:
        """Call ``function``, which saves to the unit's ROI folder; the status line shows a refused save."""
        self.error = ""
        try:
            function(*args, **kwargs)
        except (OSError, ValueError) as error:
            self.error = f"save failed: {error}"

    def set_trim(self, seconds: float, every_unit: bool = False) -> None:
        """Store the seconds left off the start of this unit, or of every unit
        of the file without a trim of its own, and reload the rows; the picked
        ROIs and the windows stay.
        """
        if every_unit:
            write_trim(self.path, seconds, None)
            write_trim(self.path, None, self.unit)
        else:
            write_trim(self.path, seconds, self.unit)
        self._kept = (self.picked, self.windows, self.active)
        self.choose(self.unit)

    def set_group(self, name: str, line: int, member: bool) -> None:
        """Put ``line`` into the group ``name`` of this unit, or take it out, in the domain file, and reload the rows; the picked ROIs and the windows stay."""
        start = {g.name: list(g.extra["lines"]) for g in self._groups()}
        write_membership(self.path, self.unit, name, line, member, start)
        self._kept = (self.picked, self.windows, self.active)
        self.choose(self.unit)

    def set_role(self, row, role: str) -> None:
        """Give ``row`` the role spine or shaft (empty: none) and save it: a drawn ROI's as its class in the rois zarr, any other's in the domain file."""
        if row.source == "drawn":
            edit_drawn(self.path, self._scan_arr, row.uid, role=role)
            row.extra["class"] = role
            row.label = drawn_label(row.extra["note"], role, row.uid)
            if self.roles.pop(row.extra["note"], None):
                write_role(self.path, self.unit, row.extra["note"], "")
            return
        write_role(self.path, self.unit, role_key(row), role)
        if role:
            self.roles[role_key(row)] = role
        else:
            self.roles.pop(role_key(row), None)

    def set_pair(self, spine, shaft) -> None:
        """Pair the ``spine`` row with the ``shaft`` row (None: with the nearest) and save it in the domain file."""
        shaft_id = "" if shaft is None else role_key(shaft)
        write_pair(self.path, self.unit, role_key(spine), shaft_id)
        if shaft_id:
            self.pairs[role_key(spine)] = shaft_id
        else:
            self.pairs.pop(role_key(spine), None)

    def row_id(self, row) -> str:
        return role_key(row)

    def row_partners(self, rows) -> list[int | None]:
        """For each of ``rows``, the place among them of the shaft picked for it."""
        places = {role_key(r): i for i, r in enumerate(rows)}
        return [places.get(self.pairs.get(role_key(r), "")) for r in rows]

    def role_pairs(self) -> list[tuple]:
        """Every ``(spine row, shaft row)`` of the unit, plotted or not, paired as the Spine / shaft page pairs them."""
        roles = [self._role(r) for r in self.rows]
        spines, shafts = ([i for i, r in enumerate(roles) if r == role] for role in ROLES)
        pairs = pair_spines(spines, shafts, self.row_positions(self.rows), self.row_partners(self.rows))
        return [(self.rows[k], self.rows[j]) for k, j in pairs]

    def _forget_row(self, row) -> None:
        """Take a deleted drawn ROI out of the window and the domain file."""
        name = role_key(row)
        if name in self.pairs:
            self.set_pair(row, None)
        for spine in [r for r in self.rows if self.pairs.get(role_key(r)) == name]:
            self.set_pair(spine, None)
        if self.rejected.pop(name, None):
            write_rejected(self.path, self.unit, name, [])
        self.rows = [r for r in self.rows if r is not row]
        self.picked = self.picked - {row.key}

    def row_positions(self, rows) -> np.ndarray:
        """Each row's middle in um, ``(n_rows, 3)``: a line's or a drawn ROI's, a group's mean over its lines; NaN for a row with no position."""
        lines = self._roi_rows()
        out = np.full((len(rows), 3), np.nan)
        for i, row in enumerate(rows):
            if "center_um" in (row.extra or {}):
                out[i] = row.extra["center_um"]
                continue
            ends = [lines[k].extra for k in self._row_lines(row) if "start_um" in (lines[k].extra or {})]
            if ends:
                out[i] = np.mean([(np.asarray(e["start_um"]) + np.asarray(e["end_um"])) / 2 for e in ends], axis=0)
        return out

    def row_distances(self, rows) -> np.ndarray:
        """Each two rows' distance along the traced dendrite in um, ``(n_rows, n_rows)``: the mean over their lines on the cell; NaN without a trace."""
        out = np.full((len(rows), len(rows)), np.nan)
        if self.soma_tree is None:
            return out
        points = [
            [self.soma_um[k][2] for k in self._outline_keys(row) if k in self.soma_um and self.soma_um[k][1] <= MAX_GAP_UM]
            for row in rows
        ]
        for i in range(len(rows)):
            for j in range(len(rows)):
                if points[i] and points[j]:
                    out[i, j] = np.mean([along_between(self.soma_tree, a, b) for a in points[i] for b in points[j]])
        return out

    def _groups(self) -> list:
        """The rows that are groups of the unit's lines."""
        return [r for r in self.rows if r.source == DOMAIN_SOURCE]

    def _row_lines(self, row) -> list[int]:
        """The unit's lines ``row`` is made of: its own, or its group's."""
        extra = row.extra or {}
        if row.source == DOMAIN_SOURCE:
            return list(extra["lines"])
        return [extra["line"]] if "line" in extra else []

    def _outline_keys(self, row) -> list:
        """What the row's outlines are known by on the pictures: its lines, a drawn ROI's own row key."""
        return [row.key] if row.source == "drawn" else self._row_lines(row)

    def _block_line(self) -> str:
        """The unit's block in the domain file: its start and what changed there."""
        found = find_domains(self.path)
        if found is None:
            return ""
        book = DomainFile.read(found)
        scans = [u["key"].rsplit("_", 1)[-1] for u in self.units]
        start = book.block_start(self.unit.rsplit("_", 1)[-1], scans)
        if start is None:
            return ""
        changed = ", ".join(book.scan_labels.get(start, []))
        return f"block from MUnit_{start}" + (f": {changed}" if changed else "")

    def _picked_rows(self) -> list:
        return [r for r in self.rows if r.key in self.picked]

    def _schedule(self) -> None:
        """Process every picked row not yet shown as the current view says."""
        key = repr(self.view)
        if key != self._view_key:
            self._view_key = key
            self.process_error = ""
        if self.process_error:
            return
        for row in self._picked_rows():
            have = self._results.get(row.key)
            if (have is not None and have.view == key) or row.key in self._pending:
                continue
            self._pending[row.key] = self._worker.submit(
                compute_row, row, copy.deepcopy(self.view), key
            )

    def _color(self, row, theme: str = "dark") -> str:
        palette = COLORS[theme]
        return palette[self.rows.index(row) % len(palette)]

    def _row_rgb(self, row) -> tuple[float, float, float]:
        return rgb(self._color(row))

    def _y_unit(self) -> str:
        return KIND_UNITS[self.view.kind]

    def update(self) -> None:
        """One frame's bookkeeping, before any panel draws."""
        self.frames += 1
        if self.max_frames is not None and self.frames >= self.max_frames:
            hello_imgui.get_runner_params().app_shall_exit = True
        self.hovered_lines, self._hovering = frozenset(self._hovering), set()
        self.hovered_row, self._hovered_next = self._hovered_next, None
        self._poll()
        if self.playing:
            now = time.perf_counter()
            step = (now - self._played_at) * self.play_speed
            self._played_at = now
            x0, x1 = self.x_view
            if self._movie_on():
                self.cursor += step
                if self.cursor >= self.duration[1]:
                    self.cursor, self.playing = self.duration[1], False
                self._show_time(self.cursor)
                step = 0.0
            elif x1 + step >= self.duration[1]:
                step, self.playing = self.duration[1] - x1, False
            if step:
                self._set_x = (x0 + step, x1 + step)
        if self._dialog is not None and self._dialog.ready():
            picked = self._dialog.result()
            self._dialog = None
            if picked:
                self.unit = None
                self.open(picked[0])
        if self.rows:
            self._schedule()
            self._schedule_readouts()
            self._keys()
        if self.summary:
            self._step_summary()
        if not self.served:
            self.show_image = self._draw_floating(
                PANEL_IMAGE, self.show_image, IMAGE_SIZE, self._draw_image
            )
            if self.rows:
                self.show_scan = self._draw_floating(
                    PANEL_SCAN, self.show_scan, SCAN_SIZE, self._draw_scan, low=True
                )
        self.show_preview = self._draw_floating(
            PANEL_PREVIEW, self.show_preview, PREVIEW_SIZE, self._draw_preview
        )

    def _step_summary(self) -> None:
        """Advance ``--summary`` by one frame: open each unit in turn (all that
        ran their planned length, or ``--unit``), wait for its read-outs and
        picture to settle, write its sheet, and close the window after the last unit.
        """
        if self._listing is not None or self._loading is not None or self._exporting is not None:
            return
        if self._summary_todo is None:
            self._summary_todo = []
            if self.error:
                self.summary_done.append((str(self.path), self.error))
            for u in [] if self.error else self.units:
                if self.unit not in (None, u["key"]):
                    continue
                if self.unit is None and u["planned_s"] and u["duration_s"] < SUMMARY_COMPLETE * u["planned_s"]:
                    self.summary_done.append((u["key"], f"skipped: stopped at {u['duration_s']:.1f} of {u['planned_s']:g} s"))
                    continue
                self._summary_todo.append(u["key"])
        if self._summary_unit is None:
            if not self._summary_todo:
                hello_imgui.get_runner_params().app_shall_exit = True
                return
            self._summary_unit = self._summary_todo.pop(0)
            self.error = self.readout_error = self.status = ""
            if self.unit != self._summary_unit or not self.rows:
                self.choose(self._summary_unit)
            return
        message = self.error or self.readout_error or self.process_error or ("" if self.rows else "no rows")
        if not message and self.status.startswith("wrote"):
            message = self.status
        if not message:
            settled = (
                self.readouts is not None
                and self._reading is None
                and not self._pending
                and self._morph_picture is None
                and self._morph_stacks is None
                and self._morph_project is None
                and self._soma_job is None
                and (self._morph_on is not None or not self.morph_images)
            )
            if settled:
                self._exporting = self._worker.submit(write_summary, *self.summary_job())
            return
        self.summary_done.append((self._summary_unit, message))
        logger.info(f"{self._summary_unit}: {message}")
        self._summary_unit = None

    def _summary_rows(self) -> None:
        """Plot the unit's domain rows (else the rows the window opens with),
        as ``SUMMARY_KIND`` when every one has it, with events and the picture on.
        """
        domains = {r.key for r in self.rows if r.source == DOMAIN_SOURCE}
        self.picked = domains or self.picked
        picked = self._picked_rows()
        self.view.kind = SUMMARY_KIND if all(SUMMARY_KIND in r.kinds for r in picked) else TraceView().kind
        self.show_events = self.show_image = True

    def _movie_on(self) -> bool:
        return self.show_scan and self.scan_movie and self.cursor is not None

    def _show_time(self, t: float) -> None:
        """Move the time in view, as wide as it is, only when ``t`` is outside it: a page on when it left at the end, else around it."""
        x0, x1 = self.x_view if self._set_x is None else self._set_x
        if x0 <= t <= x1:
            return
        width = x1 - x0
        start = t if x1 < t < x1 + width else t - width / 2
        start = min(max(start, self.duration[0]), max(self.duration[1] - width, self.duration[0]))
        self._set_x = (start, start + width)

    def toggle_play(self) -> None:
        """Play the movie at the cursor while it is on, else scroll the traces; from the start once at the end."""
        self.playing, self._played_at = not self.playing, time.perf_counter()
        if not self.playing:
            return
        x0, x1 = self.x_view
        if self._movie_on():
            if self.cursor >= self.duration[1]:
                self.cursor = self.duration[0]
        elif x1 >= self.duration[1]:
            self._set_x = (self.duration[0], self.duration[0] + x1 - x0)

    def _draw_floating(self, label: str, shown: bool, size, draw, low: bool = False) -> bool:
        """A window that opens floating, at the top right or (``low``) the
        bottom right, and docks where it is dragged; returns whether it is still open.
        """
        if not shown:
            return False
        work = imgui.get_main_viewport()
        corner = imgui.ImVec2(
            work.work_pos.x + work.work_size.x - FLOAT_MARGIN,
            work.work_pos.y + (work.work_size.y - FLOAT_MARGIN if low else FLOAT_MARGIN),
        )
        imgui.set_next_window_pos(
            corner, imgui.Cond_.first_use_ever, imgui.ImVec2(1.0, 1.0 if low else 0.0)
        )
        imgui.set_next_window_size(imgui.ImVec2(*size), imgui.Cond_.first_use_ever)
        imgui.set_next_window_bg_alpha(1.0)
        expanded, shown = imgui.begin(label, True)
        if expanded:
            draw()
        imgui.end()
        return bool(shown)

    def side_shown(self) -> bool:
        if self.served:
            return self._side
        docking = hello_imgui.get_runner_params().docking_params
        return any(docking.dockable_window_of_name(p).is_visible for p in SIDE_PANELS)

    def show_side(self, shown: bool) -> None:
        """Collapse the ROIs and Settings panels so the plots take the whole
        window, or bring them back to where they were docked.
        """
        if self.served:
            self._side = shown
            return
        docking = hello_imgui.get_runner_params().docking_params
        for label in SIDE_PANELS:
            docking.dockable_window_of_name(label).is_visible = shown

    def _draw_view_menu(self) -> None:
        if not imgui.begin_menu("View"):
            return
        _, self.show_image = imgui.menu_item(PANEL_IMAGE, "m", self.show_image)
        _, self.show_scan = imgui.menu_item(PANEL_SCAN, "p", self.show_scan)
        _, self.show_preview = imgui.menu_item(PANEL_PREVIEW, "", self.show_preview)
        if self.served:
            imgui.end_menu()
            return
        docking = hello_imgui.get_runner_params().docking_params
        for label in DOCKED_PANELS:
            window = docking.dockable_window_of_name(label)
            _, window.is_visible = imgui.menu_item(label, "", window.is_visible)
        imgui.separator()
        if imgui.menu_item("Restore default layout", "", False)[0]:
            docking.layout_reset = True
            for label in DOCKED_PANELS:
                docking.dockable_window_of_name(label).is_visible = True
        imgui.end_menu()

    def _draw_app_menu(self) -> None:
        if imgui.menu_item("Open .mesc", "", False)[0]:
            self._dialog = pfd.open_file(
                "Open a .mesc",
                str(self.path.parent if self.path else Path.home()),
                ["MESc", "*.mesc"],
            )

    def _draw_menu_bar(self) -> None:
        self._draw_view_menu()
        shown = self.side_shown()
        if imgui.menu_item("Hide panels" if shown else "Show panels", "", False)[0]:
            self.show_side(not shown)
        imgui.set_item_tooltip("Collapse or bring back ROIs and Settings (s)")
        if self.path is not None:
            imgui.text_disabled(self.path.name)
        if self.units and self.rows:
            keys = [u["key"] for u in self.units]
            imgui.set_next_item_width(hello_imgui.em_size(9))
            index = keys.index(self.unit) if self.unit in keys else 0
            changed, index = imgui.combo(
                "##unit", index, [k.rsplit("/", 1)[-1] for k in keys]
            )
            if changed:
                self.choose(keys[index])
            n_channels = int(self._unit_info().get("nchannels") or 1)
            imgui.set_next_item_width(hello_imgui.em_size(4))
            changed, c = imgui.combo(
                "channel##ch", self.channel, [str(c) for c in range(n_channels)]
            )
            if changed:
                self.choose(self.unit, c)
            changed, self.registered = imgui.checkbox("registered", self.registered)
            if imgui.is_item_hovered():
                imgui.set_tooltip("Read the unit through its registration files, when it has any.")
            if changed:
                self.choose(self.unit)

    def _draw_status(self) -> None:
        if self.error:
            imgui.text_colored(ERROR, self.error)
        else:
            imgui.text_disabled(self.status)
        if self.block and self.rows:
            imgui.same_line()
            imgui.text(self.block)

    def _draw_center(self) -> None:
        if self.path is None:
            self._draw_open()
        elif self.rows:
            self._draw_pages()
        elif self._loading is not None:
            done, total = self.progress
            imgui.text(f"Reading the ROIs of {self.unit} (channel {self.channel})")
            imgui.progress_bar(
                done / total if total else 0.0,
                imgui.ImVec2(400, 0),
                f"ROI {done}/{total}" if total else "",
            )
        else:
            self._draw_units()

    def _draw_open(self) -> None:
        imgui.text("File > Open .mesc plots the ROIs of one of a file's units.")

    def _draw_units(self) -> None:
        if self._listing is not None:
            imgui.text_disabled(f"reading {self.path.name}...")
            return
        if not self.units:
            imgui.text_disabled(f"{self.path.name} has no units with ROIs to trace.")
            return
        imgui.text("Pick a unit")
        flags = (
            imgui.TableFlags_.row_bg
            | imgui.TableFlags_.borders_inner_h
            | imgui.TableFlags_.sizing_fixed_fit
        )
        if not imgui.begin_table("##units", 6, flags):
            return
        for name in ("unit", "ROIs", "layout", "rate (Hz)", "length (s)", "comment"):
            imgui.table_setup_column(name)
        imgui.table_headers_row()
        for u in self.units:
            imgui.table_next_row()
            imgui.table_next_column()
            if imgui.selectable(
                f"{u['key'].rsplit('/', 1)[-1]}##{u['key']}",
                False,
                imgui.SelectableFlags_.span_all_columns,
            )[0]:
                self.choose(u["key"])
            for value in (
                u.get("nrois"),
                u.get("kind"),
                f"{u['fs']:.0f}" if u.get("fs") else "",
                f"{u['duration_s']:.1f}" if u.get("duration_s") else "",
                u.get("comment") or "",
            ):
                imgui.table_next_column()
                imgui.text(str(value))
        imgui.end_table()

    def _keys(self) -> None:
        if imgui.get_io().want_text_input:
            return
        if imgui.is_key_pressed(imgui.Key.w, False):
            self.add_window(*self.x_view)
        if imgui.is_key_pressed(imgui.Key.f, False):
            self._set_x = self.duration
        if imgui.is_key_pressed(imgui.Key.s, False):
            self.show_side(not self.side_shown())
        if imgui.is_key_pressed(imgui.Key.m, False):
            self.show_image = not self.show_image
        if imgui.is_key_pressed(imgui.Key.p, False):
            self.show_scan = not self.show_scan
        if self.scan_points is not None:
            self._scan_keys()
        if imgui.is_key_pressed(imgui.Key.d, False):
            self.start_drawing()
        row = next((r for r in self.rows if r.key == self.hovered_row), None)
        for key, role in ((imgui.Key._1, "spine"), (imgui.Key._2, "shaft"), (imgui.Key._0, "")):
            if row is not None and imgui.is_key_pressed(key, False):
                self.write(self.set_role, row, role)
        self._event_keys()

    def _draw_settings(self) -> None:
        if not self.rows:
            return
        if not imgui.begin_tab_bar("##settings"):
            return
        for label, draw in (
            ("Processing", self._draw_processing),
            ("Read-outs", self._draw_readout_settings),
            ("Windows", self._draw_windows),
            ("Export", self._draw_export),
        ):
            if imgui.begin_tab_item(label)[0]:
                imgui.push_item_width(-hello_imgui.em_size(LABEL_EM))
                draw()
                imgui.pop_item_width()
                imgui.end_tab_item()
        imgui.end_tab_bar()

    def _shown_rows(self) -> list:
        """The rows the ROI table lists: those the filter keeps, as sorted."""
        needle = self.roi_filter.lower()
        rows = [r for r in self.rows if needle in f"{r.name} {r.source}".lower()]
        if self.roi_sort is None:
            return rows
        column, ascending = self.roi_sort
        keys = (natural_key, row_length, self._soma_sort_key, self._route_sort_key, self._role, row_source)
        return sorted(rows, key=keys[column], reverse=not ascending)

    def _soma_distance(self, row) -> float | None:
        """Distance from the soma along the trace: a line's own, a group's mean over its lines on the cell, None without one."""
        on_cell = [
            self.soma_um[k][0]
            for k in self._outline_keys(row)
            if k in self.soma_um and self.soma_um[k][1] <= MAX_GAP_UM
        ]
        return float(np.mean(on_cell)) if on_cell else None

    def _soma_sort_key(self, row) -> float:
        distance = self._soma_distance(row)
        return np.inf if distance is None else distance

    def _route_distance(self, row) -> float | None:
        """Length of the ridge route from the soma: a line's own, a group's mean over its lines, None without one."""
        routes = [self.route_um[k] for k in self._outline_keys(row) if k in self.route_um]
        return float(np.mean(routes)) if routes else None

    def _route_sort_key(self, row) -> float:
        distance = self._route_distance(row)
        return np.inf if distance is None else distance

    def _role(self, row) -> str:
        """A drawn ROI's class when it is spine or shaft, else the role in the domain file (4.1 kept a drawn ROI's there, under its name)."""
        if row.source == "drawn":
            return row.extra["class"] if row.extra["class"] in ROLES else self.roles.get(row.extra["note"], "")
        return self.roles.get(role_key(row), "")

    def _outline_rgb(self, row) -> tuple[float, float, float]:
        """The color a row's outline is drawn in: its role's, or its trace's."""
        return rgb(ROLE_COLORS[self._role(row)]) if self.color_by_role else self._row_rgb(row)

    def _row_text(self, row) -> str:
        """What a hovered drawn ROI's tooltip says."""
        partner = next((shaft.name for spine, shaft in self.role_pairs() if spine is row), None)
        role = self._role(row)
        parts = [row.name, "" if role in row.name else role, f"paired with {partner}" if partner else ""]
        return ", ".join(p for p in parts if p)

    def save_distances(self) -> Path:
        """Write the ROI table's soma distances, a row per group and per line,
        to ``<stem>_<unit>_soma_distances.csv`` in the unit's ROI folder.
        """
        path = roi_folder(self.path, tag=unit_tag(self.unit)) / (
            f"{Path(self.path).stem}_{unit_tag(self.unit)}_soma_distances.csv"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["roi", "kind", "lines", "length_um", "soma_um", "route_um", "role"])
            for row in [*self._groups(), *self._roi_rows().values(), *(r for r in self.rows if r.source == "drawn")]:
                values = ((row.extra or {}).get("length_um"), self._soma_distance(row), self._route_distance(row))
                out.writerow(
                    [
                        row.name,
                        {DOMAIN_SOURCE: "group", "drawn": "drawn"}.get(row.source, "line"),
                        " ".join(str(k) for k in self._row_lines(row)),
                        *("" if v is None or not np.isfinite(v) else f"{v:.1f}" for v in values),
                        self._role(row),
                    ]
                )
        self.status = f"wrote {path}"
        return path

    def _draw_rois(self) -> None:
        if not self.rows:
            imgui.text_disabled("no unit open")
            return
        shown = self._shown_rows()
        if imgui.small_button("draw"):
            self.start_drawing()
        imgui.set_item_tooltip("Outline spines and shafts on the scan's own pixels (d).")
        imgui.same_line()
        if imgui.small_button("all"):
            self.picked |= {r.key for r in shown}
        imgui.same_line()
        if imgui.small_button("none"):
            self.picked -= {r.key for r in shown}
        imgui.same_line()
        imgui.set_next_item_width(-imgui.FLT_MIN)
        _, self.roi_filter = imgui.input_text_with_hint(
            "##filter", "filter", self.roi_filter
        )
        if self.soma_um or self.route_um:
            if imgui.small_button("save distances"):
                self.write(self.save_distances)
            imgui.set_item_tooltip("soma (um) and route (um) of every group and line, as CSV in the unit's ROI folder")
            imgui.same_line()
        if self.soma_stack is not None:
            if imgui.small_button("edit trace"):
                stack = self.soma_stack.stack
                launch_window(
                    "mbo_utilities.cli",
                    ["stack-annotate", str(stack.filenames[0]), "--unit", stack.unit_key]
                    + ["--scan", self._morph_arr.unit_key, "--scan-file", str(self.path)],
                    "stack_annotate",
                )
            imgui.set_item_tooltip("Open the Z-stack's trace in mbo stack-annotate; soma distances follow each Save trace.")
            if self.soma_note:
                imgui.same_line()
                imgui.text_disabled(self.soma_note)
                imgui.set_item_tooltip(self.soma_note)
        flags = (
            imgui.TableFlags_.row_bg
            | imgui.TableFlags_.scroll_y
            | imgui.TableFlags_.sortable
            | imgui.TableFlags_.sort_tristate
        )
        if not imgui.begin_table("##rois", 6, flags):
            return
        imgui.table_setup_scroll_freeze(0, 1)
        imgui.table_setup_column("ROI", imgui.TableColumnFlags_.width_stretch)
        imgui.table_setup_column("um", imgui.TableColumnFlags_.width_fixed)
        # the names need the room until there is a distance to show
        for name, found in (("soma (um)", self.soma_um), ("route (um)", self.route_um)):
            hidden = 0 if found else imgui.TableColumnFlags_.disabled
            imgui.table_setup_column(name, imgui.TableColumnFlags_.width_fixed | hidden)
        imgui.table_setup_column("role", imgui.TableColumnFlags_.width_fixed)
        imgui.table_setup_column("source", imgui.TableColumnFlags_.width_fixed)
        imgui.table_headers_row()
        specs = imgui.table_get_sort_specs()
        if specs is not None and specs.specs_dirty:
            self.roi_sort = None
            if specs.specs_count > 0:
                self.roi_sort = (
                    int(specs.specs.column_index),
                    specs.specs.sort_direction == imgui.SortDirection.ascending,
                )
            specs.specs_dirty = False
        groups = self._groups()
        if not groups or self.roi_sort is not None or self.roi_filter:
            for row in shown:
                self._draw_roi_row(row, "")
            imgui.end_table()
            return
        lines, grouped = self._roi_rows(), set()
        for group in groups:
            grouped.update(group.extra["lines"])
            if self._draw_roi_row(group, "", parent=True):
                for k in group.extra["lines"]:
                    if k in lines:
                        self._draw_roi_row(lines[k], f"{group.name}/")
                imgui.tree_pop()
        loose = [row for k, row in lines.items() if k not in grouped]
        if loose:
            imgui.table_next_row()
            imgui.table_next_column()
            if imgui.tree_node_ex("ungrouped", imgui.TreeNodeFlags_.default_open):
                for row in loose:
                    self._draw_roi_row(row, "ungrouped/")
                imgui.tree_pop()
        for row in self.rows:
            if row not in groups and "line" not in (row.extra or {}):
                self._draw_roi_row(row, "")
        imgui.end_table()

    def _draw_roi_row(self, row, scope: str, parent: bool = False) -> bool:
        """One row of the ROI table; ``scope`` tells a line listed under several groups apart. A ``parent`` row opens a tree node and returns whether it is open."""
        imgui.table_next_row()
        lines = self._outline_keys(row)
        if self.hovered_lines.intersection(lines):
            imgui.table_set_bg_color(imgui.TableBgTarget_.row_bg0, imgui.get_color_u32(imgui.Col_.header_hovered))
        imgui.table_next_column()
        opened = False
        if parent:
            opened = imgui.tree_node_ex(f"##open{row.key}", imgui.TreeNodeFlags_.default_open)
            imgui.same_line()
        swatch = imgui.get_font_size()
        r, g, b = rgb(self._color(row))
        imgui.color_button(
            f"##c{scope}{row.key}",
            imgui.ImVec4(r, g, b, 1.0),
            imgui.ColorEditFlags_.no_tooltip,
            imgui.ImVec2(swatch, swatch),
        )
        imgui.same_line()
        changed, on = imgui.checkbox(f"{row.name}##{scope}{row.key}", row.key in self.picked)
        if changed:
            self.picked = (self.picked | {row.key}) if on else (self.picked - {row.key})
        if imgui.is_item_hovered():
            self._hovering.update(lines)
            self._hovered_next = row.key
        if row.source == "drawn" and imgui.begin_popup_context_item(f"##role{scope}{row.key}"):
            if imgui.is_window_appearing():
                self._menu_name = row.extra["note"]
            self._draw_role_menu(row)
            imgui.end_popup()
        if imgui.is_item_hovered() and "length_um" in (row.extra or {}):
            e = row.extra
            imgui.set_tooltip(
                f"{e.get('length_um', 0):.1f} um long, a sample every "
                f"{e.get('sample_um', 0):.2f} um; right-click for its role and groups"
            )
        if imgui.is_item_hovered() and row.source == DOMAIN_SOURCE:
            members = ", ".join(f"ROI {k}" for k in row.extra["lines"])
            imgui.set_tooltip(f"mean of every pixel of {members}")
        if "line" in (row.extra or {}) and imgui.begin_popup_context_item(f"##groups{scope}{row.key}"):
            self._draw_role_menu(row)
            imgui.separator()
            self._draw_group_menu(row.extra["line"])
            imgui.end_popup()
        imgui.table_next_column()
        if "length_um" in (row.extra or {}):
            imgui.text(f"{row.extra['length_um']:.0f}")
        imgui.table_next_column()
        distance = self._soma_distance(row)
        if distance is not None:
            imgui.text(f"{distance:.0f}")
            imgui.set_item_tooltip("along the trace saved in mbo stack-annotate, from the soma marked there")
        elif self.soma_um.keys() & set(lines):
            imgui.text_disabled("off cell")
            gaps = ", ".join(f"{self.soma_um[k][1]:.0f}" for k in lines if k in self.soma_um)
            imgui.set_item_tooltip(f"{gaps} um from the traced cell: edit the trace in mbo stack-annotate")
        imgui.table_next_column()
        route = self._route_distance(row)
        if route is not None:
            imgui.text(f"{route:.0f}")
            imgui.set_item_tooltip("cheapest route from the soma through the Z-stack's ridge filter, as SNT traces")
        imgui.table_next_column()
        options = ("", *ROLES)
        role = self._role(row)
        imgui.set_next_item_width(hello_imgui.em_size(4.5))
        changed, i = imgui.combo(f"##role{scope}{row.key}", options.index(role), list(options))
        if changed:
            self.write(self.set_role, row, options[i])
        imgui.set_item_tooltip("Spine or shaft: the Events and Spine / shaft pages call events by it. 1 and 2 over a row or an outline set it, 0 clears it.")
        imgui.table_next_column()
        if "denoised_lines" in (row.extra or {}):
            imgui.text_colored(ERROR, "rerun")
            of = ", ".join(f"ROI {k}" for k in row.extra["denoised_lines"])
            imgui.set_item_tooltip(f"its denoised trace is of {of}: rerun vnoiser")
        else:
            imgui.text_disabled(row_source(row))
        return opened

    def _draw_group_menu(self, line: int) -> None:
        """The groups of one line, each a tick that puts the line in or takes it out, and a box that starts a new group with it."""
        for group in self._groups():
            inside = line in group.extra["lines"]
            if imgui.menu_item(group.name, "", inside)[0]:
                self.write(self.set_group, group.name, line, not inside)
        imgui.separator()
        imgui.set_next_item_width(hello_imgui.em_size(9))
        entered, self._new_group = imgui.input_text_with_hint(
            "##new_group", "new group", self._new_group, imgui.InputTextFlags_.enter_returns_true
        )
        if entered and self._new_group.strip():
            self.write(self.set_group, self._new_group.strip(), line, True)
            self._new_group = ""
            imgui.close_current_popup()

    def _draw_image(self) -> None:
        if self.path is None or self.unit is None:
            return
        self._draw_morphology()

    def _draw_pages(self) -> None:
        if not imgui.begin_tab_bar("##pages_bar"):
            return
        for page, draw, read_out in (
            (PAGES[0], self._draw_traces, False),
            (PAGES[1], self._draw_spectrum, True),
            (PAGES[2], self._draw_correlation, True),
            (PAGES[3], self._draw_triggered, True),
            (PAGES[4], self._draw_events, True),
            (PAGES[5], self._draw_spine_shaft, True),
        ):
            flags = imgui.TabItemFlags_.none
            if page == self._set_page:
                flags = imgui.TabItemFlags_.set_selected
            if imgui.begin_tab_item(page, None, flags)[0]:
                self.page = page
                if not self._picked_rows():
                    imgui.text_disabled("Tick ROIs on the left to plot them.")
                elif read_out:
                    with plot_style(grid=True):
                        self._draw_readout_page(draw)
                else:
                    draw()
                imgui.end_tab_item()
        self._set_page = None
        imgui.end_tab_bar()

    def _draw_traces(self) -> None:
        picked = self._picked_rows()
        if imgui.button("Pause" if self.playing else "Play"):
            self.toggle_play()
        imgui.set_item_tooltip("Scroll the traces through the recording at the speed beside it, or play the Scan panel's movie while it is on.")
        imgui.same_line()
        imgui.set_next_item_width(hello_imgui.em_size(5))
        _, speed = imgui.input_float("s / s", self.play_speed, 0.0, 0.0, "%g")
        self.play_speed = max(speed, 1e-3)
        imgui.set_item_tooltip("Seconds of recording per second of playback.")
        imgui.same_line()
        changed, self.hold_y = imgui.checkbox("hold y", self.hold_y)
        if changed:
            self._held.clear()
        imgui.set_item_tooltip("Fix each row's y range to its whole recording instead of fitting it to the time in view.")
        self._draw_event_review()
        with plot_style(grid=True):
            self._draw_overview(picked[0])
            height = max(
                len(picked) * self.row_height, imgui.get_content_region_avail().y
            )
            with imgui_ctx.begin_child("##rows_scroll", imgui.ImVec2(0, 0)):
                width = imgui.get_content_region_avail().x
                self._draw_row_handles(len(picked), height, width)
                self._draw_rows(picked, height, width)

    def _draw_overview(self, row) -> None:
        """The whole recording of the first plotted ROI, the windows shaded
        and the view as a box: drag it to pan, its edges to resize, click
        elsewhere to jump.
        """
        result = self._results.get(row.key)
        flags = (
            implot.Flags_.no_title | implot.Flags_.no_legend | implot.Flags_.no_menus
        )
        if not implot.begin_plot(
            "##overview", imgui.ImVec2(-1, OVERVIEW_HEIGHT), flags
        ):
            return
        implot.setup_axes(
            "", "", implot.AxisFlags_.lock, X_AXIS_HIDDEN | implot.AxisFlags_.lock
        )
        implot.setup_axis_limits(implot.ImAxis_.x1, *self.duration, implot.Cond_.always)
        lo, hi = 0.0, 1.0
        if result is not None:
            lo, hi = (float(v) for v in np.nanpercentile(result.shown, (0.1, 99.9)))
            implot.setup_axis_limits(implot.ImAxis_.y1, lo, hi, implot.Cond_.always)
            x, y = result.pyramid.view(
                *self.duration, int(imgui.get_content_region_avail().x)
            )
            line(
                "##overview_line",
                y,
                x=x,
                color=rgb(self._color(row)),
                alpha=0.8,
                legend=False,
            )
        for i, window in enumerate(self.windows):
            spec = implot.Spec(
                fill_color=vec4(WINDOW_RGB, 0.35 if i == self.active else 0.15),
                flags=implot.ItemFlags_.no_legend,
            )
            implot.plot_shaded(
                f"##w{i}",
                np.array([window["start"], window["stop"]], np.float64),
                np.array([lo, lo], np.float64),
                np.array([hi, hi], np.float64),
                spec,
            )
        x0, x1 = self.x_view
        moved, nx0, _, nx1, _, _clicked, _hovered, held = implot.drag_rect(
            0, x0, lo, x1, hi, imgui.ImVec4(1, 1, 1, 0.9), 0, False, False, False
        )
        if moved:
            self._set_x = (min(nx0, nx1), max(nx0, nx1))
        elif (
            implot.is_plot_hovered()
            and imgui.is_mouse_clicked(imgui.MouseButton_.left)
            and not held
        ):
            mouse = implot.get_plot_mouse_pos().x
            width = x1 - x0
            self._set_x = (mouse - width / 2, mouse + width / 2)
        implot.end_plot()

    def _draw_row_handles(self, n: int, height: float, width: float) -> None:
        """A grab strip on the lower border of every row: dragging it sets the
        height of all rows.
        """
        origin = imgui.get_cursor_screen_pos()
        pitch = height / n
        for k in range(1, n + 1):
            y = origin.y + min(k * pitch - ROW_HANDLE / 2, height - ROW_HANDLE)
            imgui.set_cursor_screen_pos(imgui.ImVec2(origin.x, y))
            ## NOTE: submitted before the plots so the strip, not the plot under it, takes the hover
            imgui.invisible_button(f"##row_height{k}", imgui.ImVec2(width, ROW_HANDLE))
            if imgui.is_item_hovered() or imgui.is_item_active():
                imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ns)
            if imgui.is_item_active():
                dragged = pitch + imgui.get_io().mouse_delta.y / k
                self.row_height = max(dragged, MIN_ROW_HEIGHT)
        imgui.set_cursor_screen_pos(origin)

    def _draw_rows(self, picked, height: float, width: float) -> None:
        """One plot per ROI on a shared time axis, each fitting its own y to
        what is in view; the bottom one carries the time axis.
        """
        flags = implot.SubplotFlags_.link_all_x | implot.SubplotFlags_.no_title
        flags |= implot.SubplotFlags_.no_legend | implot.SubplotFlags_.no_resize
        columns = int(width)
        ## NOTE: implot puts the linked time axis back to 0 to 1 when the number of rows changes
        if len(picked) != self._rows_drawn and self._set_x is None:
            self._set_x = self.x_view
        self._rows_drawn = len(picked)
        with subplots("##rows", len(picked), 1, height=height, flags=flags) as ok:
            if not ok:
                return
            for k, row in enumerate(picked):
                self._draw_row(row, k == 0, k == len(picked) - 1, columns)
        self._set_x = None

    def _draw_row(self, row, first: bool, last: bool, columns: int) -> None:
        if not implot.begin_plot(
            f"##row{row.key}", imgui.ImVec2(-1, 0), implot.Flags_.no_title
        ):
            return
        implot.setup_axes(
            "time (s)" if last else "",
            f"{row.name} ({self._y_unit()})",
            implot.AxisFlags_.none if last else X_AXIS_HIDDEN,
            implot.AxisFlags_.none if self.hold_y else implot.AxisFlags_.auto_fit | implot.AxisFlags_.range_fit,
        )
        if self._set_x is not None:
            implot.setup_axis_limits(
                implot.ImAxis_.x1, *self._set_x, implot.Cond_.always
            )
        result = self._results.get(row.key)
        if self.hold_y and result is not None and (row.key, result.view) not in self._held:
            lo, hi = (float(v) for v in np.nanpercentile(result.shown, (0.1, 99.9)))
            implot.setup_axis_limits(implot.ImAxis_.y1, lo, hi, implot.Cond_.always)
            self._held.add((row.key, result.view))
        limits = implot.get_plot_limits()
        x0, x1 = limits.x.min, limits.x.max
        if first:
            self.x_view = (x0, x1)
        if result is not None:
            if result.pyramid_under is not None and self.show_under:
                x, y = result.pyramid_under.view(x0, x1, columns)
                line("##under", y, x=x, color=UNDER_RGB, legend=False)
            x, y = result.pyramid.view(x0, x1, columns)
            line(f"{row.name}", y, x=x, color=rgb(self._color(row)), legend=False)
            self._draw_event_marks(row, x0, x1)
            self._draw_cursor(row)
            if result.view != self._view_key:
                implot.annotation(
                    x0,
                    limits.y.max,
                    vec4(WINDOW_RGB),
                    imgui.ImVec2(4, 4),
                    True,
                    "updating",
                )
        else:
            implot.annotation(
                x0, 0.0, vec4(WINDOW_RGB), imgui.ImVec2(4, 0), True, "processing"
            )
        for i, window in enumerate(self.windows):
            spec = implot.Spec(
                fill_color=vec4(WINDOW_RGB, 0.18 if i == self.active else 0.07),
                flags=implot.ItemFlags_.no_legend | implot.ItemFlags_.no_fit,
            )
            implot.plot_shaded(
                f"##w{i}",
                np.array([window["start"], window["stop"]], np.float64),
                np.array([limits.y.min] * 2, np.float64),
                np.array([limits.y.max] * 2, np.float64),
                spec,
            )
        implot.end_plot()

    def _draw_processing(self) -> None:
        v, d, f = self.view, self.view.dff, self.view.filter
        _, value = imgui.input_float("trim start (s)", self.trim_s, 0.0, 0.0, "%g")
        self.trim_s = max(value, 0.0)
        if imgui.is_item_deactivated_after_edit():
            self.write(self.set_trim, self.trim_s)
        imgui.set_item_tooltip(
            "Seconds left off the start of this unit, here and in vnoiser."
        )
        if imgui.small_button("trim every unit"):
            self.write(self.set_trim, self.trim_s, every_unit=True)
        imgui.set_item_tooltip("Use this trim for every unit of the file.")
        imgui.separator()
        # a denoised kind only while a row on screen carries it
        kinds = [
            k for k in KINDS if "(" not in k or any(k in r.kinds for r in self.rows)
        ]
        if v.kind not in kinds:
            v.kind = denoised_source(v.kind)
        changed, i = imgui.combo(
            "kind", kinds.index(v.kind), [KINDS[k] for k in kinds]
        )
        if changed:
            v.kind = kinds[i]
        self._draw_vnoiser()
        if v.kind != "raw":
            methods = list(DFF_METHODS)
            changed, i = imgui.combo("baseline", methods.index(d.method), methods)
            if changed:
                d.method = methods[i]
            imgui.set_item_tooltip(
                "The estimate of F0 in dF/F = (F - F0) / F0."
            )
            for label, name in (
                ("window (s)", "window_s"),
                ("sigma (s)", "sigma_s"),
                ("percentile", "percentile"),
                ("gaussian (s)", "gaussian_s"),
            ):
                if self._dff_field_used(d.method, name):
                    _, value = imgui.input_float(
                        label, getattr(d, name), 0.0, 0.0, "%g"
                    )
                    setattr(d, name, max(value, 0.0))
            if d.method == "window":
                _, d.f0_start_s = imgui.input_float(
                    "F0 from (s)", d.f0_start_s, 0.0, 0.0, "%g"
                )
                _, d.f0_stop_s = imgui.input_float(
                    "F0 to (s)", d.f0_stop_s, 0.0, 0.0, "%g"
                )
        if v.kind == "zscore":
            _, value = imgui.input_float("slow drift (s)", d.slow_s, 0.0, 0.0, "%g")
            d.slow_s = max(value, 0.0)
            imgui.set_item_tooltip(
                "A Gaussian of this many seconds is taken off first; 0 keeps it."
            )
            noises = list(NOISE_ESTIMATES)
            changed, i = imgui.combo("noise", noises.index(d.noise), noises)
            if changed:
                d.noise = noises[i]
        _, v.invert = imgui.checkbox("invert", v.invert)
        imgui.set_item_tooltip(
            "Flip the trace about its mean before dF/F, for an indicator that dims with activity (JEDI, ASAP)."
        )
        imgui.same_line()
        _, v.flip = imgui.checkbox("flip", v.flip)
        imgui.set_item_tooltip("Negate what is shown.")
        imgui.separator_text("filter")
        changed, i = imgui.combo(
            "##filter", FILTERS.index(f.kind), [FILTER_LABELS[k] for k in FILTERS]
        )
        if changed:
            f.kind = FILTERS[i]
        if f.kind in ("highpass", "bandpass"):
            _, f.low_hz = imgui.input_float("low (Hz)", f.low_hz, 0.0, 0.0, "%g")
        if f.kind in ("lowpass", "bandpass"):
            _, f.high_hz = imgui.input_float("high (Hz)", f.high_hz, 0.0, 0.0, "%g")
        if f.kind in ("lowpass", "highpass", "bandpass"):
            _, order = imgui.input_int("order", f.order, 0, 0)
            f.order = min(max(order, 1), 8)
        if f.kind == "notch":
            _, f.notch_hz = imgui.input_float("line (Hz)", f.notch_hz, 0.0, 0.0, "%g")
            _, f.notch_q = imgui.input_float("Q", f.notch_q, 0.0, 0.0, "%g")
        if f.kind in ("gaussian", "mean"):
            _, value = imgui.input_float("width (ms)", f.width_ms, 0.0, 0.0, "%g")
            f.width_ms = max(value, 0.01)
        if f.kind != "none":
            _, self.show_under = imgui.checkbox("unfiltered in grey", self.show_under)
        if self.process_error:
            imgui.text_colored(ERROR, self.process_error)
        busy = len(self._pending)
        if busy:
            imgui.text_disabled(f"processing {busy} ROI{'s' if busy > 1 else ''}...")

    @staticmethod
    def _dff_field_used(method: str, name: str) -> bool:
        return {
            "window_s": method in ("maxmin", "rolling"),
            "sigma_s": method == "maxmin",
            "percentile": method in ("rolling", "percentile"),
            "gaussian_s": method == "gaussian",
        }[name]

    def add_window(self, start: float, stop: float) -> None:
        self.windows.append(
            {
                "name": f"w{len(self.windows) + 1}",
                "start": float(start),
                "stop": float(stop),
            }
        )
        self.active = len(self.windows) - 1

    def _draw_windows(self) -> None:
        if imgui.button("Add the view (w)"):
            self.add_window(*self.x_view)
        imgui.same_line()
        if imgui.button("Whole recording (f)"):
            self._set_x = self.duration
        imgui.text_disabled(f"view {self.x_view[0]:.3f} to {self.x_view[1]:.3f} s")
        remove = None
        style = imgui.get_style()
        fixed = (
            imgui.get_frame_height()
            + imgui.calc_text_size("x").x
            + 2 * style.frame_padding.x
            + 4 * style.item_spacing.x
        )
        field = (imgui.get_content_region_avail().x - fixed) / 3
        for i, window in enumerate(self.windows):
            imgui.push_id(i)
            if imgui.radio_button("##active", i == self.active):
                self.active = i
                self._set_x = (window["start"], window["stop"])
            imgui.same_line()
            imgui.set_next_item_width(field)
            _, window["name"] = imgui.input_text("##name", window["name"])
            imgui.same_line()
            imgui.set_next_item_width(field)
            _, window["start"] = imgui.input_float(
                "##start", window["start"], 0.0, 0.0, "%.3f"
            )
            imgui.same_line()
            imgui.set_next_item_width(field)
            _, window["stop"] = imgui.input_float(
                "##stop", window["stop"], 0.0, 0.0, "%.3f"
            )
            imgui.same_line()
            if imgui.small_button("x"):
                remove = i
            imgui.pop_id()
        if remove is not None:
            del self.windows[remove]
            self.active = min(self.active, len(self.windows) - 1)

    def _draw_vnoiser(self) -> None:
        """Run vnoiser on this unit's channel; its denoised traces become a kind of their own once it is done."""
        if not HAS_VNOISER:
            return
        running = self._vnoiser_pid is not None
        imgui.begin_disabled(running or self._scan_arr is None)
        if imgui.small_button("vnoiser running..." if running else "run vnoiser"):
            self.write(self.run_vnoiser)
        imgui.end_disabled()
        imgui.set_item_tooltip("Denoise every group, line and drawn ROI of this unit on this channel, with vnoiser's default settings. Tick invert first for an indicator that dims (ASAP, JEDI).")

    def run_vnoiser(self) -> None:
        """Start the vnoiser worker on this unit, with its results in the recording's ROI folder."""
        from mbo_utilities.gui.widgets.process_manager import get_process_manager
        from mbo_utilities.vnoiser.params import VnoiserSettings

        munit = self.unit.rsplit("/", 1)[-1]
        domains = vnoiser_domains(self.path, self._scan_arr)
        folder = roi_folder(self.path) / "vnoiser"
        settings = VnoiserSettings()
        ## NOTE: vnoiser flips the sign by default, for voltage indicators that dim; one that brightens must stay up
        settings.polarity = "flip_z" if self.view.invert else "none"
        self._vnoiser_pid = get_process_manager().spawn(
            task_type="vnoiser",
            args={
                "input_path": str(self.path),
                "reader_kwargs": {"unit": self.unit},
                "output_dir": str(folder),
                "units": [self.unit],
                "first_env": [scan_of(self.unit)],
                "domains": domains,
                "channel": self.channel,
                "registered": self.registered,
                "settings": settings.to_dict(),
            },
            description=f"vnoiser: {munit}, {len(domains)} domain(s)",
            output_path=str(folder),
        )
        if self._vnoiser_pid is None:
            self.error = "could not start vnoiser"
        else:
            self.status = f"vnoiser is running on {munit}"

    def _poll_vnoiser(self) -> None:
        """Once a second, read the rows again when the run this window started has finished."""
        if self._vnoiser_pid is None or time.monotonic() - self._vnoiser_polled < 1.0:
            return
        self._vnoiser_polled = time.monotonic()
        from mbo_utilities.gui.widgets.process_manager import get_process_manager

        manager = get_process_manager()
        manager.cleanup_finished()
        info = next((p for p in manager.get_running() if p.pid == self._vnoiser_pid), None)
        if info is not None and info.is_alive() and info.status == "running":
            return
        self._vnoiser_pid = None
        if info is None or info.status != "completed":
            self.error = f"vnoiser failed: {'' if info is None else info.status_message or info.status}"
        elif self.unit in (info.args or {}).get("units", ()):
            self.reload()

    def _draw_export(self) -> None:
        s = self.figure
        for label, name, fmt, low in (
            ("width (in)", "width_in", "%.1f", 1.0),
            ("row height (in)", "row_height_in", "%.2f", 0.2),
            ("font (pt)", "font_pt", "%.0f", 4.0),
            ("line (pt)", "line_pt", "%.2f", 0.1),
        ):
            _, value = imgui.input_float(label, getattr(s, name), 0.0, 0.0, fmt)
            setattr(s, name, max(value, low))
        _, bar = imgui.input_float("time bar (s)", s.time_bar_s or 0.0, 0.0, 0.0, "%g")
        s.time_bar_s = bar if bar > 0 else None
        imgui.set_item_tooltip(
            "The time bar, or the axis's tick spacing. 0 picks a round one."
        )
        _, bar = imgui.input_float("y bar", s.y_bar or 0.0, 0.0, 0.0, "%g")
        s.y_bar = bar if bar > 0 else None
        imgui.set_item_tooltip(
            "Every vertical bar's length. 0 picks a round one per row."
        )
        for label, name, options in (
            ("color", "palette", PALETTES),
            ("background", "theme", THEMES),
            ("scale", "scale", SCALES),
        ):
            changed, i = imgui.combo(
                label, options.index(getattr(s, name)), list(options)
            )
            if changed:
                setattr(s, name, options[i])
        _, dpi = imgui.input_int("dpi", s.dpi, 0, 0)
        s.dpi = min(max(dpi, 50), 1200)
        _, s.time_axis = imgui.checkbox("time axis", s.time_axis)
        imgui.same_line()
        _, s.labels = imgui.checkbox("labels", s.labels)
        _, s.transparent = imgui.checkbox("transparent", s.transparent)
        imgui.set_next_item_width(-imgui.FLT_MIN)
        _, self.folder = imgui.input_text("##folder", self.folder)
        imgui.set_item_tooltip("The folder figures are written to.")
        ready = self._ready()
        busy = self._exporting is not None or self._previewing is not None
        imgui.begin_disabled(not ready or busy)
        if imgui.button("Preview"):
            settings = self._settings(*self.x_view)
            self._previewing = self._worker.submit(
                render_preview, self.figure_traces(settings.theme), settings
            )
            self.show_preview = True
        imgui.same_line()
        if imgui.button("Export view"):
            self._exporting = self._worker.submit(
                write_exports, self.exports([("view", *self.x_view)])
            )
        active = (
            self.windows[self.active] if 0 <= self.active < len(self.windows) else None
        )
        imgui.begin_disabled(active is None)
        if imgui.button("Export window") and active is not None:
            self._exporting = self._worker.submit(
                write_exports,
                self.exports([(active["name"], active["start"], active["stop"])]),
            )
        imgui.same_line()
        if imgui.button("All windows"):
            self._exporting = self._worker.submit(
                write_exports,
                self.exports(
                    [(w["name"], w["start"], w["stop"]) for w in self.windows]
                ),
            )
        imgui.end_disabled()
        imgui.end_disabled()
        if not ready:
            imgui.text_disabled("waiting for the processing to finish")
        imgui.begin_disabled(self._morph_on is None or self._exporting is not None)
        if imgui.button("Export morphology") and self._morph_on is not None:
            self._exporting = self._worker.submit(
                write_morphology, *self.morphology_job()
            )
        imgui.end_disabled()
        imgui.set_item_tooltip(
            "Save the panel as shown and, with a placed stack, the ROI positions as a CSV."
        )
        events = None if self.readouts is None else self.readouts.events
        imgui.begin_disabled(events is None or not any(events.roles) or self._exporting is not None)
        if imgui.button("Export summary sheet") and events is not None:
            self._exporting = self._worker.submit(write_summary, *self.summary_job())
        imgui.end_disabled()
        imgui.set_item_tooltip("Save the read-out rows' events and spine / shaft pairs on one page (PDF, SVG, PNG).")
        if self.served:
            return
        imgui.same_line()
        if imgui.small_button("Open folder"):
            self.open_folder()

    def _ready(self) -> bool:
        picked = self._picked_rows()
        return bool(picked) and all(
            (r := self._results.get(row.key)) is not None and r.view == self._view_key
            for row in picked
        )

    def figure_traces(self, theme: str) -> list[FigureTrace]:
        """The plotted rows as the figure draws them, in this window's colours."""
        return [
            FigureTrace(
                row.name,
                self._results[row.key].t,
                self._results[row.key].shown,
                self._results[row.key].under if self.show_under else None,
                self._color(row, theme),
            )
            for row in self._picked_rows()
        ]

    def _settings(self, start: float, stop: float) -> FigureSettings:
        f = self.view.filter
        caption = ""
        if f.kind != "none":
            caption = (
                f"grey: unfiltered   colour: {describe(f)}"
                if self.show_under
                else describe(f)
            )
        return replace(
            self.figure,
            start_s=start,
            stop_s=stop,
            y_unit=self._y_unit(),
            caption=caption,
        )

    def stem(self, label: str, start: float, stop: float) -> str:
        """``<file>_<unit>_<kind>_<window>``, filename-safe."""
        munit = str(self.unit).rsplit("/", 1)[-1]
        window = label if label != "view" else f"{start:.3g}-{stop:.3g}s"
        return re.sub(
            r"[^\w.\-]+", "_", f"{self.path.stem}_{munit}_{self.view.kind}_{window}"
        )

    def exports(self, spans) -> list[tuple]:
        """``(traces, settings, stem, info)`` of each ``(label, start, stop)``
        span, taken on the draw thread so the worker never reads state the
        window is changing.
        """
        jobs = []
        for label, start, stop in spans:
            settings = self._settings(start, stop)
            info = {
                "source": str(self.path),
                "unit": self.unit,
                "channel": self.channel,
                "window": {"name": label, "start_s": start, "stop_s": stop},
                "view": asdict(self.view),
                "unfiltered_in_grey": self.show_under,
                "rows": [r.record() for r in self._picked_rows()],
            }
            jobs.append(
                (
                    self.figure_traces(settings.theme),
                    settings,
                    Path(self.folder) / self.stem(label, start, stop),
                    info,
                )
            )
        return jobs

    def summary_job(self) -> tuple:
        """``(sheet, stem, info)`` of the read-out rows, taken on the draw
        thread. The zoom is the Traces view when it is ``ZOOM_MAX_S`` or
        shorter, else ``ZOOM_S`` around the first global event.
        """
        e = self.readouts.events
        rows = self.readout_rows
        unit = self._unit_info()
        start, stop = self.x_view
        if stop - start > ZOOM_MAX_S:
            times = np.sort(np.concatenate([t[k == "global"] for t, k in zip(e.times, e.kinds)] + [np.zeros(0)]))
            middle = times[0] if times.size else e.span[0] + ZOOM_S / 2
            start, stop = middle - ZOOM_S / 2, middle + ZOOM_S / 2
        image, outlines, owners, view, um = None, [], [], None, 1.0
        if self._morph_on is not None:
            colors = {line: ROLE_COLORS[self._role(r)] for line, r in self._line_owners().items()}
            outlines, owners = self.figure_outlines(colors)
            image = grey_rgba(self._morph_pixels[self._morph_on])[..., 0]
            view, um = self.morph_view, um_per_px(self._morph_arr, self.morph_images[self.morph_key])
        keys = [r.key for r in rows]
        distances = [d for r in rows if (d := self._soma_distance(r)) is not None]
        sheet = SummarySheet(
            source=f"{self.path} {self.unit}",
            header={
                "Animal": "",
                "Date": str(unit.get("start_time") or "")[:10],
                "Cell / FOV": self.path.stem,
                "Session": self.unit,
                "Indicator": "",
                "Analyst": "",
                "Pipeline ver.": f"pml_utilities {mbo_utilities.__version__}",
            },
            parameters=[
                ("Microscope", f"MESc {unit.get('modality_name', '')}".strip()),
                ("Indicator", ""),
                ("Frame / line rate", f"{float(rows[0].fs or 1.0) / 1000:.3g} kHz"),
                ("Dwell time", ""),
                ("Laser λ / power", ""),
                ("Objective", ""),
                ("Depth", ""),
                ("Duration", f"{self.duration[1] - self.duration[0]:.0f} s"),
                ("Branch order", ""),
                ("Path dist. to soma", f"{min(distances):.0f} to {max(distances):.0f} µm" if distances else ""),
                ("Layer", ""),
                ("Behav. state", ""),
                ("Stimulus", ""),
            ],
            traces=[
                FigureTrace(r.name, self._results[r.key].t, self._results[r.key].shown, None, ROLE_COLORS[self._role(r)])
                for r in rows
            ],
            y_unit=self._y_unit(),
            events=e,
            settings=copy.deepcopy(self.readout),
            zoom=(start, stop),
            epochs=[(w["start"], w["stop"]) for w in self.windows],
            motion=self.motion,
            raw=[(row_times(r, len(r.F)), np.asarray(r.F, np.float64)) for r in rows if r.F is not None],
            image=image,
            outlines=outlines,
            outline_rows=[keys.index(r.key) if r.key in keys else -1 for r in owners],
            um_per_px=um,
            view=view,
            modality=unit.get("modality_name") or "linescan",
        )
        info = {
            "source": str(self.path),
            "unit": self.unit,
            "channel": self.channel,
            "view": asdict(self.view),
            "readout": asdict(self.readout),
            "span_s": list(e.span),
            "zoom_s": [start, stop],
            "roles": dict(zip(e.labels, e.roles)),
            "rows": [r.record() for r in rows],
        }
        return sheet, Path(self.folder) / self.stem("summary", *e.span), info

    def open_folder(self) -> None:
        folder = Path(self.folder)
        folder.mkdir(parents=True, exist_ok=True)
        opener = {"win32": "explorer", "darwin": "open"}.get(sys.platform, "xdg-open")
        subprocess.Popen([opener, str(folder)])

    def _draw_preview(self) -> None:
        if self._preview is None:
            imgui.text_disabled("rendering..." if self._previewing else "no preview")
            return
        h, w = self._preview.shape[:2]
        scale = min(imgui.get_content_region_avail().x / w, 1.0)
        if self.served:
            texture = self._preview_texture
            if texture is None or texture.shape != self._preview.shape:
                self._preview_texture = texture = self.make_texture(self._preview)
            elif self._preview_new:
                texture.write(self._preview)
            self._preview_new = False
            imgui.image(imgui.ImTextureRef(texture.texture_id()), imgui.ImVec2(w * scale, h * scale))
            return
        immvision.image_display(
            "##preview",
            self._preview,
            (int(w * scale), int(h * scale)),
            refresh_image=self._preview_new,
        )
        self._preview_new = False

    def attach(self, backend) -> None:
        """Take the wgpu imgui backend of the canvas a served window is drawn on."""
        self.make_texture = partial(RgbaTexture, backend)
        # apply_theme needs hello_imgui's own window
        theme = hello_imgui.theme_to_style(hello_imgui.ImGuiTheme_.darcula_darker)
        style = imgui.get_style()
        for color in range(imgui.Col_.count):
            style.set_color_(color, theme.color_(color))

    def draw_page(self) -> None:
        """One frame with no hello_imgui runner (a served canvas): the menu bar, ROIs over
        Settings in a left column, the plots, the scan over the picture in a right column
        while either is shown, and the status line.
        """
        self.update()
        size = imgui.ImVec2(0, -imgui.get_frame_height_with_spacing())
        imgui.begin_child("page", size, window_flags=imgui.WindowFlags_.menu_bar)
        if imgui.begin_menu_bar():
            self._draw_menu_bar()
            imgui.end_menu_bar()
        width, height = imgui.get_content_region_avail()
        if self._side:
            imgui.begin_child("left", imgui.ImVec2(width * LEFT_RATIO, 0), imgui.ChildFlags_.resize_x)
            imgui.begin_child("rois", imgui.ImVec2(0, height * (1 - SETTINGS_RATIO)), imgui.ChildFlags_.resize_y)
            self._draw_rois()
            imgui.end_child()
            imgui.begin_child("settings")
            self._draw_settings()
            imgui.end_child()
            imgui.end_child()
            imgui.same_line()
        pictures = [
            (label, draw)
            for label, shown, draw in ((PANEL_SCAN, self.show_scan, self._draw_scan), (PANEL_IMAGE, self.show_image, self._draw_image))
            if shown and self.rows
        ]
        room = imgui.get_content_region_avail()
        ## NOTE: one child whether or not there are pictures: implot keeps a plot's time axis under its window
        width = room.x * (1 - PICTURES_RATIO) if pictures else room.x
        if bool(pictures) != self._pictures_shown:
            ## NOTE: a child that can be resized otherwise keeps the size it had
            self._pictures_shown = bool(pictures)
            imgui.set_next_window_size(imgui.ImVec2(width, room.y))
        imgui.begin_child("plots", imgui.ImVec2(width, 0), imgui.ChildFlags_.resize_x if pictures else imgui.ChildFlags_.none)
        self._draw_center()
        imgui.end_child()
        for i, (label, draw) in enumerate(pictures):
            if i == 0:
                imgui.same_line()
                imgui.begin_group()
            last = i == len(pictures) - 1
            size = imgui.ImVec2(0, 0 if last else room.y * SCAN_RATIO)
            imgui.begin_child(label, size, imgui.ChildFlags_.none if last else imgui.ChildFlags_.resize_y)
            imgui.separator_text(label)
            draw()
            imgui.end_child()
            if last:
                imgui.end_group()
        imgui.end_child()
        self._draw_status()

    def close(self) -> None:
        for executor in (self._loader, self._worker, self._morpher, self._viewer):
            executor.shutdown(wait=False, cancel_futures=True)

    def docking_params(self) -> hello_imgui.DockingParams:
        """ROIs over Settings in a left column, the plots in the rest."""
        left = hello_imgui.DockingSplit()
        left.initial_dock = "MainDockSpace"
        left.new_dock = "Left"
        left.direction = imgui.Dir.left
        left.ratio = LEFT_RATIO
        lower = hello_imgui.DockingSplit()
        lower.initial_dock = "Left"
        lower.new_dock = "LeftLower"
        lower.direction = imgui.Dir.down
        lower.ratio = SETTINGS_RATIO
        windows = []
        for label, dock, draw in (
            (PANEL_ROIS, "Left", self._draw_rois),
            (PANEL_SETTINGS, "LeftLower", self._draw_settings),
            (PANEL_PLOTS, "MainDockSpace", self._draw_center),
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
        params.app_window_params.window_title = TITLE
        params.app_window_params.window_geometry.size = WINDOW_SIZE
        params.app_window_params.window_geometry.size_auto = False
        params.app_window_params.resizable = True
        params.ini_filename = _setup.get_default_ini_path("dashboard")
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
        params.callbacks.show_gui = self.update
        ## NOTE: a texture outliving the GL context segfaults when it is collected
        params.callbacks.before_exit = self._morph_textures.clear
        return params

    def run(self, frames: int | None = None, screenshot=None) -> None:
        """Run the window until it is closed (or ``frames`` frames, for a
        smoke test; ``screenshot`` then saves the last frame).
        """
        self.max_frames = frames
        immvision.use_rgb_color_order()
        addons = immapp.AddOnsParams()
        addons.with_implot = True
        params = self.runner_params()
        # a scripted run stays off the desktop
        params.app_window_params.hidden = screenshot is not None or self.summary
        try:
            immapp.run(runner_params=params, add_ons_params=addons)
            if screenshot is not None:
                import imageio.v3 as iio

                iio.imwrite(
                    str(screenshot),
                    np.asarray(hello_imgui.final_app_window_screenshot()),
                )
        finally:
            self.close()


def open_dashboard(
    path=None,
    unit: str | None = None,
    channel: int = 0,
    frames: int | None = None,
    screenshot=None,
    registered: bool = False,
    summary: bool = False,
) -> DashboardApp:
    """Run the dashboard on ``path`` (a ``.mesc``; None opens empty), on
    ``unit`` when given, until its window is closed; ``summary`` runs it
    hidden until each unit's summary sheet is written (``app.summary_done``).
    """
    app = DashboardApp(path, unit=unit, channel=channel, registered=registered, summary=summary)
    app.run(frames=frames, screenshot=screenshot)
    return app


def launch_dashboard(
    path=None, unit: str | None = None, registered: bool = False
) -> tuple[int, str]:
    """Open the dashboard in its own process; returns its pid and the log
    name :class:`~mbo_utilities.gui.launch.LaunchedWindow` watches.
    """
    args = [] if path is None else [str(path)]
    if unit:
        args += ["--unit", str(unit)]
    if registered:
        args += ["--registered"]
    log_name = f"dashboard_{Path(str(path)).stem if path else 'empty'}"
    return launch_window("mbo_utilities.gui.dashboard_app", args, log_name), log_name


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("path", nargs="?", type=Path, help="a .mesc file")
    ap.add_argument(
        "--unit",
        default=None,
        help="the unit to open (MUnit_28 or MSession_0/MUnit_28)",
    )
    ap.add_argument(
        "--channel", type=int, default=0, help="the channel ROIs are read from"
    )
    ap.add_argument(
        "--registered",
        action="store_true",
        help="read the unit through its registration files",
    )
    ap.add_argument(
        "--summary",
        action="store_true",
        help="write each unit's summary sheet without a window, then exit",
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
    open_dashboard(
        args.path,
        args.unit,
        args.channel,
        args.frames,
        args.screenshot,
        registered=args.registered,
        summary=args.summary,
    )


if __name__ == "__main__":
    main()
