"""The spine / shaft summary sheet: one A4 landscape page laid out like page 1
of ``spine_voltage_summary_template.pdf``, drawn from what the dashboard shows.

Section 1 and 2 hold the imaging parameters and the ROIs on their image (A to
E), 3 the traces with their local and global events (F, G), 4 the event
statistics of each kind (H to K) and 5 each spine against its shaft (L to P).
A panel the recording cannot fill keeps its place with a grey line saying
why, as the template leaves a field blank.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib
import numpy as np
import scipy.optimize
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from mbo_utilities import log
from mbo_utilities.dashboard import (
    ALL_EVENTS,
    BIN_S,
    EVENT_KINDS,
    KIND_COLORS,
    LANE_GAP,
    RANGE_PERCENTILES,
    EventStats,
    FigureOutline,
    FigureSettings,
    FigureTrace,
    ReadoutSettings,
    _envelope,
    _font,
    _save_figure,
    bar_label,
    nice_bar,
)

__all__ = ["ROLE_COLORS", "SummarySheet", "export_summary_sheet", "summary_sheet"]

logger = log.get("dashboard_sheet")

PAGE_IN = (11.69, 8.27)
DPI = 300
ROLE_COLORS = {"spine": "#d1495b", "shaft": "#2e86ab", "": "#8a8a8a"}
SECTION = "#1f3b57"
GREY = "#7a7a7a"
FILL = {"local": "#fde6cc", "global": "#e7dcf5", ALL_EVENTS: "#eeeeee"}
TITLE = "Spine / shaft imaging (AOD) — recording summary"
HEADER_CHARS = 22  ## a header value longer than this is cut in the middle
QC_FLAGS = (
    "motion < __ µm",
    "bleaching < __ %",
    "SNR > __ for all profiles",
    "ROIs manually verified",
    "exclude from pooled stats",
)
RC = {
    "font.size": 5.5,
    "axes.linewidth": 0.5,
    "axes.labelsize": 5.5,
    "xtick.labelsize": 5,
    "ytick.labelsize": 5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 5,
    "legend.frameon": False,
}


@dataclass
class SummarySheet:
    """Everything one summary sheet draws, taken from the dashboard on its draw thread.

    ``traces`` are the plotted rows as shown, in ``events.labels`` order;
    ``outlines`` the rows' lines on ``image`` with ``outline_rows`` the row of
    each (an index into ``traces``). ``view`` is the ``(col0, col1, row0, row1)``
    crop of panel D; panel B shows the whole image with that crop boxed.
    """

    source: str
    header: dict  ## field: value; "" leaves the field to fill by hand
    parameters: list  ## (name, value) of panel A
    traces: list[FigureTrace]
    y_unit: str
    events: EventStats
    settings: ReadoutSettings
    zoom: tuple[float, float]
    epochs: list = field(default_factory=list)  ## (start, stop) s shaded grey in F
    motion: object | None = None  ## MotionCorrection
    raw: list = field(default_factory=list)  ## (t, F) of each row, for the bleaching
    image: np.ndarray | None = None  ## (Y, X) grey in 0..1
    outlines: list[FigureOutline] = field(default_factory=list)
    outline_rows: list[int] = field(default_factory=list)
    um_per_px: float = 1.0
    view: tuple | None = None
    modality: str = "linescan"  ## the unit's MESc modality name


def _label(fig: Figure, rect: tuple, letter: str, title: str) -> None:
    """The panel's letter and title above its top left corner."""
    x, y, _, h = rect
    fig.text(x - 0.012, y + h + 0.012, letter, size=9, weight="bold", va="bottom")
    fig.text(x, y + h + 0.012, title, size=6.5, weight="bold", va="bottom")


def _note(ax, text: str) -> None:
    """A panel left empty: its frame off and the reason in grey."""
    ax.set_axis_off()
    ax.text(0.5, 0.5, text, ha="center", va="center", color=GREY, wrap=True, transform=ax.transAxes)


def _section(fig: Figure, x0: float, x1: float, y: float, text: str) -> None:
    """A section's name on a dark bar, then a rule to ``x1``."""
    label = fig.text(x0 + 0.004, y, text, size=6.5, weight="bold", color="white", va="center")
    width = 0.0052 * len(text) + 0.008
    fig.add_artist(Rectangle((x0, y - 0.009), width, 0.018, transform=fig.transFigure, color=SECTION, zorder=0))
    fig.add_artist(Line2D([x0 + width, x1], [y - 0.009] * 2, transform=fig.transFigure, color=SECTION, lw=0.6))
    label.set_zorder(1)


def _outlined(ax, sheet: SummarySheet, view: tuple, rows: dict) -> None:
    """``sheet.image`` cropped to ``view`` under the outlines of ``rows`` (row: label), with a scale bar."""
    col0, col1, row0, row1 = view
    ax.imshow(sheet.image, cmap="gray", origin="lower", interpolation="nearest")
    named = set()
    for outline, k in zip(sheet.outlines, sheet.outline_rows):
        if k not in rows:
            continue
        col, row = outline.pixels.T
        ax.plot(col, row, color=outline.color, lw=1.0)
        if k not in named:
            ax.annotate(rows[k], (col[-1], row[-1]), xytext=(2, 2), textcoords="offset points", color=outline.color, size=5, annotation_clip=True)
            named.add(k)
    bar_um = nice_bar((col1 - col0) * sheet.um_per_px)
    right, low = col1 - 0.05 * (col1 - col0), row0 + 0.06 * (row1 - row0)
    ax.plot([right - bar_um / sheet.um_per_px, right], [low, low], color="white", lw=1.5)
    ax.annotate(bar_label(bar_um, "µm"), (right - bar_um / sheet.um_per_px / 2, low), xytext=(0, 2), textcoords="offset points", ha="center", color="white", size=5)
    ax.set_xlim(col0, col1)
    ax.set_ylim(row0, row1)
    ax.set_axis_off()


def _stacked(ax, sheet: SummarySheet, start: float, stop: float, height: float, bands: bool, kinds: tuple) -> None:
    """The rows one under another from ``start`` to ``stop`` s, each ``height`` y units to a lane,
    named on the left; events of ``kinds`` as ticks above each row, or with ``bands`` as shaded
    spans: a global event across every row, any other on its row.
    """
    e = sheet.events
    lane = 1.0 + LANE_GAP
    n_bins = int(ax.get_position().width * PAGE_IN[0] * DPI)
    for k, tr in enumerate(sheet.traces):
        base = -k * lane
        kept = (tr.t >= start) & (tr.t <= stop)
        y = tr.y[kept]
        middle = float(np.nanmedian(y)) if y.size else 0.0
        t, y = _envelope(tr.t[kept], (y - middle) / height + 0.35, n_bins)
        color = ROLE_COLORS[e.roles[k]]
        ax.plot(t, y + base, color=color, lw=0.35, solid_joinstyle="round")
        ax.annotate(tr.label, xy=(0.0, base + 0.35), xycoords=ax.get_yaxis_transform(), xytext=(-3, 0), textcoords="offset points", ha="right", va="center", color=color, size=5.5)
        for kind in kinds:
            times = e.times[k] if kind == ALL_EVENTS else e.times[k][e.kinds[k] == kind]
            times = times[(times >= start) & (times <= stop)]
            if not bands:
                ax.vlines(times, base + 0.95, base + 1.15, color=KIND_COLORS[kind], lw=0.5, zorder=3)
            elif kind != "global":
                for t0 in times:
                    ax.fill_between([t0 + e.lags_ms[0] / 1000, t0 + e.lags_ms[-1] / 1000], base - 0.1, base + 1.0, color=KIND_COLORS[kind], alpha=0.3, lw=0)
    if bands and "global" in kinds:
        width = (e.lags_ms[-1] - e.lags_ms[0]) / 1000
        times = np.sort(np.concatenate([t[k == "global"] for t, k in zip(e.times, e.kinds)] + [np.zeros(0)]))
        times = times[(times >= start - width) & (times <= stop)]
        ## NOTE: a global event sits on several rows a few samples apart; one band each
        starts = times[np.diff(times, prepend=-np.inf) > width]
        for t0 in starts:
            ax.axvspan(t0 + e.lags_ms[0] / 1000, t0 + e.lags_ms[-1] / 1000, color=KIND_COLORS["global"], alpha=0.25, lw=0)
    ax.set_xlim(start, stop)
    ax.set_ylim(-(len(sheet.traces) - 1) * lane - 0.25, 1.25)
    ax.set_axis_off()


def _bars(ax, x0: float, y0: float, length_x: float, label_x: str, length_y: float, label_y: str) -> None:
    """A time bar from ``(x0, y0)`` to the right and, with ``label_y``, a vertical bar up from its end."""
    ax.plot([x0, x0 + length_x], [y0, y0], color="black", lw=1.0, solid_capstyle="butt", clip_on=False)
    ax.text(x0 + length_x / 2, y0, label_x, ha="center", va="top", size=5)
    if label_y:
        ax.plot([x0 + length_x] * 2, [y0, y0 + length_y], color="black", lw=1.0, solid_capstyle="butt", clip_on=False)
        ax.text(x0 + length_x, y0 + length_y / 2, " " + label_y, ha="left", va="center", size=5)


def _shortened(text: str) -> str:
    """``text`` cut to ``HEADER_CHARS`` with an ellipsis in the middle."""
    if len(text) <= HEADER_CHARS:
        return text
    keep = (HEADER_CHARS - 1) // 2
    return text[:keep] + "…" + text[-keep:]


def _cell(value: float, spread: float | None = None) -> str:
    """``value`` to 3 significant digits, with ``spread`` to 1 on a second line; "-" for NaN."""
    if not np.isfinite(value):
        return "-"
    text = np.format_float_positional(value, precision=3, unique=False, fractional=False, trim="-")
    if spread is None:
        return text
    return text + "\n±" + np.format_float_positional(spread, precision=1, unique=False, fractional=False, trim="-")


def summary_sheet(sheet: SummarySheet) -> Figure:
    """Draw ``sheet`` on one A4 landscape page in the template's layout."""
    e = sheet.events
    n = len(e.labels)
    duration = e.span[1] - e.span[0]
    spines = [k for k in range(n) if e.roles[k] == "spine"]
    paired = bool(spines) and "shaft" in e.roles
    kinds = EVENT_KINDS if any(e.roles) else (ALL_EVENTS,)
    found = sum(int(e.count[kind].sum()) for kind in kinds)
    no_events = f"no events past {sheet.settings.threshold_sd:g} SD"
    with matplotlib.rc_context({**RC, "font.family": _font()}):
        fig = Figure(figsize=PAGE_IN, facecolor="white")
        FigureCanvasAgg(fig)
        fig.text(0.02, 0.962, TITLE, size=13, weight="bold", va="center")
        fig.text(0.985, 0.962, sheet.source, size=5, color=GREY, ha="right", va="center")
        for i, (name, value) in enumerate(sheet.header.items()):
            x = 0.02 + i * 0.137
            fig.text(x, 0.935, f"{name}:", size=5.5, color=GREY, va="center")
            fig.text(x + 0.045, 0.935, _shortened(value) or "________", size=5.5, va="center")

        _section(fig, 0.02, 0.985, 0.905, "1  METADATA   ·   2  ROI OVERVIEW & QC")
        rect = (0.034, 0.70, 0.135, 0.165)
        _label(fig, rect, "A", "Imaging parameters")
        ax = fig.add_axes(rect)
        ax.set_axis_off()
        step = 1.0 / len(sheet.parameters)
        for i, (name, value) in enumerate(sheet.parameters):
            y = 1.0 - (i + 0.5) * step
            ax.text(0.0, y, name, va="center", size=5.5, transform=ax.transAxes)
            ax.text(0.52, y, value or "", va="center", size=5.5, color="black" if value else GREY, transform=ax.transAxes)
            ax.plot([0, 1], [y - step / 2] * 2, color="#d9d9d9", lw=0.4, transform=ax.transAxes)

        rect = (0.19, 0.70, 0.125, 0.165)
        _label(fig, rect, "B", "Location on reconstruction")
        ax = fig.add_axes(rect)
        if sheet.image is None:
            _note(ax, "no reference image: open the Image panel")
        else:
            height_px, width_px = sheet.image.shape
            _outlined(ax, sheet, (0, width_px, 0, height_px), {})
            col0, col1, row0, row1 = sheet.view
            ax.add_patch(Rectangle((col0, row0), col1 - col0, row1 - row0, fill=False, color="#e03c31", lw=0.8))
            ax.text(col1, row1, " FOV", color="#e03c31", size=5, va="bottom")

        rect = (0.34, 0.70, 0.26, 0.165)
        _label(fig, rect, "C", "Time averages")
        _note(fig.add_axes(rect), "line scan: no time-average image" if sheet.modality == "linescan" else f"{sheet.modality}: time averages are not read")

        rect = (0.625, 0.70, 0.13, 0.165)
        _label(fig, rect, "D", "Detected profiles")
        ax = fig.add_axes(rect)
        if sheet.image is None:
            _note(ax, "no reference image: open the Image panel")
        else:
            _outlined(ax, sheet, sheet.view, {k: e.labels[k] for k in range(n)})

        rect = (0.81, 0.805, 0.17, 0.06)
        _label(fig, rect, "E", "QC: motion & bleaching")
        ax = fig.add_axes(rect)
        motion = sheet.motion
        if not motion:
            _note(ax, "no motion correction")
        else:
            for axis, color in (("X", "#1f77b4"), ("Y", "#ff7f0e")):
                labels = [label for label in motion.traces if label.startswith(axis)]
                label = next((label for label in labels if "total" in label), labels[0] if labels else None)
                if label is not None:
                    t, shift = motion.traces[label]
                    ax.plot(t, shift, color=color, lw=0.5, label=axis.lower())
            ax.set_ylabel(f"shift ({motion.unit})")
            ax.legend(loc="upper right", ncol=2, handlelength=1.2)
            ax.set_xticklabels([])
        ax = fig.add_axes((0.81, 0.71, 0.17, 0.07))
        if not sheet.raw:
            _note(ax, "no raw trace")
        else:
            ratios = []
            for t, raw in sheet.raw:
                edges = np.arange(t[0], t[-1] + BIN_S, BIN_S)
                counts = np.histogram(t, edges)[0]
                means = np.histogram(t, edges, weights=raw)[0] / np.maximum(counts, 1)
                ratios.append(means / means[0])
            ratio = np.mean([r[: min(map(len, ratios))] for r in ratios], axis=0)
            bins = np.arange(len(ratio)) * BIN_S + BIN_S / 2
            ax.plot(bins, ratio, ".", color="black", ms=1.2)
            fit, _ = scipy.optimize.curve_fit(
                bleach_curve,
                bins,
                ratio,
                p0=(0.1, bins[-1], 0.9),
                bounds=((-np.inf, BIN_S, -np.inf), (np.inf, 1e6, np.inf)),
            )
            ax.plot(bins, bleach_curve(bins, *fit), color="#e03c31", lw=0.6)
            ax.text(0.98, 0.9, rf"$\tau_\mathrm{{bleach}}$ = {fit[1]:.3g} s", ha="right", va="top", size=5, transform=ax.transAxes)
            ax.set_ylabel("F/F$_0$")
            ax.set_xlabel("time (s)")

        _section(fig, 0.02, 0.985, 0.667, "3  TIME SERIES PER PROFILE")
        heights = np.array([np.diff(np.nanpercentile(tr.y, RANGE_PERCENTILES))[0] for tr in sheet.traces])
        height = float(np.nanmax(heights)) if heights.size else 1.0
        rect = (0.06, 0.45, 0.53, 0.18)
        _label(fig, rect, "F", f"Full recording, {sheet.y_unit} with detected events")
        ticks = "ticks: global (purple), local (orange)" if any(e.roles) else "ticks: events"
        fig.text(0.6, rect[1] + rect[3] + 0.012, f"{ticks}; grey: windows", size=5, color=GREY, ha="right", va="bottom")
        ax = fig.add_axes(rect)
        for start, stop in sheet.epochs:
            ax.axvspan(start, stop, color="#d9d9d9", lw=0)
        ax.axvspan(*sheet.zoom, color="#ffd966", alpha=0.6, lw=0)
        ax.text(np.mean(sheet.zoom), 1.25, "zoom (G)", ha="center", va="bottom", size=5, color="#b8860b")
        _stacked(ax, sheet, e.span[0], e.span[1], height, bands=False, kinds=kinds)
        lane = 1.0 + LANE_GAP
        for k in range(n):
            ax.annotate(f"SNR {_cell(e.snr[k])}\nσ {e.sigma[k]:.3g}", xy=(1.0, -k * lane + 0.75), xycoords=ax.get_yaxis_transform(), xytext=(3, 0), textcoords="offset points", va="center", size=4.5, color=GREY)
        bar_y = nice_bar(height, fraction=0.6)
        bar_t = nice_bar(duration, fraction=0.1)
        _bars(ax, e.span[1] - bar_t, -(n - 1) * lane - 0.35, bar_t, bar_label(bar_t, "s"), bar_y / height, bar_label(bar_y, sheet.y_unit))

        rect = (0.69, 0.45, 0.285, 0.18)
        _label(fig, rect, "G", f"Zoom {sheet.zoom[1] - sheet.zoom[0]:.2g} s window")
        bands = "purple band: global (all profiles); orange: local (single spine)" if any(e.roles) else "grey band: an event"
        fig.text(0.975, rect[1] + rect[3] + 0.012, bands, size=5, color=GREY, ha="right", va="bottom")
        ax = fig.add_axes(rect)
        _stacked(ax, sheet, sheet.zoom[0], sheet.zoom[1], height, bands=True, kinds=kinds)
        bar_t = nice_bar(sheet.zoom[1] - sheet.zoom[0], fraction=0.15)
        _bars(ax, sheet.zoom[1] - bar_t, -(n - 1) * lane - 0.35, bar_t, bar_label(bar_t * 1000, "ms"), 0.0, "")

        s = sheet.settings
        if any(e.roles):
            _section(fig, 0.02, 0.655, 0.415, f"4  EVENT STATS ({sheet.y_unit}): LOCAL VS GLOBAL, SEPARATELY")
            rule = (
                f"local: one spine only, absent from shaft · global: a shaft among ≥ {s.global_rows} profiles "
                f"within {s.coincidence_ms:g} ms · threshold {s.threshold_sd:g} SD"
            )
        else:
            _section(fig, 0.02, 0.655, 0.415, f"4  EVENT STATS ({sheet.y_unit}): ALL EVENTS")
            rule = f"every peak past {s.threshold_sd:g} SD, {s.gap_ms:g} ms apart · no row has a role, so none is called local or global"
        fig.text(0.655, 0.428, rule, size=5, color=GREY, ha="right")
        _section(fig, 0.67, 0.985, 0.415, "5  SPINE / SHAFT")
        width = 0.125 / len(kinds)
        averages = [fig.add_axes((0.04 + i * 0.07, 0.115, width - 0.015 * (len(kinds) - 1), 0.255)) for i in range(len(kinds))]
        _label(fig, (0.04, 0.115, 0.055, 0.255), "H", "Event-trig. avg ± 95% CI")
        if not found:
            for ax in averages:
                _note(ax, no_events)
        else:
            for ax, kind in zip(averages, kinds):
                for k in range(n):
                    if e.count[kind][k] == 0:
                        continue
                    color = ROLE_COLORS[e.roles[k]]
                    ax.fill_between(e.lags_ms, e.mean[kind][k] - e.ci[kind][k], e.mean[kind][k] + e.ci[kind][k], color=color, alpha=0.2, lw=0)
                    ax.plot(e.lags_ms, e.mean[kind][k], color=color, lw=0.6)
                ax.text(0.5, 0.97, f"{kind} events", color=KIND_COLORS[kind], weight="bold", ha="center", va="top", size=5.5, transform=ax.transAxes)
                ax.set_xlabel("t from event (ms)")
            averages[0].set_ylabel(sheet.y_unit)
            for ax in averages[1:]:
                ax.sharey(averages[0])
                ax.tick_params(labelleft=False)

        rect = (0.185, 0.115, 0.27, 0.255)
        _label(fig, rect, "I", "Per-profile summary (L = local, G = global)" if any(e.roles) else "Per-profile summary, all events")
        ax = fig.add_axes(rect)
        ax.set_axis_off()
        m = len(kinds)
        cells = np.full((n, 6, m), np.nan)  ## (rows, n freq amp rise tau half-width, kinds)
        for j, kind in enumerate(kinds):
            cells[:, 0, j] = e.count[kind]
            cells[:, 1, j] = e.count[kind] / duration
            cells[:, 2:, j] = e.kinetics[kind]
        names = ("n", "freq", "amp", "rise", "τ", "hw")
        columns = ["ROI", *(f"{name}\n{kind[0].upper()}" if m > 1 else name for name in names for kind in kinds), "SNR", "FP\n(Hz)"]
        text = [
            [e.labels[k], *(_cell(cells[k, c, j]) for c in range(6) for j in range(m)), _cell(e.snr[k]), f"{e.fp_hz[k]:.2f}"]
            for k in range(n)
        ]
        for role in ("spine", "shaft"):
            rows = [k for k in range(n) if e.roles[k] == role]
            if rows:
                mean, sd = np.nanmean(cells[rows], axis=0), np.nanstd(cells[rows], axis=0)
                text.append(
                    [f"{role} μ±sd", *(_cell(mean[c, j], sd[c, j]) for c in range(6) for j in range(m)), _cell(np.nanmean(e.snr[rows]), np.nanstd(e.snr[rows])), _cell(np.nanmean(e.fp_hz[rows]), np.nanstd(e.fp_hz[rows]))]
                )
        widths = [0.1, *([0.12 / m] * 6 * m), 0.08, 0.08]
        table = ax.table(cellText=text, colLabels=columns, colWidths=widths, loc="upper left", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(4.2)
        lines = [2] + [1] * n + [2] * (len(text) - n)
        for (r, c), cell in table.get_celld().items():
            cell.set_height(lines[r] / sum(lines))
            cell.set_linewidth(0.3)
            cell.set_edgecolor("#bfbfbf")
            if 1 <= c <= 6 * m:
                cell.set_facecolor(FILL[kinds[(c - 1) % m]])
            if c == 0 and 1 <= r <= n:
                cell.get_text().set_color(ROLE_COLORS[e.roles[r - 1]])
        ax.text(0.0, -0.02, "freq Hz · amp in " + sheet.y_unit + " · rise 10–90% ms · τ decay ms · hw half-width ms · FP: events of the trace turned over", size=4.5, color=GREY, va="top", transform=ax.transAxes)

        rect = (0.49, 0.28, 0.075, 0.09)
        _label(fig, rect, "J", "Freq & amp vs time")
        edges = np.append(e.bins_s, e.bins_s[-1] + BIN_S)
        rate_ax, amp_ax = fig.add_axes(rect), fig.add_axes((0.49, 0.115, 0.075, 0.1))
        if not found:
            _note(rate_ax, no_events)
            amp_ax.set_axis_off()
        else:
            labels = {"local": "local (mean/spine)", "global": "global", ALL_EVENTS: "all (mean/row)"}
            for kind in kinds:
                rate_ax.stairs(e.rate[kind], edges, color=KIND_COLORS[kind], lw=0.5, label=labels[kind])
                amp_ax.plot(e.bins_s + BIN_S / 2, e.bin_amplitude[kind], color=KIND_COLORS[kind], lw=0.5)
            rate_ax.set_ylabel("freq (Hz)")
            rate_ax.set_xticklabels([])
            rate_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=1, handlelength=1.0)
            amp_ax.set_ylabel(f"amp ({sheet.y_unit})")
            amp_ax.set_xlabel(f"time (s), {BIN_S:g} s bins")

        rect = (0.59, 0.115, 0.06, 0.255)
        _label(fig, rect, "K", "IEI")
        ax = fig.add_axes(rect)
        if any(e.roles):
            curves = [(np.diff(e.times[k][e.kinds[k] == "local"]), KIND_COLORS["local"], 0.5) for k in spines]
            curves.append((e.iei_ms["global"] / 1000, KIND_COLORS["global"], 0.7))
        else:
            curves = [(np.diff(e.times[k]), ROLE_COLORS[""], 0.5) for k in range(n)]
        curves = [(np.sort(iei * 1000), color, lw) for iei, color, lw in curves if iei.size]
        if not curves:
            _note(ax, no_events)
        else:
            for iei, color, lw in curves:
                ax.plot(iei, np.arange(1, iei.size + 1) / iei.size, color=color, lw=lw)
            ax.set_xscale("log")
            ax.set_xlabel("IEI (ms)")
            ax.set_ylabel("cum. frac.")

        if not paired:
            rect = (0.68, 0.135, 0.3, 0.24)
            _note(fig.add_axes(rect), "L to P need a spine and a shaft:\nset each row's role in the dashboard's ROI table")
        else:
            pairs = {e.pairs[p][r]: (f"P{p + 1}" if r == 0 else "") for p in range(len(e.pairs)) for r in (1, 0)}
            rect = (0.68, 0.285, 0.09, 0.09)
            _label(fig, rect, "L", "Ratio ROIs")
            ax = fig.add_axes(rect)
            if sheet.image is None or not e.pairs:
                _note(ax, "no pairs" if sheet.image is not None else "no reference image")
            else:
                _outlined(ax, sheet, sheet.view, pairs)
            fig.text(0.725, 0.278, "spine vs its nearest shaft", size=4.5, color=GREY, ha="center", va="top")
            ax = fig.add_axes((0.8, 0.285, 0.06, 0.09))
            fig.text(0.83, 0.385, "ratio per pair: local vs global", size=5, ha="center")
            twin = ax.twinx()
            twin.spines["right"].set_visible(True)
            for axes, kind, shift in ((ax, "local", -0.12), (twin, "global", 0.12)):
                axes.plot(np.arange(len(e.pairs)) + shift, e.ratios[kind], "o", ms=2, color=KIND_COLORS[kind])
                axes.margins(y=0.15)
                axes.tick_params(axis="y", colors=KIND_COLORS[kind])
            ax.set_xticks(range(len(e.pairs)), [f"P{p + 1}" for p in range(len(e.pairs))])
            ax.set_xlim(-0.5, len(e.pairs) - 0.5)
            ax.set_ylabel("spine / shaft amp")
            ax = fig.add_axes((0.91, 0.285, 0.055, 0.09))
            fig.text(0.9375, 0.385, f"ratio over time ({BIN_S:g} s bins)", size=5, ha="center")
            twin = ax.twinx()
            twin.spines["right"].set_visible(True)
            for axes, kind in ((ax, "local"), (twin, "global")):
                axes.stairs(e.ratio_bins[kind], edges, color=KIND_COLORS[kind], lw=0.5)
                axes.tick_params(axis="y", colors=KIND_COLORS[kind])
            ax.set_xlabel("time (s)")

            rect = (0.68, 0.135, 0.055, 0.09)
            _label(fig, rect, "M", "Local / global")
            ax = fig.add_axes(rect)
            bottom = np.zeros(len(spines))
            for kind in EVENT_KINDS:
                share = np.array([np.mean(e.kinds[k] == kind) if len(e.kinds[k]) else 0.0 for k in spines])
                ax.bar(range(len(spines)), share, 0.7, bottom=bottom, color=KIND_COLORS[kind], label=kind)
                bottom += share
            ax.set_xticks(range(len(spines)), [e.labels[k] for k in spines], rotation=45, ha="right")
            ax.set_ylim(0, 1)
            ax.set_ylabel("frac. events")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.48), ncol=2, handlelength=0.8)

            rect = (0.765, 0.135, 0.055, 0.09)
            _label(fig, rect, "N", "Sp-sh xcorr")
            ax = fig.add_axes(rect)
            for kind in EVENT_KINDS:
                ax.plot(e.xcorr_lags_ms, e.xcorr[kind], color=KIND_COLORS[kind], lw=0.6)
            ax.axvline(0, color=GREY, lw=0.4, ls=":")
            ax.set_xlabel("lag (ms)")
            ax.set_ylabel("r")

            rect = (0.86, 0.135, 0.05, 0.09)
            _label(fig, rect, "O", "Local sync")
            ax = fig.add_axes(rect)
            distance = np.array([d for _, _, d, _ in e.sync], np.float64)
            if not np.isfinite(distance).any():
                _note(ax, "no traced dendrite")
            else:
                ax.plot(distance, [s for *_, s in e.sync], "o", ms=2, color=KIND_COLORS["local"])
                ax.set_xlabel("dist. along dend. (µm)")
                ax.set_ylabel("local sync.")

            rect = (0.935, 0.135, 0.045, 0.09)
            _label(fig, rect, "P", "Attenuation")
            _note(fig.add_axes(rect), "neck length\nnot measured")

        fig.text(0.034, 0.055, "Notes / QC flags:", size=6.5, weight="bold", va="center")
        for i, flag in enumerate(QC_FLAGS):
            x = 0.16 + i * 0.165
            fig.add_artist(Rectangle((x, 0.05), 0.007, 0.01, transform=fig.transFigure, fill=False, lw=0.5))
            fig.text(x + 0.011, 0.055, flag, size=5.5, va="center")
        fig.text(0.034, 0.025, "Free text:", size=5, color=GREY, va="center")
        fig.add_artist(Line2D([0.08, 0.55], [0.02, 0.02], transform=fig.transFigure, color="#bfbfbf", lw=0.4))
        fig.text(0.985, 0.01, "page 1 / 1 · single session", size=5, color=GREY, ha="right")
    return fig


def bleach_curve(t: np.ndarray, depth: float, tau: float, floor: float) -> np.ndarray:
    """A single-exponential bleach, ``depth * exp(-t / tau) + floor``."""
    return depth * np.exp(-t / tau) + floor


def export_summary_sheet(sheet: SummarySheet, stem: Path | str, info: dict) -> list[Path]:
    """Write :func:`summary_sheet` as ``<stem>.pdf``, ``.svg`` and ``.png`` and ``info`` as ``<stem>.json``. Returns the paths written."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig = summary_sheet(sheet)
    settings = replace(FigureSettings(), dpi=DPI, transparent=False)
    written = [stem.with_name(f"{stem.name}.{fmt}") for fmt in ("pdf", "svg", "png")]
    for path in written:
        _save_figure(fig, path, settings, tight=False)
    path = stem.with_name(f"{stem.name}.json")
    path.write_text(json.dumps(info, indent=2))
    logger.info(f"dashboard: wrote the summary sheet {stem.name} to {stem.parent}")
    return [*written, path]
