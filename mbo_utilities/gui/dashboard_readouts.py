"""The dashboard's read-outs: the plotted rows' spectrum, their correlation
with each other and the motion correction, their average around the
trigger row's events, and every row's events called local or global by the
spine and shaft rows they fall on.

They measure what the rows show, so a filter set in Processing is the band of
the correlation, and they run over the active window, else the recording past
its opening transient.
:class:`ReadoutsMixin` holds the drawing, in the manner of ``gui/roi``: it has
no state of its own, every attribute is :class:`~.dashboard_app.DashboardApp`'s.
"""

from __future__ import annotations

import copy
from pathlib import Path

import matplotlib.colors
import numpy as np
from imgui_bundle import imgui, implot

from mbo_utilities.analysis.filters import describe
from mbo_utilities.dashboard import (
    EVENT_KINDS,
    KIND_COLORS,
    EventStats,
    Readouts,
    compute_events,
    compute_readouts,
    export_readouts,
)
from mbo_utilities.annotation.domains import write_rejected
from mbo_utilities.gui.imgui.lines import line, vec4, vlines

__all__ = ["KIND_RGB", "PAGES", "ReadoutsMixin", "run_readouts", "write_readouts"]

PAGES = ("Traces", "Spectrum", "Correlation", "Triggered average", "Events", "Spine / shaft")
SCALE_WIDTH = 60
EVENT_RGB = (0.95, 0.85, 0.35)
REJECTED_RGB = (0.45, 0.45, 0.45)
CURSOR_RGB = (1.0, 1.0, 1.0)
KIND_RGB = {kind: matplotlib.colors.to_rgb(color) for kind, color in KIND_COLORS.items()}
SEM_ALPHA = 0.15
TABLE_SHARE = 0.35  ## of the Events page the per-ROI table may take
TICK_PX = 10.0


def run_readouts(
    labels, results, fs, trigger, span, settings, motion, motion_filter, roles, positions, distances, partners, rejected, counted
) -> Readouts:
    """Stack the rows' samples on a worker thread and measure them."""
    traces = np.stack([r.shown for r in results])
    readouts = compute_readouts(
        labels, results[0].t, traces, fs, trigger, span, settings, motion, motion_filter, rejected[trigger]
    )
    readouts.events = compute_events(
        roles, results[0].t, traces, fs, span, settings, labels, positions, distances, partners, rejected, counted
    )
    return readouts


def write_readouts(readouts: Readouts, stem) -> str:
    written = export_readouts(readouts, stem)
    return f"wrote {len(written)} files to {written[0].parent}"


class ReadoutsMixin:
    """The read-out pages and their settings."""

    def _readout_span(self) -> tuple[str, float, float]:
        """``(name, start, stop)`` read: the active window, else the recording
        from ``skip_s``.
        """
        if 0 <= self.active < len(self.windows):
            w = self.windows[self.active]
            return w["name"], w["start"], w["stop"]
        start = self.duration[0] + self.readout.skip_s
        return f"the recording from {start:g} s", start, self.duration[1]

    def _trigger_row(self, picked: list):
        """The trigger row, the first plotted one when it is not plotted."""
        return next((r for r in picked if r.key == self.trigger), picked[0])

    def _schedule_readouts(self) -> None:
        """Measure the plotted rows when a read-out wants them and they changed."""
        wanted = self.page != "Traces" or self.show_events
        if not wanted or self._reading is not None or not self._ready():
            return
        picked = self._picked_rows()
        _, *span = self._readout_span()
        trigger = self._trigger_row(picked)
        roles, partners = [self._role(r) for r in picked], self.row_partners(picked)
        fs = float(picked[0].fs or 1.0)
        drawn_on = {r.extra["drawn_on"] for r in picked if r.source == "drawn"}
        rejected = [np.array(self.rejected.get(self.row_id(r), ()), float) / fs for r in picked]
        key = (
            self._view_key,
            tuple(r.key for r in picked),
            tuple(span),
            trigger.key,
            repr(self.readout),
            self.motion is None,
            tuple(roles),
            tuple(partners),
            tuple(tuple(times) for times in rejected),
            tuple(r.name for r in picked),
            self.soma_tree is None,
            len(self.soma_um),
        )
        if key == self._readouts_key:
            return
        self._readouts_key = key
        self.readout_error = ""
        self._reading = self._worker.submit(
            run_readouts,
            [r.name for r in picked],
            [self._results[r.key] for r in picked],
            fs,
            picked.index(trigger),
            tuple(span),
            copy.deepcopy(self.readout),
            self.motion,
            None
            if self.view.filter.kind == "none"
            else copy.deepcopy(self.view.filter),
            roles,
            self.row_positions(picked),
            self.row_distances(picked),
            partners,
            rejected,
            np.array(["line" not in (r.extra or {}) or r.extra["line"] not in drawn_on for r in picked], bool),
        )
        self._reading_rows = picked

    def _poll_readouts(self) -> None:
        if self._reading is None or not self._reading.done():
            return
        future, self._reading = self._reading, None
        if future.exception() is not None:
            self.readout_error = str(future.exception())
            return
        self.readouts, self.readout_rows = future.result(), self._reading_rows

    def _draw_readout_page(self, draw) -> None:
        """A read-out page, or why it has nothing to show yet."""
        if self.readout_error:
            imgui.text_colored(imgui.ImVec4(1.0, 0.45, 0.45, 1.0), self.readout_error)
        elif self.readouts is None:
            imgui.text_disabled("measuring...")
        else:
            draw(self.readouts)

    def _plot_size(self) -> imgui.ImVec2:
        """What is left of the page above one caption line."""
        line_height = imgui.get_text_line_height_with_spacing()
        return imgui.ImVec2(-1, imgui.get_content_region_avail().y - line_height)

    def _span_text(self, r: Readouts) -> str:
        return f"{r.span[0]:.3g} to {r.span[1]:.3g} s"

    def _draw_spectrum(self, r: Readouts) -> None:
        flags = implot.Flags_.no_title
        if implot.begin_plot("##spectrum", self._plot_size(), flags):
            fit = implot.AxisFlags_.auto_fit
            unit = self._y_unit()
            implot.setup_axes("frequency (Hz)", f"power ({unit})^2 / Hz", fit, fit)
            implot.setup_axis_scale(implot.ImAxis_.x1, implot.Scale_.log10)
            implot.setup_axis_scale(implot.ImAxis_.y1, implot.Scale_.log10)
            implot.setup_legend(implot.Location_.north_east)
            for k, row in enumerate(self.readout_rows):
                ## NOTE: the DC and Nyquist bins hold half a bin's power, and stretch the log axis
                line(
                    f"{row.name}: to {r.floors[k]:.0f} Hz",
                    r.power[k, 1:-1],
                    x=r.frequency[1:-1],
                    color=self._row_rgb(row),
                )
            implot.end_plot()
        imgui.text_disabled(
            f"{self._span_text(r)}, {self.readout.resolution_hz:g} Hz bins. "
            "The legend gives the Hz each row reaches its noise floor at."
        )

    def _draw_correlation(self, r: Readouts) -> None:
        n = len(r.correlation_labels)
        size = self._plot_size()
        size.x = imgui.get_content_region_avail().x - SCALE_WIDTH
        flags = implot.Flags_.equal | implot.Flags_.no_title | implot.Flags_.no_legend
        implot.push_colormap(implot.Colormap_.rd_bu)
        if implot.begin_plot("##correlation", size, flags):
            lock = implot.AxisFlags_.lock
            implot.setup_axes("", "", lock, lock)
            implot.setup_axes_limits(0, n, 0, n, implot.Cond_.always)
            ticks = (np.arange(n) + 0.5).tolist()
            short = [name.rsplit(" ", 1)[-1] for name in r.correlation_labels]
            implot.setup_axis_ticks(implot.ImAxis_.x1, ticks, short)
            implot.setup_axis_ticks(
                implot.ImAxis_.y1, ticks, r.correlation_labels[::-1]
            )
            implot.plot_heatmap(
                "##r",
                np.ascontiguousarray(r.correlation, np.float64),
                -1.0,
                1.0,
                "%.2f",
                implot.Point(0, 0),
                implot.Point(n, n),
            )
            implot.end_plot()
        imgui.same_line()
        implot.colormap_scale("r", -1.0, 1.0, imgui.ImVec2(SCALE_WIDTH - 8, size.y))
        implot.pop_colormap()
        f = self.view.filter
        band = "unfiltered" if f.kind == "none" else describe(f)
        imgui.text_disabled(f"{self._span_text(r)}, {band}")

    def _draw_triggered(self, r: Readouts) -> None:
        n = len(r.event_times)
        if n == 0:
            imgui.text_disabled("No events past the threshold on the trigger row.")
            return
        flags = implot.Flags_.no_title
        if implot.begin_plot("##triggered", self._plot_size(), flags):
            fit = implot.AxisFlags_.auto_fit
            implot.setup_axes("time from event (ms)", self._y_unit(), fit, fit)
            for k, row in enumerate(self.readout_rows):
                color = self._row_rgb(row)
                name = f"{row.name} (trigger)" if k == r.trigger else row.name
                implot.plot_shaded(
                    f"##sem{k}",
                    np.ascontiguousarray(r.lags_ms),
                    np.ascontiguousarray(r.mean[k] - r.sem[k]),
                    np.ascontiguousarray(r.mean[k] + r.sem[k]),
                    implot.Spec(
                        fill_color=vec4(color, SEM_ALPHA),
                        flags=implot.ItemFlags_.no_legend,
                    ),
                )
                line(name, r.mean[k], x=r.lags_ms, color=color)
            implot.end_plot()
        rate = n / max(r.span[1] - r.span[0], 1e-12)
        imgui.text_disabled(
            f"{n} events, {rate:.2f} Hz, mean and SEM over {self._span_text(r)}"
        )
        imgui.set_item_tooltip(
            "The trigger row's own average is picked on its noise, so it runs high."
        )

    def _event_times(self, row) -> tuple[np.ndarray, np.ndarray]:
        """``(times, rejected)`` of every event found on ``row``, in time order."""
        rows = self.readout_rows or []
        k = next((k for k, r in enumerate(rows) if r.key == row.key), None)
        if self.readouts is None or k is None:
            return np.zeros(0), np.zeros(0, bool)
        e = self.readouts.events
        times = np.concatenate([e.times[k], e.rejected[k]])
        out = np.r_[np.zeros(len(e.times[k]), bool), np.ones(len(e.rejected[k]), bool)]
        order = np.argsort(times)
        return times[order], out[order]

    def _reviewed_row(self):
        """The row whose events are stepped through: the last one clicked, else the trigger row; None with nothing plotted."""
        picked = self._picked_rows()
        if not picked:
            return None
        return next((r for r in picked if r.key == self.event_row), self._trigger_row(picked))

    def step_event(self, step: int) -> None:
        """Put the cursor on the reviewed row's next (1) or previous (-1) event."""
        row = self._reviewed_row()
        times = np.zeros(0) if row is None else self._event_times(row)[0]
        if not times.size:
            return
        half = 0.5 / float(row.fs or 1.0)
        at = self.x_view[0] if self.cursor is None else self.cursor
        i = np.searchsorted(times, at + half) if step > 0 else np.searchsorted(times, at - half) - 1
        self.cursor = float(times[int(np.clip(i, 0, times.size - 1))])
        self._show_time(self.cursor)

    def _event_at_cursor(self, row) -> tuple[int, np.ndarray, np.ndarray]:
        """``(index, times, rejected)`` of the reviewed row's event under the cursor; the index is -1 with none there."""
        times, out = self._event_times(row)
        if self.cursor is None or not times.size:
            return -1, times, out
        i = int(np.argmin(np.abs(times - self.cursor)))
        return (i if abs(times[i] - self.cursor) <= 0.5 / float(row.fs or 1.0) else -1), times, out

    def reject_event(self) -> None:
        """Take the event under the cursor out of every count and average, or put it back, and save it in the domain file."""
        row = self._reviewed_row()
        i, times, out = (-1, None, None) if row is None else self._event_at_cursor(row)
        if i < 0:
            return
        fs, name = float(row.fs or 1.0), self.row_id(row)
        frames = self.rejected.get(name, [])
        if out[i]:
            frames = [f for f in frames if abs(f / fs - times[i]) > self.readout.gap_ms / 1000]
        else:
            frames = sorted({*frames, round(times[i] * fs)})
        write_rejected(self.path, self.unit, name, frames)
        self.rejected[name] = frames

    def _event_keys(self) -> None:
        for key, step in ((imgui.Key.n, 1), (imgui.Key.b, -1)):
            if imgui.is_key_pressed(key):
                self.show_events = True
                self.step_event(step)
        if imgui.is_key_pressed(imgui.Key.x, False):
            self.write(self.reject_event)
        if self.cursor is None or not self.rows:
            return
        frame = 1.0 / float(self.rows[0].fs or 1.0)
        for key, step in ((imgui.Key.right_arrow, frame), (imgui.Key.left_arrow, -frame)):
            if imgui.is_key_pressed(key):
                self.cursor = min(max(self.cursor + step, self.duration[0]), self.duration[1])
                self._show_time(self.cursor)

    def _draw_event_review(self) -> None:
        """Steps through the events of one row and rejects those that are not real."""
        imgui.same_line()
        _, self.show_events = imgui.checkbox("events", self.show_events)
        imgui.set_item_tooltip("Mark each row's events, past the threshold in Read-outs.")
        row = self._reviewed_row()
        if not self.show_events or row is None:
            return
        i, times, out = self._event_at_cursor(row)
        imgui.begin_disabled(not times.size)
        for label, step, tip in (("<##event", -1, "Previous event (b)"), (">##event", 1, "Next event (n)")):
            imgui.same_line()
            if imgui.button(label):
                self.step_event(step)
            imgui.set_item_tooltip(tip)
        imgui.end_disabled()
        imgui.begin_disabled(i < 0)
        imgui.same_line()
        if imgui.button("Accept (x)" if i >= 0 and out[i] else "Reject (x)"):
            self.write(self.reject_event)
        imgui.end_disabled()
        imgui.set_item_tooltip("A rejected event counts in no rate, average or pair. Saved with the recording.")
        imgui.same_line()
        where = f"{i + 1} of {times.size}" if i >= 0 else f"{times.size} events"
        imgui.text_disabled(f"{row.name}: {where}" + (f", {out.sum()} rejected" if out.any() else ""))

    def _draw_cursor(self, row) -> None:
        """The cursor on one trace; a click there moves it, and picks the row whose events are stepped through."""
        if implot.is_plot_hovered() and imgui.is_mouse_released(0) and not self._dragged():
            t = implot.get_plot_mouse_pos().x
            self.cursor = min(max(t, self.duration[0]), self.duration[1])
            self.event_row = row.key
        if self.cursor is not None:
            vlines("##cursor", np.array([self.cursor]), CURSOR_RGB, legend=False)

    def _draw_event_marks(self, row, x0: float, x1: float) -> None:
        """Events in the time on screen, rejected ones in grey: each row's local
        and global ones once any row has a role, else the reviewed row's.
        """
        r = self.readouts
        if not self.show_events or r is None or self.readout_rows is None:
            return
        keys = [k.key for k in self.readout_rows]
        e = r.events
        if e is not None and any(e.roles) and row.key in keys:
            k = keys.index(row.key)
            top = implot.get_plot_pos().y
            draw = implot.get_plot_draw_list()
            implot.push_plot_clip_rect()
            marked = [(e.times[k][e.kinds[k] == kind], KIND_RGB[kind]) for kind in EVENT_KINDS]
            for times, mark in (*marked, (e.rejected[k], REJECTED_RGB)):
                first, last = np.searchsorted(times, (x0, x1))
                color = imgui.get_color_u32(vec4(mark))
                for t in times[first:last]:
                    x = implot.plot_to_pixels(float(t), 0.0).x
                    draw.add_line(imgui.ImVec2(x, top), imgui.ImVec2(x, top + TICK_PX), color, 1.5)
            implot.pop_plot_clip_rect()
            limits = implot.get_plot_limits()
            implot.annotation(
                x1,
                limits.y.max,
                imgui.ImVec4(0.8, 0.8, 0.8, 1.0),
                imgui.ImVec2(-4, 4),
                True,
                f"SNR {e.snr[k]:.1f}, SD {e.sigma[k]:.3g}",
            )
            return
        reviewed = self._reviewed_row()
        if reviewed is None or row.key != reviewed.key:
            return
        times, out = self._event_times(row)
        for name, shown, mark in (("##events", times[~out], EVENT_RGB), ("##rejected", times[out], REJECTED_RGB)):
            first, last = np.searchsorted(shown, (x0, x1))
            if last > first:
                vlines(name, shown[first:last], mark, legend=False)

    def _event_rows(self, e: EventStats, kind: str) -> list[int]:
        """The rows with events of ``kind``, in plotting order."""
        return [k for k in range(len(e.labels)) if e.count[kind][k] > 0]

    def _draw_events(self, r: Readouts) -> None:
        """Averages around local and global events, the per-ROI table, rates and amplitudes in bins, and the intervals."""
        e = r.events
        if not any(e.roles):
            imgui.text_disabled("Give rows a role (spine or shaft) in the ROI table to call events local or global.")
            return
        avail = imgui.get_content_region_avail()
        line_height = imgui.get_frame_height_with_spacing()
        table_height = min((len(e.labels) + 3) * line_height, TABLE_SHARE * avail.y)
        plot_height = (avail.y - table_height - imgui.get_text_line_height_with_spacing()) / 2
        width = (avail.x - imgui.get_style().item_spacing.x) / 2
        for i, kind in enumerate(EVENT_KINDS):
            if i:
                imgui.same_line()
            if implot.begin_plot(f"{kind}##average", imgui.ImVec2(width, plot_height)):
                fit = implot.AxisFlags_.auto_fit
                implot.setup_axes("time from event (ms)", self._y_unit(), fit, fit)
                implot.setup_legend(implot.Location_.north_east)
                for k in self._event_rows(e, kind):
                    color = self._row_rgb(self.readout_rows[k])
                    implot.plot_shaded(
                        f"##ci{kind}{k}",
                        np.ascontiguousarray(e.lags_ms),
                        np.ascontiguousarray(e.mean[kind][k] - e.ci[kind][k]),
                        np.ascontiguousarray(e.mean[kind][k] + e.ci[kind][k]),
                        implot.Spec(fill_color=vec4(color, SEM_ALPHA), flags=implot.ItemFlags_.no_legend),
                    )
                    line(f"{e.labels[k]} ({e.count[kind][k]})", e.mean[kind][k], x=e.lags_ms, color=color)
                implot.end_plot()
        self._draw_event_table(e, table_height)
        third = (avail.x - 2 * imgui.get_style().item_spacing.x) / 3
        for name, values, unit in (("rate", e.rate, "Hz"), ("amplitude", e.bin_amplitude, self._y_unit())):
            if implot.begin_plot(f"##{name}", imgui.ImVec2(third, plot_height)):
                fit = implot.AxisFlags_.auto_fit
                implot.setup_axes("time (s)", f"{name} ({unit})", fit, fit)
                implot.setup_legend(implot.Location_.north_east)
                for kind in EVENT_KINDS:
                    implot.plot_stairs(
                        kind,
                        np.ascontiguousarray(e.bins_s, np.float64),
                        np.ascontiguousarray(values[kind], np.float64),
                        implot.Spec(line_color=vec4(KIND_RGB[kind])),
                    )
                implot.end_plot()
            imgui.same_line()
        if implot.begin_plot("##iei", imgui.ImVec2(third, plot_height)):
            implot.setup_axes("interval (ms)", "fraction", implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
            implot.setup_axis_scale(implot.ImAxis_.x1, implot.Scale_.log10)
            implot.setup_legend(implot.Location_.south_east)
            for kind in EVENT_KINDS:
                iei = np.sort(e.iei_ms[kind])
                if iei.size:
                    line(f"{kind} ({iei.size})", (np.arange(1, iei.size + 1) / iei.size), x=iei, color=KIND_RGB[kind])
            implot.end_plot()
        imgui.text_disabled(
            f"{e.span[0]:.3g} to {e.span[1]:.3g} s; mean and 95% CI; rate and amplitude in 1 s bins, "
            "local rate per spine"
        )

    def _draw_event_table(self, e: EventStats, height: float) -> None:
        """One row per ROI, then the spine and shaft means and SDs."""
        columns = (
            "ROI",
            "role",
            "n (L / G)",
            "freq (Hz, L / G)",
            "amp (L / G)",
            "rise (ms, L / G)",
            "tau (ms, L / G)",
            "half-width (ms, L / G)",
            "SNR",
            "FP (Hz)",
        )
        flags = imgui.TableFlags_.borders_inner_v | imgui.TableFlags_.row_bg | imgui.TableFlags_.scroll_y
        flags |= imgui.TableFlags_.scroll_x | imgui.TableFlags_.sizing_fixed_fit
        if not imgui.begin_table("##event_table", len(columns), flags, imgui.ImVec2(0, height)):
            return
        imgui.table_setup_scroll_freeze(0, 1)
        for name in columns:
            imgui.table_setup_column(name)
        imgui.table_headers_row()
        duration = e.span[1] - e.span[0]
        n = len(e.labels)
        cells = np.full((n, 6, 2), np.nan)  ## (rows, n freq amp rise tau half-width, local global)
        for j, kind in enumerate(EVENT_KINDS):
            cells[:, 0, j] = e.count[kind]
            cells[:, 1, j] = e.count[kind] / duration
            cells[:, 2:, j] = e.kinetics[kind]
        for k in range(n):
            self._event_table_row(e.labels[k], e.roles[k], cells[k], f"{e.snr[k]:.1f}", f"{e.fp_hz[k]:.2f}")
        for role in ("spine", "shaft"):
            rows = [k for k in range(n) if e.roles[k] == role]
            if rows:
                mean, sd = np.nanmean(cells[rows], axis=0), np.nanstd(cells[rows], axis=0)
                snr = f"{np.nanmean(e.snr[rows]):.1f} +/- {np.nanstd(e.snr[rows]):.1f}"
                fp = f"{np.nanmean(e.fp_hz[rows]):.2f} +/- {np.nanstd(e.fp_hz[rows]):.2f}"
                self._event_table_row(f"{role} mean +/- sd", "", mean, snr, fp, sd)
        imgui.end_table()
        imgui.set_item_tooltip("L / G: local and global events. FP: events of the trace turned over.")

    def _event_table_row(self, label, role, cells, snr, fp, sd=None) -> None:
        """One table row: local / global in each kinetic column, then SNR and FP."""
        imgui.table_next_row()
        imgui.table_next_column()
        imgui.text(label)
        imgui.table_next_column()
        imgui.text(role)
        for c in range(6):
            imgui.table_next_column()
            parts = [
                "-" if not np.isfinite(cells[c, j]) else (f"{cells[c, j]:.3g}" if sd is None else f"{cells[c, j]:.3g}+/-{sd[c, j]:.2g}")
                for j in range(2)
            ]
            imgui.text(" / ".join(parts))
        imgui.table_next_column()
        imgui.text(snr)
        imgui.table_next_column()
        imgui.text(fp)

    def _draw_spine_shaft(self, r: Readouts) -> None:
        """Each spine and its shaft: their height ratio by kind and over time, the share of each spine's events by kind, the two traces' correlation by lag, and the spines' synchrony against distance."""
        e = r.events
        if not e.pairs:
            imgui.text_disabled("Plot a spine and a shaft to pair them. 1 and 2 over an ROI, on a picture or in the table, make it one.")
            return
        self._draw_pair_picker()
        avail = imgui.get_content_region_avail()
        spacing = imgui.get_style().item_spacing.x
        height = (avail.y - imgui.get_text_line_height_with_spacing()) / 2 - imgui.get_style().item_spacing.y
        width = (avail.x - spacing) / 2
        fit = implot.AxisFlags_.auto_fit
        names = [f"{e.labels[k]} / {e.labels[j]}" for k, j in e.pairs]
        ## NOTE: local ratios run to tens or hundreds, global ones near 1, so each kind has its own y axis
        if implot.begin_plot("##ratio_pairs", imgui.ImVec2(width, height)):
            implot.setup_axes("", "local spine / shaft")
            implot.setup_axis(implot.ImAxis_.y2, "global spine / shaft", implot.AxisFlags_.opposite)
            implot.setup_axis_limits(implot.ImAxis_.x1, -0.5, len(names) - 0.5, implot.Cond_.always)
            for j, kind in enumerate(EVENT_KINDS):
                ratios = e.ratios[kind][np.isfinite(e.ratios[kind])]
                if ratios.size:
                    pad = 0.15 * max(np.ptp(ratios), abs(ratios.max()), 1e-12)
                    axis = (implot.ImAxis_.y1, implot.ImAxis_.y2)[j]
                    implot.setup_axis_limits(axis, ratios.min() - pad, ratios.max() + pad, implot.Cond_.always)
            implot.setup_axis_ticks(implot.ImAxis_.x1, list(map(float, range(len(names)))), names)
            implot.setup_legend(implot.Location_.north_east)
            for j, kind in enumerate(EVENT_KINDS):
                implot.set_axes(implot.ImAxis_.x1, (implot.ImAxis_.y1, implot.ImAxis_.y2)[j])
                x = np.arange(len(names)) + (j - 0.5) * 0.2
                color = vec4(KIND_RGB[kind])
                implot.plot_scatter(kind, x, np.ascontiguousarray(e.ratios[kind]), implot.Spec(marker_fill_color=color, marker_line_color=color))
            implot.end_plot()
        imgui.same_line()
        if implot.begin_plot("##ratio_time", imgui.ImVec2(width, height)):
            implot.setup_axes("time (s)", "local spine / shaft", fit, fit)
            implot.setup_axis(implot.ImAxis_.y2, "global spine / shaft", fit | implot.AxisFlags_.opposite)
            implot.setup_legend(implot.Location_.north_east)
            for j, kind in enumerate(EVENT_KINDS):
                implot.set_axes(implot.ImAxis_.x1, (implot.ImAxis_.y1, implot.ImAxis_.y2)[j])
                implot.plot_stairs(
                    kind,
                    np.ascontiguousarray(e.bins_s, np.float64),
                    np.ascontiguousarray(e.ratio_bins[kind], np.float64),
                    implot.Spec(line_color=vec4(KIND_RGB[kind])),
                )
            implot.end_plot()
        third = (avail.x - 2 * spacing) / 3
        spines = [k for k in range(len(e.labels)) if e.roles[k] == "spine"]
        if implot.begin_plot("##fraction", imgui.ImVec2(third, height)):
            implot.setup_axes("", "fraction of events", implot.AxisFlags_.lock, implot.AxisFlags_.lock)
            implot.setup_axis_limits(implot.ImAxis_.x1, -0.5, len(spines) - 0.5, implot.Cond_.always)
            implot.setup_axis_limits(implot.ImAxis_.y1, 0.0, 1.0, implot.Cond_.always)
            implot.setup_axis_ticks(implot.ImAxis_.x1, list(map(float, range(len(spines)))), [e.labels[k] for k in spines])
            implot.setup_legend(implot.Location_.north, implot.LegendFlags_.outside | implot.LegendFlags_.horizontal)
            totals = np.array([max(len(e.kinds[k]), 1) for k in spines], np.float64)
            shares = np.array([[np.sum(e.kinds[k] == kind) for k in spines] for kind in EVENT_KINDS], np.float64) / totals
            ## NOTE: implot draws every bar from 0, so the stack is drawn top first
            for j in reversed(range(len(EVENT_KINDS))):
                top = np.ascontiguousarray(shares[: j + 1].sum(axis=0))
                implot.plot_bars(EVENT_KINDS[j], top, 0.6, 0.0, implot.Spec(fill_color=vec4(KIND_RGB[EVENT_KINDS[j]])))
            implot.end_plot()
        imgui.same_line()
        if implot.begin_plot("##xcorr", imgui.ImVec2(third, height)):
            implot.setup_axes("lag of shaft (ms)", "r", fit, fit)
            implot.setup_legend(implot.Location_.north_east)
            for kind in EVENT_KINDS:
                if np.isfinite(e.xcorr[kind]).any():
                    peak = e.xcorr_lags_ms[np.nanargmax(e.xcorr[kind])]
                    line(f"{kind}: peak {peak:+.2f} ms", e.xcorr[kind], x=e.xcorr_lags_ms, color=KIND_RGB[kind])
            implot.end_plot()
        imgui.same_line()
        distance = np.array([d for _, _, d, _ in e.sync], np.float64)
        if not np.isfinite(distance).any():
            imgui.text_disabled("Trace the dendrite in mbo stack-annotate\nfor synchrony against distance.")
        elif implot.begin_plot("##sync", imgui.ImVec2(third, height)):
            implot.setup_axes("distance along dendrite (um)", "synchrony", fit, fit)
            share = np.array([s for *_, s in e.sync], np.float64)
            implot.plot_scatter("##sync", distance, share, implot.Spec(marker_fill_color=vec4(KIND_RGB["local"])))
            implot.end_plot()
        imgui.text_disabled(
            f"{len(e.pairs)} spines, each with its shaft; ratio of mean heights; correlation within the "
            "average's window of each event; synchrony: share of two spines' events that are not global within the coincidence window"
        )

    def _draw_pair_picker(self) -> None:
        """A button over the plots that lists each plotted spine with the shaft it is measured against."""
        if imgui.small_button("pairs"):
            imgui.open_popup("##pairs")
        imgui.set_item_tooltip("Pick the shaft each spine is measured against; the nearest one unless picked.")
        if not imgui.begin_popup("##pairs"):
            return
        picked = self._picked_rows()
        shafts = [r for r in picked if self._role(r) == "shaft"]
        ids = [self.row_id(r) for r in shafts]
        for spine in (r for r in picked if self._role(r) == "spine"):
            now = self.pairs.get(self.row_id(spine), "")
            changed, i = imgui.combo(
                f"{spine.name}##{spine.key}", ids.index(now) + 1 if now in ids else 0, ["nearest", *(r.name for r in shafts)]
            )
            if changed:
                self.write(self.set_pair, spine, shafts[i - 1] if i else None)
        imgui.end_popup()

    def _draw_readout_settings(self) -> None:
        s = self.readout
        picked = self._picked_rows()
        name, *_ = self._readout_span()
        imgui.text_disabled(f"over {name}")
        if picked:
            trigger = self._trigger_row(picked)
            changed, i = imgui.combo(
                "trigger", picked.index(trigger), [r.name for r in picked]
            )
            if changed:
                self.trigger = picked[i].key
        changed, i = imgui.combo(
            "events are", 0 if s.polarity == 1 else 1, ["peaks", "troughs"]
        )
        if changed:
            s.polarity = 1 if i == 0 else -1
        for label, name, low in (
            ("threshold (SD)", "threshold_sd", 0.1),
            ("gap (ms)", "gap_ms", 0.0),
            ("before (ms)", "before_ms", 0.1),
            ("after (ms)", "after_ms", 0.1),
            ("bins (Hz)", "resolution_hz", 0.01),
            ("skip start (s)", "skip_s", 0.0),
        ):
            _, value = imgui.input_float(label, getattr(s, name), 0.0, 0.0, "%g")
            setattr(s, name, max(value, low))
        imgui.set_item_tooltip(
            "Left out unless a window is active: a scan opens on a transient on every row."
        )
        _, value = imgui.input_float("coincidence (ms)", s.coincidence_ms, 0.0, 0.0, "%g")
        s.coincidence_ms = max(value, 0.0)
        imgui.set_item_tooltip("Events of several rows this close are one event.")
        _, value = imgui.input_int("global rows", s.global_rows, 0, 0)
        s.global_rows = max(value, 1)
        imgui.set_item_tooltip("An event on a shaft and at least this many rows is global.")
        _, self.show_events = imgui.checkbox(
            "mark events on the trace", self.show_events
        )
        imgui.begin_disabled(self.readouts is None or self._exporting is not None)
        if imgui.button("Save read-outs") and self.readouts is not None:
            munit = str(self.unit).rsplit("/", 1)[-1]
            stem = Path(self.folder) / f"{self.path.stem}_{munit}_{self.view.kind}"
            self._exporting = self._worker.submit(write_readouts, self.readouts, stem)
        imgui.end_disabled()
        imgui.set_item_tooltip("Spectrum, correlation, average and events as CSVs.")
