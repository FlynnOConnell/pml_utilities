"""The trace rows behind the ROIs table: the ones listed, their cells and stats."""

from __future__ import annotations

import numpy as np

from mbo_utilities.annotation import DENOISED
from mbo_utilities.gui.roi._shared import PIXEL_RADIUS


class TraceTableMixin:
    """The trace rows behind the ROIs table: the ones listed, their cells and stats."""

    def _line_rows(self) -> list[tuple]:
        """Trace keys the ROIs table pins over its ROI rows: every row that stands for no drawn or algo ROI (a scanned line, a results file's domain of several lines), a line's only on its slice while the plane filter is on."""
        z, c = self.slice.z, self.slice.c
        # a run's row of an ROI whose own row carries the run's trace is that row, not another
        joined = {
            run.key
            for target, (kind, run) in self._run_kinds.items()
            if any(
                kind in t.kinds for t in self.traces if self._run_target(t) == target
            )
        }
        out = []
        for key in self.traces.keys:
            trace = self.traces.get(key)
            if (
                trace.stands_for_roi
                or trace.source == "pixel"
                or self._set_by_name(trace.source) is not None
                or key in joined
            ):
                continue
            if (
                self.order.plane is not None
                and "line" in trace.extra
                and (trace.z, trace.c) != (z, c)
            ):
                continue
            out.append(key)
        return out

    def _trace_rows(self) -> list[tuple]:
        """Every trace key in insertion order, or only the
        ones placed on the slice on screen (drawn ROIs, loaded components,
        scanned lines and pixel averages read on the channel and z-plane
        shown; a results file's rows have no slice and always show).
        """
        keys = self.traces.keys
        if not self.traces_this_slice or self.store.nz <= 1:
            return keys
        z, c = self.slice.z, self.slice.c
        out = []
        for key in keys:
            trace = self.traces.get(key)
            placed = trace is not None and (
                trace.stands_for_roi
                or trace.source == "pixel"
                or "line" in trace.extra
                or self._set_by_name(trace.source) is not None
            )
            if not placed or (trace.z == z and trace.c == c):
                out.append(key)
        return out

    def _trace_cells(self, key) -> tuple:
        """The text of one row's roi / z / c / engine / source columns."""
        trace = self.traces.get(key)
        _v, shown = self._trace_shown(key)
        if trace is None:
            return (shown, "", "", "", "")
        # a results file's rows have no slice to name
        placed = (
            trace.stands_for_roi
            or trace.source == "pixel"
            or "line" in trace.extra
            or self._set_by_name(trace.source) is not None
        )
        if not placed:
            return (shown, "", "", trace.engine, trace.source)
        return (
            shown,
            f"{trace.z + 1}",
            f"{trace.c}",
            trace.engine,
            trace.source + self._binning_tag(key),
        )

    def _trace_stat(self, key) -> tuple[int, float, float, float]:
        """``(frames, mean, peak, snr)`` of the displayed trace,
        cached until the trace sets change; snr is peak over baseline in
        robust sd units.
        """
        got = self._trace_stats.get(key)
        if got is None:
            y = self._display(key)
            f = y if y is not None else np.zeros(0, np.float32)
            if f.size:
                med = float(np.median(f))
                mad = float(np.median(np.abs(f - med)))
                peak = float(f.max())
                snr = (peak - med) / (1.4826 * mad) if mad > 0 else 0.0
                got = (int(f.size), float(f.mean()), peak, snr)
            else:
                got = (0, 0.0, 0.0, 0.0)
            self._trace_stats[key] = got
        return got

    def delete_trace_row(self, key) -> None:
        """Delete one trace row. A drawn ROI keeps its mask (and its other
        rows); an algo component is its trace, so it is marked for deletion.
        """
        self.trace_sel.discard(key)
        pair = self._key_to_pair(key)
        if pair is not None and pair[0] >= 0:
            self.mark([pair], True)
            return
        if self.traces.remove(key) is not None:
            self.status = "deleted trace"

    def _row_peaks(self) -> np.ndarray:
        """The peak of each row's displayed traces, NaN for a row without any."""
        peaks = np.full(len(self.rows), np.nan)
        for row, (si, k) in enumerate(self.rows):
            # mid store event the rows can still name an ROI the store just dropped
            if si < 0 and k >= self.n_rois or si >= len(self.derived):
                continue
            if si < 0:
                keys = [t.key for t in self.traces.for_roi(self.store.rois[k].uid)]
            else:
                keys = self._member_keys(si, k)
            values = [self._trace_stat(key)[2] for key in keys if key in self.traces]
            if values:
                peaks[row] = max(values)
        return peaks

    def _member_keys(self, si: int, k: int) -> list[tuple]:
        """Trace keys of algo row ``k`` of set ``si``: its own row, else its promoted ROI's."""
        s = self.derived[si]
        key = ("member", s.name, k)
        if key in self.traces:
            return [key]
        index = self._promoted.get((s.name, k))
        if index is None:
            return []
        return [t.key for t in self.traces.for_roi(self.store.rois[index].uid)]

    def _denoised_tag(self, keys) -> str:
        """`` · vnoiser`` when a row among ``keys`` carries that pipeline's denoised trace of the ROI."""
        made = dict.fromkeys(
            kind[len(DENOISED) + 2 : -1]
            for key in keys
            if key in self.traces
            for kind in self.traces.get(key).kinds
            if kind.startswith(f"{DENOISED} (")
        )
        return "".join(f" · {name}" for name in made)

    def _format_cell(self, name: str, item) -> str:
        """One cell of the ROIs table; ``item`` is a row, a pixel average's key, or ``("trace", key)`` for a line row."""
        if isinstance(item, tuple) and item[0] == "trace":
            _shown, z, _c, engine, source = self._trace_cells(item[1])
            if name == "source":
                trace = self.traces.get(item[1])
                scanned = trace is not None and trace.engine == "mean" and "line" in trace.extra
                if trace is not None and "unit" in trace.extra:
                    return trace.engine
                return ("scan" if scanned else source or engine) + self._denoised_tag([item[1]])
            if name == "z":
                return z
            if name == "peak":
                return f"{self._trace_stat(item[1])[2]:.3g}"
            return ""
        if isinstance(item, tuple):
            trace = self.traces.get(self.pixels.get(item))
            peak = "" if trace is None else f"{self._trace_stat(trace.key)[2]:.3g}"
            side = 2 * PIXEL_RADIUS + 1
            return {"source": "pixel", "area": f"{side * side}", "peak": peak}.get(
                name, ""
            )
        si, k = self.rows[item]
        if name == "label":
            if si < 0 and self.store.rois[k].note:
                return self.store.rois[k].note
            return self.classes.name_of(item) if self.classes.labels[item] >= 0 else ""
        if name == "source":
            # the algorithm, not the run name: the source filter lists run names
            if si < 0:
                keys = [t.key for t in self.traces.for_roi(self.store.rois[k].uid)]
                return "drawn" + self._denoised_tag(keys)
            s = self.derived[si]
            algo = s.algo or s.name
            algo = f"{algo} · promoted" if (s.name, k) in self._promoted else algo
            return algo + self._denoised_tag(self._member_keys(si, k))
        if name == "z":
            z = self.store.rois[k].plane if si < 0 else self.derived[si].z
            return self._plane_label(z)
        if name == "ok":
            return "" if si < 0 else ("yes" if self.derived[si].accepted[k] else "no")
        if name == "del":
            return "x" if self.order.columns["del"][item] else ""
        value = self.order.columns[name][item]
        if np.isnan(value):
            return ""
        return f"{int(value)}" if name == "area" else f"{float(value):.3g}"
