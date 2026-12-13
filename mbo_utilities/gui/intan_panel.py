"""An Intan recording's panels: the recordings of its folder, its rows and their traces.

A row is a channel, the difference of two amplifier channels (an EEG or EMG
pair), a column of a per-frame camera table found beside the recording
(``analysis.frame_tables``, placed on the digital line with as many pulses as
it has rows), the recording's sleep stages or one of the per-epoch numbers
they were decided from (``analysis.sleep_stages``). The stages are scored when
a recording with an EEG and an EMG row opens, and again when either row or the
notch changes. ``review`` opens them in SomnoScope's review window; a stage
corrected there shows here and stops the rescoring.

:class:`IntanPanel` draws each into whatever imgui window is open and opens
none of its own, so a host docks them as tabs or floats them:
``gui/intan_app.py`` is a window of its own, which ``gui/intan_view.py``
opens from the Studio and keeps on the Studio's playhead.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib.colors
import numpy as np
from imgui_bundle import imgui, imgui_ctx, implot

from mbo_utilities import log
from mbo_utilities.analysis.frame_tables import (
    VIDEO_SUFFIXES,
    CameraVideo,
    find_camera_files,
    read_frame_table,
)
from mbo_utilities.analysis.pulses import counted_line, pulse_trains
from mbo_utilities.analysis.sleep_stages import (
    FEATURES,
    OVERRIDES_FILE,
    STAGES,
    STAGES_FILE,
    read_epochs,
    read_staging_inputs,
    stage_recording,
    stage_spans,
    stages_folder,
    write_review_cache,
)
from mbo_utilities.arrays.intan import IntanArray, rhd_near, rhd_recordings, rhd_started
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
from mbo_utilities.gui.launch import LaunchedWindow, launch_window, tk_python
from mbo_utilities.preferences import get_intan_differences, set_intan_differences

logger = log.get("gui.intan_panel")

__all__ = ["IntanPanel", "Row", "Samples", "load_channel", "load_difference"]

ROW_HEIGHT = 120
# a digital input's row against an analog channel's, and what the time axis adds to the bottom row
DIGITAL_SHARE = 0.4
STAGES_SHARE = 0.7
STAGES_KEY = "sleep stages"
STAGE_COLORS = {
    "W": (0.95, 0.75, 0.25),
    "REM": (0.90, 0.35, 0.35),
    "NREM": (0.35, 0.60, 0.95),
    "Twitch": (0.60, 0.85, 0.50),
    "Unknown": (0.55, 0.55, 0.55),
}
NOTCHES = {"60 Hz": 60.0, "50 Hz": 50.0, "off": None}
AXIS_SHARE = 0.35
# amplifier channels ticked when a recording opens; a probe has more than fit a screen
FIRST_AMPLIFIERS = 8
TRAIN_STARTS_LISTED = 8
SPAN_COLOR = (1.0, 1.0, 1.0)
SPAN_ALPHA = 0.08
ERROR = imgui.ImVec4(1.0, 0.45, 0.45, 1.0)
READING = imgui.ImVec4(0.95, 0.85, 0.35, 1.0)


def prepare_review(arr, eeg, emg, folder) -> str:
    """Write the cache SomnoScope's review window opens and return the interpreter the window runs on."""
    write_review_cache(arr, eeg, emg, folder)
    return tk_python()


def load_channel(arr, c: int, digital: bool) -> tuple[MinMaxPyramid, dict | None]:
    """Channel ``c`` over the whole recording, with its pulse trains when it is a digital input."""
    y = arr[:, c, 0, 0, 0]
    return MinMaxPyramid(0.0, 1.0 / arr.fs, y), pulse_trains(y, arr.fs) if digital else None


def load_difference(arr, plus: int, minus: int) -> tuple[MinMaxPyramid, None]:
    """Channel ``plus`` less channel ``minus`` over the whole recording."""
    return MinMaxPyramid(0.0, 1.0 / arr.fs, arr[:, plus, 0, 0, 0] - arr[:, minus, 0, 0, 0]), None


class Samples:
    """Values at their own times, drawn as they are (a camera's frames at its trigger pulses)."""

    def __init__(self, t: np.ndarray, y: np.ndarray):
        self.t, self.y = t, y

    def view(self, x0: float, x1: float, columns: int) -> tuple[np.ndarray, np.ndarray]:
        i0, i1 = np.searchsorted(self.t, [x0, x1])
        return self.t[max(i0 - 1, 0) : i1 + 1], self.y[max(i0 - 1, 0) : i1 + 1]


@dataclass
class Row:
    """One row of the panel: ``key`` is a channel's index, else the row's name; ``kind`` a channel kind, ``difference``, ``table``, ``stages`` or ``feature``."""

    key: int | str
    name: str
    unit: str
    kind: str


def differences_path(recording) -> Path:
    """The file a recording's difference rows are kept in, beside its first file."""
    recording = Path(recording)
    return recording.parent / f"{recording.stem}.differences.json"


def channel_rgb(c: int) -> tuple[float, float, float]:
    return matplotlib.colors.to_rgb(COLORS["dark"][c % len(COLORS["dark"])])


class IntanPanel:
    """One Intan recording on screen: the recordings of its folder, its channels, the ticked ones' traces."""

    def __init__(self, path=None):
        self.arr: IntanArray | None = None
        self.recordings: list[dict] = []
        self.shown: dict[int | str, bool] = {}
        self.error = ""
        # (name, plus, minus) channel names; the ones this recording holds both channels of are rows
        self.differences: list[tuple[str, str, str]] = []
        self.stages: dict[str, np.ndarray] = {}
        # SomnoScope's epoch table by column, behind the stages row's hover and the feature rows
        self.epochs: dict[str, np.ndarray] = {}
        # the rows the stages are scored from (a difference's or a channel's name, none when empty), the notch, and the staging's status line
        self.stage_inputs = {"eeg": "", "emg": ""}
        self.notch = next(iter(NOTCHES))
        self.staging_note = ""
        self._staging: Future | None = None
        # the channels and notch the stages were last scored from, or tried with
        self._staged: tuple | None = None
        # epochs corrected by hand; any stops rescoring
        self._corrected = 0
        # SomnoScope's review window on this staging: its cache being written, the window, and the staging files as last read
        self._caching: Future | None = None
        self._review: LaunchedWindow | None = None
        self._review_read: tuple = ()
        self._review_looked = 0.0
        self._tables: dict[str, str] | None = None
        # the camera's video and each frame's time on the recording, once a digital input holds its trigger pulses
        self.video: tuple[CameraVideo, np.ndarray] | None = None
        # set by the host: draws a (Y, X) uint8 frame into a texture of its backend and returns the ImTextureRef
        self.texture = None
        self.video_note = "no camera video with a trigger line on this recording"
        self._frame: tuple | None = None
        self._new_difference = ["", "", ""]
        self._loaded: dict[int | str, tuple[MinMaxPyramid | Samples, dict | None]] = {}
        self._pending: dict[int | str, Future] = {}
        self._failed: set[int | str] = set()
        self._reader = ThreadPoolExecutor(max_workers=1)
        # a host's time on this recording and the stretch of it another recording covers, in seconds
        self.cursor: float | None = None
        self.span: tuple[float, float] | None = None
        self._x_range: tuple[float, float] | None = None
        # the time axis as last drawn and the rows it was drawn for: a row that joins would reset it to implot's 0 to 1
        self._view: tuple[float, float] | None = None
        self._drawn: tuple = ()
        if path is not None:
            self.open(path)

    def open(self, path) -> None:
        """Show the recording ``path`` leads to: a ``.rhd`` file, a folder of them, or a session folder or file near them (``rhd_near``)."""
        path = rhd_near(path)
        try:
            arr = IntanArray(path)
            recordings = rhd_recordings(arr.filenames[0].parent.glob("*.rhd"))
        except (OSError, ValueError) as e:
            self.error = f"{path.name}: {e}"
            return
        for future in self._pending.values():
            future.cancel()
        self._pending, self._loaded, self._failed = {}, {}, set()
        self._tables, self._staging, self.staging_note = None, None, ""
        self._caching = self._review = None
        self._drop_video()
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
        # the recording's own differences; one with none takes the last ones added on this machine
        kept = differences_path(arr.filenames[0])
        self.differences = (
            [tuple(row) for row in json.loads(kept.read_text())]
            if kept.exists()
            else get_intan_differences()
        )
        names = arr.metadata["channel_names"]
        paired = {name for _, plus, minus in self.differences if plus in names and minus in names for name in (plus, minus)}
        # a channel that is half of a difference starts unticked: its difference is the row
        self.shown = {
            c: kind != "amplifier" or (c in amplifiers[:FIRST_AMPLIFIERS] and names[c] not in paired)
            for c, kind in enumerate(kinds)
        }
        for signal in self.stage_inputs:
            named = [name for name, _, _ in self.differences if name.lower().startswith(signal)]
            self.stage_inputs[signal] = named[0] if named else ""
        folder = stages_folder(arr.filenames[0])
        self.stages, self.epochs, self._staged, self._corrected = {}, {}, None, 0
        if (folder / STAGES_FILE).exists():
            self._staged = read_staging_inputs(folder)
            self._take_stages()
        if self._staged is not None:
            # the rows and notch a kept staging came from, so opening it scores nothing
            eeg, emg, notch_hz = self._staged
            self.stage_inputs = {"eeg": self._row_of(eeg), "emg": self._row_of(emg)}
            self.notch = next((name for name, hz in NOTCHES.items() if hz == notch_hz), self.notch)
        self.cursor = self.span = None
        self._x_range = (0.0, arr.nt / arr.fs)

    def _drop_video(self) -> None:
        if self.video is not None:
            self.video[0].close()
        self.video = self._frame = None

    def close(self) -> None:
        self._reader.shutdown(wait=False, cancel_futures=True)
        self._drop_video()

    def rows(self) -> list[Row]:
        """Every row the recording has: its channels, the differences it holds both channels of, the camera tables placed on it, its sleep stages."""
        md = self.arr.metadata
        names = md["channel_names"]
        rows = [
            Row(c, name, md["channel_units"][c], md["channel_kinds"][c])
            for c, name in enumerate(names)
        ]
        rows += [
            Row(name, name, md["channel_units"][names.index(plus)], "difference")
            for name, plus, minus in self.differences
            if plus in names and minus in names
        ]
        rows += [Row(name, name, "", "table") for name in self._tables or ()]
        if self.stages:
            rows.append(Row(STAGES_KEY, STAGES_KEY, "", "stages"))
            rows += [Row(name, name, unit, "feature") for name, unit in FEATURES.values()]
        return rows

    def _load(self, row: Row) -> Future:
        names = self.arr.metadata["channel_names"]
        if row.kind == "difference":
            plus, minus = next(d[1:] for d in self.differences if d[0] == row.key)
            return self._reader.submit(load_difference, self.arr, names.index(plus), names.index(minus))
        return self._reader.submit(load_channel, self.arr, row.key, row.kind == "digital_in")

    def _place_camera(self, lines: dict) -> None:
        """Put the camera files beside the recording on the digital line with as many pulses as they have frames: each table column, and the first video."""
        self._tables = {}
        for path in find_camera_files(self.arr.filenames[0], VIDEO_SUFFIXES):
            try:
                video = CameraVideo(path)
            except ImportError as e:
                self.video_note = str(e)
                break
            line = counted_line(lines, video.n_frames)
            if line is None:
                self.video_note = f"{path.name}: no single digital input has {video.n_frames} pulses"
                video.close()
                continue
            self.video = video, lines[line]["edges"][: video.n_frames] / self.arr.fs
            break
        for path in find_camera_files(self.arr.filenames[0], (".csv",)):
            for name, values in read_frame_table(path).items():
                line = counted_line(lines, len(values))
                if line is None:
                    logger.warning(f"{path.name}: no single digital input has {len(values)} pulses; {name} is not shown")
                    continue
                edges = lines[line]["edges"][: len(values)]
                self._loaded[name] = Samples(edges / self.arr.fs, values[: len(edges)]), None
                self._tables[name] = f"{path.name}: frame k at pulse k of {line}"

    def poll(self) -> None:
        """Read the ticked rows and every digital input not read yet, one at a time off the draw thread; once a frame."""
        if self.arr is None:
            return
        for key, future in list(self._pending.items()):
            if not future.done():
                continue
            del self._pending[key]
            if future.exception() is not None:
                self.error = f"{key}: {future.exception()}"
                self.shown[key] = False
                self._failed.add(key)
            else:
                self._loaded[key] = future.result()
        for row in self.rows():
            if row.kind in ("table", "stages", "feature"):
                continue
            # a read that failed unticked its row; ticking it again reads it again
            wanted = self.shown.setdefault(row.key, True) or (
                row.kind == "digital_in" and row.key not in self._failed
            )
            if wanted and row.key not in self._loaded and row.key not in self._pending:
                self._pending[row.key] = self._load(row)
        if self._tables is None:
            lines = self.digital_trains()
            if lines is not None:
                self._place_camera(lines)
        if self._staging is not None and self._staging.done():
            failed, self._staging = self._staging.exception(), None
            if failed is not None:
                self.staging_note = str(failed)
            else:
                self._take_stages()
        scored_from = self._scored_from()
        if scored_from is not None and scored_from != self._staged and self._staging is None and not self._corrected:
            self.stage()
        if self._caching is not None and self._caching.done():
            cached, self._caching = self._caching, None
            if cached.exception() is not None:
                self.staging_note = str(cached.exception())
            else:
                folder = stages_folder(self.arr.filenames[0])
                args = ["gui", "--open-existing", "--cache", str(folder / "cache"), "--output", str(folder)]
                self._review = LaunchedWindow(
                    launch_window("mouse_sleep_staging", args, "somnoscope", cached.result()), "somnoscope", "SomnoScope"
                )
                self._review_read = self._staging_written()
        if self._review is not None and time.monotonic() - self._review_looked > 1.0:
            self._review_looked = time.monotonic()
            ended = self._review.poll()
            if ended is not None or self._staging_written() != self._review_read:
                self._review_read = self._staging_written()
                self._take_stages()
            if ended is not None:
                self._review = None
                self.error = ended or self.error

    def set_differences(self, differences: list[tuple[str, str, str]]) -> None:
        """Make ``differences`` the recording's rows and keep them: beside the recording for whoever opens it, and as this machine's last."""
        dropped = {d[0] for d in self.differences} - {d[0] for d in differences}
        self.differences = differences
        for name in dropped:
            self._loaded.pop(name, None)
        set_intan_differences(differences)
        try:
            differences_path(self.arr.filenames[0]).write_text(json.dumps(differences, indent=1))
        except OSError as e:
            self.error = f"differences kept on this machine only: {e}"

    def add_difference(self, name: str, plus: str, minus: str) -> None:
        """A row ``name`` of channel ``plus`` less channel ``minus``."""
        self._loaded.pop(name, None)
        self.set_differences([d for d in self.differences if d[0] != name] + [(name, plus, minus)])

    def remove_difference(self, name: str) -> None:
        self.set_differences([d for d in self.differences if d[0] != name])

    def _stage_input(self, name: str) -> tuple[str, str | None]:
        """The ``(plus, minus)`` channel names of the row ``name``: a difference's pair, or the channel alone."""
        return next((tuple(d[1:]) for d in self.differences if d[0] == name), (name, None))

    def _row_of(self, channels: tuple) -> str:
        """The row whose ``_stage_input`` is ``channels``: the channel's own, else the difference of that pair; empty when the recording has no such difference."""
        if channels[1] is None:
            return channels[0]
        return next((d[0] for d in self.differences if tuple(d[1:]) == channels), "")

    def _scored_from(self) -> tuple | None:
        """The EEG and EMG channels and the notch the stages are to be scored from; None while either row is unpicked."""
        if not all(self.stage_inputs.values()):
            return None
        eeg, emg = (self._stage_input(self.stage_inputs[signal]) for signal in ("eeg", "emg"))
        return eeg, emg, NOTCHES[self.notch]

    def _take_stages(self) -> None:
        """Read the recording's kept staging: the stages, each feature as a row at its epochs' centres, and the status line."""
        self.epochs = read_epochs(stages_folder(self.arr.filenames[0]))
        self.stages = stage_spans(self.epochs)
        centres = (self.epochs["start_s"] + self.epochs["end_s"]) / 2
        for column, (name, _) in FEATURES.items():
            self._loaded[name] = Samples(centres, self.epochs[column]), None
            self.shown.setdefault(name, False)
        minutes = [
            f"{stage} {np.diff(self.stages[stage]).sum() / 60:.1f} min" for stage in STAGES if stage in self.stages
        ]
        flagged = int((self.epochs["needs_review"] == "True").sum())
        self._corrected = int((self.epochs["manual_stage"] != "").sum())
        self.staging_note = "   ".join(minutes) + f"\n{flagged} of {len(centres)} epochs flagged for review"
        if self._corrected:
            self.staging_note += f"   {self._corrected} corrected by hand"

    def _staging_written(self) -> tuple:
        """The modification times of the staging's epochs file and corrections file; 0 for a file not there."""
        folder = stages_folder(self.arr.filenames[0])
        return tuple(
            path.stat().st_mtime_ns if path.exists() else 0 for path in (folder / STAGES_FILE, folder / OVERRIDES_FILE)
        )

    def review(self) -> None:
        """Open the staging in SomnoScope's review window, a process of its own, once its cache is written; a stage corrected there shows here within a second."""
        self._caching = self._reader.submit(
            prepare_review, self.arr, *self._staged[:2], stages_folder(self.arr.filenames[0])
        )

    def _staging_progress(self, fraction: float, message: str) -> None:
        self.staging_note = f"{fraction:.0%}  {message}"

    def stage(self) -> None:
        """Score the recording's sleep stages from the rows picked, off the draw thread and after the rows queued before it, into ``stages_folder``."""
        self.staging_note = "staging"
        self._staged = self._scored_from()
        self._staging = self._reader.submit(
            stage_recording,
            self.arr,
            *self._staged[:2],
            stages_folder(self.arr.filenames[0]),
            self._staged[2],
            self._staging_progress,
        )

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
        """One row per channel, difference, camera table column, the sleep stages and their features; a tick plots it. Under them, a new difference and the rows the stages are scored from."""
        if self.arr is None:
            imgui.text_disabled("no recording open")
            return
        rows = self.rows()
        controls = imgui.get_frame_height_with_spacing() * 3 + imgui.get_text_line_height_with_spacing() * 2
        flags = imgui.TableFlags_.row_bg | imgui.TableFlags_.scroll_y
        if imgui.begin_table("##channels", 5, flags, imgui.ImVec2(0, -controls)):
            imgui.table_setup_scroll_freeze(0, 1)
            imgui.table_setup_column("row", imgui.TableColumnFlags_.width_stretch)
            for name in ("unit", "pulses", "period (ms)", "trains"):
                imgui.table_setup_column(name, imgui.TableColumnFlags_.width_fixed)
            imgui.table_headers_row()
            swatch = imgui.get_font_size()
            for i, row in enumerate(rows):
                imgui.table_next_row()
                imgui.table_next_column()
                imgui.color_button(
                    f"##color{i}",
                    vec4(channel_rgb(i)),
                    imgui.ColorEditFlags_.no_tooltip,
                    imgui.ImVec2(swatch, swatch),
                )
                imgui.same_line()
                _, self.shown[row.key] = imgui.checkbox(
                    f"{row.name}##{i}", self.shown.get(row.key, True)
                )
                if row.kind == "table":
                    imgui.set_item_tooltip(self._tables[row.key])
                if row.kind == "feature":
                    imgui.set_item_tooltip("SomnoScope, one value per epoch")
                if row.kind == "difference":
                    imgui.set_item_tooltip("{} - {}".format(*self._stage_input(row.key)))
                    imgui.same_line()
                    if imgui.small_button(f"x##{i}"):
                        self.remove_difference(row.key)
                    imgui.set_item_tooltip("remove this difference")
                imgui.table_next_column()
                imgui.text_disabled(row.unit)
                trains = self._loaded[row.key][1] if row.key in self._loaded else None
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
        amplifiers = [row.name for row in rows if row.kind == "amplifier"]
        scored = [row.key for row in rows if row.kind == "difference"] + amplifiers
        em = imgui.get_font_size()
        new = self._new_difference
        for i, label in ((1, "-##plus"), (2, "##minus")):
            if new[i] not in amplifiers:
                new[i] = amplifiers[min(i - 1, len(amplifiers) - 1)] if amplifiers else ""
            imgui.set_next_item_width(em * 6)
            changed, at = imgui.combo(label, amplifiers.index(new[i]) if amplifiers else 0, amplifiers)
            if changed:
                new[i] = amplifiers[at]
            imgui.same_line()
        imgui.set_next_item_width(em * 5)
        _, new[0] = imgui.input_text_with_hint("##name", "name", new[0])
        imgui.same_line()
        imgui.begin_disabled(not new[0] or new[1] == new[2])
        if imgui.button("add"):
            self.add_difference(*new)
            new[0] = ""
        imgui.end_disabled()
        imgui.set_item_tooltip("add a row: the first channel less the second (EEG, EMG)")
        scored = ["", *scored]
        # a staging corrected by hand is kept as scored
        imgui.begin_disabled(bool(self._corrected))
        for signal in ("eeg", "emg"):
            if self.stage_inputs[signal] not in scored:
                self.stage_inputs[signal] = ""
            imgui.set_next_item_width(em * 6)
            changed, at = imgui.combo(
                signal.upper(), scored.index(self.stage_inputs[signal]), ["none", *scored[1:]]
            )
            if changed:
                self.stage_inputs[signal] = scored[at]
            imgui.set_item_tooltip(f"the {signal.upper()} row SomnoScope scores sleep stages from")
            imgui.same_line()
        imgui.new_line()
        imgui.set_next_item_width(em * 6)
        changed, at = imgui.combo("EMG notch", list(NOTCHES).index(self.notch), list(NOTCHES))
        if changed:
            self.notch = list(NOTCHES)[at]
        imgui.end_disabled()
        imgui.same_line()
        imgui.begin_disabled(
            not self.stages or self._staged is None or self._caching is not None or self._review is not None
        )
        if imgui.button("review"):
            self.review()
        imgui.end_disabled()
        imgui.set_item_tooltip("correct stages in SomnoScope's review window; a correction shows here and stops rescoring")
        imgui.text_disabled(self.staging_note)
        imgui.set_item_tooltip(f"scored by SomnoScope into {stages_folder(self.arr.filenames[0])}")

    def draw_video(self) -> None:
        """The camera's frame at ``cursor``, fitted to the space left, over its frame number and time."""
        if self.video is None or self.texture is None or self.cursor is None:
            imgui.text_disabled(self.video_note)
            return
        video, times = self.video
        k = int(np.clip(np.searchsorted(times, self.cursor, side="right") - 1, 0, len(times) - 1))
        if self._frame is None or self._frame[0] != k:
            pixels = video.frame(k)
            self._frame = k, self.texture(pixels), pixels.shape
        _, ref, (height, width) = self._frame
        avail = imgui.get_content_region_avail()
        scale = min(avail.x / width, (avail.y - imgui.get_text_line_height_with_spacing()) / height)
        imgui.image(ref, imgui.ImVec2(width * scale, height * scale))
        imgui.text_disabled(f"{video.path.name}   frame {k + 1} of {video.n_frames}   {times[k]:.3f} s")

    def draw_traces(self) -> float | None:
        """The ticked rows stacked on one time axis, digital inputs and the sleep stages in shorter rows.

        ``span`` is shaded and ``cursor`` is a line the user can drag; returns
        the time it was dragged to this frame, else None.
        """
        if self.arr is None:
            imgui.text_disabled("File > Open .rhd shows a recording's channels.")
            return None
        rows = [(i, row) for i, row in enumerate(self.rows()) if self.shown.get(row.key, True)]
        if not rows:
            imgui.text_disabled("no row ticked")
            return None
        if self._x_range is None and self._drawn != tuple(i for i, _ in rows):
            self._x_range = self._view
        self._drawn = tuple(i for i, _ in rows)
        moved = None
        shares = [
            {"digital_in": DIGITAL_SHARE, "stages": STAGES_SHARE}.get(row.kind, 1.0) for _, row in rows
        ]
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
                    for i, row in rows:
                        dragged = self._draw_row(i, row, row is rows[-1][1], int(avail.x))
                        moved = dragged if dragged is not None else moved
        self._x_range = None
        return moved

    def _draw_stages(self) -> None:
        """Each stage's spans as blocks in its own lane of the open plot, ``STAGES`` from the top; hovering an epoch shows its stage, rule and review reason."""
        pos, size = implot.get_plot_pos(), implot.get_plot_size()
        draw = implot.get_plot_draw_list()
        implot.push_plot_clip_rect()
        for lane, stage in enumerate(reversed(STAGES)):
            col = imgui.get_color_u32(vec4(STAGE_COLORS[stage]))
            for start, stop in self.stages.get(stage, ()):
                p0 = implot.plot_to_pixels(float(start), lane + 0.9)
                p1 = implot.plot_to_pixels(float(stop), lane + 0.1)
                if p1.x >= pos.x and p0.x <= pos.x + size.x:
                    draw.add_rect_filled(p0, imgui.ImVec2(max(p1.x, p0.x + 1.0), p1.y), col)
        implot.pop_plot_clip_rect()
        if not implot.is_plot_hovered():
            return
        at, epochs = implot.get_plot_mouse_pos().x, self.epochs
        k = int(np.searchsorted(epochs["start_s"], at, side="right")) - 1
        if k < 0 or at >= epochs["end_s"][k]:
            return
        scored = "by hand" if epochs["manual_stage"][k] else f"rule score {float(epochs['confidence'][k]):.2f}"
        imgui.set_tooltip(
            f"{epochs['final_stage'][k]}   {epochs['start_s'][k]:g} to {epochs['end_s'][k]:g} s   {scored}\n"
            f"{epochs['decision_path'][k]}   {epochs['review_reason'][k]}"
        )

    def _draw_row(self, i: int, row: Row, last: bool, columns: int) -> float | None:
        if not implot.begin_plot(f"##row{i}", imgui.ImVec2(-1, 0), implot.Flags_.no_title):
            return None
        seconds = self.arr.nt / self.arr.fs
        digital, stages = row.kind == "digital_in", row.kind == "stages"
        implot.setup_axes(
            "time (s)" if last else "",
            row.unit,
            implot.AxisFlags_.none if last else X_AXIS_HIDDEN,
            implot.AxisFlags_.lock | (implot.AxisFlags_.no_tick_labels if digital else 0)
            if digital or stages
            else implot.AxisFlags_.auto_fit | implot.AxisFlags_.range_fit,
        )
        if digital:
            implot.setup_axis_limits(implot.ImAxis_.y1, -0.2, 1.6, implot.Cond_.always)
        if stages:
            implot.setup_axis_limits(implot.ImAxis_.y1, 0.0, len(STAGES), implot.Cond_.always)
            implot.setup_axis_ticks(
                implot.ImAxis_.y1, [k + 0.5 for k in range(len(STAGES))], list(reversed(STAGES)), False
            )
        if self._x_range is not None:
            implot.setup_axis_limits(implot.ImAxis_.x1, *self._x_range, implot.Cond_.always)
        implot.setup_axis_limits_constraints(implot.ImAxis_.x1, 0.0, seconds)
        limits = implot.get_plot_limits()
        self._view = (limits.x.min, limits.x.max)
        if self.span is not None:
            bands([self.span[0]], [self.span[1]], SPAN_COLOR, SPAN_ALPHA)
        loaded = self._loaded.get(row.key)
        if stages:
            self._draw_stages()
        elif loaded is not None:
            x, y = loaded[0].view(limits.x.min, limits.x.max, columns)
            line(f"##line{i}", y, x=x, color=channel_rgb(i), legend=False)
        if not stages:
            implot.annotation(
                limits.x.min,
                limits.y.max,
                vec4(channel_rgb(i)) if loaded is not None else READING,
                imgui.ImVec2(4, 4),
                True,
                row.name if loaded is not None else "reading",
            )
        dragged = None
        if self.cursor is not None:
            at, _ = drag_vline(0, self.cursor, CURSOR_COLOR, tag=last)
            dragged = at if at != self.cursor else None
            if implot.is_plot_hovered() and imgui.get_io().key_shift and imgui.is_mouse_clicked(0):
                dragged = float(implot.get_plot_mouse_pos().x)
        implot.end_plot()
        return dragged
