"""The real-time window: MESc through its FemtoAPI server, and sleep stages of an Intan recording while it is written.

MESc: its state and file tree on a timer, a command console and a channel read, each exchange
timed and written to ``~/.mbo/logs/<stamp>_femto_api.jsonl``. Commands that change MESc (anything
not a getter or a reader) are refused until **allow commands that change MESc** is ticked.

Sleep: :class:`mbo_utilities.analysis.live_staging.LiveStager` on an RHX recording folder, one
stage per 5 s epoch once the baseline is on disk, written to ``live_epochs.csv`` beside it.

    mbo realtime                                   # MESc on this machine
    mbo realtime --intan D:/intan/sleep_261215     # and live sleep stages of that recording
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from imgui_bundle import hello_imgui, imgui, immapp, implot
from imgui_bundle import portable_file_dialogs as pfd

from mbo_utilities.analysis.live_staging import LiveSettings, LiveStager
from mbo_utilities.analysis.sleep_stages import STAGES, STAGING_FS
from mbo_utilities.femto_api import URL, Exchange, FemtoSession, changed_paths, is_read_only
from mbo_utilities.gui import _setup
from mbo_utilities.gui.imgui.lines import hlines, line, subplots, vec4
from mbo_utilities.gui.intan_panel import STAGE_COLORS
from mbo_utilities.preferences import get_intan_differences, get_mbo_dirs

__all__ = ["RealtimeWindow", "main", "open_realtime"]

TITLE = "Real time"
WINDOW_SIZE = (1500, 900)
LEFT_RATIO = 0.3
ERROR = imgui.ImVec4(1.0, 0.45, 0.45, 1.0)
STATE_COMMANDS = ("FemtoAPIMicroscope.getMicroscopeState()", "FemtoAPIMicroscope.getAcquisitionState()")
TREE_COMMAND = "FemtoAPIFile.getChildTree()"
PRESETS = ("FemtoAPIFile.getProcessingState()", *STATE_COMMANDS, TREE_COMMAND, "FemtoAPIFile.getFileList()")
HISTORY_KEPT = 500
CHANGES_KEPT = 200
ROWS_PLOTTED = 16
REPLY_SHOWN = 20_000  ## characters of a reply the console draws
READ_MAX_VALUES = 2_000_000  ## a larger slab as JSON is tens of MB of text for MESc to write and this window to parse
SLEEP_POLL_S = 1.0
STATE_SHOWN = 160  ## characters of a state reply in the changes list


def draw_json(value, label: str) -> None:
    """Any JSON value as a tree: containers open, leaves are ``label: value``."""
    if not isinstance(value, (dict, list)):
        imgui.bullet_text(f"{label}: {value}")
        return
    if imgui.tree_node(f"{label} ({len(value)})###{label}"):
        for key, inside in value.items() if isinstance(value, dict) else enumerate(value):
            draw_json(inside, str(key))
        imgui.tree_pop()


def pair_of(name: str, given: tuple | None) -> tuple[str, str]:
    """``(plus, minus)`` of the EEG or EMG: as given, else the Intan window's difference row of that name, else blank."""
    if given is not None:
        return given[0], given[1] if len(given) > 1 else ""
    row = next((r for r in get_intan_differences() if r[0].upper() == name), None)
    return ("", "") if row is None else (row[1], row[2])


class RealtimeWindow:
    """One connection to MESc and one live staging, and what each last answered."""

    def __init__(self, url: str = URL, intan=None, eeg: tuple | None = None, emg: tuple | None = None):
        self.url = url
        self.session: FemtoSession | None = None
        self.capture: Path | None = None
        self.history: list[Exchange] = []
        self.shown: Exchange | None = None
        self.states: dict[str, str] = {}
        self.tree = None
        self.tree_seconds = 0.0
        self.changes: list[str] = []
        self.watch = True
        self.period_s = 2.0
        self._polled = 0.0
        self._watching = 0  ## watch commands sent and not answered yet
        self.command = PRESETS[0]
        self.allow_changes = False
        self.refused = ""
        self.handle, self.from_dims, self.count_dims = "0,0,0,0", "0,0,0", "512,1,1"
        self.converted = False
        self.samples: np.ndarray | None = None
        self.read_note = ""
        self.intan_folder = "" if intan is None else str(intan)
        self.eeg, self.emg = list(pair_of("EEG", eeg)), list(pair_of("EMG", emg))
        self.notch_hz = 60.0
        self.baseline_minutes = 10.0
        self.window_minutes = 30.0
        self.follow = True
        self.stager: LiveStager | None = None
        self.sleep_error = ""
        self._stepper = ThreadPoolExecutor(max_workers=1)
        self._step: Future | None = None
        self._stepped = 0.0
        self._folder_dialog = None
        self.frames, self.max_frames = 0, None

    def connect(self) -> None:
        if self.session is not None:
            self.session.close()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.capture = get_mbo_dirs()["logs"] / f"{stamp}_femto_api.jsonl"
        self.session = FemtoSession(self.url, self.capture)
        self.tree, self.states, self.changes, self._watching = None, {}, [], 0

    def send(self, command: str, tag: str = "") -> None:
        """Queue ``command``; one that would change MESc is refused unless that is allowed."""
        if not self.allow_changes and not is_read_only(command):
            self.refused = f"not sent, it is not a getter or reader: {command}"
            return
        self.refused = ""
        self.session.send(command, tag)

    def start_sleep(self) -> None:
        """Start a live staging of the folder in the panel, replacing one running."""
        folder = Path(self.intan_folder.strip().strip('"'))
        if not folder.is_dir():
            self.sleep_error = f"no folder {folder}"
            return
        if not self.eeg[0] or not self.emg[0]:
            self.sleep_error = "give the EEG and EMG channels (minus may stay blank)"
            return
        settings = LiveSettings(
            eeg=(self.eeg[0], self.eeg[1] or None),
            emg=(self.emg[0], self.emg[1] or None),
            notch_hz=self.notch_hz or None,
            baseline_minutes=self.baseline_minutes,
        )
        self.stager, self.sleep_error, self._step = LiveStager(folder, settings), "", None

    def update(self) -> None:
        self.frames += 1
        if self.max_frames is not None and self.frames >= self.max_frames:
            hello_imgui.get_runner_params().app_shall_exit = True
        self._update_mesc()
        self._update_sleep()

    def _update_mesc(self) -> None:
        if self.session is None:
            return
        for exchange in self.session.poll():
            self._take(exchange)
        now = imgui.get_time()
        if self.watch and self.session.connected and self._watching == 0 and now - self._polled >= self.period_s:
            self._polled = now
            for command in (*STATE_COMMANDS, TREE_COMMAND):
                self.session.send(command, "watch")
            self._watching = len(STATE_COMMANDS) + 1

    def _update_sleep(self) -> None:
        if self._folder_dialog is not None and self._folder_dialog.ready():
            picked = self._folder_dialog.result()
            self._folder_dialog = None
            if picked:
                self.intan_folder = picked
        if self.stager is None:
            return
        if self._step is not None and self._step.done():
            step, self._step = self._step, None
            if step.exception() is not None:
                self.sleep_error = f"live staging stopped: {step.exception()}"
                self.stager = None
                return
        if self._step is None and time.monotonic() - self._stepped >= SLEEP_POLL_S:
            self._stepped = time.monotonic()
            self._step = self._stepper.submit(self.stager.step)

    def _take(self, exchange: Exchange) -> None:
        """File one finished exchange: a watched state or tree, a channel read, or a line of the console's history."""
        stamp = exchange.at[11:23]
        if exchange.tag == "watch":
            self._watching = max(self._watching - 1, 0)
        if exchange.command in STATE_COMMANDS:
            if exchange.reply != self.states.get(exchange.command, exchange.reply):
                name = exchange.command.split(".")[1].removesuffix("()")
                self.changes.append(f"{stamp}  {name}: {exchange.reply[:STATE_SHOWN]}")
            self.states[exchange.command] = exchange.reply
        if exchange.command == TREE_COMMAND and exchange.value is not None:
            if self.tree is not None:
                self.changes.extend(f"{stamp}  {change}" for change in changed_paths(self.tree, exchange.value))
            self.tree, self.tree_seconds = exchange.value, exchange.seconds
        del self.changes[:-CHANGES_KEPT]
        if exchange.tag == "read":
            self._take_read(exchange)
        if exchange.tag != "watch":
            self.history.append(exchange)
            del self.history[:-HISTORY_KEPT]
            self.shown = exchange

    def _take_read(self, exchange: Exchange) -> None:
        megabytes = len(exchange.reply) / 1e6
        if not isinstance(exchange.value, list):
            self.samples, self.read_note = None, f"the reply is not a JSON array: {exchange.reply[:200]}"
            return
        ## NOTE: a ragged reply cannot be an array; the reply text stays in the console
        try:
            self.samples = np.asarray(exchange.value, np.float64)
        except ValueError:
            self.samples, self.read_note = None, "the reply is a JSON array of uneven rows; see the console"
            return
        self.read_note = f"shape {self.samples.shape}, {megabytes:.2f} MB of text in {exchange.seconds * 1e3:.0f} ms"

    def _draw_connection(self) -> None:
        imgui.set_next_item_width(-hello_imgui.em_size(6))
        _, self.url = imgui.input_text("##url", self.url)
        imgui.same_line()
        if imgui.button("connect"):
            self.connect()
        _, self.watch = imgui.checkbox("watch", self.watch)
        imgui.set_item_tooltip("Ask for the microscope state, the acquisition state and the file tree on a timer.")
        imgui.same_line()
        imgui.set_next_item_width(hello_imgui.em_size(8))
        _, self.period_s = imgui.slider_float("##period", self.period_s, 0.5, 10.0, "every %.1f s")
        for command in STATE_COMMANDS:
            imgui.separator_text(command.split(".")[1].removesuffix("()"))
            imgui.text_wrapped(self.states.get(command, ""))
        imgui.separator_text("changes")
        for change in reversed(self.changes):
            imgui.text_wrapped(change)

    def _draw_tree(self) -> None:
        if self.tree is None:
            imgui.text_disabled("no tree yet")
            return
        imgui.text_disabled(f"getChildTree in {self.tree_seconds * 1e3:.0f} ms")
        draw_json(self.tree, "tree")

    def _draw_console(self) -> None:
        for preset in PRESETS:
            if imgui.small_button(preset.split(".")[1]):
                self.command = preset
            imgui.same_line()
        imgui.new_line()
        imgui.set_next_item_width(-hello_imgui.em_size(5))
        entered, self.command = imgui.input_text("##command", self.command, imgui.InputTextFlags_.enter_returns_true)
        imgui.same_line()
        if (imgui.button("send") or entered) and self.session is not None:
            self.send(self.command)
        _, self.allow_changes = imgui.checkbox("allow commands that change MESc", self.allow_changes)
        imgui.set_item_tooltip("Off: only getters and readers are sent. On: a command can start a scan or edit a file.")
        if self.refused:
            imgui.text_colored(ERROR, self.refused)
        height = imgui.get_content_region_avail().y * 0.45
        if imgui.begin_table("##history", 3, imgui.TableFlags_.row_bg | imgui.TableFlags_.scroll_y, imgui.ImVec2(0, height)):
            imgui.table_setup_column("sent", imgui.TableColumnFlags_.width_fixed)
            imgui.table_setup_column("ms", imgui.TableColumnFlags_.width_fixed)
            imgui.table_setup_column("command")
            imgui.table_headers_row()
            for index in range(len(self.history) - 1, -1, -1):
                exchange = self.history[index]
                imgui.table_next_row()
                imgui.table_next_column()
                picked = imgui.selectable(
                    f"{exchange.at[11:23]}##{index}", exchange is self.shown, imgui.SelectableFlags_.span_all_columns
                )[0]
                if picked:
                    self.shown = exchange
                imgui.table_next_column()
                imgui.text(f"{exchange.seconds * 1e3:.0f}")
                imgui.table_next_column()
                imgui.text(exchange.command or "(sent by MESc)")
            imgui.end_table()
        if self.shown is not None:
            imgui.text_disabled(f"reply, {len(self.shown.reply)} characters")
            if self.shown.error:
                imgui.same_line()
                imgui.text_colored(ERROR, self.shown.error)
            imgui.begin_child("##reply")
            imgui.text_wrapped(self.shown.reply[:REPLY_SHOWN])
            imgui.end_child()

    def _draw_channel(self) -> None:
        width = hello_imgui.em_size(9)
        for label, name in (("handle", "handle"), ("fromDims", "from_dims"), ("countDims", "count_dims")):
            imgui.set_next_item_width(width)
            _, value = imgui.input_text(label, getattr(self, name))
            setattr(self, name, value)
            imgui.same_line()
        _, self.converted = imgui.checkbox("converted", self.converted)
        imgui.same_line()
        if imgui.button("read") and self.session is not None:
            counts = [int(v) for v in self.count_dims.replace(" ", "").split(",") if v.isdigit()]
            if int(np.prod(counts)) > READ_MAX_VALUES:
                self.read_note = f"{int(np.prod(counts)):,} values; read at most {READ_MAX_VALUES:,} at a time"
            else:
                call = "readChannelDataJSON" if self.converted else "readRawChannelDataJSON"
                self.send(f"FemtoAPIFile.{call}('{self.handle}', '{self.from_dims}', '{self.count_dims}')", "read")
        imgui.set_item_tooltip("Read this slab of one channel as JSON; handle is file,session,unit,channel.")
        imgui.text_disabled(self.read_note)
        if self.samples is None or self.samples.size == 0:
            return
        if not implot.begin_plot("##samples", imgui.ImVec2(-1, -1), implot.Flags_.no_title):
            return
        implot.setup_axes("sample", "", implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
        rows = self.samples.reshape(-1, self.samples.shape[-1])[:ROWS_PLOTTED]
        for k, row in enumerate(rows):
            line(f"{k}", row)
        implot.end_plot()

    def _draw_sleep_controls(self) -> None:
        imgui.set_next_item_width(-hello_imgui.em_size(12))
        _, self.intan_folder = imgui.input_text_with_hint("##intan", "RHX recording folder", self.intan_folder)
        imgui.same_line()
        if imgui.button("browse") and self._folder_dialog is None:
            self._folder_dialog = pfd.select_folder("RHX recording folder", self.intan_folder or str(Path.home()))
        imgui.same_line()
        if self.stager is None:
            if imgui.button("start"):
                self.start_sleep()
        elif imgui.button("stop"):
            self.stager, self._step = None, None
        imgui.begin_disabled(self.stager is not None)
        width = hello_imgui.em_size(5)
        for label, pair in (("EEG", self.eeg), ("EMG", self.emg)):
            imgui.set_next_item_width(width)
            _, pair[0] = imgui.input_text(f"##{label}plus", pair[0])
            imgui.same_line()
            imgui.text("-")
            imgui.same_line()
            imgui.set_next_item_width(width)
            _, pair[1] = imgui.input_text(f"{label}##minus", pair[1])
            imgui.same_line()
        imgui.set_next_item_width(width)
        _, self.notch_hz = imgui.input_float("notch (Hz)", self.notch_hz, 0, 0, "%.0f")
        imgui.same_line()
        imgui.set_next_item_width(hello_imgui.em_size(8))
        _, self.baseline_minutes = imgui.slider_float("baseline", self.baseline_minutes, 2.0, 30.0, "%.0f min")
        imgui.set_item_tooltip("SomnoScope's thresholds come from this much recording; stages start after it.")
        imgui.end_disabled()

    def _draw_sleep(self) -> None:
        self._draw_sleep_controls()
        if self.sleep_error:
            imgui.text_colored(ERROR, self.sleep_error)
        stager = self.stager
        if stager is None:
            return
        rows = stager.rows[:]
        recording = stager.recording
        recorded_min = 0.0 if recording.fs is None else recording.n_samples / recording.fs / 60
        if not recording.files:
            imgui.text_disabled(f"waiting for a .rhd file in {stager.folder}")
            return
        if stager.calibration is None:
            imgui.text_disabled(
                f"{recorded_min:.1f} min of {self.baseline_minutes:.0f} min baseline on disk, {len(recording.files)} files"
            )
            return
        newest = rows[-1]
        lag = "" if newest["lag_s"] is None else f", decided {newest['lag_s']:.1f} s after the epoch ended"
        imgui.text_colored(vec4(STAGE_COLORS.get(newest["stage"], STAGE_COLORS["Unknown"])), newest["stage"])
        imgui.same_line()
        imgui.text_disabled(f"{recorded_min:.1f} min on disk, {len(rows)} epochs{lag}; {stager.out}")
        _, self.follow = imgui.checkbox("follow", self.follow)
        imgui.same_line()
        imgui.set_next_item_width(hello_imgui.em_size(8))
        _, self.window_minutes = imgui.slider_float("##window", self.window_minutes, 2.0, 240.0, "last %.0f min")
        epoch_min = (rows[0]["end_s"] - rows[0]["start_s"]) / 60
        emg = np.array([r["emg_rms_uv"] for r in rows])
        ratio = np.array([r["theta_delta_ratio"] for r in rows])
        thresholds = stager.thresholds
        height = imgui.get_content_region_avail().y
        with subplots("##sleep", 3, 1, height=height * 0.75, flags=implot.SubplotFlags_.link_all_x) as ok:
            if not ok:
                return
            if implot.begin_plot("##stages"):
                implot.setup_axes("", "", implot.AxisFlags_.no_tick_labels, implot.AxisFlags_.lock)
                implot.setup_axis_limits(implot.ImAxis_.y1, 0, len(STAGES), implot.Cond_.always)
                implot.setup_axis_ticks(implot.ImAxis_.y1, [k + 0.5 for k in range(len(STAGES))], list(reversed(STAGES)), False)
                if self.follow:
                    right = len(rows) * epoch_min
                    implot.setup_axis_limits(implot.ImAxis_.x1, right - self.window_minutes, right, implot.Cond_.always)
                self._draw_stage_lanes(rows, epoch_min)
                implot.end_plot()
            for label, values, names, last in (
                ("EMG RMS (uV)", emg, (("wake_emg_uv", "W"), ("rem_emg_max_uv", "REM")), False),
                ("theta / delta", ratio, (("rem_theta_delta_ratio", "REM"),), True),
            ):
                if implot.begin_plot(f"##{label}"):
                    implot.setup_axes("minutes" if last else "", label, 0 if last else implot.AxisFlags_.no_tick_labels, implot.AxisFlags_.auto_fit)
                    line(label, values, xscale=epoch_min, xstart=epoch_min / 2, color=(0.85, 0.85, 0.85), legend=False)
                    for name, stage in names:
                        hlines(name, thresholds[name], STAGE_COLORS[stage])
                    implot.end_plot()
        if implot.begin_plot("##newest", imgui.ImVec2(-1, -1)):
            implot.setup_axes("seconds of the newest epoch", "uV", 0, implot.AxisFlags_.auto_fit)
            implot.setup_axis_limits(implot.ImAxis_.x1, 0, epoch_min * 60, implot.Cond_.always)
            for label, signal in (("EEG", stager.last_eeg), ("EMG", stager.last_emg)):
                if signal is not None:
                    line(label, signal, xscale=1 / STAGING_FS)
            implot.end_plot()

    def _draw_stage_lanes(self, rows: list, epoch_min: float) -> None:
        """Each epoch as a block in its stage's lane, ``STAGES`` from the top; baseline epochs are fainter."""
        pos, size = implot.get_plot_pos(), implot.get_plot_size()
        draw = implot.get_plot_draw_list()
        lanes = {stage: lane for lane, stage in enumerate(reversed(STAGES))}
        implot.push_plot_clip_rect()
        for row in rows:
            lane = lanes.get(row["stage"], lanes["Unknown"])
            p0 = implot.plot_to_pixels(row["start_s"] / 60, lane + 0.9)
            p1 = implot.plot_to_pixels(row["start_s"] / 60 + epoch_min, lane + 0.1)
            if p1.x >= pos.x and p0.x <= pos.x + size.x:
                alpha = 0.45 if row["phase"] == "baseline" else 1.0
                colour = imgui.get_color_u32(vec4(STAGE_COLORS[row["stage"] if row["stage"] in lanes else "Unknown"], alpha))
                draw.add_rect_filled(p0, imgui.ImVec2(max(p1.x, p0.x + 1.0), p1.y), colour)
        implot.pop_plot_clip_rect()

    def _draw_status(self) -> None:
        if self.session is None:
            imgui.text_disabled("not connected")
        elif self.session.error:
            imgui.text_colored(ERROR, self.session.error)
        elif not self.session.connected:
            imgui.text_disabled(f"connecting to {self.session.url} ...")
        else:
            imgui.text_disabled(f"connected to {self.session.url}; capture {self.capture}")

    def docking_params(self) -> hello_imgui.DockingParams:
        """MESc over the tree in a left column; the console, the channel read and the sleep stages as tabs in the rest."""
        left = hello_imgui.DockingSplit()
        left.initial_dock = "MainDockSpace"
        left.new_dock = "Left"
        left.direction = imgui.Dir.left
        left.ratio = LEFT_RATIO
        left_lower = hello_imgui.DockingSplit()
        left_lower.initial_dock = "Left"
        left_lower.new_dock = "LeftLower"
        left_lower.direction = imgui.Dir.down
        left_lower.ratio = 0.5
        windows = []
        for label, dock, draw in (
            ("MESc", "Left", self._draw_connection),
            ("Tree", "LeftLower", self._draw_tree),
            ("Console", "MainDockSpace", self._draw_console),
            ("Sleep", "MainDockSpace", self._draw_sleep),
            ("Channel", "MainDockSpace", self._draw_channel),
        ):
            window = hello_imgui.DockableWindow()
            window.label = label
            window.dock_space_name = dock
            window.gui_function = draw
            window.focus_window_at_next_frame = label == "Sleep" and bool(self.intan_folder)
            windows.append(window)
        docking = hello_imgui.DockingParams()
        docking.docking_splits = [left, left_lower]
        docking.dockable_windows = windows
        return docking

    def run(self, frames: int | None = None, screenshot=None) -> None:
        """Run the window until it is closed, or for ``frames`` frames; ``screenshot`` then saves the last one."""
        self.max_frames = frames
        params = hello_imgui.RunnerParams()
        params.app_window_params.window_title = TITLE
        params.app_window_params.window_geometry.size = WINDOW_SIZE
        params.app_window_params.window_geometry.size_auto = False
        params.app_window_params.resizable = True
        # a scripted run stays off the desktop
        params.app_window_params.hidden = screenshot is not None
        params.ini_filename = _setup.get_default_ini_path("realtime")
        params.imgui_window_params.default_imgui_window_type = (
            hello_imgui.DefaultImGuiWindowType.provide_full_screen_dock_space
        )
        params.imgui_window_params.show_status_bar = True
        params.imgui_window_params.show_status_fps = False
        params.imgui_window_params.tweaked_theme.theme = hello_imgui.ImGuiTheme_.darcula_darker
        params.docking_params = self.docking_params()
        params.callbacks.show_status = self._draw_status
        params.callbacks.show_gui = self.update
        addons = immapp.AddOnsParams()
        addons.with_implot = True
        self.connect()
        if self.intan_folder:
            self.start_sleep()
        try:
            immapp.run(runner_params=params, add_ons_params=addons)
            if screenshot is not None:
                import imageio.v3 as iio

                iio.imwrite(str(screenshot), np.asarray(hello_imgui.final_app_window_screenshot()))
        finally:
            self.session.close()
            self._stepper.shutdown(wait=False, cancel_futures=True)


def open_realtime(
    url: str = URL, intan=None, eeg=None, emg=None, frames: int | None = None, screenshot=None
) -> RealtimeWindow:
    """Run the real-time window on the MESc at ``url`` and, given ``intan``, live sleep stages of that RHX folder."""
    window = RealtimeWindow(url, intan, eeg, emg)
    window.run(frames=frames, screenshot=screenshot)
    return window


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default=URL, help="the FemtoAPI server's websocket")
    ap.add_argument("--intan", type=Path, default=None, help="an RHX recording folder to stage while it is written")
    ap.add_argument("--eeg", nargs="+", default=None, metavar="CHANNEL", help="EEG channel, then the one subtracted")
    ap.add_argument("--emg", nargs="+", default=None, metavar="CHANNEL", help="EMG channel, then the one subtracted")
    ap.add_argument("--frames", type=int, default=None, help="exit after this many frames")
    ap.add_argument("--screenshot", type=Path, default=None, help="with --frames: save the last frame")
    args = ap.parse_args(argv)
    open_realtime(args.url, args.intan, args.eeg, args.emg, args.frames, args.screenshot)


if __name__ == "__main__":
    main()
