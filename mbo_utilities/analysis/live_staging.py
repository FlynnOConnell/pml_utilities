"""Sleep stages of an Intan recording while Intan RHX is still writing it.

RHX appends data blocks to one ``.rhd`` file and starts a new one every few minutes.
:class:`LiveRecording` reads the whole blocks on disk at each refresh; a file whose header
is not written yet waits for the next one. :class:`LiveStager` scores a baseline stretch
with SomnoScope once it is on disk, keeps those thresholds, and then gives each new 5 s
epoch a stage from that epoch's samples alone (SomnoScope's features and its
``_stage_row``), as the closed-loop simulation of 2026-12-11 did. SomnoScope's passes
that read later epochs (twitches, ECG rescue) are left out, so an online stage can
differ from the stage of the finished recording.

Each epoch is appended to ``live_epochs.csv`` in the recording's staging folder
(:func:`mbo_utilities.analysis.sleep_stages.stages_folder`) as soon as it is decided.
"""

from __future__ import annotations

import csv
import struct
import time
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from mbo_utilities import log
from mbo_utilities.analysis.sleep_stages import RAIL_UV, STAGING_FS, stages_folder
from mbo_utilities.arrays.intan import AMPLIFIER_UV, read_rhd_header, rhd_started

__all__ = ["LIVE_FILE", "LiveRecording", "LiveSettings", "LiveStager"]

logger = log.get("analysis.live_staging")

LIVE_FILE = "live_epochs.csv"
FEATURES = ("eeg_rms_uv", "emg_rms_uv", "delta_rel", "theta_rel", "theta_delta_ratio")
MARGIN_S = 1.0  ## samples read before an epoch so the resampling filter has settled when the epoch starts
COLUMNS = (
    "epoch",
    "start_s",
    "end_s",
    "phase",
    *FEATURES,
    "artifact",
    "stage",
    "available_at",
    "decided_at",
    "decision_ms",
    "lag_s",
)


@dataclass
class LiveSettings:
    """The channels and the rules of one live staging."""

    eeg: tuple  ## (plus, minus) channel names, minus None for one channel
    emg: tuple
    notch_hz: float | None = 60.0
    baseline_minutes: float = 10.0


@dataclass
class LiveFile:
    """One ``.rhd`` file of the recording and the whole blocks on disk at the last refresh."""

    path: Path
    header: dict
    n_blocks: int = 0


class LiveRecording:
    """The ``.rhd`` files of one RHX recording folder, read as far as RHX has written them."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.files: list[LiveFile] = []
        self.fs: float | None = None
        self.started: datetime | None = None

    @property
    def n_samples(self) -> int:
        return sum(f.n_blocks * f.header["samples_per_block"] for f in self.files)

    def refresh(self) -> int:
        """Take in new files and new whole blocks; returns the samples on disk."""
        known = {f.path for f in self.files}
        for path in sorted(self.folder.glob("*.rhd")):
            if path in known:
                continue
            ## NOTE: RHX writes a new file's header in pieces; a partial one is read again at the next refresh
            try:
                header = read_rhd_header(path)
            except (struct.error, ValueError, UnicodeDecodeError, EOFError):
                break
            names = [c["custom_name"] for c in header["channels"]]
            if self.files and names != [c["custom_name"] for c in self.files[0].header["channels"]]:
                raise ValueError(f"{path.name} has other channels than {self.files[0].path.name}: another recording")
            self.files.append(LiveFile(path, header))
        if self.files and self.fs is None:
            self.fs = self.files[0].header["fs"]
            self.started = rhd_started(self.files[0].path)
        for f in self.files:
            f.n_blocks = (f.path.stat().st_size - f.header["offset"]) // f.header["block"].itemsize
        return self.n_samples

    def amplifier_uv(self, name: str, start: int, stop: int) -> np.ndarray:
        """Samples ``start`` to ``stop`` of amplifier channel ``name`` in microvolts, across files."""
        amplifiers = [c for c in self.files[0].header["channels"] if c["kind"] == "amplifier"]
        row = next((k for k, c in enumerate(amplifiers) if c["custom_name"] == name), None)
        if row is None:
            raise ValueError(f"no amplifier channel {name}; there are {', '.join(c['custom_name'] for c in amplifiers)}")
        pieces, edge = [], 0
        for f in self.files:
            n = f.header["samples_per_block"]
            size = f.n_blocks * n
            lo, hi = max(start - edge, 0), min(stop - edge, size)
            if lo < hi:
                b0, b1 = lo // n, -(-hi // n)
                ## NOTE: read, not memory-mapped: on Windows a mapping of a file RHX is still extending can block its writes
                block = f.header["block"]
                blocks = np.fromfile(f.path, dtype=block, count=b1 - b0, offset=f.header["offset"] + b0 * block.itemsize)
                raw = blocks["amplifier"][:, row, :].reshape(-1)[lo - b0 * n : hi - b0 * n]
                pieces.append((raw.astype(np.float32) - 32768) * AMPLIFIER_UV)
            edge += size
        return np.concatenate(pieces) if pieces else np.zeros(0, np.float32)

    def signal_uv(self, pair: tuple, start: int, stop: int) -> np.ndarray:
        """``plus`` less ``minus`` (when given) over samples ``start`` to ``stop``, at ``STAGING_FS``."""
        plus, minus = pair
        y = self.amplifier_uv(plus, start, stop)
        if minus is not None:
            y = y - self.amplifier_uv(minus, start, stop)
        rate = Fraction(STAGING_FS / self.fs).limit_denominator(1000)
        return resample_poly(y, rate.numerator, rate.denominator).astype(np.float32)


@dataclass
class LiveStager:
    """One live staging: the recording, its settings, the thresholds once the baseline is in and every epoch decided."""

    folder: Path
    settings: LiveSettings
    recording: LiveRecording = None
    calibration: dict | None = None
    rows: list = field(default_factory=list)
    last_eeg: np.ndarray | None = None  ## the newest epoch's EEG at STAGING_FS, uV
    last_emg: np.ndarray | None = None
    out: Path | None = None
    _config: dict | None = None
    _config_epoch: dict | None = None

    def __post_init__(self):
        self.folder = Path(self.folder)
        self.recording = LiveRecording(self.folder)

    @property
    def thresholds(self) -> dict:
        return {} if self.calibration is None else self.calibration["thresholds"]

    def step(self) -> int:
        """Read what RHX has written since the last step and decide every epoch now complete; returns how many."""
        from mouse_sleep_staging import staging

        available = self.recording.refresh()
        if not self.recording.files:
            return 0
        if self._config is None:
            self._config = deepcopy(staging.DEFAULT_CONFIG)
            self._config["filters"]["emg_notch_hz"] = [] if self.settings.notch_hz is None else [float(self.settings.notch_hz)]
            self._config["quality"]["eeg_rail_uv"] = RAIL_UV * (1 if self.settings.eeg[1] is None else 2)
            self._config["quality"]["emg_rail_uv"] = RAIL_UV * (1 if self.settings.emg[1] is None else 2)
            self.out = stages_folder(self.recording.files[0].path) / LIVE_FILE
            self.out.parent.mkdir(parents=True, exist_ok=True)
            with open(self.out, "w", newline="") as f:
                csv.writer(f).writerow(COLUMNS)
        epoch_s = float(self._config["epoch_seconds"])
        fs = self.recording.fs
        n_epoch = round(epoch_s * fs)
        n_done = len(self.rows)
        n_ready = available // n_epoch
        if self.calibration is None:
            n_baseline = round(self.settings.baseline_minutes * 60 / epoch_s)
            if n_ready < n_baseline:
                return 0
            return self._calibrate(staging, n_baseline, n_epoch, epoch_s)
        seen = datetime.now()
        margin = round(MARGIN_S * fs)
        for k in range(n_done, n_ready):
            started = time.perf_counter()
            start = k * n_epoch
            first = max(start - margin, 0)
            dropped = round((start - first) * STAGING_FS / fs)
            eeg = self.recording.signal_uv(self.settings.eeg, first, start + n_epoch)[dropped:]
            emg = self.recording.signal_uv(self.settings.emg, first, start + n_epoch)[dropped:]
            epoch = {"eeg": eeg, "emg": emg, "fs": float(STAGING_FS), "n_samples": len(eeg)}
            table, _ = staging.analyze_recording(epoch, self._config_epoch)
            features = table.iloc[0]
            previous = self.rows[-1]["stage"] if self.rows else None
            stage = "Unknown"
            if not bool(features["artifact"]):
                stage = staging._stage_row(features, self.calibration, self._config, previous_stage=previous)[0]
            self.last_eeg, self.last_emg = eeg, emg
            self._add(k, epoch_s, "online", features, stage, seen, time.perf_counter() - started)
        return n_ready - n_done

    def _calibrate(self, staging, n_baseline: int, n_epoch: int, epoch_s: float) -> int:
        """Score the baseline epochs together, as SomnoScope scores a recording, and keep its thresholds and notch."""
        seen, started = datetime.now(), time.perf_counter()
        eeg = self.recording.signal_uv(self.settings.eeg, 0, n_baseline * n_epoch)
        emg = self.recording.signal_uv(self.settings.emg, 0, n_baseline * n_epoch)
        baseline = {"eeg": eeg, "emg": emg, "fs": float(STAGING_FS), "n_samples": len(eeg)}
        table, self.calibration = staging.analyze_recording(baseline, self._config)
        self._config_epoch = deepcopy(self._config)
        self._config_epoch["filters"]["emg_notch_hz"] = self.calibration["config"]["filters"]["emg_notch_hz"]
        self._config_epoch["filters"]["emg_auto_harmonics"] = False
        seconds = (time.perf_counter() - started) / len(table)
        for k, (_, features) in enumerate(table.iterrows()):
            self._add(k, epoch_s, "baseline", features, str(features["auto_stage"]), seen, seconds)
        self.last_eeg, self.last_emg = eeg[-round(epoch_s * STAGING_FS) :], emg[-round(epoch_s * STAGING_FS) :]
        logger.info(f"live staging: baseline of {len(table)} epochs scored; thresholds {self.thresholds}")
        return len(table)

    def _add(self, k: int, epoch_s: float, phase: str, features, stage: str, seen: datetime, seconds: float) -> None:
        """Keep one decided epoch and append it to ``live_epochs.csv``; ``lag_s`` is from the epoch's end on the clock of the first file's name."""
        decided = datetime.now()
        end_s = (k + 1) * epoch_s
        started = self.recording.started
        lag = None if started is None else (decided - (started + timedelta(seconds=end_s))).total_seconds()
        row = {
            "epoch": k,
            "start_s": k * epoch_s,
            "end_s": end_s,
            "phase": phase,
            **{name: float(features[name]) for name in FEATURES},
            "artifact": bool(features["artifact"]),
            "stage": stage,
            "available_at": seen.isoformat(timespec="milliseconds"),
            "decided_at": decided.isoformat(timespec="milliseconds"),
            "decision_ms": round(seconds * 1e3, 1),
            "lag_s": None if lag is None else round(lag, 3),
        }
        self.rows.append(row)
        with open(self.out, "a", newline="") as f:
            csv.writer(f).writerow([row[name] for name in COLUMNS])
