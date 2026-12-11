"""Sleep stages of an EEG and EMG recording, scored by SomnoScope and read back as epochs.

SomnoScope (``mouse_sleep_staging``) scores five-second epochs as ``W``,
``NREM``, ``REM``, ``Twitch`` or ``Unknown`` and writes ``staging_epochs.csv``.
:func:`stage_recording` runs it on channels of a 5D recording whose T axis is
samples (an ``IntanArray``), :func:`read_epochs` reads its file by column and
:func:`stage_spans` gives ``{stage: (n, 2)}`` start and stop seconds on that
recording's clock. :func:`write_review_cache` writes the two signals as the
cache SomnoScope's review window opens; the corrections made there
(``manual_overrides.csv``) are read back with the epochs.
"""

from __future__ import annotations

import csv
import json
import os
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from mbo_utilities import log
from mbo_utilities.annotation.paths import roi_folder
from mbo_utilities.preferences import get_mbo_dirs

logger = log.get("analysis.sleep_stages")

__all__ = [
    "FEATURES",
    "STAGES",
    "STAGES_FILE",
    "read_epochs",
    "read_stages",
    "read_staging_inputs",
    "stage_recording",
    "stage_spans",
    "stages_folder",
    "write_review_cache",
]

# SomnoScope's labels, in the order a hypnogram stacks them from the top
STAGES = ("W", "REM", "NREM", "Twitch", "Unknown")
STAGES_FILE = "staging_epochs.csv"
# the channels and notch a staging was scored from, which SomnoScope's own files do not name
INPUTS_FILE = "staging_inputs.json"
# SomnoScope's review window rewrites this on every correction, and staging_epochs.csv only on its Save
OVERRIDES_FILE = "manual_overrides.csv"
# the per-epoch numbers SomnoScope decides a stage from: its column -> (name, unit)
FEATURES = {
    "theta_delta_ratio": ("EEG theta / delta", ""),
    "delta_rel": ("EEG delta fraction", ""),
    "emg_rms_uv": ("EMG RMS", "uV"),
    "confidence": ("rule score", ""),
}
# SomnoScope's filters are designed at this rate
STAGING_FS = 1000
# an Intan amplifier's range in µV; the difference of two channels spans twice it
RAIL_UV = 6380.0


def stages_folder(recording) -> Path:
    """The folder a recording's staging is kept in: ``<first file's stem>.somnoscope`` beside it, or under the mbo cache when its folder cannot be written."""
    recording = Path(recording)
    beside = recording.parent / f"{recording.stem}.somnoscope"
    if beside.exists() or os.access(recording.parent, os.W_OK):
        return beside
    return roi_folder(beside, get_mbo_dirs()["cache"] / "somnoscope")


def read_epochs(folder) -> dict[str, np.ndarray]:
    """The ``staging_epochs.csv`` in ``folder`` by column, one value per epoch: ``start_s``, ``end_s`` and ``FEATURES`` as floats, the rest as text.

    A stage corrected in SomnoScope's review window (``manual_overrides.csv``) replaces the epoch's ``manual_stage`` and ``final_stage``.
    """
    with (Path(folder) / STAGES_FILE).open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    overrides = Path(folder) / OVERRIDES_FILE
    if overrides.exists():
        with overrides.open(newline="") as f:
            for corrected in csv.DictReader(f):
                row = rows[int(corrected["epoch"])]
                row["manual_stage"] = row["final_stage"] = corrected["manual_stage"]
    numeric = {"start_s", "end_s", *FEATURES}
    return {
        name: np.array([r[name] for r in rows], dtype=np.float64 if name in numeric else str)
        for name in reader.fieldnames
    }


def stage_spans(epochs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """``{stage: (n, 2)}`` start and stop seconds of ``read_epochs``' final stages; consecutive epochs of one stage are one span."""
    spans: dict[str, list[list[float]]] = {}
    last = None
    for stage, start, stop in zip(epochs["final_stage"].tolist(), epochs["start_s"].tolist(), epochs["end_s"].tolist()):
        if stage == last and spans[stage][-1][1] == start:
            spans[stage][-1][1] = stop
        else:
            spans.setdefault(stage, []).append([start, stop])
        last = stage
    return {stage: np.asarray(rows, dtype=np.float64) for stage, rows in spans.items()}


def read_stages(folder) -> dict[str, np.ndarray]:
    """:func:`stage_spans` of the ``staging_epochs.csv`` in ``folder``."""
    return stage_spans(read_epochs(folder))


def read_staging_inputs(folder) -> tuple | None:
    """The ``(eeg, emg, notch_hz)`` the staging in ``folder`` was scored from, as :func:`stage_recording` takes them; None when it does not say."""
    path = Path(folder) / INPUTS_FILE
    if not path.exists():
        return None
    kept = json.loads(path.read_text())
    return tuple(kept["eeg"]), tuple(kept["emg"]), kept["notch_hz"]


def channel_uv(arr, plus: str, minus: str | None) -> np.ndarray:
    """Channel ``plus`` of ``arr`` over the whole recording, less channel ``minus`` when given, at ``STAGING_FS``."""
    names = arr.metadata["channel_names"]
    y = arr[:, names.index(plus), 0, 0, 0]
    if minus is not None:
        y = y - arr[:, names.index(minus), 0, 0, 0]
    rate = Fraction(STAGING_FS / arr.fs).limit_denominator(1000)
    return resample_poly(y, rate.numerator, rate.denominator).astype(np.float32)


def write_review_cache(arr, eeg: tuple[str, str | None], emg: tuple[str, str | None], folder) -> Path:
    """Write the signals the staging in ``folder`` was scored from as SomnoScope's cache, ``folder/cache``, and return it.

    SomnoScope's review window opens a staging with its cache (``eeg.f32``,
    ``emg.f32``, ``manifest.json``). One that already holds these channels is kept.
    """
    from mouse_sleep_staging.dataio import CACHE_VERSION, DTYPE

    cache = Path(folder) / "cache"
    manifest = cache / "manifest.json"
    sources = {"eeg": {"channels": list(eeg)}, "emg": {"channels": list(emg)}}
    if manifest.exists() and json.loads(manifest.read_text())["sources"] == sources:
        return cache
    cache.mkdir(parents=True, exist_ok=True)
    # SomnoScope takes the manifest as the mark of a complete cache
    manifest.unlink(missing_ok=True)
    signals = {"eeg": channel_uv(arr, *eeg), "emg": channel_uv(arr, *emg)}
    for name, signal in signals.items():
        signal.astype(DTYPE).tofile(cache / f"{name}.f32")
    n_samples = len(signals["eeg"])
    manifest.write_text(
        json.dumps(
            {
                "cache_version": CACHE_VERSION,
                "fs": STAGING_FS,
                "n_samples": n_samples,
                "duration": n_samples / STAGING_FS,
                "units": "uV",
                "source_fs": arr.fs,
                "sources": sources,
            },
            indent=1,
        )
    )
    return cache


def stage_recording(
    arr,
    eeg: tuple[str, str | None],
    emg: tuple[str, str | None],
    folder,
    notch_hz: float | None = 60.0,
    progress_callback=None,
) -> dict[str, np.ndarray]:
    """Score ``arr`` with SomnoScope and write its result files, and the channels and notch they came from, into ``folder``.

    ``eeg`` and ``emg`` are each ``(plus, minus)`` channel names, ``minus``
    None for a single channel. Returns :func:`read_stages` of the result.
    """
    try:
        from mouse_sleep_staging.staging import (
            DEFAULT_CONFIG,
            analyze_recording,
            export_results,
        )
    except ImportError as e:
        raise ImportError(
            "sleep staging needs SomnoScope: uv pip install git+https://github.com/neurontoddz/SomnoScope.git"
        ) from e

    config = deepcopy(DEFAULT_CONFIG)
    config["filters"]["emg_notch_hz"] = [] if notch_hz is None else [float(notch_hz)]
    config["quality"]["eeg_rail_uv"] = RAIL_UV * (1 if eeg[1] is None else 2)
    config["quality"]["emg_rail_uv"] = RAIL_UV * (1 if emg[1] is None else 2)
    signals = {"eeg": channel_uv(arr, *eeg), "emg": channel_uv(arr, *emg), "fs": float(STAGING_FS)}
    signals["n_samples"] = len(signals["eeg"])
    logger.info(f"staging {signals['n_samples'] / STAGING_FS:.1f} s: EEG {eeg}, EMG {emg}, notch {notch_hz} Hz")
    results, calibration = analyze_recording(signals, config, progress=progress_callback)
    export_results(results, calibration, config, folder)
    (Path(folder) / INPUTS_FILE).write_text(json.dumps({"eeg": eeg, "emg": emg, "notch_hz": notch_hz}))
    stages = read_stages(folder)
    seconds = {stage: float(np.diff(spans).sum()) for stage, spans in stages.items()}
    logger.info(f"staged into {folder}: {seconds}")
    return stages
