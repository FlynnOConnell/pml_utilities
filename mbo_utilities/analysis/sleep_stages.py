"""Sleep stages of an EEG and EMG recording, scored by SomnoScope and read back as epochs.

SomnoScope (``mouse_sleep_staging``) scores five-second epochs as ``W``,
``NREM``, ``REM``, ``Twitch`` or ``Unknown`` and writes ``staging_epochs.csv``.
:func:`stage_recording` runs it on channels of a 5D recording whose T axis is
samples (an ``IntanArray``), :func:`read_stages` reads its file as
``{stage: (n, 2)}`` start and stop seconds on that recording's clock.
"""

from __future__ import annotations

import csv
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from mbo_utilities import log

logger = log.get("analysis.sleep_stages")

__all__ = ["STAGES", "STAGES_FILE", "read_stages", "stage_recording", "stages_folder"]

# SomnoScope's labels, in the order a hypnogram stacks them from the top
STAGES = ("W", "REM", "NREM", "Twitch", "Unknown")
STAGES_FILE = "staging_epochs.csv"
# SomnoScope's filters are designed at this rate
STAGING_FS = 1000
# an Intan amplifier's range in µV; the difference of two channels spans twice it
RAIL_UV = 6380.0


def stages_folder(recording) -> Path:
    """The folder a recording's staging is written to: ``<first file's stem>.somnoscope`` beside it."""
    recording = Path(recording)
    return recording.parent / f"{recording.stem}.somnoscope"


def read_stages(folder) -> dict[str, np.ndarray]:
    """``{stage: (n, 2)}`` start and stop seconds from the ``staging_epochs.csv`` in ``folder``; consecutive epochs of one stage are one span."""
    with (Path(folder) / STAGES_FILE).open(newline="") as f:
        epochs = [(r["final_stage"], float(r["start_s"]), float(r["end_s"])) for r in csv.DictReader(f)]
    spans: dict[str, list[list[float]]] = {}
    last = None
    for stage, start, stop in epochs:
        if stage == last and spans[stage][-1][1] == start:
            spans[stage][-1][1] = stop
        else:
            spans.setdefault(stage, []).append([start, stop])
        last = stage
    return {stage: np.asarray(rows, dtype=np.float64) for stage, rows in spans.items()}


def channel_uv(arr, plus: str, minus: str | None) -> np.ndarray:
    """Channel ``plus`` of ``arr`` over the whole recording, less channel ``minus`` when given, at ``STAGING_FS``."""
    names = arr.metadata["channel_names"]
    y = arr[:, names.index(plus), 0, 0, 0]
    if minus is not None:
        y = y - arr[:, names.index(minus), 0, 0, 0]
    rate = Fraction(STAGING_FS / arr.fs).limit_denominator(1000)
    return resample_poly(y, rate.numerator, rate.denominator).astype(np.float32)


def stage_recording(
    arr,
    eeg: tuple[str, str | None],
    emg: tuple[str, str | None],
    folder,
    notch_hz: float | None = 60.0,
    progress_callback=None,
) -> dict[str, np.ndarray]:
    """Score ``arr`` with SomnoScope and write its result files into ``folder``.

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
    stages = read_stages(folder)
    seconds = {stage: float(np.diff(spans).sum()) for stage, spans in stages.items()}
    logger.info(f"staged into {folder}: {seconds}")
    return stages
