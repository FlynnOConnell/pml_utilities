"""Pulses on a digital line: the rising edges, their period and the trains they come in."""

from __future__ import annotations

import numpy as np


def pulse_trains(level: np.ndarray, fs: float, gap: float = 5.0) -> dict:
    """The rising edges of a digital line sampled at ``fs`` Hz.

    ``level`` is low at 0 and high at 1. ``edges`` is the sample each pulse
    rises on, ``period_s`` the median time between them (NaN under two) and
    ``trains`` the first and last edge of each train as rows of indices into
    ``edges``: a wait longer than ``gap`` periods ends one.
    """
    high = np.asarray(level) > 0.5
    edges = np.flatnonzero(high[1:] & ~high[:-1]) + 1
    if len(edges) < 2:
        return {
            "edges": edges,
            "period_s": float("nan"),
            "trains": np.zeros((len(edges), 2), dtype=np.intp),
        }
    waits = np.diff(edges)
    period = float(np.median(waits))
    breaks = np.flatnonzero(waits > gap * period)
    return {
        "edges": edges,
        "period_s": period / fs,
        "trains": np.column_stack(
            [np.concatenate([[0], breaks + 1]), np.concatenate([breaks, [len(edges) - 1]])]
        ),
    }


def train_spans(trains: dict, fs: float) -> np.ndarray:
    """Start and stop of each train of :func:`pulse_trains` in seconds, ``(n, 2)``; a train stops one period after its last edge."""
    edges, rows = trains["edges"], trains["trains"]
    return np.column_stack(
        [edges[rows[:, 0]] / fs, edges[rows[:, 1]] / fs + trains["period_s"]]
    )


def recording_train(
    lines: dict,
    fs: float,
    seconds: float,
    near: float | None = None,
    slack: float = np.inf,
    tolerance: float = 1e-3,
) -> tuple | None:
    """The frame-clock train of a recording ``seconds`` long, as ``(line, start_s, stop_s)``.

    ``lines`` is :func:`pulse_trains` of each digital line sampled at ``fs``
    Hz, by name. A train is the recording's when its length is within
    ``tolerance`` of ``seconds`` (5 ms at least) and, with ``near`` (where
    another clock puts the recording's start, in seconds), it starts within
    ``slack`` seconds of it; of several, the one starting nearest ``near``.
    None when no train fits, or several do and ``near`` is not given.
    """
    found = [
        (line, float(start), float(stop))
        for line, trains in lines.items()
        for start, stop in train_spans(trains, fs)
        if abs(stop - start - seconds) <= max(0.005, tolerance * seconds)
        and (near is None or abs(start - near) <= slack)
    ]
    if len(found) > 1 and near is None:
        return None
    return min(found, key=lambda span: abs(span[1] - (near or 0.0)), default=None)


def counted_line(lines: dict, n: int, tolerance: int = 1) -> str | None:
    """The digital line whose pulses number ``n``, give or take ``tolerance`` (a camera's trigger for ``n`` frames).

    ``lines`` is :func:`pulse_trains` of each line by name. None when no
    line fits or several do.
    """
    found = [line for line, trains in lines.items() if abs(len(trains["edges"]) - n) <= tolerance]
    return found[0] if len(found) == 1 else None
