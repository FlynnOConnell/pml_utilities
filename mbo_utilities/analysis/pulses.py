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
