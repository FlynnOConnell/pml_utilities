"""What can be read off traces sampled in time: their power spectrum, how they
correlate, what they do around events, how far those events stand out, which
events several traces share, the shape of an average event, and how much of
them their motion correction explains.

Every function takes plain arrays on one clock, so the same read-out runs on a
raw trace or on anything already filtered: a band-limited correlation is
:func:`correlation_matrix` of band-passed traces. Events come from
:func:`detect_events`, thresholded on a robust noise estimate so the events
themselves do not raise it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.signal

__all__ = [
    "MAD_TO_SD",
    "MotionCoupling",
    "correlation_matrix",
    "coincident_groups",
    "confidence_curve",
    "confidence_held",
    "confidence_reach",
    "detect_events",
    "dprime",
    "event_amplitudes",
    "event_dprime",
    "lagged_correlation",
    "motion_coupling",
    "noise_floor_hz",
    "power_spectrum",
    "threshold_for_confidence",
    "triggered_average",
    "waveform_kinetics",
]

# a confidence counted on fewer events than this is not offered: 1 - 1 / found caps it under 0.9
CONFIDENCE_MIN_FOUND = 10
# the median absolute deviation of a Gaussian times this is its SD
MAD_TO_SD = 1.4826
# the top of the spectrum, as a share of its bins, that is taken as noise
FLOOR_SHARE = 0.25
# 1 Hz bins over minutes scatter by a few percent, so this is well clear of them
FLOOR_FACTOR = 1.25
SMOOTH_BINS = 5
# a voltage spike fills about 1 ms and peaks about 3 ms after its onset (ASAP7y's
# rise); 50 ms is the quiet imgui_ophys's d' lesson asks of a voltage event
DPRIME_WINDOW_MS = 1.0
DPRIME_RISE_MS = 3.0
DPRIME_QUIET_MS = 50.0
# 1 s windows beat 2 and 4 s on real scans: fewer false calls, more hits, and more
# windows in a short recording. The first seconds hold RTMC's settling step, which
# every scan shares, and below 10 s a real coupling is mostly missed
COUPLING_WINDOW_S = 1.0
COUPLING_LOW_HZ = 1.0
COUPLING_HIGH_HZ = 50.0
COUPLING_SKIP_S = 2.0
COUPLING_MIN_S = 10.0
COUPLING_RATE_HZ = 400.0
# windows overlap this many times over, so a short recording still has many shifts
COUPLING_HOPS = 8


def power_spectrum(
    y: np.ndarray, fs: float, resolution_hz: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """``(frequency, power)`` of ``y`` along its last axis by Welch's method,
    in segments ``1 / resolution_hz`` seconds long; power is per Hz, in the
    square of ``y``'s unit.
    """
    segment = min(int(round(fs / resolution_hz)), y.shape[-1])
    return scipy.signal.welch(y, fs=fs, nperseg=segment, detrend="constant", axis=-1)


def noise_floor_hz(frequency: np.ndarray, power: np.ndarray) -> float:
    """The frequency a spectrum first falls within ``FLOOR_FACTOR`` of the
    median of its top ``FLOOR_SHARE``, the band a white noise floor fills.
    """
    smooth = np.convolve(power[1:], np.ones(SMOOTH_BINS) / SMOOTH_BINS, mode="valid")
    floor = np.median(power[int(len(power) * (1 - FLOOR_SHARE)) :])
    return float(frequency[1 + np.argmax(smooth <= FLOOR_FACTOR * floor)])


def correlation_matrix(traces: np.ndarray) -> np.ndarray:
    """Pearson r of ``(n_traces, n_samples)``, ``(n_traces, n_traces)``; a
    flat trace correlates with nothing, so its row and column are 0.
    """
    centred = traces - traces.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centred, axis=1)
    norm = np.where(norm > 0, norm, np.inf)
    unit = centred / norm[:, None]
    return unit @ unit.T


def detect_events(
    y: np.ndarray,
    fs: float,
    threshold_sd: float = 4.0,
    gap_ms: float = 5.0,
    polarity: int = 1,
) -> np.ndarray:
    """Sample indices of ``y``'s peaks past ``threshold_sd`` robust SDs of its
    median, at least ``gap_ms`` apart; ``polarity`` -1 finds troughs.
    """
    if polarity not in (1, -1):
        raise ValueError(f"polarity must be 1 or -1, got {polarity!r}")
    centred = polarity * (y - np.median(y))
    sd = MAD_TO_SD * np.median(np.abs(centred))
    if sd == 0:
        return np.zeros(0, np.int64)
    distance = max(int(round(gap_ms * fs / 1000)), 1)
    peaks, _ = scipy.signal.find_peaks(
        centred, height=threshold_sd * sd, distance=distance
    )
    return peaks


def triggered_average(
    traces: np.ndarray, events: np.ndarray, before: int, after: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """``(mean, sem, n)`` of ``(n_traces, n_samples)`` around ``events``, each
    ``(n_traces, before + after + 1)``; an event too near an end is left out.
    Each snippet keeps its own level: the mean over the first ``before // 2``
    samples is taken off, so a slow drift does not add to the average.
    """
    n_samples = traces.shape[1]
    kept = events[(events >= before) & (events + after < n_samples)]
    if len(kept) == 0:
        empty = np.zeros((traces.shape[0], before + after + 1))
        return empty, empty, 0
    window = kept[:, None] + np.arange(-before, after + 1)  ## (n_events, n_lags)
    snippets = traces[:, window].astype(np.float64)  ## (n_traces, n_events, n_lags)
    snippets -= snippets[:, :, : max(before // 2, 1)].mean(axis=2, keepdims=True)
    sem = snippets.std(axis=1) / np.sqrt(len(kept))
    return snippets.mean(axis=1), sem, len(kept)


def event_amplitudes(y: np.ndarray, events: np.ndarray, before: int) -> np.ndarray:
    """Each event's height: ``y`` at the event less its mean over the ``before // 2``
    samples from ``before`` earlier, the baseline :func:`triggered_average` takes off;
    NaN for an event too near the start.
    """
    out = np.full(len(events), np.nan)
    kept = events >= before
    window = (events[kept] - before)[:, None] + np.arange(max(before // 2, 1))
    out[kept] = y[events[kept]] - y[window].mean(axis=1)
    return out


def coincident_groups(events: list[np.ndarray], window: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Group the events of several traces: an event joins the group open when it
    falls within ``window`` samples of that group's first event, else opens one.

    Returns
    -------
    tuple
        ``(first, member)``: each group's first sample ``(n_groups,)``, and for each
        trace the group of each of its events.
    """
    times = np.concatenate([np.asarray(e, np.int64) for e in events])
    traces = np.repeat(np.arange(len(events)), [len(e) for e in events])
    order = np.argsort(times, kind="stable")
    group = np.empty(len(times), np.int64)
    first, start = [], None
    for i in order:
        if start is None or times[i] - start > window:
            start = times[i]
            first.append(start)
        group[i] = len(first) - 1
    return np.asarray(first, np.int64), [group[traces == k] for k in range(len(events))]


def _crossing(y: np.ndarray, start: int, level: float, step: int) -> float:
    """The fractional index where ``y`` first falls below ``level`` walking from ``start`` by ``step``; NaN if it never does."""
    below = np.flatnonzero(y[start::step] < level) if step > 0 else np.flatnonzero(y[start::-1] < level)
    if below.size == 0:
        return float("nan")
    i = start + step * int(below[0])
    j = i - step
    return j + (y[j] - level) / (y[j] - y[i]) * step


def waveform_kinetics(mean: np.ndarray, before: int, fs: float) -> tuple[float, float, float, float]:
    """``(amplitude, rise, decay, half_width)`` of an average event with its baseline
    taken off, the event at sample ``before``: the peak at or after it, the 10 to 90%
    rise, the time from the peak to 1/e of it (the decay time constant of a single
    exponential) and the width at half the peak, all in ms; NaN where a level is not
    crossed inside the window.
    """
    peak = before + int(np.argmax(mean[before:]))
    amplitude = float(mean[peak])
    if not amplitude > 0:
        return amplitude, float("nan"), float("nan"), float("nan")
    ms = 1000.0 / fs
    rise = _crossing(mean, peak, 0.9 * amplitude, -1) - _crossing(mean, peak, 0.1 * amplitude, -1)
    decay = _crossing(mean, peak, amplitude / np.e, 1) - peak
    half = _crossing(mean, peak, 0.5 * amplitude, 1) - _crossing(mean, peak, 0.5 * amplitude, -1)
    return amplitude, rise * ms, decay * ms, half * ms


def lagged_correlation(x: np.ndarray, y: np.ndarray, lags: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Pearson r of ``x[i]`` and ``y[i + lag]`` over the sample indices ``samples``, for
    each of ``lags``; a sample whose partner falls off ``y`` is left out at that lag.
    """
    out = np.full(len(lags), np.nan)
    for k, lag in enumerate(lags):
        kept = samples[(samples + lag >= 0) & (samples + lag < len(y))]
        if kept.size > 1:
            out[k] = np.corrcoef(x[kept], y[kept + lag])[0, 1]
    return out


def dprime(top: np.ndarray, bottom: np.ndarray) -> float:
    """``(mean top - mean bottom) / sqrt(0.5 * (var top + var bottom))``, the
    sensitivity index of Zhang et al. 2023 (jGCaMP8), after McNicol 2004; NaN
    when a pool is empty or both are constant.
    """
    if top.size == 0 or bottom.size == 0:
        return float("nan")
    pooled = np.sqrt(0.5 * (top.var() + bottom.var()))
    return float((top.mean() - bottom.mean()) / pooled) if pooled > 0 else float("nan")


def confidence_curve(
    found: np.ndarray, noise: np.ndarray, thresholds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(n_found, confidence)`` at each threshold: ``1 - (noise + 1) / found``,
    both counted at or above it, never under 0 (0 where nothing is found).

    ``found`` holds the heights of the events of a trace, ``noise`` those the
    same rule finds where no event can be (the trace flipped).
    """
    thresholds = np.asarray(thresholds, dtype=float)
    n_found = found.size - np.searchsorted(np.sort(found), thresholds, side="left")
    n_noise = noise.size - np.searchsorted(np.sort(noise), thresholds, side="left")
    confidence = np.where(
        n_found > 0, 1.0 - (n_noise + 1) / np.maximum(n_found, 1), 0.0
    )
    return n_found, np.maximum(confidence, 0.0)


def confidence_held(
    found: np.ndarray, noise: np.ndarray, lo: float, hi: float
) -> tuple[np.ndarray, np.ndarray]:
    """``(thresholds, held)``: the found heights in ``[lo, hi]`` and ``hi``
    (the highest threshold for each set of events found), those leaving at
    least :data:`CONFIDENCE_MIN_FOUND` events, each with the lowest confidence
    of it and every higher one. Confidence is not monotone (a denoised
    trace's smallest wiggles score high), so a threshold is only as good as
    the worst one above it.
    """
    found, noise = np.asarray(found, dtype=float), np.asarray(noise, dtype=float)
    thresholds = np.unique(np.r_[found[(found >= lo) & (found <= hi)], hi])
    n_found, confidence = confidence_curve(found, noise, thresholds)
    kept = n_found >= CONFIDENCE_MIN_FOUND
    held = np.minimum.accumulate(confidence[kept][::-1])[::-1]
    return thresholds[kept], held


def threshold_for_confidence(
    found: np.ndarray, noise: np.ndarray, target: float, lo: float, hi: float
) -> float | None:
    """The lowest threshold in ``[lo, hi]`` from which the confidence stays at
    or above ``target`` (:func:`confidence_held`); None when none does.
    """
    thresholds, held = confidence_held(found, noise, lo, hi)
    reached = held >= target - 1e-9
    return float(thresholds[reached][0]) if reached.any() else None


def confidence_reach(found: np.ndarray, noise: np.ndarray, lo: float, hi: float) -> float:
    """The highest confidence :func:`threshold_for_confidence` can be asked for."""
    _, held = confidence_held(found, noise, lo, hi)
    return float(held.max()) if held.size else 0.0


def event_dprime(trace: np.ndarray, events: np.ndarray, fs: float) -> tuple[float, int]:
    """``(d', n)`` of ``trace`` at the peaks ``events`` (sample indices): each
    isolated peak's mean over ``DPRIME_WINDOW_MS`` around it against the same
    length ending ``DPRIME_RISE_MS`` before it. A window's mean is one
    observation, so d' does not depend on the sampling rate. A peak needs
    ``DPRIME_QUIET_MS`` to itself beforehand and a whole window afterwards;
    one too near an end is left out.
    """
    events = np.sort(np.asarray(events, dtype=np.int64))
    width = max(int(round(DPRIME_WINDOW_MS * fs / 1000)), 1)
    rise = int(round(DPRIME_RISE_MS * fs / 1000))
    gaps = np.diff(events)
    alone = np.ones(events.size, dtype=bool)
    alone[1:] &= gaps >= DPRIME_QUIET_MS * fs / 1000
    alone[:-1] &= gaps >= width
    peaks = events[alone]
    peaks = peaks[(peaks >= rise + width) & (peaks + width <= trace.size)]
    window = peaks[:, None] + np.arange(width)  ## (n_events, width)
    top = trace[window - width // 2].mean(axis=1)
    bottom = trace[window - rise - width].mean(axis=1)
    return dprime(top, bottom), len(peaks)


@dataclass
class MotionCoupling:
    """How much of one trace its recording's motion correction explains.

    ``share`` is the part of the trace's power from ``COUPLING_LOW_HZ`` to
    ``COUPLING_HIGH_HZ`` the motion explains, past what the same trace gets moved
    along in time, so it reads as a fraction of that power. ``p`` ranks the real
    alignment among those moved traces. A coupling says the two move together,
    never which moved which.
    """

    frequency: np.ndarray  ## (n_bins,) Hz
    coherence: np.ndarray  ## (n_bins,) all axes together
    axes: dict[str, np.ndarray]  ## label: (n_bins,) that axis alone
    chance: np.ndarray  ## (n_bins,) 95th percentile of the moved traces' coherence
    share: float
    p: float


def motion_coupling(
    trace: np.ndarray, motion: dict[str, np.ndarray], fs: float
) -> MotionCoupling | None:
    """The coherence of ``trace`` with ``motion`` (label: shift, on the trace's
    clock), None with under ``COUPLING_MIN_S`` to read.

    Coherence compares each frequency with itself, so a slow drift in both adds
    nothing to their spikes' band, and any fixed lag or sign is the same to it.
    Every window's spectrum is taken once; the trace's windows moved along by whole
    hops, wrapping round, are the null, which keeps both signals' own rhythm and
    only breaks their alignment. A plain correlation's p-value assumes independent
    samples and called 78% of trace and motion pairs from different scans coupled.
    """
    start = int(COUPLING_SKIP_S * fs)
    if (trace.size - start) / fs < COUPLING_MIN_S:
        return None
    moving = {label: y for label, y in motion.items() if np.ptp(y) > 0}
    factor = max(int(fs // COUPLING_RATE_HZ), 1)
    rows = np.stack([trace, *moving.values()]).astype(np.float64)[:, start:]
    rows = rows[:, : rows.shape[1] // factor * factor]
    rows = rows.reshape(len(rows), -1, factor).mean(axis=2)
    size = int(round(COUPLING_WINDOW_S * fs / factor))
    hop = max(size // COUPLING_HOPS, 1)
    windows = np.lib.stride_tricks.sliding_window_view(rows, size, axis=1)[:, ::hop]
    spectra = np.fft.rfft(
        scipy.signal.detrend(windows, axis=2) * np.hanning(size), axis=2
    )  ## (n_rows, n_windows, n_frequencies)
    frequency = np.fft.rfftfreq(size, factor / fs)
    ## NOTE: whole-sample windows put bins a hair off whole Hz, 0.9999 at 2777.8 Hz
    half_bin = frequency[1] / 2
    band = (frequency > COUPLING_LOW_HZ - half_bin) & (
        frequency < COUPLING_HIGH_HZ + half_bin
    )
    x, m = spectra[0][:, band], spectra[1:][:, :, band]
    n_windows = x.shape[0]
    ## NOTE: cross[a, s] is the trace moved s windows along against axis a; x before conj(m) is what keeps R^2 <= 1
    cross = (
        np.fft.ifft(np.fft.fft(x, axis=0) * np.conj(np.fft.fft(m, axis=1)), axis=1)
        / n_windows
    )  ## (n_axes, n_windows, n_bins)
    power = (np.abs(x) ** 2).mean(axis=0)
    inner = np.einsum("akf,bkf->fab", m, np.conj(m)) / n_windows
    joint = (
        np.einsum("asf,fab,bsf->sf", cross, np.linalg.pinv(inner), np.conj(cross)).real
        / power
    )  ## (n_windows, n_bins)
    clear = -(-size // hop)  ## nearer shifts share samples with the real one
    null = joint[clear : n_windows - clear + 1]
    shares = joint @ power / power.sum()
    null_shares = shares[clear : n_windows - clear + 1]
    return MotionCoupling(
        frequency=frequency[band],
        coherence=joint[0],
        axes={
            label: np.abs(cross[a, 0]) ** 2 / (power * inner[:, a, a].real)
            for a, label in enumerate(moving)
        },
        chance=np.percentile(null, 95, axis=0),
        share=max(float(shares[0] - np.median(null_shares)), 0.0),
        p=float((1 + np.sum(null_shares >= shares[0])) / (1 + null_shares.size)),
    )
