"""Trace rows are shown through one profile per pipeline (AGENTS.md §7.6, Trace display).

A :class:`TraceProfile` lists the kinds a pipeline's rows can show
(``DISPLAY_KINDS``: the trace kinds of the results zarr, plus ``SUBTRACTED``,
the raw trace minus its neuropil, for a pipeline that measured a real
``Fneu``), the one shown first, the :class:`DffSettings` for a dF/F and a
z-score computed from raw when the row carries none, and the unit its raw
traces are in. The Traces panel and the trace table read every row through
:func:`display_trace`; nothing else decides what a row's numbers mean. A
pipeline outside this package registers its profile with
:func:`register_trace_profile` when it registers its ``PipelineInfo``; an
engine with no profile gets ``DEFAULT_TRACE_PROFILE``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mbo_utilities.analysis.dff import (
    NOISE_ESTIMATES,
    baseline,
    dfof_maxmin,
    dfof_percentile,
    robust_sd,
)
from mbo_utilities.analysis.filters import gaussian

__all__ = [
    "DEFAULT_TRACE_PROFILE",
    "DENOISED",
    "DENOISERS",
    "DFF_METHODS",
    "DISPLAY_KINDS",
    "DffSettings",
    "SUBTRACTED",
    "TRACE_PROFILES",
    "TraceProfile",
    "available_kinds",
    "computed_dff",
    "computed_zscore",
    "deflect",
    "denoised_kind",
    "denoised_source",
    "display_trace",
    "displayed_kind",
    "register_denoiser",
    "register_trace_profile",
    "smoothed",
    "trace_profile",
    "y_label",
]

# the one kind no file stores: the raw trace minus its neuropil, computed here
SUBTRACTED = "raw - neuropil"

# results.TRACE_KINDS and SUBTRACTED -> y axis label, in selector order; y_label adds the unit to the MEASURED kinds
DISPLAY_KINDS: dict[str, str] = {
    "dff": "dF/F (%)",
    "denoised": "denoised",
    "zscore": "z-score",
    "raw": "F",
    "neuropil": "Fneu",
    SUBTRACTED: "F - Fneu",
    "spikes": "spikes (a.u.)",
}

# the kind every denoised trace is a variant of; each variant is named by what made it
DENOISED = "denoised"

# measured from the pixels, in the profile's unit
MEASURED = ("raw", "neuropil", SUBTRACTED)

# computed here from the measured trace when a row carries none
COMPUTED = ("dff", "zscore")

# DffSettings.method -> panel name; every method but percentile is sized in seconds, so a row without fs gets percentile
DFF_METHODS: dict[str, str] = {
    "maxmin": "rolling max-min",
    "rolling": "rolling percentile",
    "gaussian": "Gaussian low-pass",
    "exponential": "bleaching fit",
    "window": "fixed window (MESc F0)",
    "percentile": "static percentile",
}


@dataclass
class DffSettings:
    """Baseline and noise settings for a dF/F and a z-score computed from a measured trace.

    ``method`` (:data:`DFF_METHODS`) finds F0: ``maxmin`` smooths by
    ``sigma_s`` and takes suite2p's rolling max of the rolling min over
    ``window_s``; ``rolling`` the rolling ``percentile`` over ``window_s``;
    ``gaussian`` a Gaussian low-pass of ``gaussian_s`` seconds (the voltage
    archive's, 1500 samples at its 1075 Hz); ``exponential`` a bleaching fit;
    ``window`` the mean from ``f0_start_s`` to ``f0_stop_s`` (MESc's F0);
    ``percentile`` the row's static ``percentile``. The z-score is dF/F
    minus a Gaussian of ``slow_s`` seconds (0 keeps it), over its SD or
    robust SD (``noise``, :data:`~mbo_utilities.analysis.dff.NOISE_ESTIMATES`).
    """

    method: str = "maxmin"
    window_s: float = 5.0
    sigma_s: float = 0.05
    percentile: float = 20.0
    gaussian_s: float = 1.4
    f0_start_s: float = 0.0
    f0_stop_s: float = 1.0
    noise: str = "sd"
    slow_s: float = 5.0

    def __post_init__(self):
        if self.method not in DFF_METHODS:
            raise ValueError(
                f"dF/F method must be one of {tuple(DFF_METHODS)}, got {self.method!r}"
            )
        if self.noise not in NOISE_ESTIMATES:
            raise ValueError(
                f"noise must be one of {NOISE_ESTIMATES}, got {self.noise!r}"
            )


@dataclass(frozen=True)
class TraceProfile:
    """One pipeline's display rules: the kinds its rows show, the default kind, its dF/F scale and raw unit.

    A pipeline that measured a real neuropil lists ``neuropil`` and
    ``SUBTRACTED`` among its ``kinds`` and subtracts it with ``neuropil_coeff``.
    ``denoised_of`` is the kind its ``denoised`` trace is a denoised version of.
    """

    pipeline: str
    kinds: tuple[str, ...]
    default: str
    neuropil_coeff: float = 0.7
    dff_percent: bool = True
    unit: str = "a.u."
    dff: DffSettings = field(default_factory=DffSettings)
    denoised_of: str = "dff"


DEFAULT_TRACE_PROFILE = TraceProfile(
    pipeline="", kinds=("dff", "denoised", "zscore", "raw"), default="dff"
)

TRACE_PROFILES: dict[str, TraceProfile] = {
    # norm_traces is a fraction (or a z-score per norm_method); a dF/F computed here is F - 0.7 Fneu over a static 20th percentile
    "suite2p": TraceProfile(
        pipeline="suite2p",
        kinds=("dff", "zscore", "raw", "neuropil", SUBTRACTED, "spikes"),
        default="dff",
        dff_percent=False,
        dff=DffSettings(method="percentile"),
    ),
    # masknmf: norm_traces in percent; its Fneu is zeros, so nothing to subtract
    "masknmf": TraceProfile(
        pipeline="masknmf",
        kinds=("dff", "denoised", "zscore", "raw"),
        default="dff",
        dff=DffSettings(method="percentile"),
    ),
    # the curated (denoised) trace first; dfof_raw is a fraction, raw the lines' means in counts
    "vnoiser": TraceProfile(
        pipeline="vnoiser",
        kinds=("denoised", "dff", "zscore", "raw"),
        default="denoised",
        dff_percent=False,
        unit="counts",
        denoised_of="zscore",
    ),
    # the ROI tool's mask means (with a neuropil ring for a drawn ROI) and a MESc unit's line and patch means
    "mean": TraceProfile(
        pipeline="mean",
        kinds=("dff", "zscore", "raw", "neuropil", SUBTRACTED),
        default="dff",
    ),
}


def denoised_kind(name: str) -> str:
    """The kind of the denoised trace ``name`` made: ``denoised (vnoiser)``."""
    return f"{DENOISED} ({name})"


def smoothed(y: np.ndarray, fs: float | None, settings: DffSettings) -> np.ndarray:
    """``y`` under a Gaussian of ``settings.sigma_s`` seconds, at least one sample (one sample when ``fs`` is unknown)."""
    sigma = max(1.0, settings.sigma_s * float(fs)) if fs else 1.0
    return gaussian(np.asarray(y)[None, :], sigma, axis=1)[0].astype(np.float32)


# denoised kind -> (source kind, compute, engines); a `denoised` trace a row carries needs no entry
DENOISERS: dict[str, tuple] = {}


def register_denoiser(name: str, source: str = "raw", compute=None, engines=None) -> None:
    """Offer ``denoised (name)`` for every row that shows ``source``.

    A row that carries a ``denoised`` trace (a results file's ``traces/denoised``)
    already offers it as ``denoised (<its pipeline>)``; this is for a pipeline
    whose denoised trace is stored under another kind, and for one computed here.

    Parameters
    ----------
    name : str
        What made the trace: a pipeline (``masknmf``) or a method (``gaussian``).
    source : str
        The kind it is made from, any kind but a denoised one.
    compute : callable, optional
        ``compute(y, fs, settings)`` of the source as displayed, with the
        row's rate and the panel's ``DffSettings``. None: the stored source is
        the denoised trace.
    engines : tuple of str, optional
        The pipelines whose rows offer it. None: every row.
    """
    DENOISERS[denoised_kind(name)] = (source, compute, engines)


# masknmf's raw trace is its demixed, denoised component
register_denoiser("masknmf", source="raw", engines=("masknmf",))
register_denoiser("gaussian", source="dff", compute=smoothed)


def denoised_source(kind: str) -> str:
    """The kind ``kind`` (``denoised (vnoiser)``) is a denoised version of: its ``DENOISERS`` source, else its pipeline's ``denoised_of``."""
    if kind in DENOISERS:
        return DENOISERS[kind][0]
    return trace_profile(kind[len(DENOISED) + 2 : -1]).denoised_of


def register_trace_profile(profile: TraceProfile) -> None:
    """Make ``profile`` the one rows with ``engine == profile.pipeline`` use."""
    TRACE_PROFILES[profile.pipeline] = profile


def trace_profile(engine: str) -> TraceProfile:
    """The profile for an engine / results pipeline name, else the default."""
    return TRACE_PROFILES.get(str(engine), DEFAULT_TRACE_PROFILE)


def available_kinds(trace) -> tuple[str, ...]:
    """The kinds ``trace`` can show, in its profile's order: the arrays it
    carries, ``dff`` and ``zscore`` whenever it has a raw trace to compute
    them from, ``SUBTRACTED`` whenever it has both a raw trace and a
    neuropil, and its denoised kinds (the ``denoised`` trace it carries, named
    after its pipeline, the ones it carries under their own name, as
    ``denoised (vnoiser)`` on a row another pipeline measured, then each of
    ``DENOISERS`` whose source it shows) where the profile lists ``denoised``,
    else last.
    """
    profile = trace_profile(trace.engine)
    out = []
    for kind in profile.kinds:
        if kind == SUBTRACTED:
            has = trace.F is not None and trace.Fneu is not None
        elif kind == DENOISED:
            has = False
        else:
            has = trace.array(kind) is not None or (
                kind in COMPUTED and trace.F is not None
            )
        if has:
            out.append(kind)
    denoised = [denoised_kind(trace.engine)] * (trace.array(DENOISED) is not None)
    denoised += [k for k in trace.kinds if k.startswith(f"{DENOISED} (") and k not in denoised]
    for kind, (source, _compute, engines) in DENOISERS.items():
        applies = engines is None or trace.engine in engines
        if applies and source in out and kind not in denoised:
            denoised.append(kind)
    at = profile.kinds.index(DENOISED) if DENOISED in profile.kinds else len(out)
    at = sum(kind in out for kind in profile.kinds[:at])
    return tuple(out[:at] + denoised + out[at:])


def displayed_kind(trace, kind: str | None = None) -> str | None:
    """The kind :func:`display_trace` shows for ``kind``: ``kind`` when the
    row has it, else the profile's default, else the first it has.
    ``denoised`` is the row's own pipeline's (``denoised (vnoiser)``); a row
    without the denoised kind asked for shows the kind it is a denoised
    version of (:func:`denoised_source`).
    """
    kinds = available_kinds(trace)
    if not kinds:
        return None
    if kind == DENOISED:
        kind = denoised_kind(trace.engine)
    if kind in kinds:
        return kind
    if kind is not None and kind.startswith(f"{DENOISED} (") and denoised_source(kind) in kinds:
        return denoised_source(kind)
    default = trace_profile(trace.engine).default
    if default == DENOISED:
        default = denoised_kind(trace.engine)
    return default if default in kinds else kinds[0]


def deflect(y: np.ndarray, subtract: bool = False, invert: bool = False) -> np.ndarray:
    """``y`` transformed about its own mean over time ``m`` the way the viewer
    transforms each pixel: ``y - m`` (subtract), ``2m - y`` (invert) or
    ``m - y`` (both). Always a new float32 array.
    """
    out = np.array(y, dtype=np.float32)
    if not (subtract or invert) or out.size == 0:
        return out
    m = np.float32(np.nanmean(out))
    out -= m
    if invert:
        np.negative(out, out=out)
    if not subtract:
        out += m
    return out


def computed_dff(f: np.ndarray, fs: float | None, settings: DffSettings) -> np.ndarray:
    """dF/F of one measured trace over ``settings``' baseline, as a fraction;
    a baseline at or below zero gives zero there. A method sized in seconds
    takes the static percentile when ``fs`` is unknown.
    """
    f = np.asarray(f, np.float32)[None, :]
    method = settings.method
    if method == "percentile" or not fs:
        return dfof_percentile(f, settings.percentile)[0]
    if method == "maxmin":
        return dfof_maxmin(f, fs, settings.window_s, settings.sigma_s)[0]
    f0 = baseline(
        f,
        fs,
        "percentile" if method == "rolling" else method,
        sigma=max(0.5, settings.gaussian_s * float(fs)),
        window_s=settings.window_s,
        percentile=settings.percentile,
        f0_window_s=(settings.f0_start_s, settings.f0_stop_s),
    )
    out = np.zeros(f.shape, np.float64)
    np.divide(f - f0, f0, out=out, where=f0 > 0)
    return out[0].astype(np.float32)


def computed_zscore(
    dff: np.ndarray, fs: float | None, settings: DffSettings
) -> np.ndarray:
    """``(dff - slow) / noise``: a dF/F minus its Gaussian of ``slow_s``
    seconds (its mean when that is 0 or ``fs`` unknown), over the SD or the
    robust SD of what is left.
    """
    d = np.asarray(dff, np.float64)[None, :]
    if settings.slow_s > 0 and fs:
        residual = d - gaussian(d, settings.slow_s * float(fs), axis=1)
    else:
        residual = d - d.mean()
    scale = (
        residual.std() if settings.noise == "sd" else float(robust_sd(residual)[0, 0])
    )
    if not scale > 0:
        return np.zeros(d.shape[1], np.float32)
    return (residual[0] / scale).astype(np.float32)


def _measured(trace, kind: str) -> np.ndarray:
    """The row's ``raw``, ``neuropil`` or ``SUBTRACTED`` trace as float32."""
    if kind == "neuropil":
        return np.asarray(trace.Fneu, np.float32)
    f = np.asarray(trace.F, np.float32)
    if kind == SUBTRACTED:
        coeff = trace_profile(trace.engine).neuropil_coeff
        f = f - coeff * np.asarray(trace.Fneu, np.float32)
    return f


def display_trace(
    trace,
    kind: str | None = None,
    settings: DffSettings | None = None,
    subtract: bool = False,
    invert: bool = False,
    flip: bool = False,
) -> np.ndarray | None:
    """The row's trace as the panel plots it, in the kind
    :func:`displayed_kind` picks, or None when the row carries nothing.

    ``raw`` is the raw trace alone, ``neuropil`` its neuropil alone and
    ``SUBTRACTED`` the raw trace minus the profile's ``neuropil_coeff`` times
    the neuropil. ``dff`` is the row's own dF/F when it has one (scaled to
    percent), else one computed with ``settings`` (the profile's own when
    None, :func:`computed_dff`) from the ``SUBTRACTED`` trace when the row
    has one, the raw trace otherwise; ``zscore`` likewise the row's own, else
    :func:`computed_zscore` of that dF/F. Every other kind is the array the
    row carries under that name. A denoised kind is the ``denoised`` trace
    the row carries when it is its own pipeline's, else its ``DENOISERS``
    entry: the stored source, or ``compute`` of the source as displayed.

    ``subtract`` and ``invert`` are the viewer's Mean Subtraction and Invert
    Deflection, applied with :func:`deflect` to what was measured from the
    pixels: the ``MEASURED`` kinds, and the trace a ``dff`` is computed from
    here (invert only; a dF/F is already relative to its baseline). A
    pipeline's own kinds are shown as it wrote them, sign included.

    ``flip`` turns whatever is shown over, the panel's own switch: a
    measured trace (and one a dF/F is computed from) is inverted about its
    mean, undoing the viewer's inversion when that is on; any other kind is
    negated.
    """
    shown = displayed_kind(trace, kind)
    if shown is None:
        return None
    if shown in MEASURED:
        return deflect(_measured(trace, shown), subtract, invert != flip)
    sign = np.float32(-1.0 if flip else 1.0)
    profile = trace_profile(trace.engine)
    if shown.startswith(DENOISED):
        own = trace.array(shown)
        if own is None and shown == denoised_kind(trace.engine):
            own = trace.array(DENOISED)
        if own is None:
            source, compute, _engines = DENOISERS[shown]
            own = trace.array(source)
            if compute is not None:
                y = display_trace(trace, source, settings, subtract, invert)
                own = compute(y, trace.fs, settings or profile.dff)
        return sign * np.asarray(own, np.float32)
    own = trace.array(shown)
    if own is not None:
        own = np.asarray(own, np.float32)
        if shown == "dff" and not profile.dff_percent:
            own = own * np.float32(100.0)
        return sign * own
    base = SUBTRACTED if SUBTRACTED in available_kinds(trace) else "raw"
    settings = settings or profile.dff
    f = deflect(_measured(trace, base), invert=invert != flip)
    dff = computed_dff(f, trace.fs, settings)
    if shown == "zscore":
        return computed_zscore(dff, trace.fs, settings)
    return (dff * np.float32(100.0)).astype(np.float32)


def y_label(
    trace,
    kind: str | None = None,
    subtract: bool = False,
    invert: bool = False,
    flip: bool = False,
) -> str:
    """The y axis label for the row as :func:`display_trace` shows it.

    A ``MEASURED`` kind is named with the viewer's deflection and its unit (the
    row's ``extra["unit"]``, else its profile's): ``F (a.u.)``, ``Fneu
    (a.u.)``, ``F - 0.7 Fneu (a.u.)``, ``mean - F (photons)``; a kind
    computed here from an inverted trace adds ``, inverted``; any other kind
    ``flip`` negated is ``-z-score``.
    """
    shown = displayed_kind(trace, kind)
    if shown is None:
        return ""
    if shown.startswith(DENOISED):
        return f"-{shown}" if flip else shown
    computed = shown in COMPUTED and trace.array(shown) is None
    if shown in MEASURED or computed:
        invert = invert != flip
    elif flip:
        return f"-{DISPLAY_KINDS[shown]}"
    if shown in MEASURED:
        profile = trace_profile(trace.engine)
        unit = trace.extra.get("unit") or profile.unit
        name = DISPLAY_KINDS[shown]
        if shown == SUBTRACTED:
            name = f"F - {profile.neuropil_coeff:g} Fneu"
            if subtract or invert:
                name = f"({name})"
        if subtract and invert:
            name = f"mean - {name}"
        elif subtract:
            name = f"{name} - mean"
        elif invert:
            name = f"2 mean - {name}"
        return f"{name} ({unit})"
    if computed and invert:
        return f"{DISPLAY_KINDS[shown]}, inverted"
    return DISPLAY_KINDS[shown]
