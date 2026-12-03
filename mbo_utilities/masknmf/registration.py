"""Rigid registration of a recording's z-planes with masknmf, kept as shifts and replayed on the recording.

The shifts of a plane are estimated on one channel, on a running mean of its
frames, since one frame of a fast scan is too noisy to register, and on the
plane's own pixels (a ROI smaller than the frame is padded). Each plane gets
one file, masknmf's own (``RigidRegistrationArray.export``) plus an
``mbo_registration`` attribute naming the slice it was estimated on; no movie
is written. ``imread(path, registration=True)`` reads the recording through
the files (``arrays.RegisteredView``).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import h5py
import numpy as np
import scipy.ndimage

from mbo_utilities import log
from mbo_utilities.analysis.roi_traces import roi_geometry
from mbo_utilities.annotation.paths import roi_folder
from mbo_utilities.arrays._registered_view import PROVENANCE_ATTR, recording_planes
from mbo_utilities.arrays.plane import PlaneMovie
from mbo_utilities.results import unit_name

__all__ = [
    "MAX_SHIFTS",
    "REFERENCE_SECONDS",
    "reference_frames_at",
    "register_plane",
    "registration_files",
    "registration_path",
    "unit_tag",
]

logger = log.get("masknmf.registration")

REGISTRATION_SUFFIX = ".registration.hdf5"
# from a 444 Hz iGluSnFR ribbon scan: one frame registers with 1.5 px of jitter, the nine of 20 ms with 0.2
REFERENCE_SECONDS = 0.02
MAX_SHIFTS = (15, 15)


def unit_tag(key) -> str:
    """A recording's key in a file holding several, as it is spelled in file names: ``MSession_0_MUnit_3``; ``""`` for None."""
    return str(key or "").strip("/").replace("/", "_")


def registration_path(fpath, tag: str = "", plane: int = 1, root=None) -> Path:
    """The registration file of one z-plane (1-based) of ``fpath`` in its ``roi_folder``: ``<stem>_zplane01.registration.hdf5``, with ``<tag>`` after the stem for one recording of a file holding several."""
    base = Path(fpath)
    stem = base.stem if base.suffix else base.name
    name = "_".join(part for part in (stem, tag, unit_name("plane", plane)) if part)
    return roi_folder(fpath, root) / f"{name}{REGISTRATION_SUFFIX}"


def registration_files(arr, root=None) -> list[Path]:
    """The registration files in ``arr``'s ``roi_folder`` for the planes on its Z axis, in that order; empty for an array with no path."""
    source = getattr(arr, "source_path", None)
    if source is None:
        return []
    tag = unit_tag(getattr(arr, "unit_key", None))
    files = [registration_path(source, tag, plane + 1, root) for plane in recording_planes(arr)]
    return [file for file in files if file.is_file()]


def reference_frames_at(fs) -> int:
    """Frames in ``REFERENCE_SECONDS`` at ``fs`` Hz, at least one; one for a recording with no rate."""
    return max(1, round(REFERENCE_SECONDS * float(fs))) if fs else 1


class _RunningMean:
    """``(T, Y, X)`` float32 mean of the ``size`` frames around each frame of ``movie``.

    ``scipy.ndimage.uniform_filter1d`` along T, computed for the frames asked for, so the movie is never in memory whole.
    """

    ndim = 3
    dtype = np.dtype(np.float32)

    def __init__(self, movie, size: int):
        self.movie = movie
        self.size = int(size)
        self.shape = tuple(int(n) for n in movie.shape)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        frames = np.arange(self.shape[0])[key[0]]
        wanted = np.atleast_1d(frames)
        before, after = self.size // 2, (self.size - 1) // 2
        start, stop = int(wanted.min()), int(wanted.max()) + 1
        low, high = max(start - before, 0), min(stop + after, self.shape[0])
        block = np.asarray(self.movie[low:high], np.float32)
        # the frames past either end are the movie mirrored, as uniform_filter1d's reflect mode
        block = np.pad(block, ((before - (start - low), after - (high - stop)), (0, 0), (0, 0)), mode="symmetric")
        mean = scipy.ndimage.uniform_filter1d(block, size=self.size, axis=0, mode="nearest")
        out = mean[before + wanted - start][(slice(None), *key[1:])]
        return out[0] if np.ndim(frames) == 0 else out


def register_plane(
    arr,
    path,
    channel: int = 1,
    plane: int = 1,
    reference_frames: int | None = None,
    max_shifts: tuple[int, int] = MAX_SHIFTS,
    device: str = "auto",
    progress_callback=None,
) -> Path:
    """
    Estimate the rigid shifts of one z-plane on one channel and write them to ``path``.

    Parameters
    ----------
    arr : LazyArray
        A recording as ``mbo_utilities.imread`` opens it, as recorded.
    path : str or Path
        The registration file; an existing one is replaced once the new one is whole.
    channel, plane : int
        1-based channel and position on ``arr``'s Z axis.
    reference_frames : int, optional
        Frames in the running mean a shift is estimated from; 1 estimates on single frames.
        None is ``reference_frames_at(arr.fs)``.
    max_shifts : tuple[int, int]
        Largest shift masknmf searches, in px.
    device : str
        Where masknmf estimates the shifts.
    progress_callback : callable, optional
        Called as ``progress_callback(fraction, message)``.

    Returns
    -------
    Path
        ``path``.
    """
    import masknmf

    path = Path(path)
    started = time.time()
    c, z = int(channel) - 1, int(plane) - 1
    if reference_frames is None:
        reference_frames = reference_frames_at(getattr(arr, "fs", None))
    logger.info(f"registering channel {channel}, plane {plane} of {arr.shape}: {reference_frames} reference frames")
    if progress_callback is not None:
        progress_callback(0.05, "Reading the movie...")
    recording_plane = recording_planes(arr)[z]
    # the plane's own pixels: a ROI smaller than the frame is padded with zeros, which hold every frame still
    height, width = roi_geometry(arr)[recording_plane]
    movie = PlaneMovie(arr, z=z, c=c).crop(0, height, 0, width)  ## (T, height, width)
    reference = _RunningMean(movie, reference_frames) if reference_frames > 1 else movie
    if progress_callback is not None:
        progress_callback(0.3, "Building the template...")
    corrector = masknmf.RigidMotionCorrector(max_shifts=tuple(int(s) for s in max_shifts), device=device)
    corrector.compute_template(reference)
    if progress_callback is not None:
        progress_callback(0.5, "Estimating shifts...")
    registration = corrector.motion_correct(reference_movie=reference, target_movie=movie)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.tmp")
    partial.unlink(missing_ok=True)
    registration.export(partial)
    source = getattr(arr, "source_path", None)
    provenance = {
        "path": None if source is None else str(source),
        "reader_kwargs": dict(getattr(arr, "reader_kwargs", None) or {}),
        "c": c,
        "z": recording_plane,
        "extent": [int(height), int(width)],
        "n_frames": int(movie.shape[0]),
        "reference_frames": int(reference_frames),
        "max_shifts": [int(s) for s in max_shifts],
        "duration_seconds": round(time.time() - started, 2),
    }
    with h5py.File(partial, "a") as f:
        f.attrs[PROVENANCE_ATTR] = json.dumps(provenance)
    # a reader never meets a file without its provenance
    os.replace(partial, path)
    shifts = registration.shifts.cpu().numpy()
    logger.info(
        f"registration written to {path}: shift SD {shifts[:, 0].std():.2f}, {shifts[:, 1].std():.2f} px, "
        f"{provenance['duration_seconds']} s"
    )
    if progress_callback is not None:
        progress_callback(1.0, "Registration written.")
    return path
