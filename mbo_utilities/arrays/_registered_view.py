"""Read-time rigid registration over any 5D TCZYX lazy array.

Frame ``t`` of a z-plane is the source's frame moved by the shift a masknmf
registration file holds for it (``mbo_utilities.masknmf.register_plane``
writes one file per z-plane). The shifts were estimated on one channel and
move every channel of the plane; a plane without a file reads as recorded. It
is the viewer's Registered as data: a trace, a pipeline or a writer handed
this view reads the registered movie, and ``reader_kwargs`` names the files so
a worker that re-opens the path gets the same frames.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from mbo_utilities.arrays._base import _normalize_key
from mbo_utilities.arrays._registration import _TCZYX, _validated_tczyx_shape
from mbo_utilities.arrays.features._motion import MotionCorrection
from mbo_utilities.arrays.plane import PlaneMovie
from mbo_utilities.lazy_array import LazyArray

__all__ = [
    "PROVENANCE_ATTR",
    "REGISTRATION_KEY",
    "RegisteredView",
    "recording_planes",
    "with_registration",
]

REGISTRATION_KEY = "registration"
PROVENANCE_ATTR = "mbo_registration"


def recording_planes(source) -> list[int]:
    """The recording's z-plane (0-based) behind each Z index of ``source``: the reader's ``planes`` when a selection picked some, else every plane in order."""
    planes = getattr(source, "planes", None)
    if planes is None:
        return list(range(int(source.shape[2])))
    return [int(plane) - 1 for plane in planes]


class RegisteredView(LazyArray):
    """5D TCZYX float32 view of ``source`` with the frames of each registered z-plane shifted.

    ``files`` are registration files of ``source``, one per z-plane; the
    plane of the recording each belongs to is in its ``mbo_registration``
    attribute, so a ROI selection that moves the planes on the source's Z axis
    moves their shifts with them.
    """

    # the source's own mean is of the recorded frames; None makes `temporal_mean` stream this view
    temporal_mean = None

    def __init__(self, source, files, device: str = "cpu"):
        nt = _validated_tczyx_shape(source)[0]
        self._source = source
        self._device = device
        self._files: dict[int, Path] = {}
        self._provenance: dict[int, dict] = {}
        self._bound: tuple[tuple[int, ...], dict] | None = None
        on_axis = recording_planes(source)
        # json's spelling of the kwargs, as the files hold theirs
        ours = json.loads(json.dumps(dict(getattr(source, "reader_kwargs", None) or {})))
        for path in files:
            with h5py.File(path, "r") as f:
                provenance = json.loads(f.attrs[PROVENANCE_ATTR])
            z = int(provenance["z"])
            if provenance["n_frames"] != nt or z not in on_axis:
                raise ValueError(
                    f"{Path(path).name} holds shifts for {provenance['n_frames']} frames of plane {z + 1}; "
                    f"the recording has {nt} frames and plane(s) {', '.join(str(p + 1) for p in on_axis)}"
                )
            theirs = provenance.get("reader_kwargs") or {}
            other = sorted(k for k in ours.keys() & theirs.keys() if ours[k] != theirs[k])
            if other:
                raise ValueError(
                    f"{Path(path).name} holds shifts of {', '.join(f'{k}={theirs[k]!r}' for k in other)}; "
                    f"this recording is {', '.join(f'{k}={ours[k]!r}' for k in other)}"
                )
            self._files[z] = Path(path)
            self._provenance[z] = provenance
        self._bind()

    def _bind(self) -> dict:
        """``{(c, z): fastophys.RigidRegistrationArray}`` for the registered planes now on the source's Z axis, loaded again when a ROI selection moved them."""
        planes = tuple(recording_planes(self._source))
        if self._bound is None or self._bound[0] != planes:
            import fastophys

            nc = _validated_tczyx_shape(self._source)[1]
            self._bound = (
                planes,
                {
                    (c, z): fastophys.RigidRegistrationArray.from_hdf5(
                        self._files[plane], input_movie=PlaneMovie(self._source, z=z, c=c), device=self._device
                    )
                    for z, plane in enumerate(planes)
                    if plane in self._files
                    for c in range(nc)
                },
            )
        return self._bound[1]

    @property
    def source(self):
        return self._source

    @property
    def _arr(self):
        return self._source

    @property
    def registration(self) -> dict:
        """``{(c, z): fastophys.RigidRegistrationArray}`` for every channel of every registered plane on the Z axis, 0-based."""
        return self._bind()

    @property
    def registration_files(self) -> dict[int, Path]:
        """The registration file of each registered z-plane on the Z axis, 0-based."""
        return {
            z: self._files[plane]
            for z, plane in enumerate(recording_planes(self._source))
            if plane in self._files
        }

    @property
    def motion_correction(self) -> MotionCorrection:
        """The shifts the files hold, in px: ``Y`` and ``X`` for a recording of one plane, else one pair named after its plane."""
        from mbo_utilities.results import unit_name

        nt, _, nz, _, _ = self._shape5d()
        fs = getattr(self._source, "fs", None)
        t = np.arange(nt) / fs if fs else np.arange(nt, dtype=np.float64)
        motion = MotionCorrection(source="masknmf", unit="px")
        planes = recording_planes(self._source)
        for z in self.registration_files:
            shifts = self._bind()[(0, z)].shifts.cpu().numpy()  ## (n_frames, 2) row, column
            suffix = "" if nz == 1 else f" {unit_name('plane', planes[z] + 1)}"
            for axis, column in (("Y", 0), ("X", 1)):
                motion.traces[f"{axis}{suffix}"] = (t, shifts[:, column])
                if suffix:
                    motion.planes[f"{axis}{suffix}"] = z
        return motion

    @property
    def reader_kwargs(self) -> dict:
        kwargs = dict(getattr(self._source, "reader_kwargs", None) or {})
        kwargs[REGISTRATION_KEY] = [str(self._files[z]) for z in sorted(self._files)]
        return kwargs

    @property
    def dtype(self):
        return np.dtype(np.float32)

    @property
    def dims(self) -> tuple[str, ...]:
        return _TCZYX

    def _shape5d(self) -> tuple[int, int, int, int, int]:
        return _validated_tczyx_shape(self._source)

    @property
    def metadata(self) -> dict:
        meta = dict(getattr(self._source, "metadata", None) or {})
        files = list(self.registration_files.values())
        if not files:
            # a ROI selection left no registered plane on the Z axis: the frames are as recorded
            return meta
        # names, not paths: the key travels with a written file to other machines
        meta[REGISTRATION_KEY] = [file.name for file in files]
        meta["processing_history"] = [
            *(meta.get("processing_history") or []),
            {
                "step": REGISTRATION_KEY,
                "files": [str(file) for file in files],
                "reference_channel": sorted(
                    {int(p["c"]) for z, p in self._provenance.items() if self._files[z] in files}
                ),
            },
        ]
        return meta

    @metadata.setter
    def metadata(self, value):
        meta = dict(value or {})
        meta.pop(REGISTRATION_KEY, None)
        history = meta.get("processing_history")
        if history:
            meta["processing_history"] = [
                h for h in history if not (isinstance(h, dict) and h.get("step") == REGISTRATION_KEY)
            ]
        self._source.metadata = meta

    def __getitem__(self, key):
        key = _normalize_key(key, 5)
        t, c, z, y, x = key + (slice(None),) * (5 - len(key))
        nt, nc, nz, _, _ = self._shape5d()
        frames = np.atleast_1d(np.arange(nt)[t])
        registrations = self._bind()
        planes = []
        for ci in np.atleast_1d(np.arange(nc)[c]):
            for zi in np.atleast_1d(np.arange(nz)[z]):
                registration = registrations.get((int(ci), int(zi)))
                if registration is None:
                    recorded = np.asarray(self._source[t, int(ci), int(zi), y, x], np.float32)
                    planes.append(recorded[None] if isinstance(t, (int, np.integer)) else recorded)
                else:
                    planes.append(registration[frames.tolist(), y, x].cpu().numpy())
        out = np.stack(planes, axis=1)  ## (T, C * Z, ...)
        out = out.reshape(len(frames), np.size(np.arange(nc)[c]), np.size(np.arange(nz)[z]), *out.shape[2:])
        drop = tuple(0 if isinstance(k, (int, np.integer)) else slice(None) for k in (t, c, z))
        return out[drop]

    def __array__(self, dtype=None, copy=None):
        frame = np.asarray(self[0, 0, 0])
        return frame if dtype is None else frame.astype(dtype)

    def __getattr__(self, name):
        # filenames, source_path, roi, ... come from the source; underscore
        # names are not forwarded so __init__ stays recursion-safe
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_source"), name)

    def __setattr__(self, name, value):
        # reader settings the writers set (roi, fix_phase, ...) belong to the source
        if name.startswith("_") or isinstance(getattr(type(self), name, None), property):
            object.__setattr__(self, name, value)
            return
        setattr(self._source, name, value)

    def _imwrite(self, outpath, **kwargs):
        from mbo_utilities.arrays._base import _imwrite_base

        return _imwrite_base(self, outpath, **kwargs)

    def __repr__(self) -> str:
        return (
            f"RegisteredView(shape={self.shape}, planes={sorted(z + 1 for z in self._files)}, "
            f"source={type(self._source).__name__})"
        )


def with_registration(source, files, device: str = "cpu"):
    """``source`` read through its registration ``files``, or as recorded when there are none.

    Never stacks: an existing view is re-based on its source.
    """
    if isinstance(source, RegisteredView):
        source = source.source
    files = [files] if isinstance(files, (str, Path)) else list(files or ())
    return RegisteredView(source, files, device=device) if files else source
