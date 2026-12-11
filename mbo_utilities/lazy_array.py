"""``LazyArray``, the base of every array ``imread`` returns, and the dispatch registry.

Imports only the standard library, so ``isinstance(obj, LazyArray)`` in a
downstream package (lbm_suite2p_python) never pulls in numpy, tifffile or zarr.
"""

from __future__ import annotations

from os.path import commonpath
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from mbo_utilities.arrays.features import MotionCorrection
    from mbo_utilities.behavior import Behavior
    from mbo_utilities.results import Results

# canonical dims by reported rank (OME-NGFF 0.5: time -> channel -> space)
_DEFAULT_DIMS_BY_NDIM: dict[int, tuple[str, ...]] = {
    2: ("Y", "X"),
    3: ("T", "Y", "X"),
    4: ("T", "Z", "Y", "X"),
    5: ("T", "C", "Z", "Y", "X"),
}


class LazyArray:
    """Base class for every array ``imread()`` can return.

    Subclasses implement ``_shape5d()`` returning a 5-tuple (T, C, Z, Y, X)
    with singletons for unused dims, plus ``__getitem__``, ``dtype``,
    ``metadata`` and ``can_open()``. This base provides the named 5D size
    accessors and the registry hooks used by ``imread()`` dispatch.
    """

    PRIORITY: ClassVar[int] = 50

    def _shape5d(self) -> tuple[int, int, int, int, int]:
        """Return the 5D TCZYX shape. subclasses must implement this."""
        raise NotImplementedError

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        """Shape as 5D TCZYX. subclasses may override (e.g. squeezed views)."""
        return self._shape5d()

    @property
    def ndim(self) -> int:
        """Always 5 for a canonical LazyArray."""
        return 5

    @property
    def nt(self) -> int:
        """Number of timepoints."""
        return self._shape5d()[0]

    @property
    def nc(self) -> int:
        """Number of channels."""
        return self._shape5d()[1]

    @property
    def nz(self) -> int:
        """Number of z-planes."""
        return self._shape5d()[2]

    @property
    def ny(self) -> int:
        """Spatial height."""
        return self._shape5d()[3]

    @property
    def nx(self) -> int:
        """Spatial width."""
        return self._shape5d()[4]

    _metadata: dict | None = None
    _declared_dims: tuple[str, ...] | None = None
    _dimension_specs = None

    @property
    def dims(self) -> tuple[str, ...]:
        """Dimension labels; declared order if set, else canonical by rank."""
        if self._declared_dims is not None:
            return self._declared_dims
        return _DEFAULT_DIMS_BY_NDIM.get(self.ndim, ("T", "C", "Z", "Y", "X"))

    @dims.setter
    def dims(self, value) -> None:
        from mbo_utilities import log
        from mbo_utilities.arrays.features._dim_labels import parse_dims

        # a rank mismatch warns and falls back to the rank guess, never raises
        self._declared_dims = parse_dims(value, self.ndim, strict=False)
        self.invalidate_dimension_specs()
        log.get().info("dims %s  shape %s", "".join(self._declared_dims), self.shape)

    @property
    def metadata(self) -> dict:
        """Metadata dict (never None). Subclasses may override the getter."""
        if self._metadata is None:
            self._metadata = {}
        return self._metadata

    @metadata.setter
    def metadata(self, value: dict) -> None:
        if not isinstance(value, dict):
            raise TypeError(f"metadata must be a dict, got {type(value)}")
        # a `dims` key stays plain metadata, whatever its length; NumpyArray, which re-permutes on it, overrides this
        self._metadata = dict(value)

    @property
    def dimension_specs(self):
        """Reactive DimensionSpecs built from dims/shape/metadata."""
        if self._dimension_specs is None:
            from mbo_utilities.arrays.features._dim_spec import DimensionSpecs

            self._dimension_specs = DimensionSpecs.from_array(self)
        return self._dimension_specs

    def invalidate_dimension_specs(self) -> None:
        self._dimension_specs = None

    @property
    def spatial_dims(self) -> tuple[str, ...]:
        return self.dimension_specs.spatial_dims

    @property
    def iteratable_dims(self) -> tuple[str, ...]:
        return self.dimension_specs.iteratable_dims

    @property
    def batch_dims(self) -> tuple[str, ...]:
        return self.dimension_specs.batch_dims

    @property
    def num_timepoints(self) -> int:
        """Number of timepoints (T), name-keyed via dimension_specs."""
        return self.dimension_specs.num_timepoints

    @property
    def num_zplanes(self) -> int:
        """Number of z-planes (Z), name-keyed via dimension_specs."""
        return self.dimension_specs.num_zplanes

    @property
    def num_planes(self) -> int:
        """Z-plane count; alias of num_zplanes (picks up subclass overrides)."""
        return self.num_zplanes

    @property
    def dx(self) -> float:
        """Pixel size in X from metadata (1.0 if unknown)."""
        return self.dimension_specs.dx

    @property
    def dy(self) -> float:
        """Pixel size in Y from metadata (1.0 if unknown)."""
        return self.dimension_specs.dy

    @property
    def dz(self) -> float | None:
        """Z-step size from metadata (None if no Z dim)."""
        return self.dimension_specs.dz

    @property
    def fs(self) -> float | None:
        """Sampling rate of T in Hz from metadata (None if unknown)."""
        return self.dimension_specs.fs

    @property
    def finterval(self) -> float | None:
        """Sampling interval of T in seconds (None if unknown)."""
        return self.dimension_specs.finterval

    @property
    def slider_dims(self) -> tuple[str, ...] | None:
        from mbo_utilities.arrays.features._dim_labels import get_slider_dims

        return get_slider_dims(self)

    def summary_stats_dim_role(self, name: str):
        """``(is_series_candidate, off_role)`` of the summary-stats tab for the canonical axis ``name``.

        ``off_role`` is the role the dim takes when it is not the chosen series
        axis. Override per array to reclassify a dim: an array whose ``T`` axis
        holds spatial tiles returns ``(False, GROUP)`` so tiles are broken out,
        not averaged (`mbo_utilities.arrays.features._summary_stats`).
        """
        from mbo_utilities.arrays.features._summary_stats import default_dim_role

        return default_dim_role(name)

    def summary_stats_metrics(self):
        """Metric columns shown by the summary-stats tab (default: mean/std/SNR).

        Override to add or replace metrics; each is a
        `mbo_utilities.arrays.features._summary_stats.StatsMetric`.
        """
        from mbo_utilities.arrays.features._summary_stats import DEFAULT_METRICS

        return DEFAULT_METRICS

    def summary_stats_spec(
        self, *, dims=None, shape=None, series_pref=None, labels=None
    ):
        """Resolve this array's summary-stats layout into a ``SummaryStatsSpec``.

        ``dims``/``shape`` default to the array's own; the GUI passes the
        rendered (possibly singleton-squeezed) view so axis positions match
        what it indexes. ``series_pref`` ("z"/"t") and ``labels`` (canonical ->
        display label) come from the GUI. The spec states exactly what the tab
        will show via ``spec.describe()``.
        """
        from mbo_utilities.arrays.features._summary_stats import (
            build_summary_stats_spec,
        )

        return build_summary_stats_spec(
            tuple(dims) if dims is not None else tuple(self.dims),
            tuple(shape) if shape is not None else tuple(self.shape),
            dim_role=self.summary_stats_dim_role,
            metrics=self.summary_stats_metrics(),
            series_pref=series_pref,
            labels=labels,
        )

    def _summary_stats_store_path(self) -> str | None:
        """Path to the zarr store that caches this array's summary stats.

        Returns None when the array is not single-zarr-backed (the stats are
        then kept only in memory for the session). Disk-backed subclasses
        (ZarrArray, IsoviewArray) override this with their store path so the
        GUI can persist/reload stats without recomputing every open.
        """
        return None

    def save_summary_stats(self, payload: dict, means=None) -> bool:
        """Writes a summary-stats payload (and mean stack) into `_summary_stats_store_path`; False when not disk-backed."""
        path = self._summary_stats_store_path()
        if path is None:
            return False
        from mbo_utilities.arrays.features._summary_stats import write_stats_store

        write_stats_store(path, payload, means)
        return True

    def load_summary_stats(self):
        """Return cached ``(payload, means|None)`` from the store, or None."""
        path = self._summary_stats_store_path()
        if path is None:
            return None
        from mbo_utilities.arrays.features._summary_stats import read_stats_store

        return read_stats_store(path)

    def dim_index(self, label: str) -> int | None:
        try:
            return self.dims.index(label.upper())
        except ValueError:
            return None

    def has_dim(self, label: str) -> bool:
        return self.dim_index(label) is not None

    @property
    def motion_correction(self) -> MotionCorrection | None:
        """The shifts a motion-correction stage applied over this recording
        (``features.MotionCorrection``), or None when the source records none.
        A reader whose format carries them overrides this: MESc's RTMC curves
        today; a registration's per-frame offsets take the same shape.
        """
        return None

    @property
    def behavior(self) -> Behavior | None:
        """What the animal did during this recording (``behavior.Behavior``:
        signals, events and epochs on the recording's clock), or None when
        nothing is attached. A behavior log is a file of its own, so
        ``behavior.behavior_for(arr)`` finds the one recorded with this file,
        reads it on first use and sets this; a reader whose format carries
        behavior overrides it.
        """
        return getattr(self, "_behavior", None)

    @behavior.setter
    def behavior(self, value: Behavior | None) -> None:
        self._behavior = value

    @property
    def results(self) -> Results | None:
        """A pipeline's output for this recording (``results.Results``: units,
        traces, ROIs, events, images), or None when nothing is attached. A
        reader whose format is a pipeline's own output (``Suite2pArray``,
        ``ResultsArray``) answers its own; anything else can be handed one.
        """
        return getattr(self, "_results", None)

    @results.setter
    def results(self, value: Results | None) -> None:
        self._results = value

    @property
    def registration(self) -> dict | None:
        """The registrations this array is read through, ``{(c, z): array}``
        0-based, or None for an array as recorded. Each array reads its
        slice's frames as ``(T, Y, X)`` with stored shifts applied (masknmf's
        ``RigidRegistrationArray``); ``arrays.RegisteredView`` answers them.
        """
        return None

    @property
    def output_dir(self) -> Path | None:
        """The folder everything made from this recording is written to (``annotation.paths.roi_folder``): ``<stem>_processed`` beside its file, with a folder per recording inside for a file holding several; None for an array with no path."""
        from mbo_utilities.annotation.paths import roi_folder, unit_tag

        source = self.source_path
        if source is None:
            return None
        return roi_folder(source, tag=unit_tag(getattr(self, "unit_key", None)))

    @property
    def source_path(self) -> Path | None:
        """Canonical path `imread()` uses to reconstruct this array.

        default implementation derives it from `self.filenames` (list or
        single path) or falls back to `self.path`. subclasses whose files
        span per-plane subdirectories (e.g. volumetric Suite2p) must
        override — a file path like `.../plane01/data.bin` is not
        equivalent to its parent directory once passed through imread.
        """
        filenames = getattr(self, "filenames", None)
        if filenames is None:
            # NumpyArray keeps `.path`, IsoView `.base_path`
            path = getattr(self, "path", None) or getattr(self, "base_path", None)
            return Path(path) if path else None
        if isinstance(filenames, (str, Path)):
            return Path(filenames)
        paths = [str(p) for p in filenames]
        if not paths:
            return None
        if len(paths) == 1:
            return Path(paths[0])
        try:
            return Path(commonpath(paths))
        except ValueError:
            return Path(paths[0]).parent

    @classmethod
    def can_open(cls, path: Path) -> bool:
        """Return True if this class can open `path`. default: no."""
        return False

    def squeeze(self):
        """Return a view with size-1 T/C/Z axes dropped (opt-in ergonomics)."""
        from mbo_utilities.squeeze import SqueezedView

        return SqueezedView(self)


_ENTRY_POINT_GROUP = "mbo_utilities.lazy_arrays"
_REGISTRY: list[type[LazyArray]] = []
_ENTRY_POINTS_LOADED = False


def register_array_class(cls: type[LazyArray], priority: int | None = None) -> None:
    """Register a LazyArray subclass for imread() dispatch.

    If `priority` is given, it overrides `cls.PRIORITY` for this class.
    Idempotent: re-registering the same class is a no-op.
    """
    if not (isinstance(cls, type) and issubclass(cls, LazyArray)):
        raise TypeError(f"{cls!r} is not a LazyArray subclass")
    if priority is not None:
        cls.PRIORITY = int(priority)
    if cls not in _REGISTRY:
        _REGISTRY.append(cls)


def _load_entry_point_arrays() -> None:
    """Load classes from the 'mbo_utilities.lazy_arrays' entry-point group.

    Cached after the first call.
    """
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED:
        return
    _ENTRY_POINTS_LOADED = True
    from importlib.metadata import entry_points

    for ep in entry_points(group=_ENTRY_POINT_GROUP):
        try:
            cls = ep.load()
        except Exception:
            continue
        if isinstance(cls, type) and issubclass(cls, LazyArray):
            register_array_class(cls)


def _dispatch(path) -> type[LazyArray] | None:
    """Return the registered class with highest PRIORITY whose can_open() wins."""
    _load_entry_point_arrays()
    p = Path(path)
    for cls in sorted(_REGISTRY, key=lambda c: c.PRIORITY, reverse=True):
        try:
            if cls.can_open(p):
                return cls
        except Exception:
            continue
    return None


def _unwrapped(arr):
    """The array one display wrapper or read-time view under ``arr``, or None for the array ``imread`` returned."""
    from mbo_utilities.arrays._average_view import FrameAveragedView
    from mbo_utilities.arrays._phasecorr_view import PhaseCorrectedView
    from mbo_utilities.arrays._registered_view import RegisteredView
    from mbo_utilities.arrays._registration import AxialShiftView
    from mbo_utilities.squeeze import SqueezedView

    if isinstance(arr, (FrameAveragedView, PhaseCorrectedView, AxialShiftView, RegisteredView)):
        return arr._source
    if isinstance(arr, SqueezedView):
        return arr.base
    if type(arr).__name__ == "_ScrubTimingProxy":
        return arr._wrapped
    if type(arr).__name__ == "_SqueezeSingletonDims":
        return arr._arr
    return None


def base_array(arr):
    """The array ``imread`` returned under the viewer's display wrappers and
    read-time views (timing proxy, squeezed singletons, frame averaging,
    registration, scan-phase correction, axial shifts), for ``isinstance`` checks.
    """
    while (inner := _unwrapped(arr)) is not None:
        arr = inner
    return arr


def registered_view(arr):
    """The ``RegisteredView`` among the display wrappers and read-time views over an array, or None when it is read as recorded."""
    from mbo_utilities.arrays._registered_view import RegisteredView

    while arr is not None and not isinstance(arr, RegisteredView):
        arr = _unwrapped(arr)
    return arr
