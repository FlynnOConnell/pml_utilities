"""One results file for every pipeline: a zarr v3 group named
``<input stem>.<yyyy-mm-dd-HH-MM-SS>.<pipeline>.zarr``.

A pipeline's native outputs (suite2p's ``F.npy`` and ``stat.npy``, masknmf's
suite2p-shaped plane dirs, the vnoiser pipeline's ``PF`` pickles) differ in
every detail; this module fixes one shape they all take so a reader,
a viewer or a notebook opens any of them the same way. The contract is
AGENTS.md §7.5; the schema is::

    <stem>.<stamp>.<pipeline>.zarr/     zarr v3 group
      attrs: mbo_results, pipeline, created, tags, units, source, settings,
             metadata, provenance
      <unit>/                           one group per plane (zplane01) or scan (scan35)
        attrs: kind, index, fs, n_rois, n_timepoints, roi_names, member_kind,
               image_shape, plus anything the pipeline adds
        traces/<kind>                   (n_rois, n_timepoints) float32, TRACE_KINDS
        rois/offsets rois/member rois/weight
                                        ragged ROI membership: ROI k is
                                        member[offsets[k]:offsets[k+1]], pixels
                                        (flat y * X + x) or line indices
        rois/iscell                     (n_rois, 2) float32, suite2p's accept flag
        members/<kind>                  (n_members, n_timepoints) float32, the members'
                                        own traces when they have them (a line scan's lines)
        events/frame events/roi         detected events, (n_events,), sorted by ROI
        images/<kind>                   (Y, X) float32 summary images, IMAGE_KINDS
      <pipeline>/                       the run's own files, in a folder named
                                        after the pipeline that wrote it
                                        (pipeline.json, timings.json, its
                                        native h5 and npy); :func:`pipeline_files`

:meth:`Results.from_suite2p` reads suite2p and masknmf output folders into
that shape without writing anything, :meth:`Results.from_pf` the vnoiser
pipeline's ``PF`` folder, :meth:`Results.read` a results file and
:meth:`Results.open` any of them; a new pipeline builds :class:`ResultUnit`
objects and calls :meth:`Results.write`. :class:`ResultsArray` opens any of
them as a :class:`LazyArray`, so `imread` returns one reader whichever
pipeline wrote the run, and a reader whose format is a pipeline's own output
(``Suite2pArray``) answers the same object on ``arr.results``.

:func:`results_name` names the file after its input so it sits beside it,
:func:`results_stamp` reads the timestamp back with ``datetime.strptime``
and :func:`newest_results` picks the latest run in a folder. Nothing matches
a results name by pattern: ask those three.
"""

from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath

import numpy as np
import zarr

from mbo_utilities import log
from mbo_utilities._writers import _make_json_serializable
from mbo_utilities.arrays._base import ReductionMixin, _imwrite_base
from mbo_utilities.arrays.features._dim_tags import TAG_REGISTRY, filename_tags
from mbo_utilities.file_io import has_plane_ops, load_plane_ops
from mbo_utilities.lazy_array import LazyArray
from mbo_utilities.metadata.base import strip_for_export
from mbo_utilities.pipeline_registry import PipelineInfo, register_pipeline

__all__ = [
    "detection_algo",
    "IMAGE_KINDS",
    "MEMBER_KINDS",
    "RESULTS_ATTR",
    "RESULTS_VERSION",
    "TRACES_PKL",
    "TRACE_KINDS",
    "UNIT_KINDS",
    "ResultUnit",
    "Results",
    "ResultsArray",
    "newest_results",
    "vnoiser_run_for_mesc",
    "pipeline_files",
    "recording_id",
    "results_dir_of",
    "results_name",
    "results_pipeline",
    "results_source",
    "results_stamp",
    "results_summary",
    "unit_for_source",
    "unit_name",
]

logger = log.get("results")

RESULTS_VERSION = 1
RESULTS_ATTR = "mbo_results"
# the vnoiser pipeline's native traces; the file that marks a PF folder
TRACES_PKL = "denoised_trace_scans.pkl"
# the rest of a PF folder, and what every pipeline writes beside its results
DFOF_H5 = "test.h5"
PROVENANCE_FILE = "pipeline.json"
EXCLUDED_DOMAINS = ("All_domains", "bg")
# the archive renamed one domain between the ROI table and the final traces
FINAL_DOMAIN_NAMES = {"soma1": "soma"}
# columns a trace raster is binned to when a run has no recording to show
RASTER_WIDTH = 4096
# the trace a raster shows, most processed first
RASTER_KINDS = ("denoised", "dff", "zscore", "raw")
# strftime both ways; results_stamp parses it, nothing matches it by pattern
RESULTS_STAMP = "%Y-%m-%d-%H-%M-%S"
# the curation window's labels, beside the run: <run>/.curation/<mode>_template_curation.json
CURATION_DIR = ".curation"
TRACE_KINDS = {
    "raw": "fluorescence in the recording's units (suite2p F; a line's mean counts)",
    "neuropil": "neuropil fluorescence (suite2p Fneu)",
    "dff": "dF/F (masknmf norm_traces in percent; lbm_suite2p_python's and the "
    "vnoiser pipeline's dfof_raw as a fraction)",
    "zscore": "z-scored trace (lbm_suite2p_python norm_traces with norm_method zscore)",
    "denoised": "denoised trace (the vnoiser pipeline's curated trace)",
    "spikes": "deconvolved activity (suite2p spks)",
}
IMAGE_KINDS = {
    "mean": "mean image (suite2p meanImg)",
    "max": "max projection (suite2p max_proj)",
    "corr": "correlation image (suite2p Vcorr)",
    "ref": "registration reference (suite2p refImg)",
}
MEMBER_KINDS = ("pixel", "line")
UNIT_KINDS = ("plane", "scan")
_UNIT_ATTRS = (
    "kind",
    "index",
    "fs",
    "n_rois",
    "n_timepoints",
    "roi_names",
    "member_kind",
    "image_shape",
)
_CHUNK = (256, 8192)


@dataclass
class ResultUnit:
    """One plane or scan of a results file: ``n_rois`` ROIs with ``(n_rois, n_timepoints)`` traces.

    ``members[k]`` lists ROI ``k``'s members (flat pixel indices into
    ``image_shape``, or line indices) with ``weights[k]`` their weights;
    ``member_traces`` holds the members' own traces when they have them.
    ``events`` maps an ROI name to the frames of its detected events.
    """

    name: str
    kind: str
    index: int
    fs: float | None = None
    roi_names: list[str] = field(default_factory=list)
    traces: dict[str, np.ndarray] = field(default_factory=dict)
    member_kind: str = "pixel"
    members: list[np.ndarray] = field(default_factory=list)
    weights: list[np.ndarray] | None = None
    image_shape: tuple[int, int] | None = None
    iscell: np.ndarray | None = None
    member_traces: dict[str, np.ndarray] = field(default_factory=dict)
    events: dict[str, np.ndarray] = field(default_factory=dict)
    images: dict[str, np.ndarray] = field(default_factory=dict)
    attrs: dict = field(default_factory=dict)

    @property
    def n_rois(self) -> int:
        return len(self.roi_names)

    @property
    def n_timepoints(self) -> int:
        for arr in (*self.traces.values(), *self.member_traces.values()):
            return int(np.shape(arr)[1])
        return 0

    def member_roi(self, member) -> int | None:
        """The index of the ROI whose members include ``member``, or None."""
        for k, members in enumerate(self.members):
            if member in members:
                return k
        return None


@dataclass
class Results:
    """One run's output, every array in memory.

    :meth:`read` reads a results file back; :meth:`from_suite2p` and
    :meth:`from_pf` give a pipeline's native folder the same shape without
    writing anything; :meth:`open` takes any of them. A pipeline builds its
    :class:`ResultUnit` objects, constructs one of these and calls
    :meth:`write`.
    """

    pipeline: str = ""
    units: dict[str, ResultUnit] = field(default_factory=dict)
    source: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    tags: list[str] | None = None
    created: str = ""
    path: Path | None = None

    def __getitem__(self, name: str) -> ResultUnit:
        return self.units[name]

    @classmethod
    def open(cls, path) -> Results:
        """Any run's output: a results file read back, the newest one in a
        folder, else the pipeline's native folder (the vnoiser pipeline's
        ``PF`` pickles, suite2p or masknmf plane dirs) in the same shape.
        The one door onto a run.
        """
        path = Path(path)
        if results_pipeline(path) is not None:
            return cls.read(path)
        found = newest_results(path)
        if found is not None:
            return cls.read(found)
        if (path / TRACES_PKL).is_file():
            return cls.from_pf(path)
        return cls.from_suite2p(path)

    @classmethod
    def read(cls, path) -> Results:
        """A results file read back, every array in memory."""
        path = Path(path)
        root = zarr.open_group(str(path), mode="r")
        attrs = dict(root.attrs)
        if RESULTS_ATTR not in attrs:
            raise ValueError(f"{path} is not a results file (no {RESULTS_ATTR!r} attr)")
        units = {}
        for name in attrs["units"]:
            group = root[name]
            a = dict(group.attrs)
            k = int(a["n_rois"])
            offsets = group["rois/offsets"][:]
            member = group["rois/member"][:]
            weight = group["rois/weight"][:]
            traces = {
                kind: group["traces"][kind][:] for kind in group["traces"].array_keys()
            }
            member_traces = (
                {
                    kind: group["members"][kind][:]
                    for kind in group["members"].array_keys()
                }
                if "members" in group
                else {}
            )
            images = (
                {
                    kind: group["images"][kind][:]
                    for kind in group["images"].array_keys()
                }
                if "images" in group
                else {}
            )
            frame = group["events/frame"][:]
            roi_index = group["events/roi"][:]
            roi_names = [str(n) for n in a["roi_names"]]
            events = {roi_names[i]: frame[roi_index == i] for i in np.unique(roi_index)}
            units[name] = ResultUnit(
                name=name,
                kind=str(a["kind"]),
                index=int(a["index"]),
                fs=None if a.get("fs") is None else float(a["fs"]),
                roi_names=roi_names,
                traces=traces,
                member_kind=str(a["member_kind"]),
                members=[member[offsets[i] : offsets[i + 1]] for i in range(k)],
                weights=[weight[offsets[i] : offsets[i + 1]] for i in range(k)],
                image_shape=None
                if a.get("image_shape") is None
                else (int(a["image_shape"][0]), int(a["image_shape"][1])),
                iscell=group["rois/iscell"][:],
                member_traces=member_traces,
                events=events,
                images=images,
                attrs={
                    key: value for key, value in a.items() if key not in _UNIT_ATTRS
                },
            )
        return cls(
            pipeline=str(attrs.get("pipeline", "")),
            units=units,
            source=dict(attrs.get("source") or {}),
            settings=dict(attrs.get("settings") or {}),
            metadata=dict(attrs.get("metadata") or {}),
            provenance=dict(attrs.get("provenance") or {}),
            tags=[str(t) for t in attrs.get("tags", [])],
            created=str(attrs.get("created", "")),
            path=path,
        )

    @classmethod
    def from_suite2p(cls, path, plane_dirs=None) -> Results:
        """Suite2p or masknmf output as results, read from the native files.

        ``path`` is one plane dir or a folder of ``zplaneNN`` / ``planeNN``
        dirs, taken in plane-number order; ``plane_dirs`` names the dirs
        outright in the order their planes stack (a ``Suite2pArray`` passes
        its own). A dir without ``stat.npy`` and ``F.npy`` (a registration-only
        run) gives no unit, and every unit records its ``plane_dir`` and ``z``,
        the position its plane has in that order. ``F`` is ``raw``, ``Fneu``
        ``neuropil``, ``spks`` ``spikes``, ``norm_traces`` ``dff`` or
        ``zscore`` (:func:`norm_traces_kind`); ``stat`` gives each ROI's pixels
        and ``lam`` weights; ``meanImg``, ``max_proj``, ``Vcorr`` and ``refImg``
        are the images.
        ``index`` is the plane number: a ``zplaneNN`` tag is 1-based, vanilla
        suite2p's ``planeN`` 0-based.
        """
        from mbo_utilities.metadata import get_param

        path = Path(path)
        if plane_dirs is None:
            if (path / "stat.npy").is_file():
                plane_dirs = [path]
            else:
                found = [
                    p
                    for p in path.iterdir()
                    if p.is_dir()
                    and (p / "stat.npy").is_file()
                    and (p / "F.npy").is_file()
                ]
                numbers = {
                    p: re.search(r"plane(\d+)", p.name, re.IGNORECASE) for p in found
                }
                plane_dirs = sorted(
                    found,
                    key=lambda p: (
                        numbers[p] is None,
                        int(numbers[p].group(1)) if numbers[p] else 0,
                        p.name,
                    ),
                )
        units, pipeline, settings, metadata = [], "suite2p", {}, {}
        for z, plane_dir in enumerate(Path(p) for p in plane_dirs):
            if not (
                (plane_dir / "stat.npy").is_file() and (plane_dir / "F.npy").is_file()
            ):
                continue
            ops = load_plane_ops(plane_dir) if has_plane_ops(plane_dir) else {}
            stat = np.load(plane_dir / "stat.npy", allow_pickle=True)
            F = np.load(plane_dir / "F.npy")
            vanilla = re.fullmatch(r"plane(\d+)", plane_dir.name, re.IGNORECASE)
            z_tags = [
                t
                for t in filename_tags(plane_dir.name)
                if t.definition.label == "zplane"
            ]
            if vanilla:
                index = int(vanilla.group(1)) + 1
            elif z_tags:
                index = int(z_tags[0].start)
            else:
                index = int(ops.get("plane") or z + 1)
            ly, lx = int(ops.get("Ly", 0) or 0), int(ops.get("Lx", 0) or 0)
            if not ly or not lx:
                for key in ("meanImg", "max_proj", "refImg"):
                    if isinstance(ops.get(key), np.ndarray) and ops[key].ndim == 2:
                        ly, lx = ops[key].shape
                        break
            if len(stat) and not lx:
                raise ValueError(
                    f"{plane_dir}: no Ly/Lx or image in its ops, so the ROI pixels "
                    "cannot be placed in the frame"
                )
            members, weights = [], []
            for s in stat:
                ypix, xpix = (
                    np.asarray(s["ypix"], dtype=np.int64).ravel(),
                    np.asarray(s["xpix"], dtype=np.int64).ravel(),
                )
                members.append(ypix * lx + xpix)
                weights.append(
                    np.asarray(
                        s.get("lam", np.ones(ypix.size)), dtype=np.float32
                    ).ravel()
                )
            traces = {"raw": F}
            for file, kind in (
                ("Fneu.npy", "neuropil"),
                ("spks.npy", "spikes"),
                ("norm_traces.npy", norm_traces_kind(ops)),
            ):
                if (plane_dir / file).is_file():
                    traces[kind] = np.load(plane_dir / file)
            images = {}
            for key, kind in (
                ("meanImg", "mean"),
                ("max_proj", "max"),
                ("Vcorr", "corr"),
                ("refImg", "ref"),
            ):
                image = ops.get(key)
                if not (isinstance(image, np.ndarray) and image.ndim == 2):
                    continue
                # suite2p crops max_proj and Vcorr to yrange/xrange; ROI pixels are full-frame
                if ly and lx and image.shape != (ly, lx) and "yrange" in ops:
                    (y0, y1), (x0, x1) = ops["yrange"][:2], ops["xrange"][:2]
                    if image.shape == (y1 - y0, x1 - x0):
                        full = np.zeros((ly, lx), image.dtype)
                        full[y0:y1, x0:x1] = image
                        image = full
                images[kind] = image
            units.append(
                ResultUnit(
                    name=unit_name("plane", index),
                    kind="plane",
                    index=index,
                    fs=get_param(ops, "fs") if ops else None,
                    roi_names=[str(i) for i in range(len(stat))],
                    traces=traces,
                    member_kind="pixel",
                    members=members,
                    weights=weights,
                    image_shape=(ly, lx) if ly and lx else None,
                    iscell=np.load(plane_dir / "iscell.npy")
                    if (plane_dir / "iscell.npy").is_file()
                    else None,
                    images=images,
                    attrs={"plane_dir": str(plane_dir), "z": z},
                )
            )
            if ops.get("pipeline") == "masknmf":
                pipeline = "masknmf"
                settings = dict(ops.get("masknmf") or {})
            if not metadata:
                metadata = ops
        if not units:
            raise FileNotFoundError(
                f"no stat.npy and F.npy in {path} or its plane dirs"
            )
        by_name = {}
        for u in units:
            if u.name in by_name:
                raise ValueError(
                    f"{by_name[u.name].attrs['plane_dir']} and {u.attrs['plane_dir']} "
                    f"are both {u.name}; pass plane_dirs to choose one"
                )
            by_name[u.name] = u
        return cls(
            pipeline=pipeline,
            units=by_name,
            settings=settings,
            metadata=metadata,
            path=path,
        )

    @classmethod
    def from_pf(cls, pf_dir) -> Results:
        """The vnoiser pipeline's ``PF`` folder of pickles as results, one scan per unit.

        The domains are the ROIs (``roi_names``), their lines the members, the
        curated trace is ``denoised``, ``test.h5`` gives ``dff`` and ``zscore``,
        the peaks are the events, ``traces/scan<id>_f.npy`` each domain's
        ``raw`` trace and ``traces/scan<id>_rois.npy`` the members' (when the
        folder has them). The folder's ``pipeline.json`` is the
        ``provenance``; a run without denoising, which writes no pickles,
        takes its scan and domain tables from it.
        """
        import h5py

        pf_dir = Path(pf_dir)
        files = pipeline_files(pf_dir)
        traces_pkl = _read_pickle(pf_dir / TRACES_PKL)
        rates = {
            str(k): v for k, v in (_read_pickle(pf_dir / "fs_scans.pkl") or {}).items()
        }
        rois = _read_pickle(pf_dir / "scanIDs_ROIs.pkl") or {}
        peaks = _read_pickle(pf_dir / "detected_events_peaks.pkl") or {}
        provenance = {}
        if (files / PROVENANCE_FILE).is_file():
            provenance = json.loads((files / PROVENANCE_FILE).read_text())
        traces = {
            str(s): {str(d): np.asarray(t) for d, t in v.items()}
            for s, v in (traces_pkl or {}).items()
        }
        if not rois and provenance.get("scan_ids"):
            rois = {
                "scanID_spatial": provenance["scan_ids"],
                "scanID_1st_env": provenance.get("first_env") or [],
                "domain_ROInumber": provenance.get("domains") or {},
                "roi_list": provenance.get("roi_list") or {},
            }
        scan_ids = [str(s) for s in rois.get("scanID_spatial", list(traces))]
        first_env = {str(s) for s in rois.get("scanID_1st_env", [])}
        scan_labels = provenance.get("scan_labels") or {}
        roi_list = {
            str(s): [int(r) for r in v] for s, v in (rois.get("roi_list") or {}).items()
        }
        source = dict(provenance.get("source") or {})
        source_units = {str(k): str(v) for k, v in (source.get("units") or {}).items()}
        if not source.get("mesc"):
            from mbo_utilities.analysis.linescan import experiment_linescan_mesc

            beside = experiment_linescan_mesc(pf_dir)
            if beside is not None:
                source["mesc"] = str(beside)
        domains = {
            FINAL_DOMAIN_NAMES.get(str(k), str(k)): [int(r) for r in v]
            for k, v in (rois.get("domain_ROInumber") or {}).items()
            if str(k) not in EXCLUDED_DOMAINS
        }
        traced = list(dict.fromkeys(d for v in traces.values() for d in v))
        if not traced:
            traced = list(domains)
        names = [d for d in domains if d in traced] + [
            d for d in traced if d not in domains
        ]
        # the run's own record of the rates wins: fs_scans.pkl is the scanner's, pipeline.json the traces'
        declared = {
            str(k): float(v) for k, v in (provenance.get("fs_hz") or {}).items()
        }
        units = []
        block = -1 if scan_ids and scan_ids[0] in first_env else 0
        for scan in scan_ids:
            block += scan in first_env
            if traces:
                rows = [d for d in names if d in traces.get(scan, {})]
                kinds = {
                    "denoised": np.stack([traces[scan][d] for d in rows])
                    if rows
                    else np.zeros((0, 0), np.float32)
                }
            else:
                rows, kinds = list(names), {}
            if (files / DFOF_H5).is_file():
                with h5py.File(files / DFOF_H5, "r") as f:
                    if scan in f:
                        kinds["dff"] = f[scan]["dfof_raw"][:]
                        kinds["zscore"] = f[scan]["dfof_zscore"][:]
            member_traces = {}
            raw_file = files / "traces" / f"scan{scan}_rois.npy"
            if raw_file.is_file():
                member_traces["raw"] = np.load(raw_file)
            # each domain's F (pixels, background, reference; never inverted)
            f_file = files / "traces" / f"scan{scan}_f.npy"
            if f_file.is_file():
                kinds["raw"] = np.load(f_file)
            rate = declared.get(scan, rates.get(scan))
            found = {
                str(d): np.asarray(v, dtype=np.int64)
                for d, v in (peaks.get(scan) or {}).items()
            }
            units.append(
                ResultUnit(
                    name=unit_name("scan", _scan_index(scan, scan_ids)),
                    kind="scan",
                    index=_scan_index(scan, scan_ids),
                    fs=None if rate is None else float(rate),
                    roi_names=rows,
                    traces=kinds,
                    member_kind="line",
                    members=[
                        np.asarray(domains.get(d, []), dtype=np.int64) for d in rows
                    ],
                    member_traces=member_traces,
                    events={d: found[d] for d in rows if d in found and found[d].size},
                    attrs={
                        "scan_id": scan,
                        "source_unit": source_units.get(scan) or f"MUnit_{scan}",
                        "first_env": scan in first_env,
                        "block": block,
                        "labels": list(scan_labels.get(scan, [])),
                        "member_ids": roi_list.get(scan, []),
                    },
                )
            )
        return cls(
            pipeline="vnoiser",
            units={u.name: u for u in units},
            source=source,
            settings=dict(provenance.get("settings") or {}),
            metadata=dict(provenance.get("source_metadata") or {}),
            provenance=provenance,
            path=pf_dir,
        )

    def write(self, path, overwrite: bool = False) -> Path:
        """Write the units as one results file at ``path``; returns it.

        ``source`` says what was processed (path, units or planes, reader
        kwargs), ``settings`` is the pipeline's ``Settings.to_dict()``,
        ``metadata`` the source array's metadata (stripped for export) and
        ``provenance`` whatever else the pipeline recorded. ``tags`` default
        to the ones in the file's own name.
        """
        path = Path(path)
        units = list(self.units.values())
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists; pass overwrite=True")
        if not units:
            raise ValueError("no units to write")
        names = [u.name for u in units]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate unit names: {names}")
        for unit in units:
            if unit.kind not in UNIT_KINDS:
                raise ValueError(
                    f"{unit.name}: kind must be one of {UNIT_KINDS}, got {unit.kind!r}"
                )
            if unit.member_kind not in MEMBER_KINDS:
                raise ValueError(
                    f"{unit.name}: member_kind must be one of {MEMBER_KINDS}, got {unit.member_kind!r}"
                )
            k, t = unit.n_rois, unit.n_timepoints
            for kind, arr in unit.traces.items():
                if kind not in TRACE_KINDS:
                    raise ValueError(
                        f"{unit.name}: unknown trace kind {kind!r}; use one of {sorted(TRACE_KINDS)}"
                    )
                if np.shape(arr) != (k, t):
                    raise ValueError(
                        f"{unit.name}: traces/{kind} is {np.shape(arr)}, expected ({k}, {t})"
                    )
            for kind, arr in unit.member_traces.items():
                if kind not in TRACE_KINDS:
                    raise ValueError(
                        f"{unit.name}: unknown trace kind {kind!r}; use one of {sorted(TRACE_KINDS)}"
                    )
                if np.ndim(arr) != 2 or np.shape(arr)[1] != t:
                    raise ValueError(
                        f"{unit.name}: members/{kind} is {np.shape(arr)}, expected (n_members, {t})"
                    )
            if len(unit.members) != k:
                raise ValueError(
                    f"{unit.name}: {len(unit.members)} member lists for {k} ROIs"
                )
            if unit.weights is not None and [len(w) for w in unit.weights] != [
                len(m) for m in unit.members
            ]:
                raise ValueError(f"{unit.name}: weights do not match members")
            if unit.iscell is not None and np.shape(unit.iscell) != (k, 2):
                raise ValueError(
                    f"{unit.name}: iscell is {np.shape(unit.iscell)}, expected ({k}, 2)"
                )
            for kind, arr in unit.images.items():
                if kind not in IMAGE_KINDS:
                    raise ValueError(
                        f"{unit.name}: unknown image kind {kind!r}; use one of {sorted(IMAGE_KINDS)}"
                    )
                if np.ndim(arr) != 2:
                    raise ValueError(
                        f"{unit.name}: images/{kind} must be (Y, X), got {np.shape(arr)}"
                    )
            unknown = [r for r in unit.events if r not in unit.roi_names]
            if unknown:
                raise ValueError(f"{unit.name}: events for unknown ROIs {unknown}")
            clash = [a for a in unit.attrs if a in _UNIT_ATTRS]
            if clash:
                raise ValueError(
                    f"{unit.name}: attrs {clash} are written by the schema"
                )

        created = datetime.now(UTC).isoformat(timespec="seconds")
        tags = [
            str(t)
            for t in (
                self.tags
                if self.tags is not None
                else (x.to_string() for x in filename_tags(path))
            )
        ]
        root = zarr.open_group(str(path), mode="w", zarr_format=3)
        root.attrs.update(
            {
                RESULTS_ATTR: RESULTS_VERSION,
                "pipeline": str(self.pipeline),
                "created": created,
                "tags": tags,
                "units": names,
                "source": _make_json_serializable(dict(self.source or {})),
                "settings": _make_json_serializable(dict(self.settings or {})),
                "metadata": _make_json_serializable(
                    strip_for_export(dict(self.metadata or {}))
                ),
                "provenance": _make_json_serializable(dict(self.provenance or {})),
            }
        )
        for unit in units:
            k, t = unit.n_rois, unit.n_timepoints
            group = root.create_group(unit.name)
            group.attrs.update(
                {
                    "kind": unit.kind,
                    "index": int(unit.index),
                    "fs": None if unit.fs is None else float(unit.fs),
                    "n_rois": k,
                    "n_timepoints": t,
                    "roi_names": [str(n) for n in unit.roi_names],
                    "member_kind": unit.member_kind,
                    "image_shape": None
                    if unit.image_shape is None
                    else [int(v) for v in unit.image_shape],
                    **_make_json_serializable(dict(unit.attrs)),
                }
            )
            traces = group.create_group("traces")
            for kind, arr in unit.traces.items():
                data = np.ascontiguousarray(arr, dtype=np.float32)
                chunks = tuple(
                    max(1, min(n, c)) for n, c in zip(data.shape, _CHUNK, strict=True)
                )
                traces.create_array(
                    kind, data=data, chunks=chunks, dimension_names=("roi", "t")
                )
            rois = group.create_group("rois")
            offsets = np.zeros(k + 1, dtype=np.int64)
            offsets[1:] = np.cumsum([len(m) for m in unit.members])
            member = (
                np.concatenate(
                    [np.asarray(m, dtype=np.int64).ravel() for m in unit.members]
                )
                if k
                else np.zeros(0, np.int64)
            )
            if unit.weights is None:
                weight = np.ones(len(member), dtype=np.float32)
            else:
                weight = (
                    np.concatenate(
                        [np.asarray(w, dtype=np.float32).ravel() for w in unit.weights]
                    )
                    if k
                    else np.zeros(0, np.float32)
                )
            rois.create_array("offsets", data=offsets, chunks=(max(1, k + 1),))
            rois.create_array(
                "member", data=member, chunks=(max(1, min(len(member), 1 << 20)),)
            )
            rois.create_array(
                "weight", data=weight, chunks=(max(1, min(len(weight), 1 << 20)),)
            )
            iscell = (
                np.ones((k, 2), dtype=np.float32)
                if unit.iscell is None
                else np.asarray(unit.iscell, dtype=np.float32)
            )
            rois.create_array("iscell", data=iscell, chunks=(max(1, k), 2))
            if unit.member_traces:
                members = group.create_group("members")
                for kind, arr in unit.member_traces.items():
                    data = np.ascontiguousarray(arr, dtype=np.float32)
                    chunks = tuple(
                        max(1, min(n, c))
                        for n, c in zip(data.shape, _CHUNK, strict=True)
                    )
                    members.create_array(
                        kind, data=data, chunks=chunks, dimension_names=("member", "t")
                    )
            events = group.create_group("events")
            frames, roi_index = [], []
            for i, roi in enumerate(unit.roi_names):
                found = np.asarray(unit.events.get(roi, ()), dtype=np.int64).ravel()
                frames.append(np.sort(found))
                roi_index.append(np.full(found.size, i, dtype=np.int32))
            frame = np.concatenate(frames) if frames else np.zeros(0, np.int64)
            roi_index = (
                np.concatenate(roi_index) if roi_index else np.zeros(0, np.int32)
            )
            events.create_array(
                "frame", data=frame, chunks=(max(1, min(frame.size, 1 << 20)),)
            )
            events.create_array(
                "roi", data=roi_index, chunks=(max(1, min(roi_index.size, 1 << 20)),)
            )
            if unit.images:
                images = group.create_group("images")
                for kind, arr in unit.images.items():
                    data = np.ascontiguousarray(arr, dtype=np.float32)
                    images.create_array(
                        kind, data=data, chunks=data.shape, dimension_names=("y", "x")
                    )
        self.path, self.created, self.tags = path, created, tags
        logger.info(f"wrote {len(units)} unit(s) of {self.pipeline} results to {path}")
        return path


def norm_traces_kind(ops: dict) -> str:
    """The trace kind a plane's ``norm_traces.npy`` holds: ``zscore`` when its
    ops say lbm_suite2p_python z-scored it (``norm_method``), else ``dff``
    (lbm_suite2p_python's as a fraction, masknmf's in percent).
    """
    return "zscore" if ops.get("norm_method") == "zscore" else "dff"


def unit_name(kind: str, index: int) -> str:
    """``zplane01`` for plane 1 (the Z tag of the filename system), ``scan35`` for scan 35."""
    if kind == "plane":
        definition = TAG_REGISTRY["Z"]
        return f"{definition.label}{int(index):0{definition.zero_pad}d}"
    if kind == "scan":
        return f"scan{int(index)}"
    raise ValueError(f"kind must be one of {UNIT_KINDS}, got {kind!r}")


def _clean(part: str) -> str:
    """``part`` as one dot-separated field of a results filename."""
    return re.sub(r"[^A-Za-z0-9-]+", "_", part).strip("_")


def results_name(
    source, when: datetime | None = None, extra_tags=(), pipeline: str = ""
) -> str:
    """``<stem>.<yyyy-mm-dd-HH-MM-SS>.<pipeline>.zarr`` for ``source``.

    The stem is the source filename's, so the file sits beside its input
    under the input's own name (``session1.mesc`` ->
    ``session1.2026-09-21-14-30-22.vnoiser.zarr``); ``extra_tags`` follow it.
    The timestamp is local time to the second, so two runs in a day are two
    files and a listing sorts chronologically; :func:`results_stamp` reads it
    back with ``datetime.strptime``.
    """
    when = when or datetime.now()
    name = Path(source).name
    stem = name[: -len(".zarr")] if name.endswith(".zarr") else Path(name).stem
    parts = [_clean(stem) or "results"]
    parts += [c for c in (_clean(str(t)) for t in extra_tags) if c]
    parts.append(f"{when:{RESULTS_STAMP}}")
    if pipeline:
        parts.append(_clean(str(pipeline)))
    return ".".join(parts) + ".zarr"


def results_stamp(path) -> datetime | None:
    """The time a results file was written, read from the timestamp in its name; None when the name carries none."""
    for part in Path(path).name.split("."):
        try:
            return datetime.strptime(part, RESULTS_STAMP)
        except ValueError:
            continue
    return None


def newest_results(folder, pipeline: str | None = None, source=None) -> Path | None:
    """The newest results file directly in ``folder`` by the timestamp in its
    name, limited to one ``pipeline`` and to the runs made from the recording
    ``source`` (:func:`results_source`; a run naming no recording counts) when
    given; None when there is none.

    A file named before this convention has no timestamp and sorts oldest.
    """
    folder = Path(folder)
    if not folder.is_dir():
        return None
    found = [
        p
        for p in folder.glob("*.zarr")
        if (kind := results_pipeline(p)) is not None
        and pipeline in (None, kind)
        and (source is None or results_source(p) in ("", Path(source).name))
    ]
    if not found:
        return None
    return max(found, key=lambda p: (results_stamp(p) or datetime.min, p.name))


def detection_algo(ops: dict) -> str:
    """The detector that produced a run dir's ROIs: the engine, or for suite2p the algorithm its ops configured (``s2p-sourcery``, ``s2p-sparsery``, ``s2p-cellpose``)."""
    wf = ops.get("roi_workflow") or {}
    engine = str(
        wf.get("engine")
        or ("masknmf" if ops.get("pipeline") == "masknmf" else "suite2p")
    )
    if engine != "suite2p":
        return engine
    # lbm_suite2p_python's db_settings derivation
    if ops.get("algorithm"):
        return f"s2p-{ops['algorithm']}"
    if ops.get("anatomical_only"):
        return "s2p-cellpose"
    return "s2p-sparsery" if ops.get("sparse_mode", True) else "s2p-sourcery"


def results_pipeline(path) -> str | None:
    """The ``pipeline`` attr of a results file, or None when ``path`` is not one.

    Reads only ``zarr.json``, so it is cheap enough for ``can_open``.
    """
    meta = Path(path) / "zarr.json"
    if not meta.is_file():
        return None
    try:
        doc = json.loads(meta.read_text())
    except (OSError, ValueError):
        return None
    attrs = doc.get("attributes") or {}
    if doc.get("node_type") != "group" or RESULTS_ATTR not in attrs:
        return None
    return str(attrs.get("pipeline", ""))


def results_summary(path) -> dict | None:
    """``{"pipeline", "units", "n_rois", "created"}`` of a results file from its
    ``zarr.json`` files alone (no arrays opened), or None when ``path`` is not one.
    """
    path = Path(path)
    pipeline = results_pipeline(path)
    if pipeline is None:
        return None
    attrs = json.loads((path / "zarr.json").read_text()).get("attributes") or {}
    units = [str(u) for u in attrs.get("units") or []]
    n_rois = 0
    for name in units:
        meta = path / name / "zarr.json"
        if meta.is_file():
            n_rois += int(
                (json.loads(meta.read_text()).get("attributes") or {}).get("n_rois")
                or 0
            )
    return {
        "pipeline": pipeline,
        "units": units,
        "n_rois": n_rois,
        "created": str(attrs.get("created", "")),
    }


def pipeline_files(path) -> Path:
    """The folder holding a run's own files: ``pipeline.json``, ``timings.json``, its native h5 and npy, ``traces/``.

    Inside a results file they are one folder named after the pipeline that
    wrote it, so one path is the whole output; ``path`` may be that file or a
    folder holding it. A native output folder (a ``PF`` of pickles, a run that
    left its files loose) is its own answer.
    """
    path = Path(path)
    pipeline = results_pipeline(path)
    if pipeline is not None:
        return path / pipeline if pipeline else path
    found = newest_results(path)
    if found is not None:
        own = found / (results_pipeline(found) or "")
        # a folder holding a results file answers for it only once the run has
        # moved its files inside; an older run left them loose in the folder
        if own.is_dir():
            return own
    return path


def results_source(path) -> str:
    """The file name of the recording a run was made from, as its ``source``
    block records it, or "" when it names none (the archive's PF folders).
    ``path`` is a results file or a native output folder.
    """
    path = Path(path)
    if results_pipeline(path) is not None:
        doc = json.loads((path / "zarr.json").read_text())["attributes"]
    else:
        file = pipeline_files(path) / PROVENANCE_FILE
        doc = json.loads(file.read_text()) if file.is_file() else {}
    block = doc.get("source") or {}
    # a path written on Windows keeps its backslashes on any machine
    return PureWindowsPath(str(block.get("path") or block.get("mesc") or "")).name


def results_dir_of(path) -> Path | None:
    """The run output ``path`` names: a results file itself, the vnoiser
    pipeline's ``PF`` folder of pickles, or a folder holding either (its own
    results file, or a ``PF`` beside it); None for anything else.

    Suite2p and masknmf plane dirs are not claimed here: they open as a
    ``Suite2pArray``, whose ``results`` is :meth:`Results.from_suite2p` of them.
    """
    p = Path(path)
    if p.is_file():
        return p.parent if p.name == TRACES_PKL else None
    if not p.is_dir():
        return None
    if results_pipeline(p) is not None:
        return p
    for folder in (p, p / "PF"):
        if (folder / TRACES_PKL).is_file():
            return folder
        found = newest_results(folder)
        if found is not None:
            # a folder holding a results file and the run's own files loose beside
            # it is itself the run, as a version before the files moved inside left
            return folder if (folder / PROVENANCE_FILE).is_file() else found
    return None


def vnoiser_run_for_mesc(mesc_path) -> Path | None:
    """The vnoiser pipeline's latest output for a line scan: the newest results
    file made from it in its output folder's ``vnoiser`` (the picked one, then the one beside it), else beside it, else a ``PF`` folder of pickles
    beside it or one folder up (the ``<expt>/<expt>/<expt>.mesc`` layout keeps
    ``<expt>/PF``); None when there is none. Another recording's run in the
    same folder is never this one's.
    """
    from mbo_utilities.annotation.paths import folder_beside, roi_folder

    mesc_path = Path(mesc_path)
    for folder in (roi_folder(mesc_path) / "vnoiser", folder_beside(mesc_path) / "vnoiser", mesc_path.parent):
        found = newest_results(folder, "vnoiser", source=mesc_path)
        if found is not None:
            return found
    for parent in (mesc_path.parent.parent, mesc_path.parent):
        found = results_dir_of(parent / "PF")
        # the archive's PF folders name no recording
        if found is not None and results_source(found) in ("", mesc_path.name):
            return found
    return None


def unit_frames(results: Results, unit: ResultUnit) -> tuple[int, int] | None:
    """The half-open window of the recording's frames ``unit``'s traces cover:
    its scan's own (``scan_frames``, a run of trimmed scans), else the run's
    (``frames``), else None for the whole recording.
    """
    source = results.source or {}
    scan = str(unit.attrs.get("scan_id", ""))
    window = (source.get("scan_frames") or {}).get(scan) or source.get("frames")
    return None if not window else (int(window[0]), int(window[1]))


def unit_for_source(results: Results, source_unit: str) -> str | None:
    """The unit of ``results`` that processed recording unit ``source_unit``
    (``MSession_0/MUnit_30``, or just ``MUnit_30``), or None.

    Matched on the unit's ``source_unit`` attr, falling back to the trailing
    number, which is a scan's ``index``.
    """
    tail = str(source_unit).rsplit("/", 1)[-1]
    for name, unit in results.units.items():
        if str(unit.attrs.get("source_unit", "")).rsplit("/", 1)[-1] == tail:
            return name
    number = tail.rsplit("_", 1)[-1]
    if number.isdigit():
        return next(
            (n for n, u in results.units.items() if u.index == int(number)), None
        )
    return None


# AGENTS.md 7.2 puts a pipeline's info on its widget; the vnoiser widget needs
# imgui, and `mbo info` and the file dialogs must know the format without it
register_pipeline(
    PipelineInfo(
        name="vnoiser",
        description="vnoiser pipeline: AOD ROI traces, dF/F, wavelet denoising, peaks",
        input_patterns=["**/*.mesc"],
        output_patterns=[
            "**/*.vnoiser.zarr",
            f"**/PF/{TRACES_PKL}",
            f"**/PF/{PROVENANCE_FILE}",
            "**/PF/test.h5",
        ],
        input_extensions=["mesc"],
        output_extensions=["pkl", "h5", "json", "zarr"],
        marker_files=[TRACES_PKL],
        category="processor",
    )
)


def trace_label(unit: ResultUnit, roi: str) -> str:
    """How one ROI trace of a unit reads in the curation window."""
    return f"scan {unit.attrs.get('scan_id', unit.index)} / {roi}"


def recording_id(unit: ResultUnit, roi: str) -> str:
    """The curation's id of one ROI trace, ``scan=<id>/domain=<name>``, which
    keys its labels under ``<run>/.curation``.

    The words are the archive's and stay whatever the results file calls the
    unit, so a trace curated before the run was a results file still matches.
    """
    return f"scan={unit.attrs.get('scan_id', unit.index)}/domain={roi}"


def carry_curation(run, previous) -> list[str]:
    """Copy ``previous``'s curation into ``run``'s (both results files, under
    :data:`CURATION_DIR`) for every recording whose scan and domain (name,
    ROIs, pixel rule) are the same in both, read on the same channel, frames
    and planes; returns the recording ids carried. Labels sit on samples, so
    one whose peak a changed setting moved matches nothing.
    """
    run, previous = Path(run), Path(previous)
    old_dir, new_dir = previous / CURATION_DIR, run / CURATION_DIR
    if not old_dir.is_dir():
        return []
    was = (
        json.loads((previous / "zarr.json").read_text())["attributes"].get("source")
        or {}
    )
    now = json.loads((run / "zarr.json").read_text())["attributes"].get("source") or {}
    if any(
        was.get(k) != now.get(k) for k in ("channel", "frames", "scan_frames", "planes")
    ):
        return []
    old_domains = was.get("domains") or {}
    same = [
        n
        for n, entry in (now.get("domains") or {}).items()
        if old_domains.get(n) == entry
    ]
    scans = [s for s in now.get("units") or {} if s in (was.get("units") or {})]
    rids = {f"scan={s}/domain={d}" for s in scans for d in same}
    carried = set()
    for file in sorted(old_dir.glob("*.json")):
        doc = json.loads(file.read_text())
        target = new_dir / file.name
        out = json.loads(target.read_text()) if target.is_file() else {}
        if isinstance(doc.get("recordings"), dict):
            # slow / fast: one entry per recording
            taken = {k: v for k, v in doc["recordings"].items() if k in rids}
            out = {**doc, **out, "recordings": taken | out.get("recordings", {})}
        elif isinstance(doc.get("events"), dict):
            # vnoiser's: events keyed "<rid>|sample=<n>", detection settings keyed by rid
            taken = {
                k: v
                for k, v in doc["events"].items()
                if v.get("recording", k.split("|sample=")[0]) in rids
            }
            detection = {
                key: {r: x for r, x in value.items() if r in rids}
                if isinstance(value, dict)
                else value
                for key, value in (doc.get("candidate_detection") or {}).items()
            }
            out = {
                **doc,
                **out,
                "data_path": str(run),
                "candidate_detection": detection | out.get("candidate_detection", {}),
                "events": taken | out.get("events", {}),
            }
            taken = {
                v.get("recording", k.split("|sample=")[0]) for k, v in taken.items()
            }
        else:
            continue
        if not taken:
            continue
        carried |= set(taken)
        new_dir.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(out, indent=2))
    return sorted(carried)


def _read_pickle(path):
    """A PF folder's pickle, or None when it is not there."""
    path = Path(path)
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        return pickle.load(handle)


def _scan_index(scan: str, scan_ids: list[str]) -> int:
    """A scan's numeric index: its id when that is a number, else its position."""
    return int(scan) if str(scan).isdigit() else scan_ids.index(scan)


class ResultsArray(ReductionMixin, LazyArray):
    """One run's output as an array: a results file, or a pipeline's native
    output folder read as one, whichever pipeline wrote it.

    The image is the recording the run processed when that file is reachable
    (``results.source``), so the viewer shows the movie the traces came from;
    without it the image is a raster of the traces, one row per ROI per unit,
    reported as ``(1, 1, units, rois, columns)``. The units, traces, ROIs,
    events and images are on :attr:`results` either way.

    Parameters
    ----------
    filenames : path
        A results file, the vnoiser pipeline's ``PF`` folder or its
        ``denoised_trace_scans.pkl``, or a folder holding either.
    unit : str, optional
        The unit the image and ``fs`` follow, by its results name
        (``scan30``, ``zplane01``) or by the recording unit it processed
        (``MSession_0/MUnit_30``); the first unit by default.
    source : bool
        Open the recording as the image when it is reachable; False always
        shows the trace raster.
    """

    PRIORITY = 70

    @classmethod
    def can_open(cls, file: Path | str) -> bool:
        return isinstance(file, (str, Path)) and results_dir_of(file) is not None

    def __init__(
        self, filenames: Path | str, unit: str | None = None, source: bool = True
    ):
        path = results_dir_of(filenames)
        if path is None:
            raise FileNotFoundError(f"no results file or {TRACES_PKL} at {filenames}")
        self.path = path
        self.filenames = [path]
        self._metadata: dict = {}
        self.results = Results.open(path)
        names = list(self.results.units)
        if unit is not None and unit not in self.results.units:
            resolved = unit_for_source(self.results, unit)
            if resolved is None:
                raise ValueError(f"{path} has no unit {unit!r}; its units are {names}")
            unit = resolved
        self.unit = unit or (names[0] if names else "")
        self._source = None
        self._raster = None
        if source:
            self._open_source()

    def _open_source(self) -> None:
        """Open the recording this run processed as the image, when it is reachable."""
        from mbo_utilities.annotation.paths import roi_folder, saved_file, unit_tag
        from mbo_utilities.reader import imread

        recording = self.source_recording
        if recording is None or not self.unit:
            return
        kwargs = dict(self.results.source.get("reader_kwargs") or {})
        source_unit = str(self.results.units[self.unit].attrs.get("source_unit") or "")
        if source_unit:
            kwargs.setdefault("unit", source_unit)
        scan = str(self.results.units[self.unit].attrs.get("scan_id") or "")
        files = (self.results.source.get("registration") or {}).get(scan)
        if files:
            # the run read this scan through its registration files; one that moved is looked for in the ROI folder
            folder = roi_folder(recording, tag=unit_tag(source_unit))
            found = [
                Path(named) if Path(named).is_file() else saved_file(folder / Path(named).name, recording)
                for named in files
            ]
            if all(found):
                kwargs.setdefault("registration", found)
            else:
                gone = ", ".join(Path(named).name for named, file in zip(files, found) if file is None)
                logger.warning(f"{recording.name} is shown as recorded: {gone} is not on this machine")
        try:
            self._source = imread(recording, **kwargs)
        except Exception as error:
            logger.warning(
                f"{recording.name} does not open ({error}); showing the trace raster"
            )

    @property
    def pipeline(self) -> str:
        return self.results.pipeline

    @property
    def source_recording(self) -> Path | None:
        """The recording this run processed, when that file is on this machine."""
        block = self.results.source
        named = block.get("path") or block.get("mesc")
        return Path(named) if named and Path(named).is_file() else None

    @property
    def raster_bin(self) -> int:
        """Samples per raster column, so the longest trace spans at most ``RASTER_WIDTH`` columns."""
        longest = max((u.n_timepoints for u in self.results.units.values()), default=1)
        return max(1, -(-longest // RASTER_WIDTH))

    @property
    def raster(self) -> np.ndarray:
        """``(units, rois, columns)`` float32: every unit's traces binned by
        ``raster_bin``, NaN past a trace's end and for a row a unit lacks.
        """
        if self._raster is None:
            units = list(self.results.units.values())
            b = self.raster_bin
            width = max(1, -(-max((u.n_timepoints for u in units), default=1) // b))
            rows = max((u.n_rois for u in units), default=1)
            out = np.full(
                (max(len(units), 1), max(rows, 1), width), np.nan, dtype=np.float32
            )
            for i, unit in enumerate(units):
                kind = next((k for k in RASTER_KINDS if k in unit.traces), None)
                if kind is None:
                    continue
                for j, trace in enumerate(unit.traces[kind]):
                    n = len(trace) // b
                    out[i, j, :n] = (
                        np.asarray(trace[: n * b], np.float32)
                        .reshape(n, b)
                        .mean(axis=1)
                    )
                    if n * b < len(trace):
                        out[i, j, n] = trace[n * b :].mean()
            self._raster = out
        return self._raster

    def _shape5d(self) -> tuple[int, int, int, int, int]:
        if self._source is not None:
            return self._source._shape5d()
        units, rois, width = self.raster.shape
        return (1, 1, units, rois, width)

    @property
    def dtype(self):
        return self._source.dtype if self._source is not None else np.dtype(np.float32)

    def __getitem__(self, key):
        if self._source is not None:
            return self._source[key]
        return self.raster[None, None][key]

    def __len__(self) -> int:
        return self.shape[0]

    @property
    def source_path(self) -> Path:
        return self.path

    @property
    def motion_correction(self):
        """The recording's motion correction, when the recording is the image."""
        return None if self._source is None else self._source.motion_correction

    @property
    def reader_kwargs(self) -> dict:
        """Kwargs `imread` needs to re-open this unit in another process."""
        return {"unit": self.unit}

    @property
    def unit_key(self) -> str:
        """The recording unit shown, ``MSession_0/MUnit_30``, or empty without one."""
        if self._source is not None:
            return str(getattr(self._source, "unit_key", ""))
        unit = self.results.units.get(self.unit)
        return str(unit.attrs.get("source_unit", "")) if unit is not None else ""

    @property
    def slider_dim_labels(self) -> tuple[str, ...]:
        if self._source is not None:
            return self._source.slider_dim_labels
        return ("Unit",) if len(self.results.units) > 1 else ()

    @property
    def metadata(self) -> dict:
        md = dict(self._source.metadata) if self._source is not None else {}
        unit = self.results.units.get(self.unit)
        md.update(
            {
                "results_path": str(self.path),
                "pipeline": self.results.pipeline,
                "results_unit": self.unit,
                "results_units": list(self.results.units),
                f"{self.results.pipeline}_settings": dict(self.results.settings),
                "source_recording": None
                if self.source_recording is None
                else str(self.source_recording),
                "source_unit": self.unit_key,
            }
        )
        if unit is not None and unit.fs is not None:
            md.setdefault("fs", unit.fs)
        for key in ("timing", "processing_history"):
            if key in self.results.provenance:
                md[key] = self.results.provenance[key]
        md.update(self._metadata)
        return md

    @metadata.setter
    def metadata(self, value: dict) -> None:
        if not isinstance(value, dict):
            raise TypeError(f"metadata must be a dict, got {type(value)}")
        self._metadata = dict(value)

    def trace(
        self, roi: str, kind: str = "denoised", unit: str | None = None
    ) -> np.ndarray:
        """One ROI's trace of ``kind`` in ``unit`` (the current unit by default)."""
        found = self.results.units[unit or self.unit]
        return found.traces[kind][found.roi_names.index(str(roi))]

    def events(self, roi: str, unit: str | None = None) -> np.ndarray:
        """Frames of an ROI's detected events; empty when none were detected."""
        found = self.results.units[unit or self.unit]
        return found.events.get(str(roi), np.zeros(0, dtype=np.int64))

    def _imwrite(self, outpath, **kwargs):
        if self._source is not None:
            return self._source._imwrite(outpath, **kwargs)
        return _imwrite_base(self, outpath, **kwargs)

    def save(self, outpath, **kwargs):
        return self._imwrite(outpath, **kwargs)
