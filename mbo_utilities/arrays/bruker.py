"""Bruker two-photon recordings: HDF5 exports, and PrairieView's raw CYCLE_*_RAWDATA_* files."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import numpy as np

from mbo_utilities import log
from mbo_utilities.arrays._base import DIMS, ReductionMixin, _imwrite_base
from mbo_utilities.arrays.h5 import _index_5d_into_labeled, _iter_h5_datasets
from mbo_utilities.lazy_array import LazyArray, register_array_class
from mbo_utilities.pipeline_registry import PipelineInfo, register_pipeline

logger = log.get("arrays.bruker")

_BRUKER_INFO = PipelineInfo(
    name="bruker",
    description="Bruker two-photon recordings exported to HDF5",
    input_patterns=["**/*.h5", "**/*.hdf5"],
    output_patterns=[],
    input_extensions=["h5", "hdf5"],
    output_extensions=[],
    marker_files=[],
    category="reader",
)
register_pipeline(_BRUKER_INFO)


def _plain(value):
    """An h5 attribute as a python value: bytes decoded, arrays as lists."""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _bruker_datasets(f: h5py.File) -> list[str]:
    """Datasets in an open file whose ``imaging_system`` attr says bruker."""
    return [
        d["key"]
        for d in _iter_h5_datasets(f)
        if str(_plain(f[d["key"]].attrs.get("imaging_system", ""))).lower() == "bruker"
    ]


class BrukerArray(ReductionMixin, LazyArray):
    """One Bruker recording in an HDF5 file as (T, C, Z, Y, X).

    The dataset carries ``imaging_system = "bruker"`` and names its axes with
    HDF5 dimension labels (``t z y x c`` in the files seen so far); those labels,
    not the dataset's rank, decide which axis is which. ``element_size_um``
    lists the pixel size of the spatial axes in their stored order, and
    ``frame_period`` is the time between samples on T.
    """

    PRIORITY = 60

    def __init__(self, filenames: Path | str, dataset: str | None = None):
        self.filenames = [Path(filenames)]
        path = self.filenames[0]
        self._f = h5py.File(path, "r")
        try:
            if dataset is None:
                found = _bruker_datasets(self._f)
                if not found:
                    raise ValueError(
                        f"no dataset marked imaging_system=bruker in {path}"
                    )
                dataset = found[0]
            self._d = self._f[dataset]
            self.dataset_name = dataset
            labels = tuple(self._d.dims[i].label.upper() for i in range(self._d.ndim))
            if (
                any(label not in DIMS for label in labels)
                or len(set(labels)) != len(labels)
                or not {"Y", "X"} <= set(labels)
            ):
                raise ValueError(
                    f"dataset '{dataset}' in {path} has dimension labels "
                    f"{labels}; expected distinct letters from TCZYX including Y and X"
                )
            self._raw_dims = labels
            self._metadata = self._build_metadata()
        except Exception:
            self._f.close()
            raise

    def _build_metadata(self) -> dict:
        md = {k: _plain(v) for k, v in self._f.attrs.items()}
        md.update(
            {k: _plain(v) for k, v in self._d.attrs.items() if k != "DIMENSION_LABELS"}
        )
        nt, nc, nz, ny, nx = self._shape5d()
        spatial = [d for d in self._raw_dims if d in "ZYX"]
        sizes = md.get("element_size_um")
        if isinstance(sizes, list) and len(sizes) == len(spatial):
            size_of = dict(zip(spatial, sizes))
            md["dx"] = float(size_of["X"])
            md["dy"] = float(size_of["Y"])
            # a single plane has no z-step; its z entry is a placeholder
            if nz > 1:
                md["dz"] = float(size_of["Z"])
        elif sizes is not None:
            logger.warning(
                "element_size_um %s does not match spatial axes %s in %s; "
                "pixel size left unset",
                sizes,
                "".join(spatial),
                self.filenames[0].name,
            )
        md.update(
            {
                "num_timepoints": nt,
                "num_color_channels": nc,
                "num_zplanes": nz,
                "Ly": ny,
                "Lx": nx,
                "dtype": self._d.dtype.name,
                "h5_dataset": self.dataset_name,
                "h5_raw_dims": "".join(self._raw_dims),
            }
        )
        return md

    @classmethod
    def can_open(cls, file: Path | str) -> bool:
        p = Path(file)
        if not (p.is_file() and p.suffix.lower() in (".h5", ".hdf5")):
            return False
        try:
            with h5py.File(p, "r") as f:
                return bool(_bruker_datasets(f))
        except OSError:
            return False

    def _shape5d(self) -> tuple[int, int, int, int, int]:
        sizes = dict(zip(self._raw_dims, self._d.shape))
        return tuple(sizes.get(d, 1) for d in DIMS)

    @property
    def dtype(self):
        return self._d.dtype

    def __len__(self) -> int:
        return self.nt

    def __getitem__(self, key):
        return _index_5d_into_labeled(self._d, key, self._raw_dims)

    def __array__(self, dtype=None, copy=None):
        data = np.asarray(self[0, 0, 0])
        return data if dtype is None else data.astype(dtype)

    @property
    def reader_kwargs(self) -> dict:
        return {"dataset": self.dataset_name}

    def close(self):
        self._f.close()

    def _imwrite(
        self,
        outpath: Path | str,
        overwrite=False,
        target_chunk_mb=50,
        ext=".tiff",
        progress_callback=None,
        debug=None,
        planes=None,
        **kwargs,
    ):
        return _imwrite_base(
            self,
            outpath,
            planes=planes,
            ext=ext,
            overwrite=overwrite,
            target_chunk_mb=target_chunk_mb,
            progress_callback=progress_callback,
            debug=debug,
            **kwargs,
        )


register_array_class(BrukerArray)


# PrairieView raw files: one uint16 stream split across files, each frame (Y, X, samples per pixel, C) with
# planes interleaved frame by frame.
PATTERN_RAW = "CYCLE_000001_RAWDATA_*"
# 13-bit recordings (PrairieView 5) store samples offset by 2**13; one below the offset carries no signal and is
# left out of its pixel's mean, as lab4.convert.bruker does. 16-bit recordings (PrairieView 6) store one value a
# pixel, zero at 0.
OFFSET_RAW = 2**13
BIT_DEPTH_OFFSET = 13
BIT_DEPTH_AS_STORED = 16
# an XML without bitDepth is read the way lab4 and other PrairieView readers read every raw file: on the offset
BIT_DEPTH_DEFAULT = BIT_DEPTH_OFFSET
SEQUENCE_VOLTAGE = "TSeries Voltage Output Experiment"
FRAMES_FLIP_CHECK = 20
# below this adjacent-row correlation either way, the leading frames are too blank to call the flip
CORRELATION_FLIP_MIN = 0.1
FRAMES_PER_DECODE = 32


def _find_prairie_xml(directory: Path) -> Path | None:
    """The scan XML PrairieView names after its folder, else the first other .xml; macOS ``._`` copies skipped."""
    named = directory / f"{directory.name}.xml"
    if named.is_file():
        return named
    xmls = sorted(p for p in directory.glob("*.xml") if not p.name.startswith("."))
    return xmls[0] if xmls else None


def _prairie_folder(path: Path | str) -> Path:
    """The recording folder for a raw folder, its scan .xml or one of its RAWDATA files."""
    path = Path(path)
    return path if path.is_dir() else path.parent


def _read_prairie_xml(path: Path) -> dict:
    """
    Frame size, pixel size, bit depth, samples per pixel, frames, planes and channels from a PrairieView scan XML.

    One imaging sequence is a T-series of single planes; several are one volume each, planes in each.
    """
    root = ET.parse(path).getroot()
    found = {}
    for node in root.find("PVStateShard").findall("PVStateValue"):
        key = node.attrib["key"]
        if key == "linesPerFrame":
            found["ny"] = int(node.attrib["value"])
        elif key == "pixelsPerLine":
            found["nx"] = int(node.attrib["value"])
        elif key in ("resonantSamplesPerPixel", "samplesPerPixel"):
            found["samples_per_pixel"] = int(node.attrib["value"])
        elif key == "bitDepth":
            found["bit_depth"] = int(node.attrib["value"])
        elif key == "micronsPerPixel":
            for child in node:
                if child.attrib["index"] == "XAxis":
                    found["dx"] = float(child.attrib["value"])
                elif child.attrib["index"] == "YAxis":
                    found["dy"] = float(child.attrib["value"])
    sequences = [
        [frame for frame in seq.findall("Frame")]
        for seq in root.iter("Sequence")
        if seq.get("type") != SEQUENCE_VOLTAGE
    ]
    if not sequences or not sequences[0]:
        raise ValueError(f"{path} lists no imaging frames")
    if len(sequences) == 1:
        found["nz"], found["nt"] = 1, len(sequences[0])
    else:
        found["nz"], found["nt"] = len(sequences[0]), len(sequences)
    first = sequences[0][0]
    found["channel_names"] = [f.attrib["channelName"] for f in first.findall("File")]
    found["nc"] = len(found["channel_names"])
    shard = first.find("PVStateShard")
    for node in shard.findall("PVStateValue") if shard is not None else []:
        if node.attrib["key"] == "framePeriod":
            found["frame_period"] = float(node.attrib["value"])
    missing = {"ny", "nx", "samples_per_pixel"} - set(found)
    if missing:
        raise ValueError(f"{path} does not give {', '.join(sorted(missing))}")
    return found


def _samples_offset(bit_depth: int, samples_per_pixel: int) -> bool:
    """
    Whether raw samples sit on the 2**13 offset (13-bit), or are pixel values as stored (16-bit, one a pixel).

    Raises
    ------
    ValueError
        For any other bit depth and samples per pixel, whose layout has not been seen.
    """
    if bit_depth == BIT_DEPTH_OFFSET:
        return True
    if bit_depth == BIT_DEPTH_AS_STORED and samples_per_pixel == 1:
        return False
    raise ValueError(
        f"no known raw layout for bitDepth {bit_depth} with samplesPerPixel {samples_per_pixel}"
    )


def _decode_raw(samples: np.ndarray) -> np.ndarray:
    """
    Raw samples (..., Y, X, samples per pixel, C) as pixels (..., Y, X, C): the mean of each pixel's samples at
    or above the offset, less the offset, rounded down; 0 where none is.

    Integer floor division gives what lab4's float nanmean truncated to uint16 gives.
    """
    values = samples.astype(np.int32) - OFFSET_RAW
    valid = values >= 0
    sums = np.where(valid, values, 0).sum(axis=-2)
    counts = valid.sum(axis=-2)
    return np.where(counts > 0, sums // np.maximum(counts, 1), 0).astype(np.uint16)


def _adjacent_row_correlation(image: np.ndarray) -> float:
    """Correlation of each row with the next: high when rows line up, low when every other one is mirrored."""
    top = image[:-1].ravel().astype(np.float64)
    bottom = image[1:].ravel().astype(np.float64)
    top -= top.mean()
    bottom -= bottom.mean()
    denominator = np.sqrt((top * top).sum() * (bottom * bottom).sum())
    return 0.0 if denominator == 0 else float((top * bottom).sum() / denominator)


def _odd_lines_reversed(frames: np.ndarray) -> bool:
    """
    Whether decoded frames (n, Y, X, C) are uncorrected bidirectional scans, their odd lines reversed.

    Compares the mean image of the channel with the most variance as stored and with odd lines flipped; frames
    too blank to tell either way count as stored correctly.
    """
    channel = int(frames.reshape(-1, frames.shape[-1]).var(axis=0).argmax())
    reference = frames[..., channel].mean(axis=0)
    flipped = reference.copy()
    flipped[1::2] = flipped[1::2, ::-1]
    as_stored = _adjacent_row_correlation(reference)
    as_flipped = _adjacent_row_correlation(flipped)
    return max(as_stored, as_flipped) >= CORRELATION_FLIP_MIN and as_flipped > as_stored


class _PrairieRawStream:
    """The raw files as a read-only (T, Z, Y, X, C) uint16 dataset, decoding only the frames indexed."""

    def __init__(
        self,
        files: list[Path],
        nt: int,
        nz: int,
        ny: int,
        nx: int,
        nc: int,
        samples_per_pixel: int,
        offset: bool,
    ):
        self.files = files
        self.sizes = np.array([f.stat().st_size for f in files], dtype=np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.sizes)])
        self.nz, self.ny, self.nx, self.nc = nz, ny, nx, nc
        self.samples_per_pixel = samples_per_pixel
        self.offset = offset
        self.nbytes_plane = ny * nx * samples_per_pixel * nc * 2
        self.nt = min(nt, int(self.starts[-1] // (self.nbytes_plane * nz)))
        self.shape = (self.nt, nz, ny, nx, nc)
        self.dtype = np.dtype(np.uint16)
        self.ndim = 5
        self.flip = False

    def read_bytes(self, start: int, count: int) -> bytes:
        """Count bytes of the stream from start, across file boundaries."""
        chunks = []
        while count > 0:
            i = int(np.searchsorted(self.starts, start, side="right")) - 1
            with self.files[i].open("rb") as f:
                f.seek(start - int(self.starts[i]))
                chunk = f.read(
                    min(count, int(self.sizes[i] - (start - self.starts[i])))
                )
            chunks.append(chunk)
            start, count = start + len(chunk), count - len(chunk)
        return b"".join(chunks)

    def read_planes(self, first: int, count: int) -> np.ndarray:
        """Consecutive planes of the stream, plane index t * nz + z, as (count, Y, X, C)."""
        out = np.empty((count, self.ny, self.nx, self.nc), dtype=np.uint16)
        for i in range(0, count, FRAMES_PER_DECODE):
            n = min(FRAMES_PER_DECODE, count - i)
            raw = np.frombuffer(
                self.read_bytes((first + i) * self.nbytes_plane, n * self.nbytes_plane),
                np.uint16,
            )
            samples = raw.reshape(n, self.ny, self.nx, self.samples_per_pixel, self.nc)
            out[i : i + n] = _decode_raw(samples) if self.offset else samples[..., 0, :]
        if self.flip:
            out[:, 1::2] = out[:, 1::2, ::-1]
        return out

    def __getitem__(self, key) -> np.ndarray:
        key_t, key_z, key_y, key_x, key_c = key
        ts = np.arange(self.nt)[key_t]
        zs = np.arange(self.nz)[key_z]
        planes = (
            np.atleast_1d(ts)[:, None] * self.nz + np.atleast_1d(zs)[None, :]
        ).ravel()
        if planes.size > 1 and np.all(np.diff(planes) == 1):
            frames = self.read_planes(int(planes[0]), planes.size)
        else:
            frames = np.empty((planes.size, self.ny, self.nx, self.nc), dtype=np.uint16)
            for i, plane in enumerate(planes):
                frames[i] = self.read_planes(int(plane), 1)[0]
        frames = frames.reshape(np.size(ts), np.size(zs), self.ny, self.nx, self.nc)
        pick_t = 0 if np.ndim(ts) == 0 else slice(None)
        pick_z = 0 if np.ndim(zs) == 0 else slice(None)
        return frames[pick_t, pick_z, key_y, key_x, key_c]


class BrukerRawArray(ReductionMixin, LazyArray):
    """
    One PrairieView recording as (T, C, Z, Y, X), read from its raw ``CYCLE_000001_RAWDATA_*`` files.

    Opens the recording folder, its scan .xml or one of its raw files. Frames are read as they are indexed:
    16-bit recordings as stored, 13-bit ones decoded the way lab4.convert.bruker writes them to imaging.h5, samples
    above the offset averaged per pixel. Odd lines are flipped when the first frames show an uncorrected
    bidirectional scan.
    """

    PRIORITY = 60

    def __init__(self, filenames: Path | str):
        folder = _prairie_folder(filenames)
        path_xml = _find_prairie_xml(folder)
        files = sorted(folder.glob(PATTERN_RAW))
        if path_xml is None or not files:
            raise ValueError(
                f"{folder} holds no PrairieView scan .xml with {PATTERN_RAW} files"
            )
        self.filenames = files
        self.path_xml = path_xml
        found = _read_prairie_xml(path_xml)
        if "bit_depth" not in found:
            logger.warning(
                "%s gives no bitDepth; reading it as %d-bit, its samples offset by %d",
                path_xml.name,
                BIT_DEPTH_DEFAULT,
                OFFSET_RAW,
            )
            found["bit_depth"] = BIT_DEPTH_DEFAULT
        self._stream = _PrairieRawStream(
            files,
            nt=found["nt"],
            nz=found["nz"],
            ny=found["ny"],
            nx=found["nx"],
            nc=found["nc"],
            samples_per_pixel=found["samples_per_pixel"],
            offset=_samples_offset(found["bit_depth"], found["samples_per_pixel"]),
        )
        if self._stream.nt < found["nt"]:
            logger.warning(
                "%s lists %d frames but its raw files hold %d; the rest are left out",
                path_xml.name,
                found["nt"],
                self._stream.nt,
            )
        n = min(FRAMES_FLIP_CHECK, self._stream.nt * self._stream.nz)
        self._stream.flip = n > 0 and _odd_lines_reversed(
            self._stream.read_planes(0, n)
        )
        self._metadata = self._build_metadata(found)

    def _build_metadata(self, found: dict) -> dict:
        nt, nc, nz, ny, nx = self._shape5d()
        md = {
            "imaging_system": "bruker",
            "source": "prairieview raw",
            "num_timepoints": nt,
            "num_color_channels": nc,
            "num_zplanes": nz,
            "Ly": ny,
            "Lx": nx,
            "dtype": "uint16",
            "channel_names": found["channel_names"],
            "samples_per_pixel": found["samples_per_pixel"],
            "bit_depth": found["bit_depth"],
            "bidirectional_flipped": self._stream.flip,
            "prairie_xml": str(self.path_xml),
        }
        if "dx" in found:
            md["dx"], md["dy"] = found["dx"], found["dy"]
        if found.get("frame_period"):
            md["frame_period"] = found["frame_period"]
            # framePeriod is one plane's; a timepoint of a ZSeries is nz planes
            md["fs"] = 1.0 / (found["frame_period"] * nz)
        return md

    @classmethod
    def can_open(cls, file: Path | str) -> bool:
        p = Path(file)
        if p.is_file() and not (
            p.suffix.lower() == ".xml" or p.name.startswith("CYCLE_")
        ):
            return False
        folder = _prairie_folder(p)
        return (
            folder.is_dir()
            and any(folder.glob(PATTERN_RAW))
            and _find_prairie_xml(folder) is not None
        )

    def _shape5d(self) -> tuple[int, int, int, int, int]:
        nt, nz, ny, nx, nc = self._stream.shape
        return (nt, nc, nz, ny, nx)

    @property
    def dtype(self):
        return self._stream.dtype

    def __len__(self) -> int:
        return self.nt

    def __getitem__(self, key):
        return _index_5d_into_labeled(self._stream, key, ("T", "Z", "Y", "X", "C"))

    def __array__(self, dtype=None, copy=None):
        data = np.asarray(self[0, 0, 0])
        return data if dtype is None else data.astype(dtype)

    @property
    def reader_kwargs(self) -> dict:
        return {}

    def close(self):
        pass

    def _imwrite(
        self,
        outpath: Path | str,
        overwrite=False,
        target_chunk_mb=50,
        ext=".tiff",
        progress_callback=None,
        debug=None,
        planes=None,
        **kwargs,
    ):
        return _imwrite_base(
            self,
            outpath,
            planes=planes,
            ext=ext,
            overwrite=overwrite,
            target_chunk_mb=target_chunk_mb,
            progress_callback=progress_callback,
            debug=debug,
            **kwargs,
        )


register_array_class(BrukerRawArray)
