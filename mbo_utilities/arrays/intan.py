"""Intan RHD2000 recordings (``.rhd``): the channels sampled at the amplifier rate as a time series."""

from __future__ import annotations

import re
import struct
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from mbo_utilities import log
from mbo_utilities.arrays._base import ReductionMixin, _imwrite_base, _normalize_key
from mbo_utilities.lazy_array import LazyArray, register_array_class
from mbo_utilities.pipeline_registry import PipelineInfo, register_pipeline

logger = log.get("arrays.intan")

_INTAN_INFO = PipelineInfo(
    name="intan",
    description="Intan RHD2000 electrophysiology recordings",
    input_patterns=["**/*.rhd"],
    output_patterns=[],
    input_extensions=["rhd"],
    output_extensions=[],
    marker_files=[],
    category="reader",
)
register_pipeline(_INTAN_INFO)

MAGIC = 0xC6912702
# a channel record's signal type, by its integer
SIGNAL_KINDS = ("amplifier", "aux", "supply", "adc", "digital_in", "digital_out")
# the kinds sampled once per timestamp, in the order they sit on the C axis
CHANNEL_KINDS = ("amplifier", "adc", "digital_in")
CHANNEL_UNITS = {"amplifier": "uV", "adc": "V", "digital_in": ""}
AMPLIFIER_UV = 0.195
# board ADC volts per count and the count at zero volts, by board mode
ADC_VOLTS = {0: (50.354e-6, 0), 1: (152.59e-6, 32768), 13: (312.5e-6, 32768)}
NOTCH_HZ = {0: 0, 1: 50, 2: 60}
# folder names, by their start, an Intan recording is looked for in beside an imaging recording
INTAN_FOLDERS = ("intan", "lfp", "eeg")
# how far apart the clocks of the Intan computer and another acquisition computer may be
CLOCK_SLACK_S = 60.0
# a session folder's .rhd files are looked for this many folders down
NEAR_DEPTH = 3


def _qstring(f) -> str:
    """One Qt QString: a uint32 byte count (0xFFFFFFFF for null), then UTF-16LE text."""
    (n_bytes,) = struct.unpack("<I", f.read(4))
    if n_bytes == 0xFFFFFFFF:
        return ""
    return f.read(n_bytes).decode("utf-16-le")


def read_rhd_header(path: Path | str) -> dict:
    """The header of one ``.rhd`` file (formats 1.0 to 3.x).

    ``channels`` lists every enabled channel of every kind in file order;
    ``block`` is the dtype of one data block and ``offset`` the byte the
    blocks start at.
    """
    path = Path(path)
    with path.open("rb") as f:
        start = f.read(8)
        if len(start) < 8 or struct.unpack("<I", start[:4])[0] != MAGIC:
            raise ValueError(f"{path} is not an Intan RHD2000 file")
        major, minor = struct.unpack("<hh", start[4:])
        version = (major, minor)
        (fs,) = struct.unpack("<f", f.read(4))
        dsp, dsp_cutoff, lower, upper = struct.unpack("<hfff", f.read(14))
        f.read(12)  # the three desired frequencies
        (notch,) = struct.unpack("<h", f.read(2))
        f.read(8)  # impedance test frequencies
        notes = [_qstring(f) for _ in range(3)]
        n_temperature = struct.unpack("<h", f.read(2))[0] if version >= (1, 1) else 0
        board_mode = struct.unpack("<h", f.read(2))[0] if version >= (1, 3) else 0
        reference = _qstring(f) if major > 1 else ""
        (n_groups,) = struct.unpack("<h", f.read(2))
        channels = []
        for _ in range(n_groups):
            group = _qstring(f)
            _qstring(f)
            group_on, n_channels, _ = struct.unpack("<hhh", f.read(6))
            if not (n_channels > 0 and group_on > 0):
                continue
            for _ in range(n_channels):
                native, custom = _qstring(f), _qstring(f)
                native_order, _, kind, on, chip_channel, board_stream = struct.unpack(
                    "<hhhhhh", f.read(12)
                )
                f.read(8)  # spike scope trigger settings
                magnitude, phase = struct.unpack("<ff", f.read(8))
                if on:
                    channels.append(
                        {
                            "name": native,
                            "custom_name": custom or native,
                            "kind": SIGNAL_KINDS[kind],
                            "port": group,
                            "native_order": native_order,
                            "chip_channel": chip_channel,
                            "board_stream": board_stream,
                            "impedance_ohm": magnitude,
                            "impedance_phase_deg": phase,
                        }
                    )
        offset = f.tell()

    count = {kind: sum(c["kind"] == kind for c in channels) for kind in SIGNAL_KINDS}
    n = 128 if major > 1 else 60
    block = [("t", "<i4" if version >= (1, 2) else "<u4", n)]
    if count["amplifier"]:
        block.append(("amplifier", "<u2", (count["amplifier"], n)))
    if count["aux"]:
        block.append(("aux", "<u2", (count["aux"], n // 4)))
    if count["supply"]:
        block.append(("supply", "<u2", count["supply"]))
    if n_temperature:
        block.append(("temperature", "<i2", n_temperature))
    if count["adc"]:
        block.append(("adc", "<u2", (count["adc"], n)))
    if count["digital_in"]:
        block.append(("digital_in", "<u2", n))
    if count["digital_out"]:
        block.append(("digital_out", "<u2", n))
    return {
        "version": f"{major}.{minor}",
        "fs": float(fs),
        "dsp_enabled": bool(dsp),
        "dsp_cutoff_hz": dsp_cutoff,
        "lower_bandwidth_hz": lower,
        "upper_bandwidth_hz": upper,
        "notch_filter_hz": NOTCH_HZ.get(notch, 0),
        "notes": notes,
        "board_mode": board_mode,
        "reference_channel": reference,
        "channels": channels,
        "samples_per_block": n,
        "block": np.dtype(block),
        "offset": offset,
    }


def _open_rhd(path: Path) -> dict:
    """One ``.rhd`` file: its header, its data blocks memory-mapped, and its first and last timestamp."""
    header = read_rhd_header(path)
    n_bytes = path.stat().st_size - header["offset"]
    if n_bytes <= 0:
        raise ValueError(
            f"{path.name} holds a header and no data; Intan's one file per signal type "
            "and one file per channel formats are not read"
        )
    if n_bytes % header["block"].itemsize:
        raise ValueError(
            f"{path.name} does not end on a data block ({n_bytes} bytes of "
            f"{header['block'].itemsize}-byte blocks)"
        )
    blocks = np.memmap(path, dtype=header["block"], mode="r", offset=header["offset"])
    first, last = int(blocks["t"][0, 0]), int(blocks["t"][-1, -1])
    n_samples = blocks.shape[0] * header["samples_per_block"]
    if last - first + 1 != n_samples:
        logger.warning(
            f"{path.name}: {last - first + 1 - n_samples} samples are missing between "
            "its first and last timestamp; times after the gap are early by that much"
        )
    return {
        "path": path,
        "header": header,
        "blocks": blocks,
        "n_samples": n_samples,
        "first": first,
        "last": last,
    }


def rhd_recordings(files) -> list[list[dict]]:
    """``files`` in name order, opened and grouped into recordings.

    The Intan software starts a new file every few minutes, so one recording
    is a run of files with the same channels and rate whose timestamps
    continue from one file into the next.
    """
    recordings: list[list[dict]] = []
    for path in sorted(Path(f) for f in files):
        file = _open_rhd(path)
        last = recordings[-1][-1] if recordings else None
        if (
            last is not None
            and file["first"] == last["last"] + 1
            and file["header"]["fs"] == last["header"]["fs"]
            and file["header"]["channels"] == last["header"]["channels"]
        ):
            recordings[-1].append(file)
        else:
            recordings.append([file])
    return recordings


def rhd_started(path: Path | str) -> datetime | None:
    """When the Intan software started a file, from the ``_YYMMDD_HHMMSS`` it ends the name with."""
    stamp = re.search(r"_(\d{6}_\d{6})$", Path(path).stem)
    return datetime.strptime(stamp.group(1), "%y%m%d_%H%M%S") if stamp else None


def intan_clock(stamp: str, zone: str = "") -> datetime:
    """An ISO time as the Intan computer's clock read it: in ``zone``, without the zone.

    A ``.rhd`` name carries that clock's time and no zone. ``zone`` is an IANA
    name (``America/Chicago``); "" is this machine's own. A time that names no
    zone is taken as read off that clock already.
    """
    at = datetime.fromisoformat(stamp)
    if not at.tzinfo:
        return at
    return at.astimezone(ZoneInfo(zone) if zone else None).replace(tzinfo=None)


def find_intan(recording, started: datetime) -> Path | None:
    """The first file of the Intan recording that was running at ``started`` (by its own clock, :func:`intan_clock`), beside ``recording``.

    Looked for in the recording's folder, one folder up, the folders of
    either named ``intan*``, ``lfp*`` or ``eeg*`` and the folders directly
    inside those (the Intan software makes one per recording). The two
    computers' clocks may be ``CLOCK_SLACK_S`` apart; of several recordings
    that close, the one ``started`` is nearest.
    """
    recording = Path(recording)
    folders = [recording.parent, recording.parent.parent]
    named = [
        d
        for folder in folders
        for d in sorted(folder.iterdir())
        if d.is_dir() and d.name.lower().startswith(INTAN_FOLDERS)
    ]
    folders += named + [d for folder in named for d in sorted(folder.iterdir()) if d.is_dir()]
    files = [f for folder in dict.fromkeys(folders) for f in folder.glob("*.rhd")]
    fits = []
    for group in rhd_recordings(files):
        began = rhd_started(group[0]["path"])
        if began is None:
            continue
        seconds = sum(f["n_samples"] for f in group) / group[0]["header"]["fs"]
        after = (started - began).total_seconds()
        outside = max(-after, after - seconds, 0.0)
        if outside <= CLOCK_SLACK_S:
            fits.append((outside, group[0]["path"]))
    return min(fits, key=lambda fit: fit[0], default=(0.0, None))[1]


def rhd_near(path) -> Path:
    """The ``.rhd`` file or folder of them that ``path`` leads to.

    A ``.rhd`` file or a folder holding some is itself. Any other folder
    gives the first folder with ``.rhd`` files up to ``NEAR_DEPTH`` folders
    inside it (a session folder); any other file (the session's ``.mesc``)
    the same from its own folder, then from the folder above. ``path`` when
    none is found.
    """
    path = Path(path)
    if path.suffix.lower() == ".rhd":
        return path
    starts = [path] if path.is_dir() else [path.parent, path.parent.parent]
    for start in starts:
        for depth in range(NEAR_DEPTH + 1):
            found = sorted(start.glob("*/" * depth + "*.rhd"))
            if found:
                return found[0].parent
    return path


class IntanArray(ReductionMixin, LazyArray):
    """One Intan RHD2000 recording as (T, C, 1, 1, 1), float32.

    T is the samples at the amplifier rate (``fs``). C is every channel
    sampled once per timestamp: the amplifier channels in microvolts, the
    board ADC inputs in volts, then one channel of 0 and 1 per enabled digital
    input; ``channel_names``, ``channel_units`` and ``channel_kinds`` name
    them. Auxiliary inputs (a quarter of the rate), the supply voltage and
    the temperature sensors are not read.

    A file opens the recording it is part of, with every file of the same
    folder its timestamps continue into; a folder opens its first recording.
    """

    # a whole recording, under the imaging formats: a folder holding both opens the imaging
    PRIORITY = 55

    def __init__(self, filenames: Path | str | list):
        named = (
            [Path(filenames)]
            if isinstance(filenames, (str, Path))
            else [Path(f) for f in filenames]
        )
        one = named[0] if len(named) == 1 else None
        if one is not None and one.is_dir():
            candidates = list(one.glob("*.rhd"))
        elif one is not None:
            candidates = list(one.parent.glob("*.rhd"))
        else:
            candidates = named
        recordings = rhd_recordings(candidates)
        if not recordings:
            raise FileNotFoundError(f"no .rhd file in {filenames}")
        if one is not None and one.is_file():
            files = next(r for r in recordings if any(f["path"] == one for f in r))
        else:
            files = recordings[0]
            if len(recordings) > 1:
                logger.info(
                    f"{len(recordings)} recordings; opening the one that starts with "
                    f"{files[0]['path'].name}. Open a file to see another: "
                    f"{', '.join(r[0]['path'].name for r in recordings[1:])}"
                )
        self._files = files
        self.filenames = [f["path"] for f in files]
        self._header = files[0]["header"]
        # the first sample of each file on T, and the end of the last
        self._edges = np.cumsum([0, *(f["n_samples"] for f in files)])
        # one (kind, row of its block field or bit of the digital word) per index of C
        self._columns = []
        for kind in CHANNEL_KINDS:
            of_kind = [c for c in self._header["channels"] if c["kind"] == kind]
            self._columns += [
                (kind, c["native_order"] if kind == "digital_in" else row, c)
                for row, c in enumerate(of_kind)
            ]
        self._metadata = self._build_metadata()

    def _build_metadata(self) -> dict:
        header = self._header
        nt, nc, nz, ny, nx = self._shape5d()
        vendor = {
            k: v for k, v in header.items() if k not in ("fs", "block", "offset")
        }
        vendor["first_timestamp"] = self._files[0]["first"]
        started = rhd_started(self.filenames[0])
        if started is not None:
            vendor["started"] = started.isoformat()
        return {
            "fs": header["fs"],
            "num_timepoints": nt,
            "num_color_channels": nc,
            "num_zplanes": nz,
            "Ly": ny,
            "Lx": nx,
            "dtype": "float32",
            "channel_names": [c["custom_name"] for _, _, c in self._columns],
            "channel_units": [CHANNEL_UNITS[kind] for kind, _, _ in self._columns],
            "channel_kinds": [kind for kind, _, _ in self._columns],
            "file_paths": [str(p) for p in self.filenames],
            "frames_per_file": [f["n_samples"] for f in self._files],
            "intan": vendor,
        }

    @classmethod
    def can_open(cls, file: Path | str) -> bool:
        p = Path(file)
        if not (p.is_file() and p.suffix.lower() == ".rhd"):
            return False
        with p.open("rb") as f:
            return f.read(4) == struct.pack("<I", MAGIC)

    def _shape5d(self) -> tuple[int, int, int, int, int]:
        return (int(self._edges[-1]), len(self._columns), 1, 1, 1)

    @property
    def dtype(self):
        return np.dtype("float32")

    def __len__(self) -> int:
        return self.nt

    @property
    def source_path(self) -> Path:
        # the first file re-opens this recording; the folder would open its first one
        return self.filenames[0]

    def _read(self, samples: range, columns) -> np.ndarray:
        """The samples of an ascending range as ``(len(samples), len(columns))``, file by file."""
        out = np.empty((len(samples), len(columns)), np.float32)
        n = self._header["samples_per_block"]
        step = samples.step
        for file, start, stop in zip(self._files, self._edges[:-1], self._edges[1:]):
            # the positions of the range that fall in this file
            i0 = max(0, -(-(int(start) - samples.start) // step))
            i1 = min(len(samples), -(-(int(stop) - samples.start) // step))
            if i0 >= i1:
                continue
            local = range(samples[i0] - int(start), samples[i1 - 1] - int(start) + 1, step)
            b0 = local.start // n
            blocks = file["blocks"][b0 : local[-1] // n + 1]
            within = slice(local.start - b0 * n, local[-1] - b0 * n + 1, step)
            for j, column in enumerate(columns):
                kind, row, _ = self._columns[column]
                if kind == "digital_in":
                    out[i0:i1, j] = (blocks["digital_in"].reshape(-1)[within] >> row) & 1
                    continue
                raw = blocks[kind][:, row].reshape(-1)[within].astype(np.float32)
                if kind == "amplifier":
                    out[i0:i1, j] = (raw - 32768) * AMPLIFIER_UV
                else:
                    volts, zero = ADC_VOLTS.get(self._header["board_mode"], ADC_VOLTS[0])
                    out[i0:i1, j] = (raw - zero) * volts
        return out

    def __getitem__(self, key):
        key = _normalize_key(key, 5)
        if len(key) > 5:
            raise IndexError(
                f"too many indices for array: array is 5-dimensional, but {len(key)} were indexed"
            )
        key = key + (slice(None),) * (5 - len(key))
        t_key, c_key = key[0], key[1]
        columns = np.atleast_1d(np.arange(self.nc)[c_key])
        if isinstance(t_key, slice):
            samples = range(self.nt)[t_key]
        elif isinstance(t_key, (int, np.integer)):
            t = range(self.nt)[t_key]
            samples = range(t, t + 1)
        else:
            samples = np.asarray(t_key)
            samples = np.where(samples < 0, samples + self.nt, samples)
        if len(samples) == 0:
            out = np.empty((0, len(columns)), np.float32)
        elif isinstance(samples, range) and samples.step > 0:
            out = self._read(samples, columns)
        elif isinstance(samples, range):
            out = self._read(samples[::-1], columns)[::-1]
        else:
            # scattered samples: the span that covers them, then the ones asked for
            low, high = int(samples.min()), int(samples.max())
            if low < 0 or high >= self.nt:
                raise IndexError(f"index out of bounds for axis 0 with size {self.nt}")
            out = self._read(range(low, high + 1), columns)[samples - low]
        drop = tuple(
            0 if isinstance(k, (int, np.integer)) else slice(None) for k in (t_key, c_key)
        )
        return out[:, :, None, None, None][drop + key[2:]]

    def __array__(self, dtype=None, copy=None):
        data = np.asarray(self[0, 0, 0])
        return data if dtype is None else data.astype(dtype)

    @property
    def reader_kwargs(self) -> dict:
        return {}

    def close(self):
        # the maps close when their last view is collected; a read after this raises
        self._files = None

    def _imwrite(
        self,
        outpath: Path | str,
        overwrite=False,
        target_chunk_mb=50,
        ext=".zarr",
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


register_array_class(IntanArray)
