"""IntanArray on small genuine ``.rhd`` files: units, channel order, recordings that span files, 5D indexing and save-as."""

import logging
from datetime import datetime

import h5py
import numpy as np
import pytest
import zarr

import mbo_utilities as mbo
from mbo_utilities.arrays.intan import (
    IntanArray,
    find_intan,
    intan_clock,
    read_rhd_header,
    rhd_recordings,
    rhd_started,
)

from tests.intan_rhd import write_rhd

FS = 20000.0
N_BLOCKS = 40


def _counts(n_samples: int, seed: int = 0):
    """Three amplifier channels, two ADC inputs and a digital word with a 1 kHz and a 100 Hz square wave on bits 0 and 3."""
    rng = np.random.default_rng(seed)
    amplifier = rng.integers(30000, 35000, (3, n_samples)).astype(np.uint16)
    adc = rng.integers(0, 65535, (2, n_samples)).astype(np.uint16)
    t = np.arange(n_samples)
    digital = ((t // 10) % 2 + ((t // 100) % 2) * 8).astype(np.uint16)
    return amplifier, adc, digital


@pytest.fixture
def recording(tmp_path):
    """One file of format 3.3: ``(path, amplifier, adc, digital)``."""
    amplifier, adc, digital = _counts(128 * N_BLOCKS)
    path = tmp_path / "mouse_261207_163359.rhd"
    write_rhd(path, amplifier, digital, adc, fs=FS, digital_bits=(0, 3), names=["EEG", "EMG1", "EMG2"])
    return path, amplifier, adc, digital


@pytest.fixture
def split(tmp_path):
    """A recording the software split into two files, then a second recording: ``(folder, amplifier of the first)``."""
    amplifier, _, digital = _counts(128 * N_BLOCKS)
    half = 128 * N_BLOCKS // 2
    folder = tmp_path / "session"
    folder.mkdir()
    write_rhd(folder / "s_261207_100000.rhd", amplifier[:, :half], digital[:half], fs=FS)
    write_rhd(folder / "s_261207_100100.rhd", amplifier[:, half:], digital[half:], fs=FS, first=half)
    write_rhd(folder / "s_261207_110000.rhd", amplifier[:, :256], digital[:256], fs=FS)
    return folder, amplifier


def test_channels_are_in_physical_units(recording):
    path, amplifier, adc, digital = recording
    arr = mbo.imread(path)
    assert isinstance(arr, IntanArray)
    assert arr.shape == (128 * N_BLOCKS, 7, 1, 1, 1) and arr.dtype == np.float32
    assert arr.fs == FS
    md = arr.metadata
    assert md["channel_names"] == ["EEG", "EMG1", "EMG2", "ANALOG-IN-0", "ANALOG-IN-1", "DIGITAL-IN-00", "DIGITAL-IN-03"]
    assert md["channel_units"] == ["uV"] * 3 + ["V"] * 2 + ["", ""]
    assert md["channel_kinds"] == ["amplifier"] * 3 + ["adc"] * 2 + ["digital_in"] * 2
    data = arr[:][:, :, 0, 0, 0]
    np.testing.assert_allclose(data[:, :3], (amplifier.T.astype(np.float64) - 32768) * 0.195, rtol=1e-6)
    np.testing.assert_allclose(data[:, 3:5], adc.T * 50.354e-6, rtol=1e-6)
    assert np.array_equal(data[:, 5], digital & 1)
    assert np.array_equal(data[:, 6], (digital >> 3) & 1)


def test_header_lands_in_the_vendor_namespace(recording):
    path, *_ = recording
    intan = mbo.imread(path).metadata["intan"]
    assert intan["version"] == "3.3" and intan["notes"] == ["first note", "", ""]
    assert intan["notch_filter_hz"] == 60 and intan["first_timestamp"] == 0
    assert intan["started"] == "2026-12-07T16:33:59"
    # the switched-off amplifier channel and the switched-off port are not listed
    assert [c["name"] for c in intan["channels"] if c["kind"] == "amplifier"] == ["A-000", "A-001", "A-002"]
    assert sorted({c["kind"] for c in intan["channels"]}) == ["adc", "amplifier", "aux", "digital_in", "supply"]


def test_board_mode_scales_the_adc(tmp_path):
    amplifier, adc, _ = _counts(128)
    path = tmp_path / "a.rhd"
    write_rhd(path, amplifier, adc=adc, board_mode=13)
    np.testing.assert_allclose(
        IntanArray(path)[:, 3:5, 0, 0, 0], (adc.T.astype(np.float64) - 32768) * 312.5e-6, rtol=1e-5
    )


def test_format_1_has_blocks_of_60(tmp_path):
    amplifier, _, digital = _counts(60 * 7)
    path = tmp_path / "old_240705_164723.rhd"
    write_rhd(path, amplifier, digital, fs=FS, version=(1, 5), digital_bits=(0,))
    arr = IntanArray(path)
    assert arr.shape == (420, 4, 1, 1, 1)
    assert arr.metadata["intan"]["version"] == "1.5" and arr.metadata["intan"]["samples_per_block"] == 60
    np.testing.assert_allclose(arr[:, :3, 0, 0, 0], (amplifier.T.astype(np.float64) - 32768) * 0.195, rtol=1e-6)
    assert np.array_equal(arr[:, 3, 0, 0, 0], digital & 1)


def test_files_whose_timestamps_continue_are_one_recording(split, caplog, monkeypatch):
    folder, amplifier = split
    assert [len(r) for r in rhd_recordings(folder.glob("*.rhd"))] == [2, 1]
    monkeypatch.setattr(logging.getLogger("mbo.reader"), "propagate", True)
    with caplog.at_level(logging.INFO, logger="mbo.reader"):
        arr = mbo.imread(folder)
    # the second file is part of the recording opened, the third is another recording
    assert "holds 2 recordings" in caplog.text and "s_261207_110000.rhd" in caplog.text
    assert "s_261207_100100.rhd" not in caplog.text
    assert arr.nt == amplifier.shape[1]
    assert arr.metadata["frames_per_file"] == [128 * N_BLOCKS // 2] * 2
    np.testing.assert_allclose(arr[:, 0, 0, 0, 0], (amplifier[0].astype(np.float64) - 32768) * 0.195, rtol=1e-6)
    # either file of the first recording opens all of it, and the first file opens it again
    assert mbo.imread(folder / "s_261207_100100.rhd").nt == arr.nt
    assert arr.source_path == folder / "s_261207_100000.rhd"
    assert mbo.imread(folder / "s_261207_110000.rhd").nt == 256


def test_a_folder_with_a_movie_opens_the_movie(split):
    folder, _ = split
    with h5py.File(folder / "zz_movie.h5", "w") as f:
        movie = f.create_dataset("imaging", data=np.zeros((4, 1, 8, 8, 1), np.int16))
        for i, label in enumerate("tzyxc"):
            movie.dims[i].label = label
        movie.attrs["imaging_system"] = "bruker"
    assert type(mbo.imread(folder)).__name__ == "BrukerArray"
    assert isinstance(mbo.imread(folder / "s_261207_100000.rhd"), IntanArray)


def test_only_a_file_with_the_magic_number_is_claimed(tmp_path):
    (tmp_path / "notes.rhd").write_bytes(b"not an intan file")
    assert not IntanArray.can_open(tmp_path / "notes.rhd")
    assert not IntanArray.can_open(tmp_path)
    with pytest.raises(ValueError, match="not an Intan"):
        IntanArray(tmp_path / "notes.rhd")


def test_the_recording_running_when_a_scan_started_is_found_beside_it(tmp_path):
    amplifier, _, _ = _counts(128 * N_BLOCKS)
    scan = tmp_path / "imaging" / "scan.mesc"
    scan.parent.mkdir()
    for name in ("s_261207_100000", "s_261207_110000"):
        (tmp_path / "Intan" / name).mkdir(parents=True)
        write_rhd(tmp_path / "Intan" / name / f"{name}.rhd", amplifier, fs=FS)
    # 0.256 s of recording, and the two computers' clocks may be a minute apart
    assert find_intan(scan, datetime(2026, 12, 7, 11, 0, 30)) == tmp_path / "Intan" / "s_261207_110000" / "s_261207_110000.rhd"
    assert find_intan(scan, datetime(2026, 12, 7, 9, 59, 30)) == tmp_path / "Intan" / "s_261207_100000" / "s_261207_100000.rhd"
    assert find_intan(scan, datetime(2026, 12, 7, 10, 30, 0)) is None
    # files beside the scan are found too; a folder of another name is not looked in
    (tmp_path / "Intan").rename(tmp_path / "ephys")
    assert find_intan(scan, datetime(2026, 12, 7, 11, 0, 30)) is None
    write_rhd(tmp_path / "imaging" / "s_261207_120000.rhd", amplifier, fs=FS)
    assert find_intan(scan, datetime(2026, 12, 7, 12, 0, 0)) == tmp_path / "imaging" / "s_261207_120000.rhd"
    # a recording stopped half a minute before the next began: the scan belongs to the one it started in
    write_rhd(tmp_path / "imaging" / "s_261207_120030.rhd", amplifier, fs=FS)
    assert find_intan(scan, datetime(2026, 12, 7, 12, 0, 31)) == tmp_path / "imaging" / "s_261207_120030.rhd"


def test_a_start_time_is_read_as_the_intan_clock_showed_it():
    # MESc stamps the instant at a fixed -05:00; in July the rig's clocks are an hour ahead of that
    assert intan_clock("2024-07-05T13:36:04-05:00", "America/New_York") == datetime(2024, 7, 5, 14, 36, 4)
    assert intan_clock("2026-12-07T10:00:00-05:00", "America/New_York") == datetime(2026, 12, 7, 10, 0, 0)
    assert intan_clock("2024-07-05T14:36:04") == datetime(2024, 7, 5, 14, 36, 4)


@pytest.mark.parametrize(
    "key",
    [
        (slice(100, 4000, 7),),
        (slice(2500, 2620),),
        (slice(None, None, -640),),
        (slice(5000, 100, -3), 1),
        ([5, 3, 5119, -1],),
        (17,),
        (-1, 2),
        (slice(10, 20), slice(1, None), 0),
        (slice(10, 20), [0, 4], slice(None)),
        (slice(10, 20), 4, slice(None), 0, 0),
        (Ellipsis, 0, 0),
        (slice(0, 0),),
    ],
)
def test_indexing_matches_numpy(split, key):
    folder, _ = split
    arr = mbo.imread(folder)
    full = arr[:]
    assert full.shape == arr.shape
    assert np.array_equal(arr[key], full[key])


def test_index_out_of_range_raises(recording):
    arr = IntanArray(recording[0])
    with pytest.raises(IndexError):
        arr[arr.nt]
    with pytest.raises(IndexError):
        arr[[0, arr.nt]]
    with pytest.raises(IndexError):
        arr[0, 7]


def test_a_header_with_no_data_is_refused(tmp_path):
    amplifier, _, _ = _counts(128)
    full, bare = tmp_path / "full.rhd", tmp_path / "sub" / "info.rhd"
    bare.parent.mkdir()
    write_rhd(full, amplifier)
    bare.write_bytes(full.read_bytes()[: read_rhd_header(full)["offset"]])
    with pytest.raises(ValueError, match="no data"):
        IntanArray(bare)


def test_missing_samples_are_reported(tmp_path, caplog, monkeypatch):
    amplifier, _, _ = _counts(256)
    folder = tmp_path / "gap"
    folder.mkdir()
    write_rhd(folder / "a.rhd", amplifier)
    raw = bytearray((folder / "a.rhd").read_bytes())
    # move the second block's timestamps 500 samples on
    offset = read_rhd_header(folder / "a.rhd")["offset"]
    start = offset + (len(raw) - offset) // 2
    raw[start : start + 512] = (np.arange(128, 256) + 500).astype("<i4").tobytes()
    (folder / "a.rhd").write_bytes(raw)
    intan_logger = logging.getLogger("mbo.arrays.intan")
    monkeypatch.setattr(intan_logger, "propagate", True)
    with caplog.at_level(logging.WARNING, logger="mbo.arrays.intan"):
        IntanArray(folder)
    assert any("500 samples are missing" in r.message for r in caplog.records)


def test_started_reads_the_file_name():
    assert rhd_started("stan47_240705_164723.rhd").isoformat() == "2024-07-05T16:47:23"
    assert rhd_started("renamed.rhd") is None


def test_save_as_follows_the_selection(recording, tmp_path):
    arr = mbo.imread(recording[0])
    mbo.imwrite(arr, tmp_path / "out", ext=".zarr", channels=[1, 4, 6], timepoints=list(range(101, 2101, 2)), show_progress=False)
    back = mbo.imread(next((tmp_path / "out").glob("*.zarr")))
    assert back.shape == (1000, 3, 1, 1, 1) and back.fs == FS / 2
    assert np.array_equal(back[:], arr[100:2100:2][:, [0, 3, 5]])
    assert back.metadata["channel_names"] == ["EEG", "ANALOG-IN-0", "DIGITAL-IN-00"]
    assert back.metadata["channel_units"] == ["uV", "V", ""]
    assert back.metadata["channel_kinds"] == ["amplifier", "adc", "digital_in"]


def test_time_series_chunks_hold_many_samples(recording, tmp_path):
    arr = mbo.imread(recording[0])
    mbo.imwrite(arr, tmp_path / "z", ext=".zarr", show_progress=False)
    mbo.imwrite(arr, tmp_path / "h", ext=".h5", show_progress=False)
    stored = zarr.open(str(next((tmp_path / "z").glob("*.zarr"))), mode="r")["0"]
    assert stored.chunks == (65536, 1, 1, 1, 1) and stored.shards == (65536, 1, 1, 1, 1)
    with h5py.File(next((tmp_path / "h").glob("*.h5")), "r") as f:
        assert f["mov"].chunks == (arr.nt, 1, 1, 1, 1)
    assert np.array_equal(mbo.imread(next((tmp_path / "h").glob("*.h5")))[:], arr[:])


@pytest.mark.parametrize("ext", [".tiff", ".bin"])
def test_image_formats_refuse_a_time_series(recording, tmp_path, ext):
    with pytest.raises(ValueError, match="time series"):
        mbo.imwrite(mbo.imread(recording[0]), tmp_path / "out", ext=ext, show_progress=False)
