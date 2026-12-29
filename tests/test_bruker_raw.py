"""BrukerRawArray: PrairieView CYCLE_*_RAWDATA_* files, 16-bit as stored, 13-bit decoded the way lab4.convert.bruker does."""

from __future__ import annotations

import numpy as np
import pytest
from mbo_utilities import imread
from mbo_utilities.arrays import BrukerRawArray
from mbo_utilities.arrays.bruker import OFFSET_RAW, _decode_raw

SAMPLES_PER_PIXEL = 3


def write_xml(
    folder, nt, nz, ny, nx, channels, bit_depth=13, samples_per_pixel=SAMPLES_PER_PIXEL
):
    """A PrairieView scan XML: one T-series sequence for one plane, else one sequence per volume."""
    files = "".join(
        f'<File channel="{i + 1}" channelName="{name}"/>'
        for i, name in enumerate(channels)
    )
    state = '<PVStateShard><PVStateValue key="framePeriod" value="0.1"/></PVStateShard>'
    frame = f"<Frame>{files}{state}</Frame>"
    if nz == 1:
        sequences = f'<Sequence type="TSeries Timed Element">{frame * nt}</Sequence>'
    else:
        sequences = (
            f'<Sequence type="TSeries ZSeries Element">{frame * nz}</Sequence>' * nt
        )
    voltage = '<Sequence type="TSeries Voltage Output Experiment"><Frame/></Sequence>'
    state_bit_depth = (
        ""
        if bit_depth is None
        else f'<PVStateValue key="bitDepth" value="{bit_depth}"/>'
    )
    (folder / f"{folder.name}.xml").write_text(
        '<PVScan version="6.0"><PVStateShard>'
        f'<PVStateValue key="linesPerFrame" value="{ny}"/>'
        f'<PVStateValue key="pixelsPerLine" value="{nx}"/>'
        f"{state_bit_depth}"
        f'<PVStateValue key="samplesPerPixel" value="{samples_per_pixel}"/>'
        '<PVStateValue key="micronsPerPixel"><IndexedValue index="XAxis" value="0.269"/>'
        '<IndexedValue index="YAxis" value="0.27"/></PVStateValue>'
        f"</PVStateShard>{voltage}{sequences}</PVScan>"
    )


def encode(pixels, rng, reverse_odd_lines):
    """
    Raw samples for pixels (planes, Y, X, C): three samples a pixel averaging to it, one of them sometimes below
    the offset (dropped); pixels of 0 get only samples below the offset.
    """
    if reverse_odd_lines:
        pixels = pixels.copy()
        pixels[:, 1::2] = pixels[:, 1::2, ::-1]
    samples = (
        np.repeat(pixels[..., None, :], SAMPLES_PER_PIXEL, axis=-2).astype(np.int64)
        + OFFSET_RAW
    )
    dropped = rng.random(pixels.shape) < 0.3
    samples[..., 2, :] = np.where(
        dropped, rng.integers(0, OFFSET_RAW, pixels.shape), samples[..., 2, :]
    )
    samples[np.broadcast_to((pixels == 0)[..., None, :], samples.shape)] = 5
    return samples.astype(np.uint16)


@pytest.fixture
def recording(tmp_path):
    """A 2-plane, 2-channel bidirectional recording, its stream split mid-frame across three files."""
    rng = np.random.default_rng(0)
    nt, nz, ny, nx, nc = 5, 2, 8, 12, 2
    yy, xx = np.mgrid[:ny, :nx]
    # smooth rows, so the odd-line check sees a reversed scan
    pixels = (100 + 40 * xx + 3 * yy)[None, :, :, None] * np.arange(
        1, nt * nz * nc + 1
    ).reshape(nt * nz, 1, 1, nc)
    pixels = pixels.astype(np.uint16)
    pixels[1, 0, 0, 0] = 0
    folder = tmp_path / "session04-004"
    folder.mkdir()
    write_xml(folder, nt, nz, ny, nx, ["Ch1", "Ch2"])
    stream = encode(pixels, rng, reverse_odd_lines=True).tobytes()
    cuts = [0, 1001, 2 * len(stream) // 3 + 7, len(stream)]
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        (folder / f"CYCLE_000001_RAWDATA_{i:06d}").write_bytes(stream[a:b])
    (folder / "session04-004.env").write_text("")
    # (T, Z, Y, X, C) -> (T, C, Z, Y, X)
    expected = pixels.reshape(nt, nz, ny, nx, nc).transpose(0, 4, 1, 2, 3)
    return folder, expected


def test_the_folder_its_xml_and_a_raw_file_open_as_bruker_raw(recording):
    folder, _ = recording
    for path in (
        folder,
        folder / f"{folder.name}.xml",
        folder / "CYCLE_000001_RAWDATA_000001",
    ):
        assert BrukerRawArray.can_open(path)
        assert isinstance(imread(path), BrukerRawArray)
    assert not BrukerRawArray.can_open(folder / f"{folder.name}.env")
    assert not BrukerRawArray.can_open(folder.parent)


def test_frames_decode_to_the_pixels_recorded(recording):
    folder, expected = recording
    arr = imread(folder)
    assert arr.shape == expected.shape
    assert arr.dtype == np.uint16
    np.testing.assert_array_equal(arr[:], expected)
    np.testing.assert_array_equal(arr[3, 1, 0], expected[3, 1, 0])
    np.testing.assert_array_equal(arr[::2, :, 1, 2:5], expected[::2, :, 1, 2:5])
    np.testing.assert_array_equal(arr[-1], expected[-1])
    assert arr[0, 0, 1, 0, 0] == 0
    md = arr.metadata
    assert (md["dx"], md["dy"], md["fs"], md["channel_names"]) == (
        0.269,
        0.27,
        5.0,
        ["Ch1", "Ch2"],
    )
    assert md["bidirectional_flipped"]


def test_a_scan_stored_corrected_is_not_flipped(tmp_path):
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:16, :20]
    pixels = np.repeat((500 + 30 * xx + yy)[None, :, :, None], 4, axis=0).astype(
        np.uint16
    )
    folder = tmp_path / "corrected"
    folder.mkdir()
    write_xml(folder, 4, 1, 16, 20, ["Ch2"])
    (folder / "CYCLE_000001_RAWDATA_000000").write_bytes(
        encode(pixels, rng, reverse_odd_lines=False).tobytes()
    )
    arr = imread(folder)
    assert not arr.metadata["bidirectional_flipped"]
    np.testing.assert_array_equal(arr[:, 0, 0], pixels[..., 0])


def test_an_xml_without_bit_depth_reads_on_the_offset(recording):
    folder, expected = recording
    nt, nc, nz, ny, nx = expected.shape
    write_xml(folder, nt, nz, ny, nx, ["Ch1", "Ch2"], bit_depth=None)
    arr = imread(folder)
    assert arr.metadata["bit_depth"] == 13
    np.testing.assert_array_equal(arr[:], expected)


def test_frames_the_raw_files_lack_are_left_out(recording):
    folder, expected = recording
    last = folder / "CYCLE_000001_RAWDATA_000002"
    nbytes_plane = 8 * 12 * SAMPLES_PER_PIXEL * 2 * 2
    last.write_bytes(last.read_bytes()[: -(3 * nbytes_plane)])
    arr = imread(folder)
    assert arr.nt == expected.shape[0] - 2
    np.testing.assert_array_equal(arr[:], expected[:-2])


def test_a_pixel_is_the_floor_of_its_samples_above_the_offset():
    samples = np.array(
        [
            [OFFSET_RAW + 1, OFFSET_RAW + 2, 7],
            [3, 4, 5],
            [OFFSET_RAW, OFFSET_RAW, OFFSET_RAW + 1],
        ]
    )
    assert _decode_raw(
        samples.reshape(1, 3, 3, 1).astype(np.uint16)
    ).ravel().tolist() == [1, 0, 0]


def test_a_16_bit_recording_reads_as_stored(tmp_path):
    pixels = np.random.default_rng(2).integers(
        0, 65535, (4, 16, 20, 1), dtype=np.uint16
    )
    pixels[:, :, :5] = 0
    folder = tmp_path / "prairieview6"
    folder.mkdir()
    write_xml(folder, 4, 1, 16, 20, ["Green"], bit_depth=16, samples_per_pixel=1)
    (folder / "CYCLE_000001_RAWDATA_000000").write_bytes(pixels.tobytes())
    arr = imread(folder)
    np.testing.assert_array_equal(arr[:, 0, 0], pixels[..., 0])
    assert arr.metadata["bit_depth"] == 16


@pytest.mark.parametrize("bit_depth, samples_per_pixel", [(16, 3), (14, 1)])
def test_an_unknown_raw_layout_is_refused(tmp_path, bit_depth, samples_per_pixel):
    folder = tmp_path / "unknown"
    folder.mkdir()
    write_xml(folder, 2, 1, 4, 4, ["Green"], bit_depth, samples_per_pixel)
    (folder / "CYCLE_000001_RAWDATA_000000").write_bytes(
        np.zeros(2 * 4 * 4 * samples_per_pixel, np.uint16).tobytes()
    )
    with pytest.raises(ValueError, match=f"bitDepth {bit_depth} with samplesPerPixel"):
        BrukerRawArray(folder)
