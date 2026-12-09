---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.0
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(file_formats)=
# File Formats

`imread()` and the GUI file dialogs are primarily designed to read [ScanImage](https://docs.scanimage.org/) TIFFs
and future raw filetypes supported at the [Miller Brain Observatory](https://millerbrainobservatory.github.io/).

The raw metadata is made [OME](https://www.openmicroscopy.org/ome-xml/) and ImageJ/Fiji compatible when writing to disk, ensuring downstream tools can interpret volumetric and multi-channel data correctly.

Additional formats are made as-needed for specific tasks, e.g. Suite2p `.bin` and `.h5` for microscope calibrations.

## Dimensions

`imread()` returns 5D **TCZYX** arrays. `.shape` is always length 5 and the
order is fixed:

| Axis | Index | Meaning             |
|------|-------|---------------------|
| T    | 0     | timepoints (frames) |
| C    | 1     | channels            |
| Z    | 2     | z-planes            |
| Y    | 3     | image rows          |
| X    | 4     | image columns       |

A typical LBM volumetric scan (1574 frames, 14 z-planes, 550×448) reports
`shape == (1574, 1, 14, 550, 448)` — one channel, fourteen z-planes.

Size-1 axes are kept, not dropped. To drop them for inspection or display,
use `arr.squeeze()` or `imread(path, squeeze=True)` — a view that still holds
the 5D array underneath for writers and the viewer.

`BinArray` is the one exception: it reports the rank you pass in
(see [BinArray](#binarray)).

## Quick Reference

| Input | Returns | `shape` | Description |
|-------|---------|---------|-------------|
| **`.tiff`** | | | |
| ↳ ScanImage raw | `LBMArray` | `(T, C, Z, Y, X)` | LBM with z-planes as channels |
| | `PiezoArray` | `(T, C, Z, Y, X)` | Piezo z-stacks, optional averaging |
| | `LBMPiezoArray` | `(T, C, Z, Y, X)` | LBM + piezo (pollen calibration) |
| | `SinglePlaneArray` | `(T, C, Z, Y, X)` (Z=1) | Single-plane time series |
| ↳ Standard/ImageJ | `TiffArray` | `(T, C, Z, Y, X)` | All TIFFs including ImageJ hyperstacks |
| **`.bin`** | `BinArray` | as-passed, e.g. `(T, Y, X)` | Suite2p binary (requires shape) |
| **`.h5`** | `H5Array` | `(T, C, Z, Y, X)` | HDF5 datasets |
| ↳ `imaging_system = bruker` dataset | `BrukerArray` | `(T, C, Z, Y, X)` | Bruker HDF5 export; axes from its dimension labels |
| ↳ `/imaging/data` + `frame_rate_hz` | `Lab4H5Array` | `(T, C, Z, Y, X)` | lab4 converter output (`python -m lab4.convert`); an AOD scan's ROIs on Z |
| ↳ `DemixingResults` group | `DemixingArray` | `(T, 3, 1, Y, X)` | masknmf demixing results; C = PMD / demixed / residual |
| ↳ `CompressionArray` group | `CompressedMovieArray` | `(T, 1, 1, Y, X)` | masknmf compressed movie (`compression.hdf5`, `results.hdf5`, `alignment.hdf5`) |
| **`.mesc`** | `MescArray` | `(T, C, Z, Y, X)` | Femtonics MESc, one measurement unit |
| **`.rhd`** | `IntanArray` | `(T, C, 1, 1, 1)` | Intan RHD2000 recording: samples by channel, no image |
| **`.zarr`** | `ZarrArray` | `(T, C, Z, Y, X)` | Zarr v3 / OME-Zarr |
| ↳ `<stem>.<stamp>.<pipeline>.zarr` results | `ResultsArray` / `Results.read` | traces, not an image | Any pipeline's results file (`mbo_utilities.results`); one reader whichever pipeline wrote it |
| **`.npy`** | `NumpyArray` | `(T, C, Z, Y, X)` | Memory-mapped numpy |
| **`np.ndarray`** | `NumpyArray` | `(T, C, Z, Y, X)` | In-memory wrapper |
| **Directory** | | | |
| ↳ `ops.npy` | `Suite2pArray` | `(T, C, Z, Y, X)` (Z=1) | Suite2p single-plane |
| ↳ `planeXX/ops.npy` | `Suite2pArray` | `(T, C, Z, Y, X)` | Suite2p volumetric |
| ↳ `planeXX.tiff` | `TiffArray` | `(T, C, Z, Y, X)` | Multi-plane TIFF volume |
| ↳ `config.json` + `results.hdf5` | `MasknmfRunArray` | `(T, 1, 1, Y, X)` | MaskNMF run folder: the registered movie, rebuilt from the recording |

### Detection Logic

```
imread(path)
│
├── np.ndarray ───────────────────────────► NumpyArray (in-memory)
├── .npy ─────────────────────────────────► NumpyArray (mmap)
├── .h5 / .hdf5
│   ├── /imaging/data + frame_rate_hz ────► Lab4H5Array
│   ├── imaging_system = bruker ──────────► BrukerArray
│   ├── DemixingResults group ────────────► DemixingArray (masknmf)
│   ├── CompressionArray group ───────────► CompressedMovieArray (masknmf)
│   └── else ─────────────────────────────► H5Array
├── .mesc ─────────────────────────────────► MescArray (one MUnit)
├── .rhd, or a folder of them ────────────► IntanArray (one recording)
├── .zarr ────────────────────────────────► ZarrArray
├── .bin (with ops.npy nearby) ───────────► Suite2pArray
├── .bin (no ops.npy) ────────────────────► BinArray (shape required)
│
├── .tif / .tiff
│   ├── ScanImage metadata?
│   │   ├── stack_type == "lbm" ──────────► LBMArray
│   │   ├── stack_type == "piezo" ────────► PiezoArray
│   │   ├── stack_type == "pollen" ───────► LBMPiezoArray
│   │   └── stack_type == "single_plane" ─► SinglePlaneArray
│   └── else ─────────────────────────────► TiffArray
│
└── Directory
    ├── *.zarr files ─────────────────────► ZarrArray
    ├── ops.npy ──────────────────────────► Suite2pArray
    ├── planeXX/ with ops.npy ────────────► Suite2pArray (volumetric)
    ├── planeXX.tiff files ───────────────► TiffArray (volumetric)
    └── ScanImage TIFFs ──────────────────► ScanImageArray subclass
```

## Array Types

(scanimage-arrays)=
### ScanImage Arrays

Returned when reading raw ScanImage TIFF files. `imread()` auto-detects the stack type:

This folder containing all `tiffs` for a single session can be passed to `imread`, as well as a single files or a list of files.

```python
import mbo_utilities as mbo

arr = mbo.imread("/path/to/raw/*.tif")
print(type(arr).__name__)  # LBMArray, PiezoArray, SinglePlaneArray, or LBMPiezoArray
print(arr.stack_type)      # 'lbm', 'piezo', 'single_plane', or 'pollen'
```

All ScanImage arrays support:

- **ROI handling**: `arr.roi = None` (stitch all), `arr.roi = 1` (specific ROI), `arr.roi = [1,2]` (multiple)
- **Phase correction**: `arr.fix_phase = True/False`
- **Metadata**: `arr.metadata["si"]` contains raw ScanImage headers
- **Axial Registration**: phase-correlation z-plane registration (see `compute_axial_shifts`)

(lbmarray)=
#### LBMArray

Light Beads Microscopy with z-planes interleaved as ScanImage channels.

```python
arr = mbo.imread("/path/to/lbm_data.tif")
print(arr.shape)    # (T, C, Z, Y, X), e.g. (1574, 1, 14, 550, 448)
print(arr.num_planes) # number of z-planes (= shape[2])
# note: dz must be user-supplied (not in ScanImage metadata for LBM)
```

(piezoarray)=
#### PiezoArray

A ScanImage stack (`hStackManager`, slow piezo or fast-z): volumes on T, slices on Z.
Volumes are counted from the pages, so an aborted run opens with what it saved.
`fs` is the volume rate and `dz` the stack's step.

```python
arr = mbo.imread("/path/to/piezo_folder")  # every file of the acquisition, in name order
print(arr.shape)             # (volumes, colors, slices, Y, X)
print(arr.frames_per_slice)  # saved frames per slice (framesPerSlice / logAverageFactor; 1 for fast-z)
arr.average_frames = True    # several frames per slice: average them (float32) instead of keeping them on T
```

Fast-z flyback frames are dropped. With several frames per slice and no
averaging, T runs volume by volume and repeat by repeat within it.

(lbmpiezoarray)=

#### LBMPiezoArray

Combined LBM + piezo, typically for pollen calibration. Piezo positions go on
T (not time, so `fs` is unset) and the LBM beamlets on Z; `dz` is the beamlet
spacing and must be supplied, the piezo step stays in `si.hStackManager`.

```python
arr = mbo.imread("/path/to/pollen_calibration.tif", average_frames=True)
print(arr.stack_type)  # 'pollen'
print(arr.shape)       # (piezo positions, colors, beamlets, Y, X)
```

(singleplanearray)=
#### SinglePlaneArray

Single-plane time series (no z-stack).

```python
arr = mbo.imread("/path/to/single_plane.tif")
print(arr.shape)  # (T, C, Z=1, Y, X)
```

(tiffarray)=
### TiffArray

Universal TIFF reader for non-ScanImage files. Automatically handles standard TIFF stacks,
ImageJ hyperstacks (interleaved TZYX), and multi-plane volumes (planeXX.tiff directories).

Whatever the file's on-disk rank, `.shape` is 5D TCZYX with singleton T/C/Z
filled in:

```python
# 2D image
arr = mbo.imread("/path/to/single_image.tif")
print(arr.shape)  # (1, 1, 1, Y, X)

# 3D time series
arr = mbo.imread("/path/to/tyx_stack.tif")
print(arr.shape)  # (T, 1, 1, Y, X)

# a plain or ImageJ stack is time unless dims says what the pages are
arr = mbo.imread("/path/to/zstack.tif", dims="ZYX")
print(arr.shape)  # (1, 1, Z, Y, X); dims="CYX" puts the pages on C

# ImageJ hyperstack (auto-detected)
arr = mbo.imread("/path/to/imagej_hyperstack.tif")
print(arr.shape)          # (T, 1, Z, Y, X)
print(arr.is_volumetric)  # True

# volumetric from directory of planeXX.tif files
vol = mbo.imread("/path/to/tiff_output/")
print(vol.shape)           # (T, 1, Z, Y, X)
print(vol.is_volumetric)   # True
```

(suite2parray)=
### Suite2pArray

Suite2p binary files with full ops.npy context.

```python
arr = mbo.imread("/path/to/suite2p/plane0")
print(arr.shape)     # (T, 1, 1, Y, X) — single plane
print(arr.raw_file)    # path to data_raw.bin
print(arr.reg_file)    # path to data.bin

arr.switch_channel(use_raw=True)  # toggle raw/registered

# volumetric (planeXX/ subdirs each with ops.npy)
vol = mbo.imread("/path/to/suite2p_output/")
print(vol.shape)  # (T, 1, Z, Y, X)
```

Note: frame count is computed from actual file size, not ops.npy (which may be stale).

(binarray)=
### BinArray

Direct binary file access when no ops.npy context is available. The user
supplies the shape explicitly, and the array reports exactly that rank as
`.shape` — it is the one array type whose `.shape` is not 5D.

```python
from mbo_utilities.arrays import BinArray

# requires explicit shape — any rank up to 5D
arr = BinArray("/path/to/data.bin", shape=(1000, 512, 512))
print(arr.shape)  # (1000, 512, 512) — exactly what you passed in
print(arr.nz)     # 1               — TCZYX sizes are still available

# read/write via memmap
arr[0] = new_frame
arr.close()
```

(brukerarray)=
### BrukerArray

A Bruker recording exported to HDF5: a dataset with the attribute
`imaging_system = "bruker"`. Its HDF5 dimension labels (`t z y x c` in the
files seen so far) decide the axes, whatever the rank. `element_size_um` gives
the pixel size of the spatial axes in their stored order (`dz` only when there
is more than one plane) and `frame_period` gives `fs`.

```python
arr = mbo.imread("/path/to/u005a04_20260915_FamfDay1_FOV1-002.h5")
arr.shape             # (29803, 1, 1, 512, 512)
arr.dx, arr.fs        # 1.102, 30.02
```

### IntanArray

An Intan RHD2000 recording (`.rhd`, formats 1.0 to 3.x). T is the samples at the amplifier rate, C the channels.

```python
arr = mbo.imread("/path/to/intan/sleep_test_261207_163359")   # a folder, or any file of the recording
arr.shape                        # (1000448, 6, 1, 1, 1), float32
arr.fs                           # 5000.0
arr.metadata["channel_names"]    # ['A-012', 'A-013', 'A-018', 'A-019', 'DIGITAL-IN-00', 'DIGITAL-IN-01']
eeg = arr[:, 0, 0, 0, 0]         # one channel, microvolts
mbo.imwrite(arr, "out", ext=".zarr", channels=[1, 5])   # .zarr, .h5 or .npy
```

| channels on C | unit | `channel_kinds` |
|---|---|---|
| amplifier | µV | `amplifier` |
| board ADC inputs | V | `adc` |
| digital inputs, one per enabled input | 0 / 1 | `digital_in` |

- the software starts a new file every few minutes: files of one folder whose timestamps continue are one recording
- a folder with several recordings opens the first; open a file to get the recording it is part of
- auxiliary inputs, supply voltage and temperature are not read; the header is under `metadata["intan"]`

(lab4h5array)=
### Lab4H5Array

The standardized H5 every lab4 converter (`aod`, `bruker`, `mini2p`, `slm`)
writes: one recording per file, `/imaging/data` stored `(T, Z, Y, X, C)`, or
`(T, R, Y, X, C)` for an AOD scan, whose ROIs land on Z as in `MescArray`.
HDF5 dimension labels win when the writer set them. The `/imaging` group's
`frame_rate_hz`, `pixel_size_um` and `z_step_um` give `fs`, `dx`/`dy` and
`dz`; `channel_names`, `start_time` and the parsed `device_specifics` are kept
as they are. A `z_step_um` of 0 and an empty `start_time` are placeholders and
are dropped.

lab4 writes each pipeline run beside the recording as
`<params uuid>/<pipeline>/plane<N>/`. The newest suite2p run there (suite2p
1.0's split `settings.npy` / `reg_outputs.npy` / `detect_outputs.npy`, or a
classic `ops.npy`) gives `arr.motion_correction` (its rigid shifts) and
`arr.results` (its ROIs, traces and images), so the viewer shows both with the
recording.

```python
arr = mbo.imread("/path/to/MSession_0_MUnit_3.h5")
arr.shape                   # (T, C, R, Y, X)
arr.slider_dim_labels       # ("Timepoint", "ROI")
arr.metadata["device_specifics"]["modality_name"]   # "chessboard"
```

(h5array)=
### H5Array

HDF5 datasets with auto-detection of common dataset names. Reads from
`/mov` by default — same name `mbo.imwrite(..., ext=".h5")` writes to —
falling back to `/data` or the first available dataset.

```python
arr = mbo.imread("/path/to/data.h5")
print(arr.dataset_name)  # 'mov', 'data', or first available
print(arr.shape)       # (T, C, Z, Y, X)

# specify dataset explicitly
arr = mbo.imread("/path/to/data.h5", dataset="imaging_data")
```

On write, the dataset rank follows the channel count: one channel gives a 4D
`TZYX` dataset, two or more give 5D `TCZYX`. Either is read back as the
canonical 5D shape, and the dataset carries a `dims` attribute recording which
it is.

(demixingarray)=
### DemixingArray

An hdf5 with a `DemixingResults` group: what masknmf's demixing exports, either
`results.hdf5` in a MaskNMF run folder, `demixing_results.hdf5` from an older
MaskNMF run (one per `zplaneNN/`) or `<channel>_<pass>_demixing.hdf5` from a
glutamate/calcium spine run. The file
holds factors rather than pixels, so C selects which reconstruction to
render: `0` the PMD movie (`u v`), `1` the demixed signals (`a c`), `2` the
residual. Frames are rebuilt from the factors on first read: with numpy on
the cpu, or with masknmf when the compute-GPU policy selects a CUDA device.

```python
arr = mbo.imread("run/calcium_spine_demixing.hdf5")
print(arr.shape)        # (T, 3, 1, Y, X)
arr.num_rois            # number of demixed components
arr.roi_labels          # class name per ROI, "-" when the file has none
arr.traces              # c as (T, num_rois)
arr.footprint(k)        # ROI k's footprint as a (Y, X) image

# every result file of the run: one per channel and pass, or one per plane
from mbo_utilities.arrays import list_demixing_results
for entry in list_demixing_results("run/calcium_spine_demixing.hdf5"):
    print(entry["label"], entry["channel"], entry["num_rois"])
```

`fs` comes from the `mbo_provenance` attribute older MaskNMF runs stamp;
files from other runs report no rate. `mbo <file>` opens these in masknmf's
own viewers rather than the Studio viewer (see the GUI guide).

(compressedmoviearray)=
### CompressedMovieArray

An hdf5 with a `CompressionArray` group: a movie masknmf compressed, stored as
factors. A MaskNMF run folder's `results.hdf5` holds the denoised,
registered movie, and its `alignment.hdf5` the copy registration estimated
its shifts on (Denoise before registration). Frames are rebuilt with numpy on read, in the units of the
movie that was compressed (the stored mean and noise scale are added back). A
file that also holds a `DemixingResults` group opens as a `DemixingArray`.

```python
arr = mbo.imread("plane01/compression.hdf5")
print(arr.shape)        # (T, 1, 1, Y, X)
frame = arr[100, 0, 0]  # (Y, X) float32
```

(masknmfrunarray)=
### MasknmfRunArray

A MaskNMF run folder, `<yyyymmddTHHMMSS>_masknmf_zplaneNN[_tp...]/` with
`config.json` and `results.hdf5` (AGENTS.md §7.4), opens as its registered
movie. No movie is stored: `config.json` records the recording, its reader
kwargs and read features (scan phase, invert deflection, frame average), the
plane, channel and frames, and the stored shifts are replayed on it with
masknmf. A run made with Invert Deflection replays them on the recording as
it was and inverts the result, the order the run registered in.

```python
run = "out/20261007T183740_masknmf_zplane01"
arr = mbo.imread(run)
print(arr.shape)          # (T, 1, 1, Y, X), registered
arr.raw[100]              # (Y, X) frame of the recording as the run read it
arr.motion_correction     # the shifts as Y and X traces in px
arr.results               # the run's results file, when demixing ran

# the shifts replayed on the alignment copy instead of the recording
from mbo_utilities.arrays import MasknmfRunArray
pmd = MasknmfRunArray(run, on_alignment_copy=True)
```

(mescarray)=
### MescArray

Femtonics MESc acquisitions. A `.mesc` file is an HDF5 container holding one
or more sessions (`MSession_N`), each holding one or more **measurement units**
(`MUnit_M`). A MUnit is one scan — one thing the operator ran at the scope: a
z-stack, a ribbon time series, a snapshot. They are unrelated recordings with
different shapes, so `MescArray` opens exactly one.

```python
import mbo_utilities as mbo
from mbo_utilities.arrays import list_mesc_units

# what's in the file? (headers only, no pixel data)
for u in list_mesc_units("scan.mesc"):
    print(u["index"], u["munit"], u["modality_name"], u["shape"])

arr = mbo.imread("scan.mesc", unit=2)          # by index
arr = mbo.imread("scan.mesc", unit="MUnit_2")  # or by key
```

From the CLI, `mbo info scan.mesc` prints the unit table and
`mbo scan.mesc --unit 2` opens one directly. Without `--unit`, the viewer
opens the first AOD scan (line scan, chessboard or ribbon), or the first unit
when there is none.

Once the viewer is up, the **MESc** tab (the first tab for a `.mesc`) lists
every unit; clicking a row switches to it in place, re-deriving the sliders
each time (a z-stack scrolls Z, a ribbon scrolls time and ROI, a reference
snapshot scrolls nothing). Units stay open behind the tab, so switching back
is instant.

#### Layout

`MethodType` decides what axis 0 of `Channel_N` means and how the scanned
sub-regions are packed into the raw page. `MescArray` unpacks all of them into
canonical `(T, C, Z, Y, X)`:

| `MethodType` | raw `Channel_N` | reported shape |
|---|---|---|
| 1 timeseries | `(T, Y, X)` | `(T, C, 1, Y, X)` |
| 2 zstack | `(Z, Y, X)` | `(1, C, Z, Y, X)` |
| 6 linescan | `(1, T*n_lines, X)` | `(T, C, R, n_lines, width)` |
| 7 multiline | `(1, T*n_lines, X)` | `(T, C, R, n_lines, width)` |
| 8 chessboard | `(T, Y, R*X)` | `(T, C, R, Y, X)` |
| 9 / 10 ribbon | `(T, Y, X)` | `(T, C, R, Y, X)` |

The AOD ROI index `R` sits on the `Z` axis. Those ROIs are arbitrarily placed
patches in 3D — not evenly spaced, not necessarily monotonic in z — so this is
a slot, not a depth series: `dz` stays `None` and the real geometry lives in
metadata. Check `metadata["mesc_z_axis_meaning"]` (`"roi_index"`, `"depth"` or
`"none"`) rather than inferring it from the modality.

#### Multi-ROI

Units with several ROIs use the same ROI interface as ScanImage mROI data:

```python
arr = mbo.imread("scan.mesc", unit=2)
arr.roi = None   # default: every ROI on the Z axis, one array
arr.roi = 2      # just ROI 2 -> Z collapses to 1
arr.roi = 0      # split: per-ROI viewer subplots, one roiNN/ dir per ROI on write
```

Ribbon and linescan ROIs differ in size and are zero-padded to the largest.
`metadata["mesc_roi_extents"]` records where each ROI's valid region lands, so
padding is distinguishable from genuinely dark pixels.

In the viewer every non-spatial axis is a slider, ROIs included — one image,
not a row of subplots. A unit with timepoints, channels *and* ROIs gets three
sliders, labelled with the axis names the array reports.

#### MESc-specific metadata

| Key | Meaning |
|---|---|
| `mesc_unit` / `mesc_units_in_file` | which MUnit this array reads, and how many the file holds |
| `mesc_modality` / `mesc_modality_name` | raw `MethodType` and its name |
| `mesc_layout` | how the page was unpacked (`zstack`/`tiled`/`boxes`/`packed`/`frames`) |
| `mesc_z_axis_meaning` | `"roi_index"`, `"depth"`, or `"none"` |
| `mesc_centroids` / `mesc_rotations` | per-ROI 3D centroid and orientation |
| `mesc_roi_extents` | per-ROI valid region inside the padded frame |
| `mesc_sync_frame` / `mesc_start_frame` | detected sync frame, and the crop actually applied — both in timepoints |
| `mesc_sync_frame_raw` | the same sync event as a raw scanner-frame index (`TStepInMs` units) |
| `mesc_light_paths` / `mesc_dichroic` | interleaved light paths per scanner frame, and whether switching is on |
| `mesc_raw_frame_rate` | scanner frame rate, `1000 / TStepInMs`, before the light-path split |
| `mesc_rtmc` | labels of the real-time motion-correction curves the unit carries (`X total`, `X intercycle`, `Z total layer 3`); `arr.rtmc` holds them in µm, `arr.motion_correction` the applied totals as the `MotionCorrection` every reader shares (the viewer's Traces tab draws it under the trace behind `MC`) |
| `mesc_background_unit` / `mesc_rtmc_unit` | keys of the snapshot the ROIs were drawn on (`BackgroundImagePath`) and of the real-time motion-correction stream MEScan watched (`MotionCorrectionImagePath`); `None` when the scan links none. `mbo.imread(path, unit=md["mesc_rtmc_unit"])` opens the stream |

#### Frame rate and dichroic switching

`fs` always describes the timepoints the array reports, not the rate the
scanner ran at. With dichroic light-path switching (`MethodType` 7) each path
receives every other raw frame, so one timepoint spans two scanner frames and
`fs` is halved accordingly — `num_timepoints / fs` gives the real duration
either way. The scanner's own rate stays available as `mesc_raw_frame_rate`.

The same conversion applies to alignment: `TStepInMs` ticks once per raw
frame, so a sync edge is found at a raw index (`mesc_sync_frame_raw`) and then
divided down into timepoints (`mesc_sync_frame`) before it is used as a crop.
An explicit `start_frame=` is always in timepoints.

#### Alignment and correction

Nothing is cropped or corrected by default — the array shows what is on disk.

```python
# crop to the sync curve's edge (reported in metadata either way)
arr = mbo.imread("scan.mesc", unit=2, sync_key="DiI2", sync_edge="falling")

# or drop a fixed number of leading timepoints
arr = mbo.imread("scan.mesc", unit=2, start_frame=12)
```

Bidirectional scan-phase correction is wired up but disabled; toggle it with
`arr.fix_phase = True` or from the viewer's scan-phase controls. Stored counts
are returned as-is — the channel conversion factors are exposed in
`metadata["mesc_attrs"]` rather than applied.

(zarrarray)=
### ZarrArray

Zarr v3 stores including OME-Zarr.

```python
arr = mbo.imread("/path/to/data.zarr")
print(arr.shape)   # (T, C, Z, Y, X)
print(arr.metadata)  # OME-NGFF attributes if present

# multiple zarr stores stacked as z-planes
arr = mbo.imread(["/path/plane01.zarr", "/path/plane02.zarr"])
```

You can also pass a path to the inner `zarr.json` (e.g. from a file picker)
and it will resolve to the parent `.zarr` store automatically.

(numpyarray)=
### NumpyArray

Wraps `.npy` files (memory-mapped) or in-memory numpy arrays. Input of any
rank up to 5D is accepted and presented as a 5D **TCZYX** array.

```python
import numpy as np
import mbo_utilities as mbo

# from file (memory-mapped)
arr = mbo.imread("/path/to/data.npy")

# from in-memory array
data = np.random.randn(100, 512, 512).astype(np.float32)
arr = mbo.imread(data)
print(arr.shape)  # (100, 1, 1, 512, 512)

mbo.imwrite(arr, "output", ext=".zarr")  # imwrite to any format
```

#### Dimension labels

Axes are declared with `dims`; when omitted they are **chain-guessed from the
rank**:

| Input rank | Inferred `dims` | `.shape` |
|------------|-----------------|----------|
| 2D | `YX`   | `(1, 1, 1, Y, X)` |
| 3D | `TYX`  | `(T, 1, 1, Y, X)` |
| 4D | `TZYX` | `(T, 1, Z, Y, X)` |
| 5D | `TCZYX`| `(T, C, Z, Y, X)` |

`imread()` never errors on dimensions: it logs the order it picked. If a
declared order is unusable (wrong length, duplicate or unknown axis), it
**warns and falls back to the rank guess above** rather than raising. If the
guess is wrong (e.g. a 4D two-channel movie read as `TZYX`), declare the axes:

```python
data = np.random.randn(100, 2, 512, 512).astype(np.float32)

mbo.imread(data).shape                 # (100, 1, 2, 512, 512)  -> the 2 is Z
mbo.imread(data, dims="TCYX").shape    # (100, 2, 1, 512, 512)  -> the 2 is C
```

`dims` describes the *source* axes (length == input ndim, chars from
`TCZYX`). The array is canonicalized to 5D TCZYX, so `.dims` always reports
`('T', 'C', 'Z', 'Y', 'X')` and `.shape` places each source axis
accordingly; the declared order is kept on `.input_dims`. Labels can be set
after construction — this is reactive and updates the derived OME axes and
voxel scale:

```python
arr.dims = "TCYX"                                  # or
arr.metadata = {"dims": "TCYX"}                    # or
arr.metadata = {"dimension_names": ["t","c","y","x"]}   # NGFF lowercase form
```

Because the read step only guesses, **labels must be correct before
`imwrite`** — the writer uses whatever `dims` resolved to for the OME-Zarr
`dimension_names`. Set `dims` (or `dimension_names`) if the rank guess put
your channel axis on Z.

#### Adding metadata

`.metadata` is a plain dict you can read or replace. Set the frame rate and
voxel size so they flow into OME-Zarr / ImageJ output and downstream tools:

```python
arr = mbo.imread(data, dims="TZYX")
arr.metadata = {**arr.metadata, "fs": 9.6, "dz": 15.0, "dx": 1.0, "dy": 1.0}
```

Keys use OME-compatible names (`fs`, `dx`/`dy`/`dz`, `PhysicalSizeX`, …). A
`"dims"` key in the dict is applied as the axis order.

#### Running through a pipeline

Declare the axes once, write a canonical file, then hand the path to a
pipeline. A `TZYX` volume becomes a multi-plane OME-Zarr that Suite2p runs
per plane:

```python
import lbm_suite2p_python as lsp

vol = np.random.randn(120, 2, 256, 256).astype(np.float32)   # T, Z, Y, X

arr = mbo.imread(vol, dims="TZYX")          # (120, 1, 2, 256, 256)
arr.metadata = {**arr.metadata, "fs": 10.0}

zarr_path = mbo.imwrite(arr, "out", ext=".zarr", overwrite=True)
lsp.run_volume(zarr_path, save_path="out/suite2p")   # one Suite2p run per z-plane
```

Correct labels mean the writer tags the OME-Zarr axes correctly (`t, z, y,
x`) and the pipeline extracts the right number of planes.

## Common Properties

All array types provide:

| Property      | Description                                          |
|---------------|------------------------------------------------------|
| `.shape`      | 5D `(T, C, Z, Y, X)` (`BinArray`: the rank you passed in) |
| `.dtype`      | data type                                            |
| `.ndim`       | number of dims in `.shape` (5, except `BinArray`)    |
| `.dims`       | dim labels, e.g. `('T', 'C', 'Z', 'Y', 'X')`         |
| `.nt` `.nc` `.nz` `.ny` `.nx` | individual TCZYX sizes               |
| `.metadata`   | file/array metadata dict                             |
| `.num_planes` | number of z-planes (= `.nz`)                         |

The `.nt`/`.nc`/`.nz`/`.ny`/`.nx` accessors give individual sizes and are
correct for every array type, including `BinArray`.

Most array types also provide:

| Property   | Description           |
|------------|-----------------------|
| `.close()` | release file handles  |

ScanImage-specific:

| Property      | Description                                 |
|---------------|---------------------------------------------|
| `.stack_type` | 'lbm', 'piezo', 'single_plane', or 'pollen' |
| `.num_rois`   | number of ROIs                              |
| `.roi`        | ROI selection (None, int, or list)          |
| `.fix_phase`  | enable/disable phase correction             |

Stacks (PiezoArray, LBMPiezoArray):

| Property            | Description                                  |
|---------------------|----------------------------------------------|
| `.layout`           | the `ScanLayout`: colors, beamlets, slices, repeats, flyback, volumes |
| `.frames_per_slice` | saved frames per slice                       |
| `.can_average`      | True with more than one saved frame per slice |
| `.average_frames`   | average each slice's frames instead of keeping them on T |

## Writing Data

All array types support `imwrite()`:

```python
import mbo_utilities as mbo

arr = mbo.imread("/path/to/data.tif")

# write to different formats
mbo.imwrite(arr, "output", ext=".zarr")   # OME-Zarr v3
mbo.imwrite(arr, "output", ext=".tiff")   # BigTIFF
mbo.imwrite(arr, "output", ext=".h5")     # HDF5
mbo.imwrite(arr, "output", ext=".npy")    # NumPy
mbo.imwrite(arr, "output", ext=".bin")    # Suite2p binary

# subset selection
mbo.imwrite(arr, "output", ext=".zarr", frames=range(100))
mbo.imwrite(arr, "output", ext=".zarr", planes=[0, 2, 4])

# zarr options
mbo.imwrite(arr, "output", ext=".zarr", sharded=True, compression_level=1)
```

Metadata is automatically adjusted when subsetting (e.g., `dz` doubles when selecting every 2nd plane).

## API Reference

- `mbo_utilities.imread()` - unified file reader
- `mbo_utilities.imwrite()` - unified file writer
- `mbo_utilities.arrays` - direct access to array classes
