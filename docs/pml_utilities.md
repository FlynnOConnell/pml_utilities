# PML Utilities

[**The Studio**](usage/gui_guide.md) |
[**Command Line**](usage/cli.md) |
[**File Formats**](file_formats.md) |
[**Environments**](environments.md) |
[**Issues**](https://gitlab.com/losonczylab/pml_utilities/-/issues)

Readers, pipelines and viewers for the lab's imaging data: a fork of
[mbo_utilities](https://github.com/MillerBrainObservatory/mbo_utilities) for Program in
Memory Longevity (PML). It installs the `mbo_utilities` Python package and the `mbo`
command.

```text
recording   .mesc, ScanImage .tif, lab4 or Bruker .h5, .zarr, a Suite2p folder
    |
    +-->  mbo <path>              ->  The Studio: view, check, draw ROIs, plot traces
    |       Process tab           ->  Suite2p, MaskNMF, vnoiser: ROIs and traces
    |       File > Save As        ->  .zarr .tiff .h5 .bin .mp4
    |
    +-->  mbo dashboard, curate   ->  line-scan figures, event curation
    |
    +-->  mbo.imread(path)        ->  a lazy (T, C, Z, Y, X) array in Python
```

## Install

```bash
# environment
uv venv --python 3.12.9
source .venv/bin/activate          # Windows: .venv\Scripts\activate.ps1

# pml_utilities, every extra
uv pip install "pml_utilities[all] @ git+https://github.com/FlynnOConnell/pml_utilities.git"

# the Suite2p runner, MaskNMF and the ROI tool, vnoiser
uv pip install --no-deps lbm-suite2p-python
uv pip install "git+https://github.com/masknmf/masknmf-toolbox.git@main"
uv pip install "vnoiser @ git+https://github.com/FlynnOConnell/vnoiser.git"

mbo --check-install                # every package, the GPU, the fix for anything missing
mbo --version                      # this page describes 4.1
```

`pip install` takes the same arguments. `[all]` is every extra; the
[README](https://gitlab.com/losonczylab/pml_utilities#extras) lists them one by one.

:::{warning}
We recommend [uv](https://docs.astral.sh/uv/) and an environment for `pml_utilities`
alone: it installs the same package as the PyPI `mbo_utilities`, so the two cannot
share one. The [environment guide](environments.md) has the commands.
:::

## Open

```bash
mbo                          # launcher: pick a file or folder, or type a path
mbo /path/to/data            # open a file or folder
mbo info /path/to/data       # shape, frame rate, pixel size; the units of a .mesc
```

| Input | Opens as |
|-------|----------|
| Femtonics `.mesc` | the first AOD scan; the **MESc** tab lists every unit |
| ScanImage `.tif` | a folder as one acquisition, LBM beamlets or piezo slices on Z |
| lab4 `.h5` | the recording, with the newest Suite2p run beside it |
| Bruker `.h5`, `.zarr`, `.npy`, other TIFFs | the array, axes from its labels or its rank |
| Suite2p folder | the registered movie with its ROIs and traces |
| MaskNMF run folder | the recording with the run's shifts, or masknmf's viewer when the run demixed |

Every reader returns one `(T, C, Z, Y, X)` array: [Supported File Formats](file_formats.md). A raw
PrairieView folder has no reader; `python -m lab4.convert --device bruker --input <folder>`
writes the `.h5`.

## The Studio

| Tab or menu | Holds |
|-------------|-------|
| **Image** | window functions (mean, max, std), Gaussian sigma, mean subtraction, scan-phase correction, frame averaging |
| **Signal Quality** | mean, std and SNR per plane |
| **Process** | Suite2p, MaskNMF, vnoiser |
| **MESc** | every unit of a `.mesc`, the reference image, **Registration**, **Dashboard** |
| **Widgets > Manual ROI Labeling** | the ROI tool: drawn ROIs, a run's ROIs, traces |
| **File > Save As** (`s`) | a copy of the recording in another format |
| status button, menu bar | the Process Console: progress and log of every run |

`m` opens the metadata viewer: check `fs`, `dx` and `dy` before a run. `k` lists the
keys, `h` opens the help pages. Every panel: [The Studio](usage/gui_guide.md).

## Suite2p

**Process > Suite2p** runs Suite2p, through LBM-Suite2p-Python, on the recording on
screen.

- **Set slice** picks the frames, planes and channel. Timepoints `1:500` runs the
  first 500 frames.
- **Parameters and settings > Open** lists every Suite2p and LBM-Suite2p-Python
  parameter. `fs` is filled from the recording; set `tau` and the cell diameter. A
  changed value is orange.
- **Run Suite2p** writes one folder per plane. Progress and the log are in the
  Process Console.

```text
<output>/
  zplane01_tp00001-01574/
    ops.npy           # parameters + per-step results
    stat.npy          # ROI shapes
    F.npy / Fneu.npy  # fluorescence + neuropil
    spks.npy          # deconvolved spikes
    iscell.npy        # classifier output
    data.bin          # registered binary
```

Tune on a short range, then run every frame. Open `<output>` to reload the
registered movie with its ROIs and traces.

Parameters: [Suite2p](https://suite2p.readthedocs.io/en/latest/),
[LBM-Suite2p-Python](https://millerbrainobservatory.github.io/LBM-Suite2p-Python/).
`mbo hpc` runs it on a SLURM cluster: [HPC / SLURM](usage/hpc.md).

## MaskNMF

**Process > MaskNMF** runs masknmf's own pipeline on the recording on screen, one
z-plane at a time.

- **Set slice** picks the frames, z-planes and channel.
- **Pipeline** picks the masknmf pipeline; **Parameters** opens masknmf's Parameters
  popup. The table under it lists the parameters that differ from the defaults.
- **Run MaskNMF** writes each plane's run folder (`results.hdf5`, `config.json`, the
  log) under `<output>/zplaneNN/`, plus a results zarr. Progress is in the Process
  Console.
- **View results** opens the last run in masknmf's viewer, at the stage it stopped; so does **File > Open** on its results file.

## vnoiser

**Process > vnoiser** turns a `.mesc` scan into one trace per domain, with dF/F, a
z-score, vnoiser's wavelet denoiser and its peak detector. A domain is the pixels of
one or more ROIs (lines or patches) averaged into one trace.

- **vnoiser on MUnit_n**, in the MESc tab's header, opens the tab on the unit on
  screen.
- **Domains** has one row per trace: the ROI buttons choose its lines or patches,
  **Pixels** every pixel, the brightest, most active or most correlated share, or a
  drawn mask.
- **Trace** sets the channel, **photon counts**, **Polarity**, **Background**,
  **Reference** and the dF/F baseline. **Recommended** sets what new recordings want.
- **Preview** reads the selected domain for the first seconds and follows every
  change.
- **Run vnoiser** writes `<file>.<time>.vnoiser.zarr` beside the `.mesc` and loads it
  into the Traces tab.
- **Curate** opens the event curation window.

```bash
mbo vnoiser scan.mesc --recommended --unit MUnit_5   # one scan, every ROI its own domain
mbo curate scan.mesc                                 # event curation
```

Every option: [Command Line Interface](usage/cli.md).

## ROIs and traces

**Widgets > Manual ROI Labeling** turns on the ROI tool: its tabs in the right bar
and the **Traces** panel over the image. A recording that has a run opens with the
run's ROIs and traces.

| Input | Action |
|-------|--------|
| click an ROI | plot its trace |
| `a`, then `r` | draw a polygon, add it as an ROI with its mean trace |
| `d` | delete a drawn ROI, mark a detected one for deletion |
| `ctrl+z` | undo |
| **MC** | registration shifts over the traces |

Marks, labels and drawn ROIs are saved to `<stem>.rois.zarr`, on Save or with
autosave on. The run's files are not changed.

```python
import mbo_utilities as mbo

arr = mbo.imread("/path/to/suite2p_output")
unit = arr.results.units["zplane01"]
F = unit.traces["raw"]          # (n_rois, n_timepoints)
spks = unit.traces["spikes"]
iscell = unit.iscell            # (n_rois, 2)
```

## MESc

```bash
mbo scan.mesc                               # the MESc tab lists every unit
mbo dashboard scan.mesc --unit MUnit_28     # trace figures of a unit's ROIs
mbo curate scan.mesc                        # event curation of a line scan
mbo stack-annotate stack.mesc               # annotate a Z-stack in 3D
```

- The **MESc** tab has one row per recording: session and unit, modality, shape,
  rate, duration and its lines or patches. Click a row to show it.
- **picture** opens the reference image: the scan's lines or patches drawn on the
  picture MEScan took before the scan and on every Z-stack they can be placed on.
- **RTMC** says whether real-time motion correction was on; **MC** on the Traces
  panel plots its shifts.
- **Dashboard** plots each line's or patch's mean as raw, dF/F or z-score through a
  filter and exports PNG, SVG, PDF and CSV.
- ROIs, runs and traces are kept per unit: `<stem>_MSession_0_MUnit_3.rois.zarr`.

Registration of a scan and the stack annotator: [Subcellular](subcellular.md).

## Saving files

**File > Save As** (`s`) writes a copy of the recording on screen. The viewer keeps
showing the original; open the saved file to work with it.

| Format | Description |
|--------|-------------|
| `.zarr` | OME-Zarr v3 (recommended for large data) |
| `.tiff` | ImageJ hyperstack with pixel size and frame interval; opens in Fiji |
| `.h5` | HDF5, the movie in `/mov` |
| `.bin` | Suite2p binary, one folder per plane with `ops.npy` |
| `.mp4` | video |

| Selection | Result |
|-----------|--------|
| `1:500` | first 500 frames |
| `1:5000:10` | every 10th frame, 1-5000 |
| `1:1000,500:600` | 1-1000 excluding 500-600 |

Timepoints, planes and channels take the same syntax. The dialog shows the file
name, size and shape before it writes.

```bash
mbo convert IN OUT -e .zarr
mbo convert IN OUT -e .tiff --num-timepoints 500   # OUT/tp00001-00500_ch01_zplane01.tif
```

## Serve

```bash
mbo serve --host tailscale                       # launcher on the tailnet address, port 8800
mbo serve /data/session1.mesc --host tailscale   # and open a session on it right away
mbo serve --no-token                             # localhost; ssh -L 8800:localhost:8800 server
```

`mbo serve` runs The Studio on the machine that has the GPU and the data, and a
browser on another machine shows it. Open the link it prints. Anyone with the link
reads what the user who started `mbo serve` can read; keep it on localhost or the
tailnet.

## Python

```python
import mbo_utilities as mbo

arr = mbo.imread("scan.mesc", unit="MUnit_3")   # lazy, (T, C, Z, Y, X)
arr.shape, arr.fs, arr.dx                       # frame rate in Hz, pixel size in µm
frame = arr[0, 0, 0]                            # one (Y, X) frame
mbo.imwrite(arr, "/path/to/out", ext=".zarr")
mbo.imwrite(arr, "/path/to/out", ext=".tiff", num_timepoints=500)
```

`mbo init` writes starter notebooks. The API by example: {doc}`User Guide <user_guide>`.
