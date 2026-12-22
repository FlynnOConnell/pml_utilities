(cli_usage)=

# Command Line Interface

The `mbo` command provides tools for viewing, converting, and analyzing imaging data.

| Command | Description |
|---------|-------------|
| `mbo` | Launch GUI with file dialog |
| `mbo convert` | Convert between formats |
| `mbo info` | Show array info |
| `mbo init` | Create starter notebooks |
| `mbo formats` | List supported formats |
| `mbo shortcut` | Create a desktop icon |
| `mbo gpu` | Show render/compute GPU and memory |
| `mbo serve` | Serve the GUI to a browser from a remote machine |
| `mbo stack-annotate` | Annotate structures through a Z-stack in 3D |

## GUI Mode

```bash
mbo                          # file dialog
mbo /path/to/data            # open specific file
mbo /path/to/data --metadata # show only metadata
mbo /path/to/stack.tif --dims ZYX   # a plain TIFF whose pages are z-planes (CYX: channels)
```

A MaskNMF run folder opens in the Studio, or in masknmf's demixing viewer when
the run demixed.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item}
```{image} /_images/gui/readme/01_step_file_dialog.png
:alt: File selection dialog
:width: 100%
```
:::

:::{grid-item}
```{image} /_images/gui/readme/02_step_data_view.png
:alt: Data viewer
:width: 100%
```
:::
::::

## Serve

Run the GUI on a server, where the GPU and the data are, and use it from a
browser on your own machine. Needs the `server` extra
(`uv pip install "pml_utilities[server] @ git+https://github.com/FlynnOConnell/pml_utilities.git"`).

```bash
mbo serve --host tailscale                    # launcher on the tailnet address, port 8800
mbo serve /data/session1.mesc --host tailscale  # and open a session on it right away
mbo serve --no-token                          # localhost only; then ssh -L 8800:localhost:8800 server
```

Open the link it prints; it carries a token, which the page trades for a
cookie, so later visits need only `http://<server>:8800/`. The page lists the
running sessions and browses the server's folders: click a folder to enter
it, double-click a file (or type a path and press Enter) to open it. That
page stands in for the file dialog `mbo` shows on a desktop.

`/open?path=<file or folder>` opens that path, or goes to the session already
on it, so a results page or a message can link a dataset straight into the
GUI.

Each session is a GUI process of its own on the server. While the view
changes it streams H.264 to browsers that can decode it and JPEG to the rest;
once the view is still it sends one lossless PNG, then nothing. Closing the
tab leaves the session running; one with no browser for `--idle-timeout`
minutes (default 10, 0 keeps it) is stopped, as is every session when
`mbo serve` exits. `--max-sessions` (default 1) caps how many run at once.

| Option | Default | |
|--------|---------|---|
| `--host` | `127.0.0.1` | `tailscale` for the tailnet address, `0.0.0.0` for every network |
| `--port` | 8800 | |
| `--max-sessions` | 1 | GUI processes allowed at once |
| `--idle-timeout` | 10 | minutes without a browser before a session stops |
| `--widget` | `preview` | side widget for the session `PATH` opens |
| `--bitrate` | 8 | H.264 Mbit/s while the view changes |
| `--quality` | 80 | JPEG quality while the view changes, for browsers without H.264 |
| `--token` / `--no-token` | random | the token the link carries |

Anyone with the link reads what the user who started `mbo serve` can read;
keep it on localhost or the tailnet.

### Over https, beside other pages

Browsers decode H.264 with WebCodecs, which they offer only to https pages
and `localhost`; a plain `http://<server>:8800/` page gets JPEG. `tailscale
serve` gives the gateway an https address on the tailnet, under a path of its
own:

```bash
mbo serve --port 8800 --no-token --max-sessions 4 --idle-timeout 30   # localhost only
tailscale serve --bg --set-path /studio http://127.0.0.1:8800
# https://<machine>.<tailnet>.ts.net/studio/ ; a dataset: .../studio/open?path=/data/x.h5
```

Every link the gateway writes is relative, so it works under the path
`tailscale serve` strips. `--no-token` is safe here only because the port is
bound to localhost on a machine with no other users and `tailscale serve`
answers only to the tailnet. To keep it running, run that `mbo serve` line as
a systemd user service (`Restart=on-failure`), as the results page is.

What does not work in a browser yet:

- Windows the GUI opens beside the viewer (spike average, the masknmf viewer,
  the curation dashboard) start on the server, which has no display.
- The browse buttons in the GUI's own dialogs; type the path.
- Copy and paste stay inside the GUI; nothing reaches your clipboard.

Frame rate depends on the link, not the server. A JPEG frame of a 1400 x 900
window of a noisy recording is about 500 KB; the same frame as H.264 at
8 Mbit/s is about 37 KB. A browser on the server itself receives the movie at
its full playback rate; one behind a relayed tailnet connection (`tailscale
status` shows `relay`, about 22 Mbit/s here) gets about 4 frames/s of JPEG;
8 Mbit/s of H.264 fits through it at 30 frames/s, though that has not been
measured across the relay yet. On a slower link lower `--bitrate`.

```{image} /_images/serve/serve_playback_fps.png
:alt: Frames per second reaching the browser while a movie plays
:width: 100%
```

`scripts/benchmark_serve.py` measured it (`run` from each machine, then
`plot`); `docs/_images/serve/serve_benchmark.json` holds the trials.

## Convert

Convert between formats, optionally selecting planes/timepoints and applying phase correction.

```bash
mbo convert /data/raw output/ -e .zarr               # tiff to zarr
mbo convert /data/raw output/ -e .bin                # tiff to suite2p binary
mbo convert /data/volume.zarr output/ -e .tiff       # zarr to tiff
mbo convert /data/raw output/ -p 1 -p 7              # specific planes (repeat -p)
mbo convert /data/raw output/ -t 1 -t 50             # specific timepoints (repeat -t)
mbo convert /data/raw output/ -c 1 -c 2              # specific channels (repeat -c)
mbo convert /data/raw output/ --num-timepoints 500   # first 500 timepoints
mbo convert /data/raw output/ --roi 0                # split ROIs into roiNN/ subdirs
mbo convert /data/raw output/ -e .zarr --compressor zstd --pyramid   # compressed pyramid
mbo convert /data/raw output/ --fix-phase            # with phase correction
```

| Option | Description |
|--------|-------------|
| `-e, --ext` | Output format: `.tiff`, `.zarr`, `.bin`, `.h5`, `.npy` (leading dot required) |
| `-p, --planes` | Z-plane to export (1-based); repeat for multiple: `-p 4 -p 5` |
| `-t, --timepoints` | Timepoint to export (1-based); repeat for multiple: `-t 1 -t 50` |
| `-c, --channels` | Color channel to export (1-based); repeat for multiple: `-c 1 -c 2` |
| `--num-timepoints` | Export first N timepoints |
| `--num-zplanes` | Export first N z-planes |
| `--roi` | ROI: `None`=stitch, `0`=split, `N`=specific, `"1,3"`=multiple. Split/multiple write each ROI to a `roiNN/` subdir |
| `--fix-phase` | Bidirectional phase correction |
| `--overwrite` | Replace existing files |

<details>
<summary><b>All Convert Options</b></summary>

| Option | Description |
|--------|-------------|
| `--output-name` | Output filename (binary format) |
| `--output-suffix` | Suffix appended to output filenames |
| `--order` | Reorder planes before writing (0-based indices into `--planes`) |
| `--roi-mode` | `concat_y`=stitch, `separate`=one file per ROI (implied by `--roi`) |
| `--dataset-name` | HDF5 dataset name (`.h5` only, default `mov`) |
| `--registered` | Read the input through the masknmf registration files in its ROI folder (the GUI guide's Registration section) |
| `--register-z` | Z-plane registration (Suite3D) |
| `--reg-max-frames` | register-z: subsample frame count (default 200) |
| `--reg-chunk-frames` | register-z: streaming batch size (default 10) |
| `--reg-max-xy` | register-z: search radius in pixels (default 30) |
| `--phasecorr-method` | `mean`, `median`, or `max` |
| `--border` | Phase correction: border pixels excluded from estimation |
| `--max-offset` | Phase correction: max pixel offset to search |
| `--use-fft/--no-use-fft` | Phase correction: FFT-based 2D correction |
| `--ome/--no-ome` | OME-zarr metadata (zarr only, default on) |
| `--compressor` | Zarr codec: `none`, `gzip`, `zstd`, `blosc-lz4`, `blosc-zstd` (zarr only) |
| `--compression-level` | Zarr compression level (zarr only) |
| `--sharded/--no-sharded` | Zarr v3 sharding (zarr only) |
| `--pyramid/--no-pyramid` | Write multiscale pyramid (zarr only) |
| `--pyramid-max-layers` | Max pyramid resolution levels (zarr only, default 4) |
| `--pyramid-method` | Pyramid downsampling: `mean`, `median`, `mode`, `gaussian`, `nearest`, `local_mean` |
| `--chunk-mb` | Streaming chunk size in MB (default: 100) |
| `-n, --num-frames` | Deprecated alias for `--num-timepoints` |
| `--debug` | Verbose logging |

</details>

Output is named from the timepoint, channel, and plane ranges.

```
$ mbo convert E:/demo/mk355/raw E:/demo/mk355/convert --num-timepoints 500 -p 4
Reading: E:/demo/mk355/raw
  Shape: (1574, 1, 14, 550, 448), dtype: int16
Writing: E:/demo/mk355/convert (format: .tiff)
Writing TIFF: 100%|███████████████████████████████| 500/500 [00:01<00:00, 394.76pg/s]

Done! Output saved to: E:/demo/mk355/convert/tp00001-00500_ch01_zplane04.tif
```

**Note:**
- `-e/--ext` needs the leading dot: `.zarr`, not `zarr`.
- `-p/--planes`, `-t/--timepoints`, and `-c/--channels` are repeatable; pass each value separately (`-p 4 -p 5`), not `4 5` or `4,5,6`.
- `-t/--timepoints` selects specific timepoints; `--num-timepoints` limits to the first N. (`-n/--num-frames` is a deprecated alias for `--num-timepoints`.)
- `--roi 0` (split) and `--roi "1,3"` (multiple) write each ROI to its own `roiNN/` subdirectory. `--roi N` selects one ROI; omitting `--roi` stitches all ROIs into one FOV.
- Zarr-only options (`--compressor`, `--compression-level`, `--sharded`, `--pyramid*`) are ignored for other formats. `--dataset-name` applies to `.h5` only.

## Info

Display shape, dtype, imaging metadata, and any Suite2p results found alongside the data. Nothing is loaded into memory.

```bash
mbo info /data/raw.tiff
mbo info /data/volume.zarr
mbo info /data/suite2p/plane0
mbo info /data/raw --all       # also dump the full raw metadata dict
```

```
$ mbo info E:/demo/mk301/raw
Loading: E:/demo/mk301/raw

E:/demo/mk301/raw
  Type            LBMArray
  Shape           (500, 1, 14, 448, 448)  [T, C, Z, Y, X]
  Dtype           int16

Imaging
  Frame rate      17.07 Hz
  Pixel size      2 x 2 um
  Frame size      448 x 448 px (Y x X)
  FOV             896 x 896 um

Acquisition
  Stack type      lbm
  Timepoints      500
  Z-planes        14
  Color channels  1
  mROIs           2
  Duration        29.3 s
  Value range     [-324, 4511]

Files (2)
  - mk301_03_01_2025_2roi_..._00000.tif
  - mk301_03_01_2025_2roi_..._00001.tif

Results
  none found
```

| Option | Description |
|--------|-------------|
| `--all` | Also dump the full raw metadata dict |
| `--no-metadata` | Skip imaging/acquisition sections |

## Init

Create starter notebooks: the mbo and LBM-Suite2p user guides.

```bash
mbo init                       # notebooks in current directory
mbo init /path/to/raw          # notebooks in /path/to/scripts, data path filled in
mbo init /path/to/raw -o ./nb  # custom destination directory
```

| Option | Description |
|--------|-------------|
| `-o, --output` | Destination directory (overrides default location) |
| `--overwrite` | Overwrite existing notebooks |
| `--unit` | MESc measurement unit filled into the spine pipeline (default `MSession_0/MUnit_0`) |

With a `DATA_PATH` argument, notebooks are written to a `scripts/` directory beside the data and the data path is pre-filled. Without it, notebooks go in the current directory with default paths.

```{image} /_images/cli/jupyter_lab.png
:width: 80%
:align: center
```

## Shortcut

Create a desktop icon that opens the GUI.

```bash
mbo shortcut                  # "The Studio"
mbo shortcut --name "MBO"     # custom name
```

```
Created: C:/Users/RBO/Desktop/MBO.lnk
```

Windows creates a `.lnk` (no console window); Linux creates a `.desktop` entry.

## GPU

Show which GPU renders the viewer and which runs compute (suite2p / cellpose / cupy), plus device memory.

```bash
mbo gpu               # render GPU, compute GPU, device memory
mbo gpu --processes   # also per-process VRAM
mbo gpu --watch 2     # refresh every 2s
mbo gpu --json        # machine-readable
```

```
Render GPU  (fastplotlib): NVIDIA RTX A4000 (DiscreteGPU) via Vulkan (wgpu default)
Compute GPU (suite2p/cellpose/cupy): NVIDIA RTX A4000  (cuda:0)

Device memory:
  GPU 0: NVIDIA RTX A4000 - 941/16376 MB used (6%), 15229 MB free, util 3%, 35C
```

## Utilities

```bash
mbo --check-install      # verify installation and GPU config
```

```
mbo_utilities v3.2.0 | Python 3.12.9
==================================================

CUDA Environment:
  Driver CUDA:         12.6
  GPU:                 NVIDIA RTX A4000

Features:
  [OK] PyTorch
  [OK] CuPy
  [ -] Suite2p (not installed)
  [ -] Suite3D (not installed)
  [ -] Rastermap (not installed)

Installation OK
```

## vnoiser

The spatial JEDI pipeline (Noguchi & Terada) on a `.mesc`, producing the
results the curation window reads. Each recording traces come from is one
scan: a line scan's lines, a chessboard's or ribbon's patches, or a single
patch or raster whose whole frame is the ROI. A domain is the pixels of one or
more ROIs averaged into one trace (the soma's lines, one cell's patch, the
part of a patch the cell covers). Then, in order: the file's conversion
offset, a background, a reference channel, the polarity, dF/F and the
z-score, vnoiser's wavelet denoiser with the archive's settings and the peak
detector. The parameters counted in samples are used as written at every
frame rate, as the archive was run (its 952 and 2777 Hz PF folders match only
so); the peak band-pass is capped below Nyquist. Parameters > Runtime > Scale
sample counts scales them from the reference rate instead, so a 200 Hz
chessboard scan keeps the same baseline durations. One run takes scans of one
frame rate.

| step | options | default |
|------|---------|---------|
| pixels of a domain | `--pixels all\|bright\|active\|correlated`, `--fraction`; a domain in `domains.json` may name its own, or a drawn `mask` | every pixel |
| conversion offset | `--convert` (zero then means no photons; MESc's raw counts sit about 1000 above it, which shrinks dF/F several-fold) | off (the archive's) |
| background | `--background dim\|outside\|domain`: the dimmest pixels of the ROI per frame (`--background-percentile`), the ROI pixels outside the domain, or the domain `--background-domain` | none |
| reference channel | `--reference ratio\|regress`, `--reference-channel` (mScarlet beside ASAP7) | none |
| polarity | `--polarity flip_z` (vnoiser flips the z-score), `invert_f` (pml_utilities inverts the trace about its mean before dF/F, the viewer's Invert Deflection), `none` (a brightening indicator); one, never both | `flip_z` |
| dF/F baseline | `--dfof gaussian\|percentile\|maxmin\|exponential\|window\|none`, `--dfof-window` s, `--f0 START,STOP` s (MESc's F0 window) | `gaussian`, 1500 samples |
| z-score noise | `--noise sd\|mad` | `sd` |
| denoising | `--no-denoise` stops after the z-score (zarr only) | on |
| frames | `--timepoints START:STOP` (1-based, inclusive) | every frame |
| registration | `--registered` reads each scan that has masknmf registration files in its ROI folder through them; the run's source block names the files | as recorded |

`--recommended` sets what new recordings want (the conversion offset and the
robust z-score); without it every default is the archive's. Without a
domain file every ROI is its own domain.

Until 2026-10-09 this pipeline was called `voltage` (`mbo voltage`, the
**Voltage** tab, `*.voltage.zarr`). `python scripts/convert_vnoiser_results.py
<folder>` lists the results files and ROI-widget registries under a folder
that still say so, and `--write` renames them.

```bash
mbo vnoiser scan.mesc --recommended --unit MUnit_5         # one single-patch chessboard, every ROI its own domain
mbo vnoiser scan.mesc --recommended --pixels correlated --fraction 0.2 --background outside
mbo vnoiser scan.mesc --polarity invert_f --reference regress --dfof percentile --no-denoise
mbo vnoiser stan112_expt12.mesc --init                      # stan112_expt12.domains.json template in the ROI folder
mbo vnoiser stan112_expt12.mesc                             # every scan in the domain file's one layout
mbo vnoiser stan112_expt12.mesc --unit MUnit_35 -o PF_new   # one scan, elsewhere
mbo vnoiser stan112_expt12.mesc --domains PF/scanIDs_ROIs.pkl --overwrite
mbo vnoiser stan112_expt12.mesc -p 1 -p 2 -p 3              # only ROIs 1-3 (the unit's Z axis); domains are cut down to them
mbo curate X:/data/asako/stan112/stan112_expt12             # then curate it
```

The domain file, `<stem>.domains.json` in the ROI folder (beside the file
unless a root is set in the ROI tool), is the table the vnoiser tab, `mbo
vnoiser`, the dashboard and the curation window all read; a `domains.json`
beside the file still reads. It holds one table per layout (the scans whose
ROI numbers mean the same lines), and `--unit` picks the layout when there
are several. A table names the domains and their 0-based ROI indices (lines
or patches, in drawing order), optionally the domains to run (`"run"`; all
when absent) and the scans it covers; beside the tables sit the first scan of
each block and, optionally, what changed there (`"scan_labels": {"38":
["Reward switch"]}`). `--init` writes one domain per ROI (`roi0: [0]`, ...);
merge the lines of a soma or branch by hand, as the archive's layout below
does (one table, the form `--init` writes):

```json
{"domains": {"soma1": [0, 1, 2], "basal1": [3, 4, 5]}, "scans": ["35", "38"], "first_env": ["35"]}
```

A domain may also pick its pixels: `{"rois": [3], "pixels": "correlated",
"fraction": 0.2}` keeps the fifth of ROI 3's pixels whose fast fluctuation
follows the ROI's mean best (`bright` ranks by mean, `active` by SD), and
`{"rois": [3], "pixels": "mask", "mask": {"3": [41, 42, 61, 62]}}` takes
exactly those pixels, flat row-major indices into the ROI's own
height x width.

Written to `<expt>/PF` for the archive layout
(`<expt>/<expt>/<expt>.mesc`), else `PF` beside the file:

| file | contents |
|------|----------|
| `denoised_trace_scans.pkl` | `{scan: {domain: trace}}`, the trace the curation window shows (the masked wavelet sum, no baseline) |
| `fs_scans.pkl`, `scanIDs_ROIs.pkl` | frame rate (rounded down, as the archive stored it) and the scan / domain / ROI tables |
| `detected_events_peaks.pkl`, `param_spike_detect.pkl` | peaks per domain and the thresholds (`--events LO,HI,BP_SD,AMP_SD,DUR_MS`) |
| `denoised_trace_components.pkl`, `test.h5` | the masked sum, 1 Hz / 100 Hz baselines and envelope; per-domain dF/F and z |
| `cwts.h5` | the wavelet coefficients, only with `--save-cwt` (large) |
| `pipeline.json` | provenance: source file and units, every parameter, versions, ROI pixel weights, the run's `timing` (below) and its `processing_history` (one `vnoiser_<step>` entry per step with `duration_seconds`, CPU seconds and memory, the shape suite2p's `ops.npy` uses) |
| `timings.json` | the run's timing on its own: wall and CPU seconds, peak process memory, `totals` per step, `denoise_stages` (the denoiser's `cwt`, `cluster`, `reduce`, `mask`, `baseline`, `baseline_100hz` and `peaks` summed over domains), per scan the read and each domain's dF/F and denoising, and one flat row per step (`steps`; a denoise row carries its stages as `<stage>_s`) |
| `traces/` | the same results as plain files, see below |

Every step is logged as it runs, the way the suite2p pipeline reports its
planes: the read of each ROI, each domain's dF/F, each domain's denoising with
its event count and the seconds of each stage inside it, then the writes, each
closed by one line with its wall time, CPU time and the process's memory
(current, the step's peak, the system's share), and a summary line at the end
with the totals per step and per denoiser stage. On a 476k-frame line scan at
1587 Hz a domain's wavelet transform takes about 4 s and its whole denoising
about 10 s; the dF/F baselines take about 12 s per domain and the read about
20 s per 15 ROIs. `mbo
vnoiser` prints them with a clock; the Run tab's worker writes them to the
process console's log, where its progress bar follows every ROI read and every
domain denoised. The same record is the `timing` in `pipeline.json`, the
results zarr's `provenance` and `ResultsArray.metadata`, so a notebook can
compare runs without the log.

`--zarr` (the Run tab's **Output format**, the default) writes the results as
one `<stem>.<stamp>.vnoiser.zarr` file beside the input instead of a PF folder
of pickles, the shape every pipeline's results share
(`mbo_utilities.results`). One group per scan holds the `denoised`, `dff` and
`zscore` traces `(ROI, frame)`, the lines of each ROI, the lines' `raw` traces
and the detected events; `Results.read(path)` reads it back and `imread` opens
it as a `ResultsArray`. `test.h5`, `traces/`, `pipeline.json` and
`timings.json` are written either way: inside the results file in a `vnoiser/`
folder named after the pipeline, or loose in the PF folder with `--pkl`.
The curation window opens either. `mbo results PATH` converts an
existing PF, suite2p or masknmf folder the same way. In the viewer, "Load
into Traces" on the vnoiser tab (or loading the file as a run in Manual ROI
Labeling) puts every scan's denoised and line traces in the Traces tab; a
finished zarr-format run started from the Process tab is picked up there on
its own.

`PF/traces/` needs only numpy and pandas to read
(`demos/vnoiser_results.ipynb` walks through it). Row `i` of every
`(domain, frame)` array is row `i` of `domains.csv`:

| file | contents |
|------|----------|
| `scans.csv` | scan id, MESc unit, frame rate, frames, ROIs |
| `domains.csv` | row index, domain name, ROI indices |
| `scan<id>_rois.npy` | raw mean fluorescence, `(ROI, frame)` |
| `scan<id>_f.npy` | each domain's trace after its pixels, conversion, background and reference, before any inversion (the results' `raw`), `(domain, frame)` |
| `scan<id>_background.npy`, `scan<id>_reference.npy` | what was subtracted or divided by, when there was one |
| `scan<id>_masks.json`, `scan<id>_images.npz` | each domain's pixels per ROI and each ROI's shape; each scored ROI's mean, SD and correlation images |
| `scan<id>_dfof.npy`, `scan<id>_zscore.npy`, `scan<id>_denoised.npy` | dF/F, z-score and denoised trace per domain, `(domain, frame)` |
| `scan<id>_peaks.csv` | detected events: domain, frame, time in seconds |
| `scan<id>_denoised.png`, `scan<id>_rois.png` | the denoised domains with their events, and the raw ROIs, stacked |

Events labelled in the curation window land in `PF/.curation/<mode>_template_curation.json`
(`events`: recording, `source_event_index`, `source_event_time_s`, `label`).

Run on `stan112_expt12`'s raw scans with the archive's `scanIDs_ROIs.pkl`, the
output reproduces the archive's PF traces to float precision (the peaks on 7 of
16 domains exactly, the rest with one to nine extra borderline events); the
conversion is left off (`--convert` applies the file's offset so zero means no
photons, which the archive never did).

The same pipeline is the **vnoiser** entry of the viewer's Process tab (`mbo
scan.mesc`, or `mbo <expt>/PF` to run it again on a folder's source scan): the dataset block, output folder, slice popup
(a frame window and the channel; every line is used), a Scans block ticking
which units become scans, a Domains table naming which lines make each domain
(loaded from or saved to the domain file, which Run also writes, seeded from
it, else from the newest run or a `PF` folder beside the file), the settings popup with the archive's values as
defaults, and Run, which spawns a worker the process console tracks: its
progress follows each ROI read and each domain denoised, and its log lists
every step with its time and memory. **Curate** opens the curation window
(`mbo curate`, its own process) on the folder once it is written, before
that on the file's raw lines. The curation window only reads results: every
scan of the PF folder is listed, and a scan that went through motion
correction (the AOD's RTMC) shows it over the candidate trace on the same time
axis behind the `MC` checkbox. `mbo scan.mesc` opens on the first scan the folder holds.

## Dashboard

```bash
mbo dashboard path/to/file.mesc                  # pick a unit with ROIs
mbo dashboard path/to/file.mesc --unit MUnit_28  # open one unit
mbo dashboard path/to/file.mesc --unit MUnit_28 --channel 1
mbo dashboard path/to/file.mesc --unit MUnit_28 --registered   # through its registration files
```

Opens the trace dashboard (see the GUI guide's MESc section): each line's or
patch's mean and every ROI drawn on the unit, as raw, dF/F or z-score through a
filter, over windows you mark, exported as PNG, SVG, PDF, CSV and JSON. The ROI
table's **soma (um)** column is each line's distance from the soma along the trace
of a Z-stack the scan sits in, a group's the mean of its lines. A trace saved in
`mbo stack-annotate` with a soma marked is used as it is, and again each time it is
saved. Without one the dashboard traces the stack itself (about 10 s, nothing
written) and puts the soma on the ROIs of the group named `soma`. The **route (um)**
column measures from the same soma along the cheapest route through the stack's
ridge filter, the way SNT traces between two clicks; it needs no trace, so ROIs the
trace leaves off the cell get one too. **edit trace** opens the stack in
`mbo stack-annotate` with the scan on it.

## Real time

```bash
mbo realtime                                         # MESc on this machine
mbo realtime --url ws://host:8888                    # MESc elsewhere
mbo realtime --intan D:/intan/sleep_261215_101500    # and sleep stages of that recording while RHX writes it
```

| panel | shows |
|---|---|
| **MESc** | the microscope state and the acquisition state, asked on a timer (**watch**), and every change in the file tree with its time |
| **Tree** | `getChildTree()` as MESc answers it |
| **Console** | any FemtoAPI command, its reply and the milliseconds it took. Only getters and readers are sent until **allow commands that change MESc** is ticked |
| **Channel** | one slab of a channel (`handle` is file,session,unit,channel) read as JSON and plotted |
| **Sleep** | the stage of each 5 s epoch of an RHX recording folder, its EMG RMS and theta / delta against SomnoScope's thresholds, and the newest epoch's EEG and EMG |

Every command and reply is appended to `~/.mbo/logs/<stamp>_femto_api.jsonl`. The window speaks the
manual's simple websocket protocol (`mbo_utilities/femto_api.py`), so it needs `websockets` and not the
vendor's `femtoapi` package.

The sleep stages need SomnoScope. Its thresholds come from the first 10 min of the recording
(**baseline**); after that each epoch gets a stage from its own samples once RHX has written it, and
is appended to `live_epochs.csv` in the recording's `.somnoscope` folder. SomnoScope's passes that
read later epochs are left out, so twitches are called Wake.

## Intan

```bash
mbo intan path/to/intan/session_folder      # the folder's first recording
mbo intan path/to/session_261207_163359.rhd # the recording this file is part of
mbo view path/to/session_261207_163359.rhd  # the same window
```

| panel | shows |
|---|---|
| **Recordings** | the folder's recordings: start, seconds, files; a click opens one |
| **Channels** | a tick plots a channel; a digital input lists its pulses, their period and its trains (hover: when each starts) |
| **Traces** | the ticked channels on one time axis, in µV and V; digital inputs in shorter rows |
| **Camera** | the frame at the cursor of a video in a `pupil*`, `eye*`, `camera*` or `video*` folder near the recording |

| row | made from |
|---|---|
| difference (EEG, EMG) | two amplifier channels and a name, then **add**; kept for the next recording |
| camera column | a per-frame `.csv` beside the video, frame k at pulse k of the line that triggered it |
| `sleep stages` | SomnoScope's stages in 5 s epochs, scored when a recording with an EEG and an EMG row opens, and again when either row or **EMG notch** changes |
| `EEG theta / delta`, `EEG delta fraction`, `EMG RMS`, `rule score` | the numbers each epoch's stage was decided from |

**review** opens the stages in SomnoScope's review window; a stage corrected there shows in the row and stops the rescoring.

| from the Studio (`mbo view scan.mesc`) | |
|---|---|
| window | its own, beside the Studio: the Intan recording that was running when the scan started, from the scan's folder, one folder up, or an `intan*`, `lfp*` or `eeg*` folder there |
| shaded stretch | the scan, on the digital input that holds its frame clock |
| yellow cursor | the frame on screen; dragging it moves the viewer |
| **File > Follow the Studio** | off, a scan from another session leaves the Intan recording shown |
| **Widgets > Intan** | closes the window, as closing the Studio does |

## Stack annotation

```bash
uv pip install "pml_utilities[annotate]"
mbo stack-annotate stack.mesc                           # lists the Z-stacks, or opens the only one
mbo stack-annotate stack.mesc --unit MUnit_1
mbo stack-annotate stack.zarr --voxel 2 0.5 0.5         # dz dy dx in µm, for a file that stores none
mbo stack-annotate stack.mesc --unit MUnit_37 --scan MUnit_29   # the scan's ROIs drawn on the stack
```

Annotates dendrites, spines and other structures through a Z-stack, in 3D. The
window is The Studio's viewer and ROI tool (polygons, labels, table, undo,
saving) with XZ, YZ and 3D views of the same stack, a brush that paints on XY,
XZ and YZ, and an automatic trace of one channel to edit. The `annotate` extra
adds [skan](https://skeleton-analysis.org) to the `gui` extra.

In The Studio's MESc tab, **Annotate in 3D** opens the annotator in its own
window: on the Z-stack on screen, or, with a scan on screen, on a Z-stack of the
file with that scan given as `--scan`. Its ROIs are the unit's rois
zarr, the same file The Studio's ROI tool reads and writes, so ROIs drawn in
either open in the other. Both write the whole file, so edit them in one window
at a time.

![XY, YZ, XZ and 3D views with the ROI panel](../_images/stack_annotate.png)

| Action | How |
|---|---|
| Draw a polygon | `a`, click points, click the first to close, `r` adds it |
| Paint | `b` or **Brush**, drag on XY; the stroke joins the selected ROI on this plane or starts a new one |
| Paint in depth | brush on, drag on XZ or YZ; every plane the stroke crosses gets it, in the selected ROI's class. A closed loop is filled. The stroke is one brush diameter thick around the crosshair |
| Erase | brush on, shift + drag takes the stroke out of the selected ROI; on XZ or YZ, out of every ROI of its class |
| Label | add a label under LABELS in the Curate tab; `1` to `9` or its button labels the selection or the whole group. There are no labels to start with |
| Merge | pick ROIs (ctrl / shift + click in the image or the ROIs table), **Merge**; the ones that share a plane become one ROI |
| Delete several | pick ROIs, **Delete** |
| Group ROIs | ctrl + click toggles an ROI in the group, shift + click adds one; works with the brush on |
| Undo | ctrl + z, pointer over the image or the panel; one history for ROIs and trace |
| Fill between planes | ctrl + click two ROIs on different planes, **Fill between planes** |
| Show, hide or fade a class in 3D | its row under LABELS: checkbox and opacity slider; the stack has its own at the top of the panel |
| Recolour a class | the colour square in its row under LABELS; XY, XZ, YZ and 3D follow. Lasts for the session |
| Move through the stack | z slider, or click in XZ or YZ |
| Move the crosshair | click in XY, or the y and x sliders; ctrl + click with the brush on |
| Show or hide the crosshair | `g` or **crosshair**: the lines where XZ and YZ cut XY, and the slice's line in XZ and YZ |
| Show or hide the 3D slices | **slices**: the XY, XZ and YZ planes through the crosshair inside the 3D view, outlined in their guide colours; off at start, since the opaque planes hide the projection behind them |
| Set the 3D contrast | the colorbar on the right of the 3D view: drag its handles over the channel's histogram, the gamma slider under it, right-click for a colormap. It sets the slices too |
| Show some branches in 3D, hide others | **3D mask**: the 3D view shows only the stack between two brightness percentiles of the smoothed channel, in pieces of at least **min piece** voxels (masknmf's pixel mask threshold, in 3D). Put the crosshair on a branch and **Keep piece** to show only kept pieces, or **Hide piece**; **Show all** forgets both. Picks survive a new range. XY, XZ and YZ stay whole |
| Trace | **Trace channel N** under Trace traces the channel on screen in about 8 s: paths (cyan) that meet at junctions, and dashed link proposals (orange) across gaps. XY shows the paths through the plane on screen, 3D shows all. A new trace replaces the old one; ctrl + z brings it back |
| Pick paths and links | click a line in XY or 3D; shift + click picks more. Not while the brush or the polygon tool is on |
| Edit the trace | **Delete paths**, **Accept links** (each becomes a path joining the two ends), **Reject links**, **Join paths** (two picked paths, joined where they come closest) |
| Measure from the soma | put the crosshair on the soma, **Soma at crosshair**: a yellow ring of the **radius** set beside it, and the paths joined to it turn green. Paths that pass inside the ring start at the soma. With `--scan`, the table under **Scan** gives each ROI's **route (um)**: the cheapest path from the soma through the ridge filter of the channel on screen, as SNT joins two clicks (about 10 s the first time per channel; no trace needed). A click on a row draws that ROI's route in magenta. While the trace's **paths** are shown, two more columns give its distance along the green paths and its gap to them; an ROI more than 5 um off is `off cell`. **Save trace** keeps the soma. Nothing is traced unless **Trace channel N** is clicked; a saved trace opens with its paths and links hidden, and a soma unmarked is put on the scan's ROIs of the group named `soma` |
| See where a scan recorded | `--scan MUnit_29` (`--scan-file` when another `.mesc` holds it): the scan is matched to the stack through its picture, and its lines or patches are drawn on XY on their slice, where XZ and YZ cut them, and in 3D. Under **Scan**, **ROIs** hides them, the arrows move the crosshair and the slice from one ROI to the next, and the last line gives the match and whether the recording confirms it |
| Everything else | the ROI panel; `k` lists its keys |

Saving writes `<stem>.rois.zarr` beside the stack, label image included (for a
`.mesc`, `<stem>_<unit>.rois.zarr`). **Save trace** writes the trace zarr beside it,
named the same way with `.trace.zarr`, and the stack opens with it next time. It
is a zarr v3 group: `paths/offsets` and `paths/points` (path k is
`points[offsets[k]:offsets[k+1]]`, z y x in voxels), `links` (the two ends of each
proposal), `labels/paths`, an OME-NGFF label image of the paths that napari
opens, and the voxel size, channel, source stack, `soma` (z y x in voxels) and
`soma_radius_um` in its attrs.
`mbo_utilities.annotation.neurite_trace.read_trace(path)` reads it back; plain
`zarr` reads it too.

The trace (`mbo_utilities/analysis/neurite_tracing.py`) is a ridge filter on
each plane (Sato et al. 1998), a two-level threshold in 3D (Canny 1986),
thinning, and skan to cut the skeleton into paths. Its parameters are an untuned
first guess.

## Formats

```bash
mbo formats
```

**Input:** `.tif`, `.tiff`, `.zarr`, `.bin`, `.h5`, `.hdf5`, `.npy`, `.json`
**Output:** `.tiff`, `.zarr`, `.bin`, `.h5`, `.npy`

## Upgrade

```bash
uv pip install --reinstall-package pml-utilities "pml_utilities[all] @ git+https://github.com/FlynnOConnell/pml_utilities.git"
```
