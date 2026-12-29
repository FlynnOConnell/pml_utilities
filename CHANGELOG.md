# Changelog

The notable, user-facing changes for each release since v2.5.0. Bug fixes and
smaller internal tweaks are left out.

## v2.6.0 — 2026-02-14

- Full dual-channel LBM support — index, view, and save individual channels. The GUI is now channel-aware with a channel selector.
- Read ImageJ hyperstacks directly as a `TiffArray`.
- Dimension labels throughout, with time- and plane-based slicing and volumetric outputs.
- Isoview metadata support, and OME-NGFF bumped to v0.5.

## v2.7.0 — 2026-04-03

- Early 5D array support.
- Trimmed the GUI: the standalone Cellpose and Suite2p entries are gone.
- Fixed pollen-calibration X scaling.
- CUDA 12.x install fixes and a round of dead-code cleanup.

## v3.0.0 — 2026-04-24

- New `IsoviewArray`: a single 5D array covering raw, corrected, fused, and clusterpt data, read lazily one (t, c) at a time, and wired straight into the processing pipeline.
- Internal 3D registration with Suite2p and GPU support.
- Per-channel dimension and OME-NGFF compliance across the board.
- Suite2p is now a required dependency instead of an optional one.
- Isoview gains per-camera cropping at fuse time, projections written next to the tiles, streaming fusion to avoid out-of-memory crashes, and BigStitcher orientation control.

## v3.1.0 — 2026-06-05

- Non-destructive axial registration: apply or remove per-plane shifts at read time with `with_axial_shifts`, fully reversible.
- Multi-resolution pyramids on write, with median and mode downsampling.
- zscore support and a zarr I/O cleanup pass.
- Dropped the default `_stack` suffix from output filenames.

## v3.2.0 — 2026-06-08

- Arrays are now always 5D (TCZYX). If you want the old trimmed shape, use `arr.squeeze()` or `imread(path, squeeze=True)`.
- `.shape` is the canonical 5D shape everywhere — the old `.shape5d` property has been removed.
- Pluggable readers: third-party plugins can register their own formats and override the built-ins.
- `MP4Array` unifies reading and writing mp4s; `to_video` now streams frame by frame.
- GPU toggle via the `MBO_GPU` environment variable, the `mbo gpu` CLI command, or the Options panel. Warns if you select Cellpose without a GPU build of PyTorch.
- Python 3.13 is now supported.

## v4.0.0 — 2026-11-18

- First release on PyPI as `pml_utilities`, the beta channel of `mbo_utilities`: features land here first and move into `mbo_utilities` once they settle.
- MESc line-scan tools: named ROIs and domains, `mbo dashboard` trace figures, slow / fast event curation.
- The vnoiser Parameters popup is grouped as Trace, dF/F and z-score, Wavelet denoiser and Peaks, with a live preview of one domain's trace.
- The results zarr: one output format for suite2p, MaskNMF, vnoiser and hand-drawn ROI runs.
- `mbo serve` shows The Studio in a browser.
- vnoiser is no longer an extra; it installs separately.
- The online documentation is `mbo_utilities`'; the `docs` extra is gone and `docs/` stays as its source.
- The base install is the reading and writing core; The Studio is the `gui` extra, and PyQt6, dask, imagecodecs, numba and ffmpeg are extras of their own.

## v4.1.0 — 2026-12-21

- `mbo realtime`: MESc through its FemtoAPI server (state, file tree, command console, channel read, every exchange timed and saved; only getters and readers until told otherwise), and SomnoScope sleep stages of an Intan recording while RHX writes it, one per 5 s epoch after a baseline, saved to `live_epochs.csv`.
- `mbo stack-annotate`: annotate dendrites, spines and other structures through a Z-stack in XY, XZ, YZ and 3D, with a brush on all three planes and an editable automatic trace, saved as `<stem>.trace.zarr` (paths, link proposals and an OME-NGFF label image). A `.mesc` with several Z-stacks lists them; the MESc tab's **Annotate in 3D** opens the one on screen. Install the `annotate` extra.
- Distance from the soma: **Soma at crosshair** in `mbo stack-annotate` marks the soma, and each ROI of a `--scan` gets its route from the soma through the stack's ridge filter, drawn on a click; no trace is needed. Nothing is traced unless **Trace channel N** is clicked, and a saved trace opens with its paths hidden. `mbo dashboard` shows the distances in a **soma (um)** column, from the saved trace or from one it makes itself with the soma on the group named `soma`; **edit trace** there opens the stack annotator. **Join paths** joins two picked paths.
- The stack annotator draws a crosshair on XY where XZ and YZ cut it; `g` or the **crosshair** checkbox shows or hides it with the side views' guide lines.
- The stack annotator can show the XY, XZ and YZ slices through the crosshair inside the 3D view; the **slices** checkbox turns them on.
- The stack annotator's 3D view has its own colorbar (histogram, gamma, colormap) and a **3D mask**: masknmf's pixel mask threshold in 3D, which splits the stack into bright pieces to keep or hide at the crosshair.
- A recording's behavior log is the one whose name stamp falls at its start, when the recording knows its start time (each unit of a `.mesc`); a Z-stack or a single image gets none.
- vnoiser is the `vnoiser` extra again, now from PyPI (`vnoiser>=0.2.0`).
- MaskNMF installs from masknmf-toolbox f11d491, the last commit before it became `fastophys`; `mbo --check-install` and the docs give that command.
- The viewers open on Wayland: with PyQt6 they run under XWayland, since rendercanvas cannot present to a Qt Wayland window from PyQt6.
- **Process > MaskNMF** opens masknmf's own Parameters popup and runs masknmf's own pipeline (two-photon calcium, voltage and the rest) on each z-plane. pml_utilities picks the plane, channel and frames, applies the read features and hands masknmf a `(T, Y, X)` view. Each plane's run folder is masknmf's, under `<output>/zplaneNN/`, with a results zarr beside its `results.hdf5`. **View results** opens the last run in masknmf's viewer.
- `mbo dashboard` calls events local or global by each row's role (spine or shaft): an **Events** and a **Spine / shaft** tab, ticks on the traces, and **Export summary sheet**, one page laid out like the spine / shaft voltage summary template.
- `mbo dashboard <file.mesc> --summary` writes the summary sheet of every unit that ran its planned length (or `--unit`'s) to its ROI folder without a window.
- The dashboard's Traces page plays through the recording (**Play**, **s / s**), holds each row's y range (**hold y**), and the overview box's edges resize the view.
- Removed: running drawn ROIs through suite2p or masknmf from the ROI tool (its RUN section, `shift+t` and the `.manual.zarr` run files). The Curation tab's **TRACE** section keeps the mean traces of drawn ROIs.
- Removed: `mbo asap7`, `mbo reg-denoise`, `mbo --qc`, the Registration QC viewer and the ASAP7 notebook template.

## v4.1.1 — 2026-12-22

- `scripts/install.sh` and `scripts/install.ps1` run the pml_envs installer, which installs pml_utilities with the Studio, masknmf and vnoiser at the versions the lab locks. They installed MBO's `mbo_utilities` before.
- A git install of pml_utilities made since 2026-12-01 reports 4.1.0, the same as PyPI, so `uv pip install -U pml_utilities` kept it; it now upgrades to 4.1.1.

## v4.1.2 — 2026-12-28

- PML Studio on the Lab4 website opens `mbo dashboard` and `mbo stack-annotate` in browser tabs. A viewer in a browser has no file dialogs and hides the buttons that open another window.
- Mean subtraction and frame averaging update the viewer again: pml_utilities now requires fastplotlib 0.7.1, the first release that works with rendercanvas 3.
- PrairieView raw files with `bitDepth` 16 (PrairieView 6) are read as stored; every value lost 8192 before. `bitDepth` 13 reads as before, and any other layout raises an error.
- Fixed errors in the MaskNMF tab, suite2p's Run button and the spike average of a masknmf run.
- Save As no longer replaces files with Overwrite off, applies chunk size, phase border, mean subtraction and zarr compression, and starts in the recording's output folder. A refused save shows in the window.
- Files split by ROI list only their own ROI's geometry.
- suite2p runs default to `<stem>_processed`, like the other pipelines. With a save folder picked, ROIs, traces and runs in `<stem>_processed/` are still found.
- Finished jobs no longer show as running on Linux.

## v4.1.3 — 2026-12-29

- MaskNMF runs on fastophys, masknmf-toolbox's new name, installed from PyPI with `uv pip install "fastophys>=0.1.0"`; `mbo --check-install` and the docs give that command. Runs, results and the MaskNMF tab keep their names, so existing runs open as before.
- `mbo dashboard` draws spines and shafts: the Scan panel shows a patch's own pixels as a mean or a movie, and an outlined spine or shaft gets its trace. `1`, `2` and `0` over an ROI set its role, a spine's shaft can be picked instead of the nearest, and a role stays with its ROI when another is deleted.
- The dashboard steps through events, rejects them, and runs vnoiser, following the invert box. The Studio takes in ROIs the dashboard saved instead of writing over them.
- Viewers served to a browser fill the window: the last page used controls the viewer and sets its size, the sliders take one row each, and the stack annotator loses its empty top strip.
