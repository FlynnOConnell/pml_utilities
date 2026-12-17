# AGENTS.md §5

Part of `AGENTS.md`, which indexes it; section numbers are AGENTS.md's.

## 5. Lazy arrays: the 5D contract

`imread()` returns a `LazyArray`. Its rank and axis order are fixed.

### 5.1 Shape

- `.shape` is always `(T, C, Z, Y, X)`, `.ndim` 5, `.dims` `("T", "C", "Z", "Y", "X")`.
  Size-1 axes are kept. T = samples along time (§6.1), C = color channel (also a
  bucket for an arbitrary axis, e.g. camera or view for IsoView), Z = z-plane, Y =
  rows, X = columns: OME-NGFF 0.5 order.
- `nt`, `nc`, `nz`, `ny`, `nx` are the sizes by position; `num_timepoints`,
  `num_zplanes` the same by name through `dimension_specs`.
- A subclass implements exactly `_shape5d()`, `__getitem__`, `dtype`, `can_open()`
  and sets `self._metadata`. Everything else (`shape`, `ndim`, `dims`, `metadata`,
  `dimension_specs`, `dx/dy/dz/fs/finterval`, `slider_dims`, `squeeze`,
  `source_path`) is inherited from `LazyArray`. Subclass `LazyArray` directly;
  `Shape5DMixin` is a compatibility alias scheduled for deletion.
- Spatial extent may depend on state (`roi`, axial shifts, phase correction),
  temporal and channel extent on `frame_average` and `channel`, so `_shape5d()` is
  computed, not cached.

Pinned by `tests/test_lazyarray_contract.py`, `tests/test_shape5d.py`,
`tests/test_natural_rank.py`.

### 5.2 Rank inference on read

When a source carries no axis labels, rank alone decides the labels. This is the only
guess the codebase makes (`lazy_array._DEFAULT_DIMS_BY_NDIM`,
`features/_dim_labels.DEFAULT_DIMS`, `arrays/h5._DEFAULT_RAW_DIMS`,
`arrays/numpy._apply_dim_order`, `arrays/zarr._shape_tzyx`):

| Source rank | Labels | Reported 5D shape |
|-------------|--------|-------------------|
| 2D | `YX` | `(1, 1, 1, Y, X)` |
| 3D | `TYX` | `(T, 1, 1, Y, X)` |
| 4D | `TZYX` | `(T, 1, Z, Y, X)` |
| 5D | `TCZYX` | `(T, C, Z, Y, X)` |
| >5D | rejected | `ValueError` |

- 3D is time, never a z-stack; 4D is time+z, never time+channel. Anything else is
  declared, `imread(x, dims="ZYX")`, `dims="TCYX"`, unless the metadata getter sets it.
- Declared `dims` are characters from `TCZYX`, length equal to the source rank, no
  duplicates. An unusable declaration warns and falls back to the rank guess, never
  raises. The declared order is kept on `input_dims`; `.dims` still reports 5D order.
- `dims` travels in `reader_kwargs` so a worker re-opening the path reads it the same
  way (`source_reader_kwargs(arr)`).

Format-specific labels win over the rank guess:

| Source | Axis evidence used |
|--------|--------------------|
| ImageJ / Fiji TIFF | `frames`, `slices`, `channels`. A plain stack (`slices>1`, no `hyperstack`, no `spacing`) is read as **T**; `dims="ZYX"` keeps it as Z. tifffile's `imagej=True` default writes `channels=N`, read as C until `dims` says otherwise. Page order XYCZT. |
| Plain TIFF (no axis tags) | pages go on **T**; a three-letter `dims` (`"TYX"`, `"ZYX"`, `"CYX"`) puts the one populated axis on the axis named (`tiff._apply_dims_override`, `_declared_layout`). The Studio's Page Axis panel and `mbo view --dims` are the same `dims`. |
| OME-TIFF | `SizeT`, `SizeZ`, `SizeC`; page order from `DimensionOrder`. |
| ScanImage TIFF | `metadata/scanimage.ScanLayout` from `si`, volumes counted from the pages (never `numVolumes`). LBM (an AI port saves several channels; without virtual channels, more than four saved) puts beamlets on Z and ports on C. Piezo (`hStackManager.enable`, or `hFastZ.enable` with several slices) puts slices on Z and volumes on T; a slow stack's repeats per slice follow their slice on T unless `average_frames`; fast-z flyback frames are dropped. Pollen (LBM + piezo) puts piezo positions on T. single_plane has Z=1 and every saved PMT channel on C. mROI strips are cut where `pixelResolutionXY` and a whole number of fly-to lines fill the page. |
| Multi-file TIFF | `planeNN` in the filename groups files onto Z; otherwise files concatenate along T; `roiN` yields one array per ROI. |
| Suite2p dir | `ops.npy` per plane dir, or suite2p 1.0's `settings.npy` + `reg_outputs.npy` + `detect_outputs.npy` read as one ops dict (`file_io.load_plane_ops`; `ops.npy` wins when both exist; raw binary `data_raw.bin` or `raw_data.bin`); plane dirs stack onto Z; T comes from the binary's file size, not `ops["nframes"]`. |
| MESc | `MethodType`: 1 timeseries `(T, C, 1, Y, X)`; 2 z-stack `(1, C, Z, Y, X)`; 6/7 linescan `(T, C, R, n_lines, width)`; 8 chessboard and 9/10 ribbon `(T, C, R, Y, X)`; 11 multicube has real depth on Z. `metadata["mesc_z_axis_meaning"]` says whether Z is `roi_index`, `depth` or `none`. |
| Intan RHD | no image: `(T, C, 1, 1, 1)` float32, T the samples at the amplifier rate, C the amplifier channels (µV), board ADC inputs (V) and digital inputs (0 / 1) named by `channel_names`, `channel_units`, `channel_kinds`. A recording is the files of one folder whose timestamps continue (`intan.rhd_recordings`); a file opens the recording it is part of, a folder its first. |
| Bruker HDF5 | the dataset's HDF5 dimension labels (`t z y x c`); `element_size_um` in the stored order of the spatial axes. |
| lab4 H5 | `/imaging/data` is `TZYXC` (`TRYXC` for an AOD scan, ROIs on Z) unless HDF5 dimension labels say otherwise; claimed when `/imaging` carries `frame_rate_hz` (`Lab4H5Array`). |
| H5 | dataset rank per the table; `imaging/data` 5D is `TZYXC` (Mini2P); a 4D dataset with `scan_mode` + `n_channel == shape[-1]` is `TYXC`. |
| Zarr | array rank per the table; a directory of `.zarr` stores stacks them onto Z. |
| IsoView | tree layout: TM folders → T, cameras/views → C, volume → Z. |

Pinned by `tests/test_numpy_dims.py`, `tests/test_imagej_stack.py`.

### 5.3 Indexing

- `__getitem__` takes numpy 5D semantics: a key shorter than 5 is padded with
  `slice(None)`; integer axes squeeze out; `Ellipsis` expands. Wrappers over a
  natural-rank source map keys with `arrays._base._index_5d_into_raw`.
- `np.asarray(arr)` returns one representative `(Y, X)` frame, never the whole array.
  Use `arr[:]` or chunked reads for the data.
- Reductions (`mean`, `max`, `min`, `std`, `var`, `sum`) match numpy and stream in
  chunks above 100M elements (`ReductionMixin`).
- `arrays._base.temporal_mean(arr)` is the per-pixel mean over T as `(C, Z, Y, X)`
  float32; a reader that can do better overrides it (`MescArray` reads each raw
  channel once). The viewer's Mean Subtraction and Invert Deflection use it, never the
  Signal Quality samples, which are strided and binned.
- `arr.vmin` / `arr.vmax` are the display range of the representative frame.

### 5.4 Views and sanctioned exceptions

Read-time views wrap a 5D array and stay 5D: `FrameAveragedView` (temporal binning,
T // N), `PhaseCorrectedView` (bidirectional scan phase), `AxialShiftView` (per-plane
shifts; changes Y/X when enabled), `InvertedDeflectionView` (float32, `2 * mean -
frame` about the whole source's temporal mean; the `invert_deflection` read feature,
the viewer's Invert Deflection as data), `RegisteredView` (float32; each z-plane's
frames moved by the shifts of its masknmf registration file, every channel of the
plane alike, a plane with no file as recorded; `imread(path, registration=True)`
takes the files in the ROI folder, a list takes those; the innermost view, under any
frame averaging). `base_array(arr)` unwraps them for `isinstance` checks;
`registered_view(arr)` is the `RegisteredView` in the chain or None. A registration
file names the plane of the recording it was estimated on, so a reader whose
selection moves planes along Z says which it holds (`MescArray.planes`, 1-based,
under `roi=N`; `recording_planes(arr)` reads it) and the shifts follow the plane; a
file of another frame count, of a plane not on the Z axis, or of another recording
of the same file (a `reader_kwargs` entry both name with different values) is
refused.

Four objects deliberately report a different rank:

| Object | Reported shape | Why |
|--------|----------------|-----|
| `BinArray` | the shape you passed, usually `(T, Y, X)` | suite2p's input format; suite2p reads it 3D |
| `MP4Array` | `(T, Y, X)` | video, not a dispatch target |
| `_ChannelView` (`imread(path, channel=n)`) | `(T, Z, Y, X)` | feeds single-channel pipelines that expect TZYX |
| `SqueezedView` (`arr.squeeze()`, `imread(squeeze=True)`) | size-1 T/C/Z dropped | notebook ergonomics; `.base` is the 5D array; writers use the base |

All four still implement `_shape5d()` and `nt/nc/nz/ny/nx`, so writers and pipelines
never branch on rank.

### 5.5 `imread` dispatch

1. `np.ndarray` → `NumpyArray`. A `SqueezedView` → its base. An object with
   `_imwrite` and `shape` → returned unchanged.
2. A path inside a `.zarr` store is redirected to the store root.
3. Every class in the `mbo_utilities.lazy_arrays` entry-point group (plus
   `register_array_class` calls) is asked `can_open(path)` in descending `PRIORITY`;
   ties keep entry-point order; first `True` wins. Today: `IsoviewArray` 90,
   `MasknmfRunArray` 75, `ResultsArray` 70, `Lab4H5Array` 65, `MescArray` 60, `IntanArray` 55,
   `BrukerArray` 60, everything else 50 (the ScanImage subclasses too: a file is
   part of one acquisition, so a folder concatenates; `ScanImageArray` 40,
   `TiffArray` 30).
4. Inputs no class claims (file lists, `.bin`, `.klb`, `.mp4`, `reg_tif/`, mixed
   directories) fall through to the legacy chain in `reader._imread_impl`.
5. A directory or list of files a class above 50 claims (Bruker h5, MESc: whole
   recordings each) opens one through the class of the highest `PRIORITY` among them,
   the first by name for a directory and the first listed for a list, and logs the
   files it does not hold (`reader._open_first_recording`);
   it never reaches a suffix reader that would guess the axes and never concatenates.
   A directory or list of suffix-level files (TIFF, plain h5) still concatenates
   through the legacy chain.

`can_open` must be cheap (suffix, header, sidecar presence) and never raise. Add a
class by listing it in `pyproject.toml` under `[project.entry-points."mbo_utilities.lazy_arrays"]`.

Read-time kwargs `channel`, `frame_average`, `registration`, `squeeze` are consumed
by `imread` itself; `unit` (MESc), `dataset` (H5), `dims` (TIFF/NumPy/Zarr) reach the class and
round-trip through `arr.reader_kwargs`.

### 5.6 Writers: what goes on disk

`imwrite(arr, outdir, ext=...)` always receives a 5D array. Per-format rank and
metadata placement are fixed:

| `ext` | Layout on disk | Rank rule | Axis labels on disk | Metadata placement |
|-------|----------------|-----------|---------------------|--------------------|
| `.tiff` / `.tif` | one ImageJ hyperstack BigTIFF | pages in **TZCYX** order (ImageJ XYCZT); `frames`, `slices`, `channels` always stamped | ImageJ tags + `Info` JSON (tag 50839) | ImageJ: `spacing`, `finterval`, `unit`, `XResolution`/`YResolution`; full dict after `strip_for_export` in `Info` |
| `.zarr` | one Zarr v3 group, array `0`, sharded per (c, z) | **4D TZYX** when C == 1, **5D TCZYX** when C > 1 | `dimension_names` (lowercase) and `attrs["dims"]` | `attrs["ome"]` NGFF 0.5 multiscales with axes + per-axis scale; every other key as a group attr; `0/.attrs["scale"]` for napari; `attrs["scanphase"]` when phase correction was baked in |
| `.h5` | one file, dataset `/mov` (override `dataset_name`) | 4D TZYX when C == 1, 5D TCZYX when C > 1 | `dset.attrs["dims"]` | root attrs = flat metadata (scalars as-is, others `str()`) |
| `.bin` | `zplaneNN_tpAAAAA-BBBBB/data_raw.bin` per plane (+`data_chan2.bin`) | 3D TYX int16 per (c, z) | none | `ops.npy` beside it via `write_ops`; `scanphase.npy` sidecar |
| `.npy` | `tpAAAAA-BBBBB[_chNN]_zplaneNN.npy` per (c, z), `ch` when C > 1 | 3D TYX | none | packaged with the array (`npz` layout, `.npy` suffix) |
| `.mp4` | one file per (z, c) | video | none | none |

- Filenames come from `features/_dim_tags.OutputFilename`: tags in T, C, Z order,
  spatial dims omitted, `tp` zero-padded to 5, `zplane`/`ch` to 2, ranges as
  `start-stop[-step]`; the suite2p `.bin` layout is the one exception (`zplane` first,
  to match `lbm_suite2p_python`). The same vocabulary (`TAG_REGISTRY` + `DIM_ALIASES`,
  `session` is `S`) reads tags back with `filename_tags` (`plane_03.bin` → `zplane03`,
  `mouse_V1_session1.tif` → `session01`; one-letter labels and unknown words such as
  `stan112` are not tags); the results zarr is named from them (§7.5). A new tag label
  goes in `TAG_REGISTRY`, never in a regex elsewhere.
- Every writer computes its metadata through `OutputMetadata(source, source_shape,
  source_dims, selections)` so `dz`, `fs`, `num_zplanes`, `num_timepoints`, `Lx`, `Ly`
  follow the selection (§6.6). Never re-stamp those by hand.
- Reading any written file back yields the 5D shape it was written from.
- An array whose frames are one pixel is a time series: `.zarr` and `.h5` chunk it
  along T (`_writers.SAMPLE_CHUNK_BYTES` per chunk), `.npy` writes it as is, and
  `.tiff`, `.bin` and `.mp4` raise.

Pinned by `tests/test_roundtrip.py`, `tests/test_zarr_chunking.py`,
`tests/local/test_metadata_carrythrough.py`.

### 5.7 Selections and ROIs

- Public: `planes`, `timepoints`, `channels` (1-based int, list, or `"start:stop:step"`),
  `num_timepoints`, `num_zplanes`. `frames` and `num_frames` are deprecated aliases
  that warn.
- Internal: `selection_to_indices(arr, {...})` → `{"T": [...], "C": [...], "Z": [...]}`
  0-based; `to_lsp_kwargs` re-emits 1-based `timepoints`/`planes`/`channels` for
  `imwrite` and `lbm_suite2p_python`; `to_isoview_kwargs` emits 0-based
  `timepoints`/`cameras`. Axis aliases (`view`, `cam`, `plane`, `tile`, ...) resolve
  through `_dim_labels._SLIDER_NAME_ALIASES`.
- `arr.roi`: `None` = stitched full FOV, `0` = split every ROI, `n` = ROI n, list =
  those ROIs. `imwrite(roi_mode=RoiMode.concat_y | separate)`; `separate` fans out one
  `roiNN/` directory per ROI.

Pinned by `tests/test_selection_indices.py`.

### 5.8 Motion correction

`arr.motion_correction` is the shifts a stage applied, a `features.MotionCorrection`
or `None` (`LazyArray` answers `None`; a reader overrides it; nothing in `gui` names a
source):

| Field | Meaning |
|-------|---------|
| `source` | the stage, as a plot labels it: `RTMC` for an AOD scan, `suite2p` for a suite2p run, `masknmf` for a `RegisteredView`'s registration files |
| `unit` | `um` for the AOD's real-time correction, `px` for a registration's offsets |
| `traces` | `{label: (t, shift)}`, `t` in seconds on the recording's T axis, one trace per axis; a label starts with its axis letter (`X`, `Z layer 3`) |
| `planes` | `{label: z}` for a stage that ran per z-plane; a label left out applies to every plane |

- `MescArray.motion_correction` is the `total` RTMC curves (`rtmc_motion`); the
  `intercycle` increments stay on `arr.rtmc`. A unit that armed RTMC without it ever
  moving reports `None`.
- `Suite2pArray.motion_correction` is each plane's rigid `xoff` / `yoff` from its
  `ops.npy`, in px, at `frame / fs` (frames without an `fs`); a plane with neither, or
  both all zero, gives no trace; no trace at all is `None`. One plane's traces are `X`
  and `Y`; a volume's are named after their plane dir (`X zplane03_tp00001-01574`) and
  listed in `planes`, and the Traces tab draws only the plane on screen
  (`MotionPlot.draw(z=slice.z)`, y refit on a plane change). Nonrigid block offsets
  (`xoff1` / `yoff1`) are not shown. `suite2p.registration_shifts` builds it for
  `Suite2pArray` and `Lab4H5Array`, whose `motion_correction` is the newest suite2p
  run beside its H5 (`<params uuid>/suite2p/plane<N>/`, `lab4.suite2p_run_planes`).
- GUI consumers: the Traces tab draws the shifts as a panel of masknmf's `TracePlot`
  over the traces (§7.6, `manual_roi._motion_lines`, interpolated onto the viewer's
  frames); `gui/imgui/motion.MotionPlot` draws them for the curation dashboard. Both sit
  behind one `MC` checkbox and
  neither clamps its x axis to the traces on disk: a run on a frame window leaves
  shorter traces than the recording.

Pinned by `tests/test_motion_plot.py`, `tests/test_mesc.py`,
`tests/test_suite2p_results.py`.

### 5.9 Behavior

`arr.behavior` is what the animal did, a `behavior.Behavior` or `None`, on the
recording's clock like §5.8, in the three parts NWB and Neo use:

| Field | Meaning | NWB / Neo |
|-------|---------|-----------|
| `signals` | `{name: BehaviorSignal(t, values, unit)}`: continuous measurements (`position` in mm, `speed` in mm/s) | `TimeSeries` / `AnalogSignal` |
| `events` | `{name: t}`: instants (`lick`, `reward`, `lap`) | events / `Event` |
| `epochs` | `{name: (n, 2)}`: start and stop of intervals (a reward zone, a trial) | `TimeIntervals` / `Epoch` |
| `sync`, `offset_s` | the imaging sync pulses on the logger's clock, and the logger time the recording started at (`sync[0]`, else 0); every other time is already shifted by it | |
| `source`, `subject`, `start`, `path`, `info` | logger and version, animal, wall-clock start, file, logger settings verbatim | |

- A behavior log is a file of its own, so no reader deposits it. `LazyArray.behavior`
  is a settable facet; `behavior.behavior_for(arr)` fills it on first use with
  `find_behavior(arr.source_path)`: a file a reader knows (`READERS`, by suffix) beside
  the recording, one folder up or in a sibling `behavior*` folder, named after the same
  subject and day (the first two `_` words, `u005a04_20260915`). The answer, found or
  not, is kept on the array.
- One reader: `behavior/tdml.py` for BehaviorMate's newline-delimited JSON. Treadmill
  position wraps at `track_length` (the speed unwraps it) and is zeroed after each
  lap's inter-trial interval (a jump above `MAX_SPEED_MM_S` is NaN in the speed). The
  reward valves are every valve but `sync_pin`; each context id is one epoch kind. A
  new logger is a function in `READERS`, nothing else.
- One GUI consumer: `gui/imgui/behavior.BehaviorPlot`, drawn over the trace panels by
  the Traces tab, x range held on theirs (`x_limits`), behind a `Behavior` checkbox.
  Three layers: epochs as translucent bands over the full height, the first signal on
  the left axis and the second on the right over the upper part, events as a raster
  strip along the bottom (`LANE_SHARE`: one lane per kind, a tick per event, the name
  at the left edge). Bands and lanes sit on a hidden third axis locked to lane units so
  zooming the signals never moves them; every layer is a legend entry. Never draw
  events as full-height lines: a few thousand licks bury everything. `shade_into` puts
  the same bands behind another implot plot; the Traces tab gives masknmf's
  `TracePlot` the epochs as its `span`s instead. It seeks the playhead like the motion
  plot.

Pinned by `tests/test_behavior.py`, `tests/test_manual_roi.py`
(`TestTracePlotView::test_a_recordings_behavior_rides_over_the_traces`).
