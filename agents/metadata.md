# AGENTS.md §6

Part of `AGENTS.md`, which indexes it; section numbers are AGENTS.md's.

## 6. Metadata: the canonical vocabulary

`arr.metadata` is a plain dict. One **canonical key** per physical quantity is
authoritative; every other spelling is an **alias** resolved by the registry in
`metadata/base.py::METADATA_PARAMS` (`MetadataParameter.canonical` is the registry's
own field name and stays).

### 6.1 Terms

- **Canonical key**: the registry key (`fs`, `dx`, `num_zplanes`). Consumers ask for
  it and only it.
- **Alias**: a key holding the same value verbatim (`PhysicalSizeX` ≡ `dx`), listed in
  `aliases`. **Transform alias**: a converted form (`finterval` = 1/`fs`,
  `XResolution` = 1/`dx`), listed in `transforms` as `(to_canonical, from_canonical)`.
- **Sampling rate** (`fs`, Hz): the rate of the array's T axis as reported: frame rate
  for a planar time series, volume rate for LBM and IsoView, per-light-path cycle rate
  for a MESc AOD scan, the binned rate after temporal binning. Invariant:
  `num_timepoints / fs` is the duration in seconds. "Frame rate" is a display alias.
  **Sampling interval** (`finterval`, s): `1 / fs`.
- **Vendor namespace**: source-specific extras keep a prefix and are never aliased:
  `si` (nested ScanImage header), `mesc_*`, `isoview` / `views` / `tiles`,
  `roi_groups`, `scanphase`.

### 6.2 The registry

| Canonical | Meaning | Unit | dtype | Default |
|-----------|---------|------|-------|---------|
| `dx`, `dy` | pixel size along X, Y | µm | float | 1.0 |
| `dz` | z-step | µm | float | `None` (LBM: user-supplied, never inferred) |
| `fs` | sampling rate of T | Hz | float | `None` |
| `finterval` | sampling interval | s | float | `None` |
| `vps` | volume rate, IsoView only | Hz | float | `None` |
| `Lx`, `Ly` | width, height | px | int | from shape |
| `num_timepoints` | size of T | | int | `None` |
| `num_zplanes` | size of Z | | int | 1 |
| `nchannels` | interleaved pages per frame in a raw TIFF (LBM: beamlets × colors) | | int | 1 |
| `num_color_channels` | size of C | | int | 1 |
| `num_mrois` | ScanImage mROI count | | int | 1 |
| `roi`, `fov`, `fov_um` | per-strip size, tiled FOV (px, µm) | | tuple | `None` |
| `dtype`, `shape`, `size` | array facts | | | |
| `stack_type`, `lbm_stack`, `piezo_stack` | ScanImage acquisition kind | | | `single_plane` |
| `frames_per_file`, `file_paths` | source file boundaries along T | | list | `None` |

`IMAGING_METADATA_KEYS` is the subset the GUI metadata viewer always shows. Canonical
values are stored at full float precision; rounding is for display only.

### 6.3 Platform key map

What each platform stores and which canonical key it resolves to. A reader deposits
the left-hand keys; the registry does the rest.

| Quantity | canonical | ScanImage (`si.*`) | Femtonics MESc | ImageJ / Fiji TIFF | OME (TIFF XML, NGFF) | Suite2p `ops` | IsoView XML | lab4 H5 (`/imaging` attrs) | PrairieView / Bruker |
|---|---|---|---|---|---|---|---|---|---|
| pixel size | `dx` `dy` | `objectiveResolution × scanfields.sizeXY / pixelResolutionXY` → `pixel_resolution` tuple | scan pattern `pixelSize` / `pixelSizeL`; a frame or z-stack: viewport `width` / X, `height` / Y | `XResolution` `YResolution` (px per unit, needs `unit`) | `PhysicalSizeX/Y` + `*Unit`; NGFF scale[y], scale[x] | `dx` `dy` (`umPerPixX/Y` legacy) | `camera_pixel_pitch_um / magnification` → `pixel_resolution_um` | `pixel_size_um` | `micronsPerPixel` XAxis / YAxis |
| z-step | `dz` | piezo: `hStackManager.actualStackZStepSize` else `stackZStepSize`; never for LBM, pollen or a disabled stack | multicube `voxelSizeZ`; z-stack `(MaxZ - MinZ) / (ZDim - 1)`; else `None` (ROI slots are not depths) | `spacing` | `PhysicalSizeZ`; NGFF scale[z] | `dz` (`umPerPixZ`, `z_step`) | `z_step` / `axial_step` | | ZSeries `positionCurrent` ZAxis step |
| sampling rate | `fs` | `hRoiManager.scanFrameRate`, else `1/scanFramePeriod`; piezo: `scanVolumeRate` (unset when repeats on T make it uneven); pollen: unset | `1000 / TStepInMs ÷ light paths` (`mesc_raw_frame_rate` keeps the scanner rate) | `finterval` (s) | `TimeIncrement` + `TimeIncrementUnit`; NGFF time scale (s) | `fs` | `vps` = `camera_fps / zplanes`; `fs` unset | `frame_rate_hz`; `frame_period` (s) | `1 / (framePeriod × planes)` |
| width, height | `Lx` `Ly` | page shape | `Channel_N` shape | page shape | `SizeX` `SizeY` | `Lx` `Ly` | `dimensions` | dataset shape | `pixelsPerLine` `linesPerFrame` |
| timepoints | `num_timepoints` | `ScanLayout.shape`: frames, volumes or piezo positions from the page count | axis 0 of `Channel_N` per `MethodType` | `frames` (or `slices` for a plain stack) | `SizeT` | `nframes` (reader trusts file size) | TM folders | dataset shape | TSeries frame count |
| z-planes | `num_zplanes` | LBM: saved beamlets per color port; piezo: `hStackManager.numSlices` | ROI count / depth per `MethodType` | `slices` | `SizeZ` | `nplanes` / plane dirs | `zplanes` = `dimensions[-1]` | dataset shape | ZSeries frame count |
| colors | `num_color_channels` | unique `hScan2D.virtualChannelSettings__N.source` ports | count of `Channel_N` | `channels` | `SizeC` | `nchannels` | cameras / views (`num_views`) | `n_channel` | `<File channel=...>` count |
| dtype | `dtype` | page dtype | `Channel_N.dtype` | page dtype | `Type` | `int16` | volume dtype | dataset dtype | `bitDepth` |

PrairieView has no reader yet; the column is the deposit contract for when one lands
(register those keys as aliases at the same time). lab4 H5 is the file every
`lab4.convert` device writes; its attribute names are registered aliases.

### 6.4 Inbound: readers

1. A reader deposits the source's keys into `self._metadata` and does not normalize.
   `MescArray._build_metadata` and `H5Array.metadata` are the models: canonical keys
   where the reader computed the value itself, source keys verbatim otherwise, vendor
   extras under a namespace.
2. Never stamp aliases from a reader (`nframes`, `num_frames`, `num_planes`,
   `frame_rate`, ...); `normalize_metadata` emits them at write time. Never round at
   ingest. Keys the registry resolves through a transform (`finterval`,
   `XResolution`, `TimeIncrement`) are deposited as-is.
3. `num_timepoints`, `num_zplanes`, `num_color_channels`, `Lx`, `Ly` must agree with
   `_shape5d()`. Shape is the truth; if they disagree, fix the dict.
4. A reader's `metadata` getter returns the dict and does not mutate it.
5. Unknown quantities stay absent. `arr.dx` returns 1.0 and `arr.fs`/`arr.dz` return
   `None` when nothing was stored; the layer cannot tell "unknown" from a stored 1.0,
   so never store a placeholder.

### 6.5 Query: consumers

- On an array: `arr.dx`, `arr.dy`, `arr.dz`, `arr.fs`, `arr.finterval`,
  `arr.num_timepoints`, `arr.num_zplanes`, `arr.nt/nc/nz/ny/nx`. This is the
  sanctioned path; it stays correct when `dims` or `metadata` change.
- On a dict: `get_param(md, "fs")`, `get_voxel_size(md)`. `get_param` walks canonical
  → aliases → `pixel_resolution` tuple → transforms; for `fs`/`finterval` it goes
  through `resolve_effective_rate`, precedence `fs` > `frame_rate` > `finterval` >
  OME time scale > remaining aliases (`fps` last), warning once per divergent alias
  set. `get_canonical_name(name)` maps any spelling to its canonical key or `None`.
- Never `md.get("fs")`, `md["dx"]`, or a hand-written fallback chain. Every such site
  is a bug the layer exists to delete.

### 6.6 Reactive core

- `LazyArray.dimension_specs` builds per-dimension `{role, size, scale, unit}` from
  `dims + shape + metadata` (`features/_dim_spec.DimensionSpecs`), invalidated when
  `dims` is reassigned. Roles: `Y`/`X` spatial, `T`/`Z`/`C` iteratable, camera/trial
  batch.
- `OutputMetadata(source, source_shape, source_dims, selections)` is the only
  output-side layer: it scales `dz` by the Z stride, divides `fs` by the T stride,
  nulls `fs` for non-contiguous T, recomputes every count and `Lx`/`Ly`, cuts every
  per-index list (`AXIS_KEYS`: channel names, MESc ROI geometry) to the selection
  (`select_axis_values`), repairs every
  rate alias present in the source, drops a carried OME block, and stamps
  `_metadata_provenance = {field: {base, stride}}` so a second hop never
  double-scales. Do not replace it with `DimensionSpecs.with_selections`.
- `FrameAveragedView` retimes through `scale_frame_rate(md, factor)`, which touches
  every registered rate spelling.

### 6.7 Outbound: writers

Emitted keys come from `OutputMetadata.to_dict()`, `to_imagej()`, `to_ome_ngff()`,
`VoxelSize.to_dict()`, `normalize_metadata()`, never from a hand-written map.

| Target | Keys written |
|--------|--------------|
| ImageJ TIFF | `frames` `slices` `channels` `hyperstack` `unit=um` `spacing` `finterval`; `XResolution`/`YResolution` = `1/dx`, `1/dy`; `Info` = filtered JSON |
| OME-NGFF zarr | `ome.version=0.5`, `multiscales[0].axes` from `dims_to_ome_axes`, `coordinateTransformations.scale` = `[1/fs, dz, dy, dx]` (with `1.0` for C); `dimension_names`; flat attrs |
| H5 | flat attrs; `dims` |
| Suite2p `ops.npy` | `fs` `dx` `dy` `dz` `umPerPixX/Y/Z` `pixel_resolution` `z_step` `Ly` `Lx` `nframes` + every timepoint alias, `raw_file`/`chan2_file`, `align_by_chan`; images and per-frame vectors restored to ndarrays (`normalize_ops_arrays`) |

`imwrite` records each write in `metadata["processing_history"]` via
`add_processing_step` (step, timestamp, version, inputs, outputs, duration, extra).

### 6.8 Export hygiene

- `strip_for_export(md)` runs before any TIFF/H5/Zarr stamp: drops `EXPORT_DENYLIST`
  (suite2p registration internals, summary images, per-frame vectors, pipeline
  settings, mbo-internal keys) and any value over 8192 elements unless allow-listed.
  Suite2p-only fields live only in `ops.npy`.
- `rebase_provenance_paths(md, anchor)` repairs or drops recorded paths
  (`PROVENANCE_PATH_KEYS`) that do not exist on this machine. Never re-embed another
  machine's paths.
- `plane_shifts` / `plane_shifts_params` survive export on purpose; viewers align
  planes from them at read time.

### 6.9 Display

The GUI metadata viewer (`gui/_metadata.py`) reads canonical values through the
registry (`label`, `unit`, `description`) and groups the rest under vendor namespaces.
The metadata editor writes canonical keys only.
