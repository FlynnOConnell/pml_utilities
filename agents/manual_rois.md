# AGENTS.md §7.6

Part of `AGENTS.md`, which indexes it; section numbers are AGENTS.md's.

### 7.6 Manual ROIs

Hand-drawn ROIs are a GUI-free, observable session model in
`mbo_utilities/annotation/` (`events.Observable`, after fastplotlib's
`GraphicFeature`: a view subscribes with `add_event_handler(fn, "rois")` and redraws
from the event). `gui/manual_roi.ManualRoiWidget` is one view of a `RoiModel`: the
glue (`__init__`, slider and playhead wiring, `add_roi`, loading runs as derived sets,
promotion, rois zarr persistence) over one mixin per concern in `gui/roi/`:

| Module | Mixin | Holds |
|--------|-------|-------|
| `_shared` | | the constants, `ROI_KEYS` / `KEYBINDS`, the help text, `_PlaneOrder`, `_RunSpec`, `unit_key`, `help_markdown` |
| `keys` | `KeysMixin` | `handle_keys`, `_keys_live`, the per-frame `_frame` hook |
| `overlay` | `OverlayMixin` | the mask / contour overlay, region drawing, pointer picking, `set_color_by` |
| `selection` | `SelectionMixin` | selection, the group buffer, labeling, marks, delete, undo |
| `jobs` | `JobsMixin` | quick and pixel traces (`measure_mean`) on background threads |
| `traces_panel` | `TracesPanelMixin` | `draw_traces`, `_sync_plot`, the motion and behavior rows, kind and dF/F settings |
| `trace_table` | `TraceTableMixin` | the trace rows behind the ROIs table: `_line_rows`, cells, stats |
| `curation` | `CurationMixin` | `draw_curation`, `draw_tab`, `draw_rois`, the labels, on-disk and exchange rows, the filter, `exchange` |

A mixin has no state of its own and no `__init__`; every attribute is the widget's. A
test that patches a module global (`measure_mean`) patches the mixin's
module (`gui.roi.jobs`), where the call lives. Names other modules import
(`PANEL_HEIGHT`, `KEYBINDS`, `attach_roi_widget`, `labels_path`, ...) are
re-exported from `gui/manual_roi` and listed in its `__all__`.

| Object | Holds | Emits |
|--------|-------|-------|
| `RoiLabelStore` | one `RoiRecord` per ROI (flat `pixels` and `weights` on one `plane`, `area`, `class_index`, `note`, `uid`, `source`, `color`, the `polygon` as drawn), so ROIs may overlap; `label_image(plane)` derived on demand; the label-name set, `plane_axes` | `rois` with `action` `add` `delete` `clear` `restore` `class` `note` `color` `labels` `tint` |
| `RoiTraceTable` | one `RoiTrace` per measurement | `traces` with `action` `add` `remove` `clear` |
| `RoiModel` | the two above plus the slider position (`view`, `plane`, `z`, `c`) | the two above forwarded, plus `view` when the plane changes |

- **Planes.** `RoiRecord.plane` is the flat index into the volume; `plane_axes`
  records which scrolling dims key planes (`(("c", 2), ("z", 3))`, z last, so a
  z-only store keeps `plane == z`). The store owns the arithmetic (`plane_of(pos)`,
  `plane_pos(plane)`, `plane_label(plane)`, `roi_z(i)`, `roi_c(i)`). Axis roles
  resolve through `find_slider_name`, so IsoView's `Cam` / `Zplane` sliders key planes
  too. T never keys a plane.
- **Traces.** A drawn ROI's trace is keyed `("roi", uid, z, c, engine)` (`ENGINES`:
  `mean`, `suite2p`, `masknmf`): the same measurement again replaces the row; another
  channel, z-plane or engine is another row. Rows that stand for no drawn ROI (an
  algorithm's component, a results file's line) are keyed `("member", source, k)` and
  are never pruned by ROI deletion. `frames` is the `(start, stop)` window read,
  `frame_average` the binning, `source` the run or origin. `RoiTrace.name` is a row's
  one display name; the table, the legend and the sort key read it, nothing formats
  its own.
- **Trace display** (`annotation/display.py`): the pipeline that produced a row
  decides how it is shown, through one `TraceProfile` per pipeline (`TRACE_PROFILES`,
  keyed by the row's `engine`, which a results file sets to its `pipeline`; a plugin
  calls `register_trace_profile` beside its `PipelineInfo`; else
  `DEFAULT_TRACE_PROFILE`): the kinds its rows can show (`DISPLAY_KINDS` =
  `TRACE_KINDS` plus `SUBTRACTED`, `raw - neuropil`, computed here and stored
  nowhere), the kind shown first (`vnoiser` opens on `denoised`, the rest on `dff`),
  the `DffSettings` for a dF/F and z-score computed from a raw row (`DFF_METHODS` in
  `analysis/dff.py`, all sized in seconds; a row with no `fs` gets a static
  percentile), whether a stored dF/F is percent (`masknmf`) or a fraction (`vnoiser`,
  `suite2p`; the plot is always percent), the raw `unit`, and, only when the pipeline
  measured a real `Fneu` (`suite2p`; never a mask `mean`, shown as measured, nor `masknmf`, whose `Fneu` is zeros),
  `neuropil` and `SUBTRACTED` with its `neuropil_coeff`. A denoised trace is named
  by what made it (`denoised_kind`: `denoised (vnoiser)`): a row carrying a
  `denoised` trace offers it under its pipeline's name with no code, a row another
  pipeline measured carries it under that name in `kinds`, and
  `register_denoiser(name, source, compute, engines)` adds one stored under another
  kind (`masknmf`: its `raw`) or computed here from a displayed kind (`gaussian`:
  `smoothed` dF/F over `DffSettings.sigma_s`). A row carries every kind in
  `kinds` (`RoiTrace.array(kind)`), and the panel and the trace table read every row
  through `display_trace(trace, kind, settings, subtract, invert, flip)`; nothing
  else decides what is subtracted or inverted (no neuropil checkbox, no second line
  under a trace). `raw` is `F`, `neuropil` is `Fneu`, `SUBTRACTED` is `F -
  neuropil_coeff * Fneu`, `dff` and `zscore` the row's own else `computed_dff` (from
  `SUBTRACTED` when the row has a neuropil, else `F`) and `computed_zscore` of it;
  `displayed_kind` and `y_label` (the row's `extra["unit"]`, else the profile's)
  report what was drawn. Deflection (`deflect`, about the row's own mean over T) is
  the viewer's Mean Subtraction and Invert Deflection unless the panel's **Trace**
  window overrides them (`trace_subtract`, `trace_invert`: `viewer`, `off`, `on`,
  resolved by `deflection()`); it applies to measured kinds and to a dF/F or z-score
  computed here, never to a pipeline's own kinds. `flip` negates whatever is shown
  and prefixes the label `-`. The plot is masknmf's `TracePlot` (**The stack**
  below): one line per row on the viewer's frames (`_on_frames`, interpolated from
  the row's `trace_axis`, NaN outside it, decimated to a min/max band above the
  panel's pixel count), its background set by `_TRACE_MODES`.
- **Trace coordinates.** `RoiModel.targets(indices, z=, c=)` says where each ROI is
  read: the mask always from the plane it was drawn on, the pixels from `z` / `c`
  when given, else from where it was drawn. The widget's `run_where` is `drawn` or
  `screen` (the slice on screen when tracing starts). Mean traces are measured by
  `annotation/measure.measure_mean` through `arrays/plane.PlaneMovie`. The ROI tool
  holds no pipeline: pipelines run from the Process tab or the Traces panel's run
  buttons (§7.3), and their results files load
  as derived sets (`roi_runs.DerivedSet`, `roi_runs.unit_trace`).
- **masknmf's curation viewer.** The ROI tool is laid out, keyed and styled as
  masknmf's `SingleSessionDemixingVis`, drawn with `masknmf.visualization.imgui`
  widgets (`TracePlot`, `draw_roi_table`, `RoiOrder`, `grid`, `section`,
  `draw_switch`, `help_mark`) and `masknmf.visualization.rois.FootprintSet`. The keys
  are one table, `ROI_KEYS`: masknmf's `DEMIXING` binds and labeling keys plus this
  tool's own; while the tool is on it claims `m` `c` `p` `h` `k` `o` and the arrows
  from the viewer's global shortcuts (`_keyboard.claim_keys`). Draw (`a`) arms a
  fastplotlib `PolygonSelector`; Add ROI (`r`) fills it into the store (`add_roi`);
  pixel traces (`p`, `add_pixel`) are `"pixel"` rows of the movie's 5x5 mean; delete
  (`d`) removes a drawn ROI and marks an algo row (`DerivedSet.discarded`, kept
  listed and pinned first until unmarked); every add, delete, mark and deselect is
  one Ctrl+z step (`_undo`). A click picks a drawn ROI before an algo one; ctrl
  toggles a row in the group (`buffer`), shift adds; a group plots one line per
  member in its `GROUP_COLORS` colour, shared by mask and table row. The tool is masknmf's two
  tabs, each a tab of the Studio's own bar: Curate (`draw_curation`: guide `h`,
  keybinds `k`, then OVERLAY, SELECTION, LABELS) and ROIs (`draw_tab`:
  masknmf's filter and the one `draw_roi_table`). The table's sortable rows are the
  drawn and algo ROIs; pixel averages and the rows that stand for no ROI (a scan's
  lines, a results file's domains: `_line_rows`) are pinned over them, and a click,
  ctrl+click or shift+click on one picks what the Traces panel plots. There is no
  table of traces. A window with no tab bar of its own (`mbo stack-annotate`) draws
  both under one bar (`draw_rois`).
- **Draw -> trace.** `ManualRoiWidget(auto_trace=True)` traces every ROI the moment it
  is added (its mean at the trace coordinates); no tab is selected for the user and no
  switch turns it off. A row of the ROIs table is `ROI N` (`roi_row_label`), its
  label the ROI's note, typed under the table; a run names a drawn ROI
  `uid<uid>` (`drawn_domain_name`), never by its label.
- **CSV export.** `annotation/traces.export_traces` is one CSV, `time_s` or `frame`
  then one column per row named by `RoiTrace.name`. The ROIs tab's exchange row runs
  it through `ManualRoiWidget.exchange(kind, path)`.
- **Any slice.** The viewer's sliders are the array's T, C, Z axes by position
  (`_dim_labels.slider_roles`, the table the viewer names its sliders from and
  `resolve_dim_labels` uses), whatever the array labels them (`Timepoint` /
  `Channel` / `ROI` for a MESc AOD unit, `Tile` / `View` for IsoView); the widget
  hands the store `axis_roles = {"z": <slider>, "c": <slider>}` so `roi_z` / `roi_c`
  and every trace decode the right slice. Every `LazyArray` is indexable in y and x
  (§5.3) and `PlaneMovie` reads only `arr[t, c, z, y, x]`, so no reader needs
  anything more for the ROI tool. Wherever the widget names an axis it uses the
  slider's own word (`ManualRoiWidget.axis_label`): on an AOD unit the Z axis reads
  `ROI 3`, never `z3` (`mesc_z_axis_meaning == "roi_index"`).
- **Line positions.** Where a MESc scan line or patch was drawn is
  `arrays/mesc_geometry.py`'s business and nothing else re-derives it: the segment the
  AOD scanned (`CoordinateMapJSON.maps[0].driftEndPoints`, or `contours` for patches;
  never the shorter hand-drawn `guideLine`, never `ROIJSON`, whose vertices are in the
  unrolled scan's pixels) in microns, where
  `ReferenceViewportJSON.geomTransTransl` is the `[0, 0]` corner of an image,
  `geomTransRot` its rotation (the full quaternion: image x, image y and the slice
  axis are its matrix's columns), rows grow with +y, and a stack's slice `k` sits
  `MinZ + k·step` along the slice axis from `geomTransTransl`. A point stored at `P` is
  found in a flat fast (AO z) stack at `P` minus the stack's mean RTMC
  (`um_to_voxels`, `voxels_to_um`). A scan shares that frame with its picture, not
  with a Z-stack. The reader flips no patch rows.
  `line_positions(path, unit)` gives each ROI `start_um` / `end_um`, `length_um`,
  `sample_um`; `image_overlays` draws them. An AOD
  unit's trace-table rows (`linescan_viewer.StandardTraces`, for every `ROI_LAYOUTS`
  layout and the `PATCH_MODALITIES`: the mean of each line or patch in photon counts,
  computed in the background unless `F.npy` or the vnoiser run's line means exist)
  are keyed `("member", "<MUnit> lines", k)` or `("member", "<MUnit> patches", k)`,
  carry `z = k`, `c` = the channel read, and the position in `extra` (`line`,
  `POSITION_KEYS`); the label is the ROI alone. Hovering a row lists the line's ends, length and sample spacing
  (`ManualRoiWidget._line_position` over `MescArray.line_positions`, the reader's
  cached facet; a results file's line rows get theirs stamped at load). A scan on
  screen turns the ROI tool on (`attach_standard_traces`) until the Widgets menu has
  set it either way, and the Traces panel shows while the rows are computed
  (`shows_traces`).
- **Placement.** `analysis/mesc_placement.place_scan` measures one scan on one stack:
  stored position + the shift that lands its picture on the stack (none under
  `NCC_PASS`), + the mean RTMC only when the ROIs' time means fit the stack better with
  it (`with_rtmc`), on the channel they fit best, never the one on screen. `confirmed`
  is that fit beating random offsets. A picture rotated against its stack is not placed.
  `mesc_reference.place_rois(mesc, stack_path, stack_key)` is one scan on one stack, the
  placement and its `image_overlays` at that shift; the reference image, the dashboard and
  `mbo stack-annotate --scan` all draw from it, in `overlay_rgb`'s colours.
- **Reference image.** `gui/mesc_reference.py` shows where an AOD unit's lines or
  patches sit: `picture_image` is the picture the ROIs were drawn on
  (`background_unit`), `stack_images` every Z-stack `place_scan` placed them on, each
  a max projection in channel `c` (at most `MAX_ELEMENTS`
  samples) carrying the unit's `image_overlays`. A Z-stack projects **only over the
  slices its ROIs sit on**, and `image_overlays` keeps an ROI only when its
  outline falls inside the stack's field **and** depth range; one outside is left out, never clamped onto an edge
  slice (2026-09-14 rig: a chessboard box 720 um under the only stack landed on slice
  0 over unrelated cells). `ReferenceView` is that set in a `SummaryImageViewer` popup (masknmf's full-FOV
  viewer; `roi_provider(key)` returns `(points, rgba, thickness)` polylines, MESc's
  colours, every ROI dimmed to `ON_ALPHA`, the slider's ROI drawn last at
  `SELECTED_THICKNESS` over a `HALO_THICKNESS` halo). A click on a line
  (`SummaryImageViewer.on_pick`, `ReferenceView.pick`) moves the ROI slider to it.
  The MESc tab opens the popup from the picture cell, reopens it on a unit switch and
  hands the host `reference_view` (a callable) the Traces panel offers as a button.
  Nothing draws ROIs on the viewer's own image; no projection of the unit itself is
  offered. The dashboard's morphology panel (`gui/dashboard_morphology.py`) shows the
  same images in the traces' colours, rows growing upward as in MESc.
- **ROIs drawn in the dashboard.** `gui/dashboard_scan.py` draws on the unit's own
  pixels and saves through `dashboard.add_drawn` / `edit_drawn`, which read the rois
  zarr fresh before each write. `mesc_geometry.frame_to_tissue` puts a frame's pixel on
  the patch's outline, in um or on a picture. The Studio looks at the file once a second
  and before each save (`take_disk_changes`) and merges by uid
  (`RoiLabelStore.take_changes`), so neither window writes over the other.
- **The MESc table.** One row per recording: a scan's picture (`background_unit`)
  and RTMC reference unit (`rtmc_unit`) fold into its row (`mesc_units.companions`).
  The `picture` cell is **one** button (`IMAGE_ICON`) that opens the reference image;
  no second button, no popup, no Z-stack column. The `ROIs` cell is a button onto one
  name per line or patch (`_draw_names` → `write_roi_name`, shared by the session's
  scans with as many ROIs of that kind); the vnoiser tab takes a table another window
  rewrote on its next poll (`_adopt_domain_file`). The `RTMC` cell is `yes` or `no`
  (`rtmc_on`: `list_mesc_units`' `rtmc` or `rtmc_armed`), detail on hover. Every header carries its meaning
  (`COLUMN_HELP`). The header's second line is the unit on screen and its actions:
  one button per `quick_pipelines` entry (`vnoiser`) that opens the
  pipeline seeded from the unit and sliders on screen (§7.2), and `Registration`.
  That button, a row's `registered` cell and File > Registration open the
  Registration window on the unit (`pipelines/registration.py`: `open_registration`,
  drawn by the host's `draw_registration_popup`, a `PipelineWidget` the Process tab
  does not list; for any 5D recording with a path), whose Run spawns
  the `register` task: `masknmf.registration.register_plane` per picked z-plane on
  the picked channel and the plane's own pixels (`roi_geometry`; a ROI smaller than
  the frame is zero padded), each writing `<stem>_<unit>_zplane01.registration.hdf5` in the
  ROI folder (masknmf's `RigidRegistrationArray.export`: shifts, no movie). The
  cell's checkbox is the host's `registered` (`PreviewDataWidget.registered`), which
  swaps the viewer onto a `RegisteredView` (§5.4) of the recording's files, so the
  ROI traces, a scan's line and patch rows, the pipelines and Save As read the
  registered frames and the `MC` panel shows the files' shifts. A recording with
  files comes on screen registered until the checkbox is cleared; `base_array` still
  finds the `MescArray`.
- **The stack.** The Traces panel is masknmf's `TracePlot` over the viewer's frames
  (seconds when the data has a rate; right-click picks frames or time, autofit, fit
  now), with no autofit so a zoom holds while selecting others; `t` keeps the
  playhead centered. Panels top to bottom: the recording's motion correction (`MC`,
  §5.8, named after its `y_label`), then the traces (named after their y label). The
  behavior raster (`Behavior`, §5.9) is a plot of its own over them, x range held on
  the trace panels'; its epochs shade the trace panels (`TracePlot.span`).
  `_sync_plot` resets the plot when frames or panels change; the panel grows by each
  part's height (`MOTION_PANEL_HEIGHT - PANEL_HEIGHT`, `BEHAVIOR_PLOT_HEIGHT`). A new
  facet sampled on the recording's clock is another `TracePlot` panel; one that is
  not (events, epochs) rides over it like the behavior.
- **Playhead.** `gui/playhead.Playhead` is the one time on screen, in seconds on the
  recording's clock (raw frames when `fs` is unknown); it emits `time` with its
  `source`. Every view keeps a `TimeAxis` (`per_second`, `offset`) and converts
  through it: the viewer's T slider (`viewer_axis`, `fs / frame_average`), each trace
  row (`trace_axis`: its own `fs` else the movie's, its `frame_average`, its frame
  window as the offset), the plot's unit (`plot_axis`: frames, seconds or ms).
  `TimeAxis.on(other)` gives the `(xscale, xstart)` a row is plotted with, so a
  windowed trace sits where it was recorded. The trace plot and the motion plot seek
  the playhead; the host's handler (`PreviewDataWidget._on_playhead`; the ROI
  widget's on a bare viewer) moves the viewer's T, whose indices event snaps
  the playhead to the frame. The ROI widget shares its host's playhead
  (`PreviewDataWidget.playhead`). A new time-bound view subscribes to the playhead
  or reads its time each frame; it never reads another view's cursor.
- **Intan window.** The Studio's Intan window is `gui/intan_app.py` in a process of
  its own (Widgets > Intan, on by default; File > Open of a `.rhd` opens one by
  hand). `gui/intan_view.IntanLink` opens it and, over a socket on this machine
  (JSON), tells it the recording on screen (`scan_message`: its Intan recording,
  start and seconds) and the playhead's time; the window sends back the time its
  cursor was dragged to and closes when the socket does. The recording on screen finds its Intan recording by `start_time`, read
  as the Intan computer's clock showed it (`intan_clock`: a `.rhd` name carries
  that clock's time and no zone; the `intan_zone` preference names the zone, this
  machine's own when empty)
  (`arrays.intan.find_intan`: its folder, one up, folders named `intan*`, `lfp*`,
  `eeg*` and the folders inside those; the one running then, clocks up to
  `CLOCK_SLACK_S` apart, of several the nearest). Its clock is the train on any
  digital input as long as the recording (`analysis.pulses.recording_train`:
  `nt / fs` within 0.1 %, starting within `CLOCK_SLACK_S` of the start by the two
  wall clocks, of several the nearest), held as
  `TimeAxis(1.0, -start)`: the panel shades the train, keeps its cursor on the
  playhead and a drag of the cursor seeks the playhead. No train of that length
  leaves the window unlinked and says so. With the window's File > Follow the
  Studio off, a recording on screen with another Intan recording leaves the one
  shown. Nothing here names an imaging format.
- **Slice.** `gui/slice.Slice` is the slice on screen the same way: every slider's
  0-based index by the viewer's dim name (`positions`), which array axis each slider
  scrolls (`roles`, from `viewer_roles`: the squeeze wrapper's kept axes when the
  viewer has one, else T, C, Z by position) and `t` / `c` / `z` by role; it emits
  `slice` with its `source` when anything but T moves. One per host
  (`PreviewDataWidget.slice`), fed by the host's one handler on `ndwidget.indices`,
  which also seeks the playhead; a widget on a bare viewer makes its own. Every view
  that depends on the channel or z-plane shown subscribes to it and never reads
  `iw.indices` itself: the ROI widget's store plane (`_on_slice` →
  `RoiModel.set_view`), its overlays and its table (the "this plane" filter turns on
  when per-plane results load, and holds a scan's line rows to the slice on screen),
  the host's mean image,
  Signal Quality's active plane (`_stats._active_stat`), the Summary Images and
  Diagnostics. Pinned by `tests/test_slice.py`.
- **Color by.** `RoiModel.column(name)` gives one number per uid (`plane`, `z`, `c`,
  `area`, `class`); `RoiModel.colorize(values, cmap, categorical)` maps them through
  a `cmap` colormap into `RoiLabelStore.tint`, a display-only colour per uid that
  `roi_rgb` prefers while set (never saved; `set_tint(None)` clears). The Curation
  tab's color by drives it (`ManualRoiWidget.set_color_by`; `peak` uses the trace
  table) and reapplies it as ROIs, labels or traces change, so overlay, table and
  legend agree without any view knowing why.
- **Shared vocabularies.** Nothing in the ROI work spells a name or a selection of
  its own: a run's units are `OutputFilename` tags in T, C, Z order (`ch01_zplane02`),
  a single ROI's run tag is the R tag (`roi02` for store index 1, 1-based like every
  tag), a full plane's dir is `results.unit_name("plane", n)`, and a run dir's
  per-slice child is recognised with `filename_tags`, never a regex. The frame
  selection is the string every Save As and pipeline row takes
  (`parse_timepoint_selection`, 1-based `start:stop:step,exclude`), kept as the
  0-based `run_tp` index list the worker tasks call `tp_indices`;
  `PlaneMovie.select(indices)` reads it (`window` is the contiguous case),
  `_slicing.index_window` says whether it is a `(start, stop, step)` window (stamped
  as `frames` on rows and runs) or a gapped list (stamped as `tp_indices`), and
  `_ops_for` scales `fs` for a stride through `OutputMetadata` (§6.6). 1-based plane /
  channel worker args come from `to_lsp_kwargs`.
- **Persistence.** Nothing is written beside the data unasked: data is often opened
  where the user cannot or should not write. Everything the widget keeps is one file,
  the rois zarr `<stem>.rois.zarr` (`annotation/ngff.py::RoiFile`,
  `annotation.paths.labels_path`), written whole on Save, or as anything changes when
  `roi_autosave` is on (off by default), into a `.tmp` sibling swapped into place. It
  is a zarr v3 group: `rois/` is the truth, ragged membership like the results
  zarr's (`offsets`, `member` as flat `y * X + x`, `weight`) plus one column per ROI
  (`uid`, `plane`, `class`, `color`, the drawn `polygon`) and the notes and sources
  in attrs, so ROIs may overlap and keep every pixel; `traces/` holds the rows of
  `SAVED_SOURCES` (quick traces and pixel averages, `raw` and `neuropil` ragged, row
  records in attrs); `labels/drawn` is an OME-NGFF 0.5 label image derived from
  `rois/` (uid per pixel, smallest ROI on top; `multiscales` axes from `plane_axes`
  plus y, x, scaled by `dz`, `dy`, `dx`; `image-label` colors and properties per
  uid; `source.image` the recording when it is a zarr) for napari, and nothing here
  reads it back; the root attrs hold `mbo_rois`, `shape`, `plane_axes`,
  `label_names`, `next_uid`, the `source` block and `runs` (the loaded runs with
  their curation: `discarded`, `classes`, `colors`, `iscell` overrides).
  `annotation.write_label_image` writes any label image that way
  (`arrays/suite2p._add_suite2p_labels` uses it for a converted zarr's
  `labels/suite2p`). A restore reads the ROI folder, then where it was saved before (`saved_file`); a file
  saved for data of another shape is left alone and the data saves as
  `<stem>_<nz>x<ny>x<nx>.rois.zarr` (`_save_suffix`). The ROI folder
  (`annotation.paths.roi_folder(fpath, root, tag)`, `LazyArray.output_dir`) is the one folder
  everything made from a recording is written to: `<stem>_processed/` beside a file (a
  directory is its own), or `<root>/<name>_<hash of the path>/` when the user picks a
  folder (`roi_folder`). An output sits at the level it covers: what belongs to the whole
  file at the top (the domain file, `vnoiser/`), what belongs to one recording of a file
  holding several in `<tag>/` (`unit_tag`: its rois zarr, registration files, dashboard
  `figures/`, and a pipeline's default folder `<pipeline>/`, `pipelines._base.default_output_dir`).
  With a folder picked, a reader still finds files in `<stem>_processed/` and older ones flat
  beside the data (`saved_file`); nothing is written there. No caller passes the folder
  preference down: `roi_folder` reads it.
  Both options live in `preferences`, set from the ROIs tab's OVERLAY > on disk row. Tints live for the session. Ctrl+z is a stack
  of store snapshots (`_push_undo` before every add, delete, mark and deselect;
  `undo` restores the store in place, `RoiLabelStore.restore`, one `restore` event).
  A file holding several recordings (a `.mesc`) keeps all of it per recording:
  `unit_key` (`manual_roi.unit_key`, the base array's) names the files
  `<stem>_<tag>.rois.zarr`
  (`labels_path(fpath, tag)`, tag `MSession_0_MUnit_3`), and a unit
  switch (`MescTabWidget._install`) parks the outgoing widget's store and runs under
  its unit and rebuilds the widget for the incoming one.

Pinned by `tests/test_roi_model.py`, `tests/test_playhead.py`,
`tests/test_trace_display.py`, `tests/test_manual_roi.py`
(`TestRunCoordinates`, `TestAutoTrace`, `TestRoiPipelineTab`, `TestPlayheadWiring`,
`TestColorBy`, `TestSliderRoles`), `tests/test_roi_runs.py`.
