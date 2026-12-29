# AGENTS.md §7.3, the vnoiser paragraphs

Part of `AGENTS.md`, which indexes it; section numbers are AGENTS.md's.

**vnoiser domains.** A domain is the pixels of one or more ROIs averaged into one
trace (`analysis/roi_traces.py`, GUI-free, no vnoiser import). An ROI is one Z
index: on an AOD unit a line, patch or box cropped to `mesc_roi_extents` (a ragged
box sits at the frame's top left); elsewhere the plane's whole frame, so a
single-patch chessboard or a raster is a scan too (`arrays.mesc.is_trace_unit`: at
least `MIN_TRACE_FRAMES`). The domain file and the task's `domains` take an ROI list
(every pixel; the archive's `domain_ROInumber`) or `{"rois", "pixels", "fraction" |
"mask"}`: `bright` / `active` / `correlated` keep the top fraction of each ROI's
pixels by mean, high-passed SD or correlation with the ROI's mean (scored on
`score_seconds` from the middle of the frames read); `mask` lists flat ROI-local
pixels. `extract_traces` reads each ROI once and applies `VnoiserSettings.traces` in
order: conversion offset, background (`dim`, `outside`, a named `domain`), reference
channel (`ratio`, `regress`), inversion. dF/F and z-score are
`VnoiserSettings.dfof` (`analysis/dff.dfof_zscore`; `gaussian` is
`vnoiser.preprocess.domain_zscore` bit for bit). Polarity (`POLARITIES`): `flip_z`
(vnoiser negates z; the archive's), `invert_f` (`traces.invert`: `2 * mean - F`
before dF/F) or `none`; `VnoiserSettings.polarity` raises when both are set and the
runner reads it first. The results' `raw` kind is each domain's trace before
inversion, so the Traces tab's own Invert Deflection is the only flip applied on
screen.

**The domain file** (`annotation/domains.py`, GUI-free, no vnoiser import) is the
one table every window reads: `<stem>.domains.json` in the recording's
`roi_folder` (`domains_path`; `find_domains` falls back to a `domains.json`
beside the data, the one-table form). A `DomainFile` holds one `Layout` per set of
scans whose ROI numbers mean the same lines (scans, domains, `run`), never found
from line positions (stan110_expt1's move up to 7.6 um under one archive table),
plus the file-wide `first_env`, `labels` and `scan_labels`, and the trim: the
seconds left off the start of every scan (`trim_s`) or of one (`scan_trim`), set
in the MESc tab's `trim` column or the dashboard and read through `trim_seconds`,
and each scan's row roles (`roles`, spine or shaft), the shaft picked for a spine
(`pairs`) and the recording frames of rejected events (`rejected`), all set in the
dashboard and keyed by `role_key`: `roi<k>` for a line, a group's name, `uid<uid>`
for a drawn ROI. A drawn ROI's own role is its class in the rois zarr, not here.
An ROI's name is its domain's: `DomainFile.name_roi` (`write_roi_name`) moves a line
into the whole-ROI domain of that name, so lines given one name (`soma`, `apical1`)
are one domain, and a scan with no layout first gets one domain per ROI shared by
the scans passed. `roi_names(scan)` reads `{roi: domain}` back and `line_label` is
the one spelling of a named line (`ROI 6 (apical1)`): the Traces tab's line rows
(`StandardTraces.relabel`), the dashboard's and the reference image's caption.
A reader applies it as a frame window (`trimmed_window`; a trim as long as the
scan leaves it whole), never as a shorter
array, so what is kept stays on the recording's clock: `load_rows` stamps
`RoiTrace.frames`, the vnoiser run and preview start each scan there and a
trimmed run records `trim_s` and `scan_frames` per scan in its source block
(`results.unit_frames` reads a unit's window back). A run with `registered` (the
task's `registered`, the viewer's Registered whatever scan is on screen; `mbo
vnoiser --registered`) reads
each scan through its registration files (§5.4) and names them per scan under
`registration` in the source block; a run's line means stand in for a unit's rows
only when both were read through the same files. The vnoiser tab seeds
from the shown scan's layout before the newest run, Save and Run write the ticked
scans' layout (`put`; block ticks as given, a layout's first scan is not a file
block start), and showing a scan of another layout brings its table; `mbo vnoiser`
reads the layout of `--unit` (`read_domains(path, scans)`). The dashboard adds each
whole-ROI domain of the unit's layout as a row (`domain_means`: the lines' means
weighted by pixel count, the mean of every pixel; a pixel rule needs a pixel read
and is left out), gives every row the unit's newest vnoiser run denoised that trace
as its `denoised (vnoiser)` kind, colours a picked domain's lines on the tissue and shows the
scan's block; `mesc_reference.roi_domains` reads the layout before the newest run.
The curation window orders recordings by scan or by domain and keeps to the
blocks of one label (`Recording.block`, `labels`). A zarr run copies the previous
run's curation of every recording whose scan and domain entry held, on the same
channel, frames and planes (`results.carry_curation`).

**The vnoiser widget** holds no trace math (the preview is
`vnoiser.pipeline.preview_domain` on a `TracePreview` thread). Its Parameters popup
is drawn from `gui/widgets/pipelines/vnoiser_hints.py` (`HINTS`: label, tooltip and tier per
field; `COLUMNS`: each stage's sections), laid out as masknmf's; a new settings field gets a
`Hint` and a place in `COLUMNS` (`tests/test_vnoiser_pipeline.py`). Its domain table
(`DomainRow`: name, ROIs, pixel rule, mask, `run`) fits the scans ticked from the
screen (`_fit_domains`): one domain per ROI unless a loaded or edited table names
only ROIs those scans have; a previous run's uncut `domains` seed a scan only when it
has as many ROIs. `seed_from_view` ticks `run` on the domains holding the ROI on
screen, adding one when the table leaves it out; the task gets the ticked domains
and the background domain. `drawn_domains` turns the ROI tool's ROIs into mask
domains (`Domain.from_frame_mask`). The viewer's Invert Deflection seeds polarity
`invert_f` and stays display only. `first_env` is the ordered block starts analysis
slices by position (`scanID_1st_env`), so a run's first scan is always in it and a
label never adds or removes an entry: `scan_labels` names what changed, beside it.

**Runs and the viewer.** `MescArray.results` is the newest vnoiser run of the file
that processed the unit on screen (`vnoiser_run_for_mesc`, `unit_for_source`), never
the container's. Saved per-ROI traces (`linescan_viewer.saved_roi_traces`) are each
ROI's raw mean from that run (`members/raw`, photon counts, same channel), never a
domain's denoised trace; the curation window shows raw recordings inverted
(`EventCurationWidget.raw_inverted`, default on, `/inverted` in the recording id)
because vnoiser's dashboard looks for peaks. `ManualRoiWidget._load_array_results`
loads a run as one row per domain with every kind written (`_line_unit_rows`; member
lines are the recording's own rows; `extra["source_unit"]`; a frame-window run
carries `RoiTrace.frames`); `load_results` (Load into Traces,
`_adopt_finished_runs`, a `--pkl` PF folder) loads only the scan that processed the
unit on screen. Domains never stand in for the recording: the ROI slider plots the
line's own mean (`StandardTraces`) and a run's denoised trace of that line, drawn ROI
or algo ROI is a kind of the ROI's own row (`denoised (vnoiser)`,
`ManualRoiWidget._attach_run_kinds`, `RoiTrace.put`; a row read under frame
averaging or over other frames first takes the run's own raw trace of the ROI); a domain of several lines is
a line beside it in the same panel (`_vnoiser_rows`, `_with_run_lines`). Under the
one kind combo a row without the denoised kind picked shows the kind it is made
from (`denoised_source`), dimmed, and a row without another kind is left out; picking a domain in the trace
table moves the slider to its first line. The Traces panel's `Run vnoiser` button
(`_draw_quick_runs`: one per `quick_pipelines` entry) seeds the tab from the view,
where the rows on the plot are the run (`plotted_rois`: their lines, their drawn
and algo ROIs as mask domains named `drawn_domain_name` / `algo_domain_name`), and
starts it (`PipelineWidget.start`), opening the tab only when something is missing;
a run loads
into the Traces tab when its worker finishes (`VnoiserPipelineWidget.poll` →
`_load_traces`, which turns Manual ROI Labeling on).

**Slow / fast curation.** The curation window's second method (`m`, the radio
buttons beside the recording's name): the fast peaks inside slow events of the raw
dF/F, a port of the CA1 voltage project's `detect_slow_fast_events.detect_trace`
(`analysis/slow_fast.detect_slow_fast`, numpy and scipy; its traces match the
original bit for bit, and a peak on a slow event's last sample is kept where the
original's float round-trip of the event's bounds drops it). The input is
`annotation/slow_fast.events_positive_dff`: the run's `dff` negated unless its
`provenance["polarity"]` is `invert_f` or `none` (no polarity, an archive folder, is
negated, as the original's `-dfof_raw`); without `dff`, `dfof_zscore(raw)`; a raw
line-scan ROI is already turned over by the window and only gets its dF/F.
`SlowFastSession` has the widget's session surface (`n`, `times_s`, `visible`,
`label`, `set_labels`, ...) with yes / no by hand only, labels keyed by the peak's
sample index so a settings change keeps every label on a peak found again, and
`excluded` for a whole trace; it writes `.curation/slow_fast_curation.json` (per
recording id: settings, labels, excluded) and needs neither vnoiser nor a GUI.
`export_run_tables(arr)` detects every ROI of a run with its saved settings and
writes `export_tables`' three CSVs beside it (`TABLE_FILES`: one row per trace with
its counts, noise, d' and settings; the slow table with `slow_id`; the fast table with
the curation `label`; an excluded trace keeps its row and no events, as the
original's `excluded=True`); the Files section's **export tables** runs it off the
draw thread, or exports the opened traces when there is no run.
`gui/slow_fast_panels.SlowFastPanelsMixin` draws it in the window's own frame: A the
fast and slow traces with slow events as bands and the edge / peak SD lines, A1-A3
slow sigma, edge SD and peak SD; Detection (Decision tab) holds the rest of
`SlowFastSettings` and **exclude trace**. The title line carries `trace_dprime` (every
candidate) and `kept_dprime` (the candidates not called no), both on `raw_trace`, a vnoiser session's `confidence` in its candidate threshold (peaks above it against peaks above it on the z-score denoised with its events pointing down) and, for a scan with motion correction,
`motion_coupling`'s share and p, computed on the load worker. Sessions are keyed `(mode,
rid)` with mode `slow_fast` beside vnoiser's three; a load error is per mode
(`Recording.errors`). **compare** (`c`) draws the other method's events on the trace
(`kept_times`: every candidate not called no). `mbo_utilities.vnoiser` re-exports
lazily (`MODES` is plain), so the window and `mbo curate` run without vnoiser,
opening on slow / fast.

**Help page.** `gui/imgui/vnoiser_help.draw_vnoiser_help(is_open, keys_open)`,
opened by the vnoiser window's `vnoiser guide` button, the curation window's `guide`
(`h`), or `python -m mbo_utilities.gui.imgui.vnoiser_help` (`--frames N
--screenshot out.png`). It holds the curation window's `KEYBINDS`, imports neither
vnoiser nor `gui._setup`, and draws an opaque window whatever the host's style.
Every number it quotes is a `VnoiserSettings` or `SlowFastSettings` default and every
colour the curation window's; `tests/test_vnoiser_help.py` says which guide line to change with them.
