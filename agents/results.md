# AGENTS.md §7.5

Part of `AGENTS.md`, which indexes it; section numbers are AGENTS.md's.

### 7.5 The results zarr

Native outputs differ per pipeline (§7.4's suite2p files, the vnoiser pipeline's `PF`
pickles). `mbo_utilities/results.py` fixes the one shape they all mold into, the
standard output format; a pipeline's native files stay its cache and compatibility
layer.

```
<stem>.<stamp>.<pipeline>.zarr/      zarr v3 group; attrs: mbo_results (schema version),
                                     pipeline, created, tags, units, source, settings,
                                     metadata (after strip_for_export), provenance
  <unit>/                            one group per plane (zplane01) or scan (scan35)
    attrs: kind, index, fs, n_rois, n_timepoints, roi_names, member_kind, image_shape,
           + whatever the pipeline adds (scan_id, source_unit, plane_dir, ...)
    traces/<kind>                    (n_rois, n_timepoints) float32; kinds: raw, neuropil,
                                     dff, zscore, denoised, spikes (TRACE_KINDS)
    rois/offsets  rois/member  rois/weight
                                     ragged membership: ROI k is member[offsets[k]:offsets[k+1]];
                                     pixels as flat y * X + x (member_kind "pixel") or line
                                     indices ("line"); weight is suite2p's lam or 1.0
    rois/iscell                      (n_rois, 2) float32
    members/<kind>                   (n_members, n_timepoints) the members' own traces when
                                     they have them (a line scan's lines)
    events/frame  events/roi         detected events (peaks), sorted by ROI
    images/<kind>                    (Y, X) float32; kinds: mean, max, corr, ref (IMAGE_KINDS)
  <pipeline>/                        the run's own files, in a folder named after the
                                     pipeline that wrote it (`pipeline_files`):
                                     pipeline.json, timings.json, its native h5 and npy,
                                     traces/
```

- **Naming.** `results_name(source, when, extra_tags, pipeline)`: the source
  filename's stem, `extra_tags`, the timestamp, the pipeline, dot separated
  (`session1.mesc` → `session1.2026-09-21-14-30-22.vnoiser.zarr`), written to `<pipeline>/`
  in its input's output folder (§7.6 Persistence). The stamp is local time to the second (`RESULTS_STAMP`), so a rerun is a new
  file and a listing sorts chronologically. Nothing matches a results name by
  pattern: `results_stamp(path)` reads the stamp back with `datetime.strptime`,
  `newest_results(folder, pipeline)` picks the latest run, and a run belongs to the
  recording its source block names (`results_source(path)`), so `newest_results(...,
  source=file)` and `vnoiser_run_for_mesc` never hand one `.mesc` another's run; a
  run naming no recording (the archive's PF folders) counts for any. Unit groups keep
  the §5.6 vocabulary (`unit_name("plane", 1)` is `zplane01`; scans are `scan<id>`).
- **Building.** A pipeline builds one `ResultUnit` per plane or scan, constructs
  `Results(pipeline=..., units={name: unit}, source=..., settings=..., metadata=...)`
  and calls `results.write(path)`. `Results.from_suite2p(dir, plane_dirs=None)` reads
  suite2p and MaskNMF folders into the same shape without writing: `F` → `raw`,
  `Fneu` → `neuropil`, `spks` → `spikes`, `norm_traces` → `dff` (or `zscore` per
  `norm_method`, `norm_traces_kind`), `stat` → pixel members,
  `meanImg`/`max_proj`/`Vcorr`/`refImg` → images (cropped ones put back into the full
  frame at `yrange`/`xrange`); ops through `load_plane_ops`; ROIs with no frame size
  raise. Plane dirs go in plane-number order (`zplaneNN` 1-based, vanilla `planeN`
  0-based) or the order given; a dir without `stat.npy` + `F.npy` gives no unit;
  every unit records `attrs["plane_dir"]` and `attrs["z"]`. `Results.from_pf(dir)`
  reads the vnoiser pipeline's `PF` folder (domains are the ROIs, their lines the
  members with `members/raw`, `test.h5` gives `dff` and `zscore`,
  `traces/scan<id>_f.npy` each domain's `raw`, peaks are the events; with
  `runtime.denoise` off the tables come from `pipeline.json`). Copy one of them for a
  new pipeline; never invent a trace or image kind, add it to the registry.
- **Writing.** It is the vnoiser pipeline's default
  (`VnoiserSettings.runtime.output_format == "zarr"`): the run works in a
  `<name>.work` scratch folder, writes the results file to `vnoiser/` in the input's output folder, moves
  `test.h5`, `traces/`, `pipeline.json` and `timings.json` into its `vnoiser/`
  (`pipeline_files`) and deletes the scratch folder. `mbo vnoiser --pkl`
  (`output_format == "pkl"`) writes the archive's PF folder instead. `mbo results
  <dir>` converts an existing suite2p, MaskNMF or PF folder.
- **Reading.** One generic reader. `Results.read(path)` reads a results file back
  (`.units[name]` → `ResultUnit`, every array in memory); `Results.open(path)` is the
  one door that takes a file, a folder holding one, or a pipeline's native folder.
  `imread` returns a `ResultsArray` (`results.py`, `PRIORITY` 70) for a results file,
  a vnoiser `PF` folder, or a folder holding one (`results_dir_of(path)`); its image
  is the recording when `results.source` names a reachable file (read through the
  scan's `registration` files when the block names them, found at their path or by
  name in the ROI folder; as recorded when one is gone), else a trace raster.
  No pipeline gets an array class of its own: a run's units, traces, ROIs, events and
  images are on `arr.results` (`LazyArray.results`, settable, None by default).
  `ResultsArray` sets it to what it opened; `Suite2pArray` answers
  `Results.from_suite2p` of its own plane dirs, read once, in the array's z order with
  `attrs["z"]` the 5D z (None for a registration-only run); `Lab4H5Array` the newest
  suite2p run beside its H5; `MescArray` the newest vnoiser run that processed its
  unit (§7.3). `results_pipeline(path)` and `results_summary(path)` read only
  `zarr.json` files and are what `can_open` and the run scanners use; `ZarrArray`
  declines a results file; `imread` never returns a results file as a movie of
  itself. No widget parses a plane dir: it asks the array for `results`.
- **Viewing.** The ROI widget takes every run through one door:
  `ManualRoiWidget.load_run(path)` opens a results file, one unit of one
  (`<file>.zarr/zplane01`), a suite2p plane dir, a masknmf run folder or a vnoiser
  `PF` folder with `Results.open`. A pixel unit becomes a `roi_runs.DerivedSet` (the
  unit, its footprints as `(ypix, xpix, lam)`, its `accepted` flags from `iscell`),
  keyed by `attrs["plane_dir"]` or `<file>/<unit>`; the run's files are never written
  to: accept / reject, marks, labels and group colors are curation and stay with the
  ROIs (the rois zarr's `runs` list, §7.6 Persistence). The array's own `results`
  load the same way when the widget opens (`_load_array_results`), one derived set
  per plane on its own z, `spks` as `spikes` and `iscell[:, 1]` as the ROI table's
  `prob` column. A manual run (pipeline `manual`, §7.6 Run coordinates) whose unit's
  `uids` name drawn ROIs still in the store merges into the trace table instead
  (`_merge_run_traces`, one `roi_runs.unit_trace` row per uid). A line unit becomes
  an `external` `TraceSet`: one row per ROI (`denoised`, else `dff`, else `raw`) and
  one per member line, named by ROI (`roi3`, `roi3 (raw)`, `roi3 line 12 (raw)`),
  carrying `fs`, the line on `z` (`extra["line"]`) and the pipeline's channel on
  `c`. `roi_runs.run_dir_complete` and `scan_run_dirs` treat results files as run
  dirs, the rois zarr's `runs` list restores them, and a finished `vnoiser` worker is
  adopted like a suite2p one, so a new pipeline that writes the results zarr reaches
  the Traces tab with no GUI code.

Pinned by `tests/test_results.py`, `tests/test_suite2p_results.py`,
`tests/test_vnoiser_pipeline.py`.
