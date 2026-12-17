# AGENTS.md §7 to §7.4

Part of `AGENTS.md`, which indexes it; section numbers are AGENTS.md's.

## 7. Pipelines

A pipeline (suite2p, MaskNMF, vnoiser, isoview, ROI workflow) reads a `LazyArray`
selection and writes an output directory. Every pipeline touches five surfaces; the
registration contract (§7.2) makes them one thing.

| Surface | Where | Purpose |
|---------|-------|---------|
| `PipelineInfo` | `pipeline_registry` | name, description, category, input/output patterns, marker files; drives file dialogs and `mbo info` |
| `PipelineWidget` | `gui/widgets/pipelines/<name>.py` | Run-tab config UI; declares availability, applicability, per-axis consumption |
| worker task | `gui/tasks.py::task_<name>(args, logger)` | re-opens the source in a subprocess and calls the runner |
| runner | `mbo_utilities/<name>/runner.py` (`run_plane`, `run_volume`) | the computation; GUI-free |
| CLI / HPC | `mbo <name>`, `mbo hpc run` | the same runner from a terminal or SLURM |

### 7.1 Package shape

```
mbo_utilities/<name>/
├── __init__.py   # lazy re-exports only
├── params.py     # settings dataclasses: GUI-free, JSON round-trip, defaults = the reference run
├── runner.py     # run_plane(arr_or_path, save_path, settings, ...) / run_volume(...)
├── outputs.py    # convert results to suite2p-shaped sidecars
└── qc.py         # figures (optional)
```

- Settings are nested dataclasses with `to_dict()` / `from_dict()`; stage tri-states
  use the suite2p convention `0` skip, `1` run, `2` force; each stage gates on its own
  native output file plus a settings hash, so a re-run with cached stages only redoes
  exports and figures.
- Heavy or optional imports (`masknmf`, `vnoiser`, `suite2p`, `torch`) are
  function-local inside the runner.
- Provenance: settings and source metadata (after `strip_for_export`) are written next
  to the outputs (`pipeline.json`, `mbo_provenance` attr) and `processing_history` is
  appended.
- Timing: the runner owns its step loop and closes every step (a plane, a scan's read,
  a domain's denoising, each write) with one INFO line carrying wall time, CPU time and
  process memory, one `processing_history` entry (`add_processing_step`,
  `duration_seconds`) and a `timing` summary (totals per step, per unit, peak memory)
  in the provenance; `timings.json` beside the outputs holds one flat row per step.
  `vnoiser/pipeline.py::_RunUsage` is the model; suite2p's `plane_times` and
  `hpc.write_timing_report` are the same record. Progress goes through
  `progress_callback(fraction, message)`, never a heartbeat line.

### 7.2 Registration contract

One class registers the whole pipeline. Subclass `PipelineWidget` and declare:

```python
class VnoiserPipelineWidget(PipelineWidget):
    name = "vnoiser"                       # selector label; unique
    is_available = HAS_VNOISER             # bool or property; cheap
    install_command = "uv pip install vnoiser"
    info = PipelineInfo(name="vnoiser", category="processor", ...)  # patterns + marker files
    axes_consumed = {"T": "range", "Z": "all", "C": "select-one"}  # see AXIS_MODES
    task_type = "vnoiser"                  # key in gui.tasks.TASKS
    task_func = staticmethod(task_vnoiser) # task_<name>(args, logger)

    @classmethod
    def applies_to(cls, arr) -> bool: ...  # safe before instantiation; arr may be None
    def draw_config(self) -> None: ...
```

and list it in `pyproject.toml`:

```toml
[project.entry-points."mbo_utilities.pipelines"]
vnoiser = "mbo_utilities.gui.widgets.pipelines.vnoiser:VnoiserPipelineWidget"
```

`load_entry_point_pipelines()` registers `info`; `load_plugin_tasks()` registers
`task_type` → `task_func`; the Run tab lists the class. Built-in and third-party
pipelines use the same path; nothing is hardcoded by name.

- `axes_consumed` values: `range` (user picks start:stop), `all` (whole axis, row
  disabled), `none` (axis hidden), `select-one` (single index). Default `range`.
- `PipelineInfo.category` is `reader`, `writer`, `processor` or `segmentation`.
  Readers register their own `PipelineInfo` at import (category `reader`); a
  pipeline's info lives on its widget.
- `extracts_traces = True` + `extract_traces(movie, labels)` opts the pipeline into
  the manual-ROI "Extract trace" action.
- A pipeline's widget is one object per host (`pipelines.pipeline_instance`), drawn
  by the Process tab; `open_pipeline(host, name)` selects it there and brings the tab
  forward. A widget never opens a window of its own or assumes what it is drawn in, so
  the Process tab can move into a window and back. The host calls every built widget's
  `poll()` once a frame whatever tab is showing; a widget that watches a worker it
  started does it there, never in `draw_config`.
- `seeds_from_view = True` + `seed_from_view()` sets the widget's selection to what
  the viewer shows (the recording on screen, the slice its sliders are on);
  `open_pipeline(..., seed=True)` calls it first, and `quick_pipelines(host)` lists
  the pipelines that apply and set it, which is how the MESc tab header and `Shift+P`
  offer `vnoiser` for the unit on screen without naming a pipeline. `start()` runs the
  selection as it stands without the tab on screen and returns False when the user
  has to set something first.

### 7.3 Input contract

A worker task receives a JSON dict and must rebuild exactly what the user was looking
at:

| Key | Meaning |
|-----|---------|
| `input_path` | `arr.source_path` |
| `reader_kwargs` | `source_reader_kwargs(arr)`: `unit`, `dataset`, `dims`, `frame_average`, `channel`, `registration` (the files the viewer read through) |
| `timepoints`, `planes`, `channels` | 1-based selection from `to_lsp_kwargs` |
| `fix_phase`, `use_fft`, `phasecorr_method`, `mean_subtraction`, `invert_deflection` | read features, applied by `apply_read_features` |
| `output_path` | output directory |
| `settings` | `Settings.to_dict()` |
| `_uuid`, `_log_file` | injected by `ProcessManager.spawn`; read by `TaskMonitor` and `setup_logging` (§8.3) |

The worker does `arr = imread(input_path, **reader_kwargs)`, then
`apply_read_features(arr, args)`, then calls the runner. Runners take a `LazyArray`
or a path and the same 1-based selection kwargs; they never take GUI objects. The
selection keys keep the 5D names whatever the axis means for the source; the runner
translates through the array's metadata, never the widget. On a MESc AOD unit Z is
the ROI index (`mesc_z_axis_meaning == "roi_index"`), so `planes` are the lines or
patches to process: the vnoiser runner reads only those, cuts every domain to them,
drops an emptied domain, and records `planes` and the given `domains` in the
provenance source block. `mbo vnoiser -p` sends `planes`; the vnoiser tab sends
domains instead (`axes_consumed` Z and C are `none`; the channel is the Trace
block's).

The vnoiser paragraphs of this section (domains, the domain file, the widget, runs and
the viewer, slow / fast curation, the help page) are in `agents/vnoiser.md`.

### 7.4 Output contract

Outputs are suite2p-shaped so `Suite2pArray`, the QC figures, the diagnostics and
summary widgets, and `mbo info` load them unchanged:

```
<save_path>/
  zplane01_tp00001-01574/
    ops.npy  stat.npy  iscell.npy  F.npy  Fneu.npy  spks.npy
    data.bin (registered)  data_raw.bin (optional)  scanphase.npy
  zplane02_tp00001-01574/
```

Filenames are matched; semantics may differ and the pipeline wins. Pipeline-specific
files keep their own names (`demixing_results.hdf5`, `PF/`, `norm_traces.npy`).

MaskNMF is the exception: pml_utilities only prepares the data, and masknmf's own
pipeline class runs it. The widget holds masknmf's Parameters popup
(`masknmf.visualization.imgui.parameters.Parameters`) and draws the pipeline's run
arguments (`stop_after`, `exclude_initial_frames`) under **Run** with its
`draw_param`; the worker calls
`masknmf.pipeline.run_planes(arr, save_path, config, runtime, run_args, ...)`, which
for each plane builds `plane_view` (the plane, channel and frames picked, the read
features applied, a `(T, Y, X)` `PlaneMovie`), records it in `pipeline.inputs`, runs
`PipelineCls.from_config(...).run(...)` with the view as the pipeline's first movie
argument (`data`; `glutamate_channel`, with `calcium_channel=None`), then writes the
results zarr with `masknmf.outputs.write_results`:

```
<save_path>/
  masknmf_config.json    the Parameters config the run took
  zplane01/
    20261119T183740_two-photon-calcium/   masknmf's run folder
      results.hdf5        masknmf's stage groups (`results.glutamate.hdf5` from its glutamate
                          pipeline; `arrays.masknmf_run.run_results` finds either)
      config.json         pipeline, configs, inputs.<movie argument> (path, reader_kwargs,
                          read_features, plane, z, c, frames | tp_indices, fs), run, timings
      <folder name>.log   masknmf's log
      <stem>.<stamp>.masknmf.zarr   the results file (§7.5) when demixing ran
```

- `MasknmfRunArray` (`imread(<run folder>)`) re-opens the recording from
  `inputs.<movie argument>` (older runs: `inputs.movie`; `arrays.masknmf_run.run_movie`) and
  replays the stored shifts, so the registered movie is never on disk. With Invert
  Deflection `plane_view` hands masknmf the uninverted movie and the run takes
  `indicator_polarity="negative"` (`2 * mean - x` holds a still mean against a
  moving frame, so registering it leaves motion behind).
- **View results** opens the newest run's results file in masknmf's viewer, a process
  of its own (`gui.masknmf_vis.launch_masknmf_viewer`: `mbo view <file>`), at the
  stage the run stopped (`masknmf.io.OpenedResults`: demixing, else the compression,
  else the registration) with the recording as the raw movie; File > Open on a
  results file does the same (`arrays.masknmf_run.viewer_file`). A run folder opens
  in the Studio (`MasknmfRunArray`), or in masknmf's viewer when its results file
  holds a `DemixingResults`.
- **Spike-triggered average** (`analysis/spike_average.SpikeSource`): one ROI of any
  run's `results` (§7.5) over the movie it was measured on (the run array's own movie
  at the unit's z, or a line unit's first line, cut to the frames its source block
  names; a MaskNMF run adds its compressed movie). Spikes are the unit's `events`, the
  events a `.curation` file beside the run accepts for `results.recording_id(unit,
  roi)`, or a threshold on one of its traces; motion is every `motion_correction` the
  movie went through, each on its own clock (`MotionCorrection.at`).
  `gui/spike_average_viewer` draws it as an `NDWidget` over the
  lag, `TracePlot` linked to it) and only runs in its own process
  (`launch_spike_average`, watched by `gui.launch.LaunchedWindow`): from the Traces
  tab's **Spike average**, the MaskNMF tab (newest run that demixed), the vnoiser tab
  (scan and ROI on screen), the launcher's **Spike-triggered average** entry and
  `mbo spike-average <run>`.

`hpc/` runs the suite2p pipeline only (`lbm_suite2p_python.pipeline`), configured by
`hpc.toml` (`[io]`, `[slurm]`, `[pipeline]`, `[parameters]`); a second pipeline gets
HPC support by exposing `run_volume(arr, save_path, **selection)` and a `pipeline`
key in the config.
