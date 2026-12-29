# AGENTS.md

Single source of truth for any agent (human or AI) contributing to pml_utilities.
The importable package is `mbo_utilities`; `pml_utilities` is only the distribution
name. `CLAUDE.md` imports this file and `STYLE.md`. Where code and this file
disagree, this file wins: fix the code when you touch it, and record anything you
cannot fix in `CONFORMANCE.md`.

§5 to §8 are summarized here and written out in `agents/`; a reference to
`AGENTS.md §7.6` is found there. Read the file a section names before changing the
code it covers.

---

## 1. Project layout

```
pml_utilities/
├── mbo_utilities/            # importable package
│   ├── lazy_array.py         # LazyArray base + imread dispatch registry (stdlib only)
│   ├── reader.py             # imread()
│   ├── writer.py             # imwrite()
│   ├── _writers.py           # per-format writers, ops.npy, processing_history
│   ├── squeeze.py            # opt-in SqueezedView
│   ├── arrays/               # one LazyArray subclass per format + read-time views
│   │   ├── _base.py          # _imwrite_base, ReductionMixin, TiffReaderMixin, DIMS
│   │   ├── features/         # dims, tags, slicing, selection, roi, phase, frame average, stats
│   │   ├── tiff.py zarr.py h5.py bruker.py numpy.py bin.py mesc.py suite2p.py mp4.py intan.py
│   │   └── isoview/          # IsoView light-sheet trees (four layouts, one class)
│   ├── metadata/             # canonical vocabulary, alias resolution, OutputMetadata
│   ├── pipeline_registry.py  # PipelineInfo + entry-point loading
│   ├── femto_api.py          # MESc's FemtoAPI server over a plain websocket: commands on a thread, each exchange timed and captured; gui/realtime_app.py is its window with live sleep stages (`mbo realtime`)
│   ├── results.py            # the results zarr every pipeline molds into + ResultsArray (§7.5)
│   ├── masknmf/              # plane_view + run_planes: masknmf's own pipelines per plane, then the results zarr; registration.py: one rigid shifts file per z-plane
│   ├── vnoiser/              # pipeline package: params / runner / outputs
│   ├── annotation/           # drawn ROIs: store, OME-NGFF rois zarr, paths, mean traces (measure.py)
│   ├── dashboard.py          # a .mesc unit's line and drawn-ROI traces (cached), processed, as stacked figures with scale bars; gui/dashboard_app.py is its hello_imgui window (`mbo dashboard`), gui/dashboard_scan.py its Scan panel: the unit's own pixels as a mean or a movie, and the spines and shafts drawn on them
│   ├── dashboard_sheet.py    # the spine / shaft summary sheet: one page of the dashboard's rows, their local and global events and spine / shaft pairs
│   ├── hpc/                  # submitit/SLURM runner for the suite2p pipeline (`mbo hpc`)
│   ├── gui/                  # The Studio (imgui + fastplotlib)
│   │   ├── gateway.py        # `mbo serve`: launcher + one studio_server process per browser session
│   │   ├── studio_server.py  # one Studio on a BrowserCanvas (canvas_server.py), served over http
│   │   ├── window_server.py  # the Intan window, the dashboard or the stack annotator on a BrowserCanvas, one per process
│   │   ├── playhead.py       # one time in seconds shared by every view (§7.6)
│   │   ├── intan_panel.py    # an Intan recording's panels (recordings, rows, traces), drawn into any window; a row is a channel, the difference of two (EEG, EMG; `intan_differences` preference), a per-frame camera table's column, the sleep stages (scored when a recording with an EEG and an EMG row opens) or a per-epoch number they were decided from; intan_app.py docks them in a window of their own (`mbo intan`), which intan_view.py opens from the Studio and keeps on its playhead (§7.6)
│   │   ├── stack_annotate.py # `mbo stack-annotate`: XY, XZ, YZ and 3D views of a Z-stack over the ROI tool, a brush on all three planes (masknmf's `paint_disk` / `apply_brush`), the trace (stack_trace_layer.py), a MESc scan's ROIs placed on it (stack_scan_layer.py)
│   │   ├── widgets/pipelines # Run tab: one PipelineWidget per pipeline
│   │   ├── tasks.py          # worker task table: task_<name>(args, logger)
│   │   └── _worker.py        # python -m mbo_utilities.gui._worker <task_type> <args_json>
│   ├── analysis/             # scan-phase, linescan, phasecorr math, MESc stack placement; filters.py: zero-phase trace filters sized in Hz and ms; trace_readouts.py: spectrum, correlation, triggered average, d', motion coupling; neurite_tracing.py: one z-stack channel traced into paths and link proposals (skan); soma_distance.py: a trace measured from its marked soma, and each scan ROI's distance along it; pulses.py: the pulse trains on a digital line and the one a recording's frames clocked; frame_tables.py: a camera's video and per-frame CSV (pupil, eye) placed on the digital line with as many pulses as it has frames; sleep_stages.py: SomnoScope's stages of an EEG and EMG pair, written to `<stem>.somnoscope/` (the mbo cache when the recording's folder is read only) with the channels and notch they came from, read back by epoch with the corrections of SomnoScope's review window, which the Intan window's `review` opens on a cache written beside them; live_staging.py: the same stages, one 5 s epoch at a time, of a recording RHX is still writing
│   ├── annotation/           # GUI-free manual-ROI model: label store, trace table, RoiModel, NGFF labels zarr; slow / fast event curation; the domain file; the trace zarr of `mbo stack-annotate` (neurite_trace.py)
│   ├── cli.py                # `mbo` (click)
│   └── assets/docs/          # in-app help pages
├── pollen/                   # pollen calibration (console script `pollen`)
├── hpc/                      # legacy sbatch scripts; fallback for `mbo hpc`
├── tests/                    # pytest; tests/local/ needs real data
├── docs/                     # Sphinx book theme + MyST
├── scripts/ demos/ examples/ docker/
└── pyproject.toml            # pins, entry points, ruff
```

`pip install -e .`, Python 3.12.7 to 3.13, `uv` for environments. Console scripts
`mbo`, `pollen`. The base is the reading and writing core (numpy, scipy, h5py, tifffile, zarr,
tqdm, click) and adds no package to a masknmf install. Extras: `gui` (The Studio),
`qt`, `video`, `codecs`, `pyramid`, `dask`, `hpc` (submitit), `server`
(uvicorn, websockets, av), `napari`, `notebooks`, `suite2p`, `annotate` (skan, for `mbo stack-annotate`), `vnoiser` (the voltage pipeline, from PyPI), `all`. Every base dependency is imported somewhere under
`mbo_utilities/`; a package one optional command needs is an extra, with the install
hint in its `ImportError`. Entry-point groups: `mbo_utilities.lazy_arrays` (readers),
`mbo_utilities.pipelines` (pipelines).

- `lbm-suite2p-python` is in the `suite2p` uv dependency group only: it depends on the
  PyPI `mbo_utilities`, which `[tool.uv] override-dependencies` removes for a checkout;
  a consumer installs the `suite2p` extra (suite2p, rastermap) and then
  `uv pip install --no-deps lbm-suite2p-python`.
- fastophys (masknmf-toolbox until 2026-12-17) is not a dependency; the user installs it
  from PyPI (`MASKNMF_HINT`, the `dev` uv group). The ROI tool draws with its imgui
  widgets (§7.6); the MaskNMF pipeline runs it. `import mbo_utilities` never imports it; only GUI
  modules and runners do. Results, tasks and run folders still name the pipeline `masknmf`.

## 2. Layer responsibilities

| Layer | Responsibility | Must not |
|-------|----------------|----------|
| `lazy_array` | `LazyArray` base, 5D accessors, `register_array_class`, `_dispatch` | Import numpy, tifffile, zarr, or any `arrays` module |
| `arrays/*` | Open one format lazily; deposit the source's metadata; implement the 5D contract (§5) | Normalize metadata; write files; import `gui` |
| `arrays/features` | Dims, tags, selection, ROI, phase, frame average, stats; format-agnostic | Know about any one file format |
| `metadata` | Canonical vocabulary, alias resolution, `OutputMetadata`, ScanImage parsing | Read pixels |
| `writer` + `_writers` | `imwrite`; emit canonical values under each format's keys; `ops.npy`; provenance | Hand-roll alias fan-out; every emitted key comes from the registry or `OutputMetadata` |
| `masknmf` `vnoiser` `hpc` | Run a pipeline from a settings dataclass; write its outputs (§7.4) | Import `imgui_bundle`, `fastplotlib`, or `mbo_utilities.gui` |
| `gui` views | Draw what the array answers (`results`, `motion_correction`, `behavior`) at the position the host's `Slice` and `Playhead` say is on screen (§7.6) | Read `iw.indices` itself; parse a pipeline's files; name a format |
| `gui/widgets/pipelines` | Draw a pipeline's config; spawn its worker task | Compute inline; hold pipeline math |
| `gui/tasks` + `gui/_worker` | Re-open the source in a subprocess and call the runner | Depend on GUI state; args are JSON |
| `gui/gateway` | Start, proxy and stop one `studio_server` process per browser session; browse folders | Import fastplotlib, `rendercanvas.auto` or any viewer; hold more than session bookkeeping |
| `cli` | Thin click wrappers over `imread`/`imwrite`/runners | Hold logic unreachable from Python |

If a change crosses a boundary, split it into two PRs or justify it in the description.

## 3. Coding standards

`STYLE.md` holds the rules ruff cannot check: dependencies, functions, comments,
logging, errors, scope of a change, indexing. `pyproject.toml` `[tool.ruff]` holds
the rules it can; `.github/workflows/format.yml` applies them on every push to
`main`. Gaps between the two and the code are listed under **Style** in `CONFORMANCE.md`.

## 4. Docstrings

Numpy style (ruff `pydocstyle` convention `numpy`). Content rules are in `STYLE.md`.

## 5. Lazy arrays: the 5D contract

Full text: `agents/lazy_arrays.md`. Read it before touching `lazy_array.py`, `reader.py`,
`writer.py`, `_writers.py` or `arrays/`.

- `imread()` returns a `LazyArray`; `.shape` is always `(T, C, Z, Y, X)`, size-1 axes kept.
- A subclass implements exactly `_shape5d()`, `__getitem__`, `dtype`, `can_open()` and sets
  `self._metadata`.
- A source with no axis labels is read by rank: 2D `YX`, 3D `TYX`, 4D `TZYX`, 5D `TCZYX`;
  anything else is declared with `dims`.
- `imwrite` always receives a 5D array; reading a written file back yields the 5D shape it
  was written from.
- `arr.results`, `arr.motion_correction` and `arr.behavior` are the array's facets; nothing
  in `gui` names a source.

## 6. Metadata: the canonical vocabulary

Full text: `agents/metadata.md`. Read it before touching `metadata/`, a reader's
`_metadata`, or any key a writer emits.

- One canonical key per physical quantity (`fs`, `dx`, `num_zplanes`); every other spelling
  is an alias in `metadata/base.py::METADATA_PARAMS`.
- Consumers read `arr.fs`, `arr.dx`, ... or `get_param(md, "fs")`. Never `md.get("fs")`,
  `md["dx"]`, or a hand-written fallback chain.
- A reader deposits the source's keys and does not normalize, stamp aliases or round.
- Emitted keys come from `OutputMetadata` and `normalize_metadata()`, never a hand-written map.

## 7. Pipelines

| Section | Full text | Read before touching |
|---------|-----------|----------------------|
| 7.1 Package shape, 7.2 Registration contract, 7.3 Input contract, 7.4 Output contract | `agents/pipelines.md` | a pipeline package, `gui/widgets/pipelines/`, `gui/tasks.py`, `masknmf/` |
| 7.3, the vnoiser paragraphs (domains, the domain file, the widget, runs and the viewer, slow / fast curation, the help page) | `agents/vnoiser.md` | `vnoiser/`, `annotation/domains.py`, `annotation/slow_fast.py`, the curation window |
| 7.5 The results zarr | `agents/results.md` | `results.py`, `arr.results`, anything that loads a run |
| 7.6 Manual ROIs (model, traces, trace display, the MESc table, playhead, slice, persistence) | `agents/manual_rois.md` | `annotation/`, `gui/manual_roi.py`, `gui/roi/`, the Traces panel, `gui/playhead.py`, `gui/slice.py`, `gui/mesc_reference.py` |

- One `PipelineWidget` subclass, listed under `[project.entry-points."mbo_utilities.pipelines"]`,
  registers a whole pipeline; nothing is hardcoded by name.
- Runners are GUI-free and take a `LazyArray` or a path plus the 1-based selection; the
  worker rebuilds the source from JSON args.
- Every pipeline molds its outputs into the results zarr; no widget parses a pipeline's
  files, it asks the array for `results`.
- Everything made from a recording is written to its ROI folder (`roi_folder`), nothing
  beside the data unasked.

## 8. Logging and the Process Console

Full text: `agents/logging.md`. Read it before touching `log.py`, `gui/_worker.py`,
`gui/tasks.py`, the Process Console or `hpc/`.

- `logger = log.get("arrays.zarr")` from `mbo_utilities.log`. Never `logging.getLogger(...)`,
  never `print()` in library code.
- A long operation takes `progress_callback(fraction, message)`; no logging above DEBUG
  inside per-frame loops.
- A worker task ends with exactly one of `monitor.finish()` or `monitor.fail(error, details)`.

## 9. Adding a new array class

1. New module `mbo_utilities/arrays/<format>.py`. Subclass `LazyArray` (plus
   `ReductionMixin`; `RoiFeatureMixin` / `PhaseCorrectionMixin` if applicable).
2. Implement `can_open` (cheap, never raises), `__init__` (open lazily, keep
   `self.filenames`), `_shape5d`, `dtype`, `__getitem__` (5D keys), `close`.
3. Set `self._metadata` per §6.4. Put every source key you can into the registry's
   vocabulary; add missing aliases to `METADATA_PARAMS` (§10), never a private
   fallback.
4. Register a `PipelineInfo(category="reader", ...)` at import.
5. Add the class to `[project.entry-points."mbo_utilities.lazy_arrays"]` with a
   `PRIORITY` above 50 if its `can_open` is more specific than a suffix check.
6. Add it to `arrays/__init__._LAZY_IMPORTS`, the `imread` docstring, and
   `docs/file_formats.md` (Quick Reference row + detection tree).
7. Tests: shape/dims/indexing in the style of `tests/test_shape5d.py`, a round-trip
   in `tests/test_roundtrip.py`, synthetic data only.

## 10. Adding a metadata parameter, alias, or platform

1. Alias for an existing quantity: append to that entry's `aliases` (value verbatim)
   or `transforms` (converted value) in `metadata/base.py`. That is the only edit;
   `ALIAS_MAP`, `get_param`, `arr.<key>`, the viewer, and the writers pick it up.
2. New quantity: a new `MetadataParameter` keyed by its canonical name with `unit`,
   `dtype`, `default`, `label`, `description`. Add it to `IMAGING_METADATA_KEYS`
   only if every dataset should show it.
3. New platform: add its keys as aliases per §6.3, add a column to that table, and
   have the reader deposit the source keys (§6.4). Never add a per-platform branch to
   `get_param`.
4. Tests in `tests/test_metadata_module.py` (`get_param` from the alias,
   `get_canonical_name`) and `tests/test_effective_rate.py` if it is a rate.

## 11. Adding a new pipeline

1. Package per §7.1 with `params.py` first; make `Settings().to_dict()` round-trip
   and reproduce the reference run with defaults.
2. Runner per §7.3 (path or array in, suite2p-shaped directory out, §7.4).
3. `task_<name>(args, logger)` in `gui/tasks.py` that only unpacks args, re-opens the
   source, calls the runner, and reports through the task monitor.
4. Widget per §7.2, entry point in `pyproject.toml`.
5. `mbo <name>` in `cli.py` calling the runner.
6. Tests without the optional package installed: settings round-trip, stage gating,
   output conversion (`tests/test_masknmf_pipeline.py` is the model). Real runs are
   `@pytest.mark.slow` and skip without data (`tests/test_vnoiser_pipeline.py`).
7. Docs: a section in `docs/usage/gui_guide.md` and, when the pipeline has a CLI
   command, `docs/usage/cli.md`.

## 12. Tests

```bash
uv run pytest tests/ -v                  # what runs on synthetic data, without the slow tests
uv run pytest tests/ --slow             # also the slow ones: over a second, or a real pipeline run
KEEP_TEST_OUTPUT=1 uv run pytest tests/  # keep outputs
MBO_PIPELINE_TIFF=/path/to/raw uv run pytest tests/local/ -v   # needs real ScanImage data
```

- Changes go to `dev` through merge requests. `main` takes `dev` when a release is
  ready; pml_envs installs `main`.
- CI (`.gitlab-ci.yml`) runs the tests without the slow ones on every merge request
  into `dev` or `main`, and every test on each push to `main`; a merge request
  merges only once its pipeline passes.
- Tests use synthetic fixtures from `tests/conftest.py`; real data lives under
  `~/.mbo/tests/lbm/mbo_utilities/` and tests skip when it is absent.
  `RENDERCANVAS_FORCE_OFFSCREEN=1` is set by `conftest.py`; no test opens a window.
- Contract tests to keep green when touching §5, §6 or §7:
  `test_lazyarray_contract.py`, `test_shape5d.py`, `test_natural_rank.py`,
  `test_numpy_dims.py`, `test_squeeze.py`, `test_imagej_stack.py`,
  `test_selection_indices.py`, `test_metadata_module.py`, `test_effective_rate.py`,
  `test_roundtrip.py`, `test_masknmf_pipeline.py`.
- No functions defined inside tests. Do not mock file formats; write a small real
  file to `tmp_path`.

## 13. Docs

```bash
cd docs && uv run make html
```

MyST + Sphinx book theme, published by the `pages` job on every push to main (https://pml-utilities-7534bc.gitlab.io; a local build is `docs/_build/html`).
`docs/file_formats.md` (formats and shapes),
`docs/canonical_metadata.md` (metadata design), `docs/development.md` (internals),
`docs/usage/` (GUI, CLI, HPC). In-app help pages live in
`mbo_utilities/assets/docs/`. This file is the contract; the docs explain usage.
When they disagree, fix the docs.

## 14. Configuration

- User state under `~/.mbo/`: `settings/preferences.json`, `logs/` (§8.5),
  `cache/`, `imgui/`, `hpc/runs/`, `tests/` (test data), `templates/`. Resolve with
  `get_mbo_dirs()`, never hardcode.
- Environment: `MBO_GPU` (GPU toggle; also `mbo gpu`), `RENDERCANVAS_FORCE_OFFSCREEN`,
  `KEEP_TEST_OUTPUT`, `MBO_PIPELINE_TIFF`; logging and retention variables in §8.5.
- HPC: `hpc.toml` written by `mbo hpc init`; Nothing in this repo contains cluster
  credentials or any other secret; do not add any.

## 15. Imgui layout

The spacing, sizing and alignment reference for the Studio's imgui code is the
`imgui-layout` skill (`~/.claude/skills/imgui-layout/SKILL.md`). Read it before
placing or aligning widgets.
