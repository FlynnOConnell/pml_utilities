# AGENTS.md §8

Part of `AGENTS.md`, which indexes it; section numbers are AGENTS.md's.

## 8. Logging and the Process Console

One logger tree, one console sink per process, one log file per background task.
`logging.md` at the repo root is the audit this section is based on.

### 8.1 Loggers

- Every module gets its logger at import from `mbo_utilities.log`: `logger =
  log.get("arrays.zarr")` is `mbo.arrays.zarr`; names follow the module path under
  `mbo`; `log.get()` with no name is the `mbo` root. Never `logging.getLogger(...)`,
  never `print()` in library code; `print` and `click.echo` are for CLI command
  output only.
- `log.py` owns the handlers. The root `mbo` logger carries the one console
  `StreamHandler`; `log.attach(handler)` adds a process-wide sink (the GUI panel, the
  worker file); `log.set_global_level(level)` sets every `mbo*` logger;
  `log.get_package_loggers()` lists them. Library code never adds a handler.
- Level: `MBO_DEBUG` selects DEBUG, else INFO, at import. `log.set_debug(enabled)` is
  the one way to change it afterwards: it writes `os.environ["MBO_DEBUG"]` (so
  spawned workers inherit it) and calls `set_global_level`; `log.debug_enabled()`
  reads it back. `mbo --debug` / `mbo view --debug` set it for a run; the GUI "Debug
  logging" toggle (`_options_popup`, `file_dialog`) also persists the preference,
  which `run_gui` applies at launch unless `MBO_DEBUG` is already set.
- The GUI's Debug panel (`gui_logger.GuiLogger`) receives every `mbo.*` record
  through a `GuiLogHandler` attached in `preview_data._init_logging`; it filters by
  level and logger, and its master level dropdown calls `set_global_level`. The
  Widgets menu (`gui/widgets/widget_toggles.py`, one checkbox per `WidgetEntry`, no
  submenus; a widget's `toggle_key` is an entry's key) also opens the ImGui Debugger
  window with no debug gate (`gui/widgets/imgui_debug.py`: Dear ImGui's metrics,
  debug log, ID stack, demo and about windows, drawn from
  `PreviewDataWidget.draw` every frame).

| Level | Use |
|-------|-----|
| DEBUG | per-chunk or per-frame detail, dispatch decisions, cache hits |
| INFO | one line at the start and end of a stage: what, shape, path, elapsed |
| WARNING | a recovered anomaly: fallback taken, stale alias, skipped file. Deduplicate repeats (`metadata/params._STALE_WARNED` pattern) |
| ERROR | `logger.exception(...)` once, immediately before re-raising or `monitor.fail` |

No logging above DEBUG inside per-frame loops. tqdm bars are for terminals; the
worker sets `TQDM_DISABLE=1` and collapses `\r` redraws to one line per bar.

Target wiring (the fix for `log.py:22`, tracked in `CONFORMANCE.md`): `log.get`
leaves `propagate=True`; the root `mbo` logger is the only logger with handlers;
`log.attach` adds to the root; the worker's `setup_logging` swaps the root console
handler for its rotating file handler, because its stdout and stderr already point
at the same file and a second stream sink duplicates every line. Until that lands,
an `mbo.<sub>` message is visible only inside the GUI (which attaches handlers to
every child) or through the `logger` a task receives; in scripts and workers, child
INFO goes nowhere and WARNING+ leaks bare through Python's `lastResort` handler.

### 8.2 Progress is not logging

- A long operation takes `progress_callback(fraction, message)` and calls it per
  chunk. It does not log per chunk.
- A worker task forwards progress to `TaskMonitor(output_dir, uuid)`, which writes
  `~/.mbo/logs/progress_{uuid}.json` atomically: `{pid, uuid, timestamp, status:
  running|completed|error, progress, message, details}`. A task ends with exactly one
  of `monitor.finish()` or `monitor.fail(error, details)`; `_worker.main` writes the
  same sidecar as a backstop (`completed` on return, `error` with the traceback on an
  exception, after logging memory at failure).
- A single blocking call that cannot report progress runs a heartbeat thread
  (`task_masknmf._heartbeat`, `_vnoiser_heartbeat`) so the watchdog sees activity.
  The watchdog terminates a worker after 120 minutes with no progress change and no
  log-file mtime change.
- Work on a GUI thread (ROI traces) has no pid or log file; it registers a
  `LocalJob` (`pm.start_job`, `set_progress`, `done` / `fail`) so it still shows in
  the console.

### 8.3 How a pipeline run reaches the Process Console

1. A widget calls `ProcessManager.spawn(task_type, args, description, output_path)`.
   `spawn` mints `task_uuid`, sets `args["_uuid"]` and `args["_log_file"]`
   (`~/.mbo/logs/{YYYYmmdd_HHMMSS}_{task_type}_{uuid[:8]}.log`), writes
   `args_{uuid}.json` (the JSON can exceed the Windows command-line limit), and
   launches `python -m mbo_utilities.gui._worker <task_type> <args_file>` detached
   (`pythonw` + `CREATE_NO_WINDOW` on Windows, `start_new_session` elsewhere) with
   **stdout and stderr redirected to the log file**, `PYTHONUTF8=1` and the GUI's
   `MBO_DEBUG`. It records a `ProcessInfo` (pid, description, task_type, log file,
   args) in `~/.mbo/cache/running_processes.json`, so the process is still tracked
   after a GUI restart (entries older than 24 h are dropped).
2. `_worker.main` reconfigures stdio (utf-8, line-buffered, `_CRCollapseWriter`),
   loads and deletes the args file, and calls `setup_logging(log_file)`: the
   `mbo.worker` logger gets a `RotatingFileHandler` (5 MB, two backups) and every
   handler the format `%(asctime)s | %(name)-22s | %(levelname)-7s | %(message)s`.
   It contains children in a Windows Job Object, starts the watchdog and the memory
   monitor (`mem_{uuid}.csv`), resolves `TASKS[task_type]` (loading entry-point
   tasks when missing), and runs `task_func(args, logger)`.
3. The log file therefore receives `mbo.worker` records, the root `mbo` console
   handler (stderr), everything the pipeline or its dependencies print, and bridged
   third-party loggers: a `_ForwardingHandler` mirrors records onto the worker
   logger's handlers and sets `propagate=False` (`_bridge_isoview_logging`); never
   attach the root console handler to a third-party logger, that writes every line
   twice.
4. The console (`gui/_popups.py`, from the menu-bar status button) calls
   `pm.cleanup_finished()` and `pm.get_running()` every frame; each `ProcessInfo`
   re-reads its sidecar (`progress_{uuid}.json`, falling back to
   `progress_{pid}.json`, identity-checked). A dead process with no terminal status
   becomes `error: Process crashed unexpectedly`. Completed rows stay five minutes;
   errors stay until dismissed. Each row shows status, description, `PID · elapsed`,
   Kill (terminates the process tree) or Dismiss, Copy (the whole log file), the
   error message, and a Log Output tailing the last 500 lines. The same registry
   backs `mbo processes [--kill PID | --kill-all | --cleanup]`.
5. `prune_logs()` runs when the manager starts: sidecars, args files and `.tmp` older
   than 24 h are deleted; the newest 25 logs are kept (`MBO_LOG_KEEP_RECENT`) and the
   rest deleted after 14 days (`MBO_LOG_RETENTION_DAYS`).

### 8.4 HPC

SLURM jobs never see the GUI. `mbo hpc run` (submitit) streams job stdout and stderr
to `<output_dir>/logs/*.out` and `*.err` (never `$TMPDIR`, even with node-local
staging); `write_timing_report` writes `<output_dir>/timings.json`;
`write_failure_report` writes `FAILURE_{role}_{task}_{pid}.log` beside the run and a
rotated copy under `~/.mbo/logs` (last 20). `record_run` keeps the last 10 launches
in `~/.mbo/hpc/runs` so `mbo hpc watch` and `mbo hpc status` with no argument find
the latest run; `watch` follows `.err` by default (`-o` for `.out`; `o` `e` `n` `p`
`q` while following). Compute-node narration belongs in `log.get("hpc.pipeline")`
with a timestamp and the job and task id, not `print`.

### 8.5 Files

| File | Written by | Read by |
|------|------------|---------|
| `~/.mbo/logs/{ts}_{task}_{uuid8}.log` | worker stdio redirect + `mbo.worker` file handler | Process Console Log Output and Copy, `mbo processes` |
| `~/.mbo/logs/progress_{uuid}.json` | `TaskMonitor.update`, `_worker._update_status` | `ProcessInfo.update_from_sidecar`, watchdog |
| `~/.mbo/logs/args_{uuid}.json` | `ProcessManager.spawn` | worker, deleted after load |
| `~/.mbo/logs/mem_{uuid}.csv` | `_worker._start_mem_monitor` | user |
| `~/.mbo/logs/FAILURE_*.log` | `hpc.pipeline.write_failure_report` | user |
| `~/.mbo/cache/running_processes.json` | `ProcessManager._save` | GUI after restart, `mbo processes` |
| `~/.mbo/hpc/runs/*.json` | `hpc.history.record_run` | `mbo hpc watch` / `status` with no argument |
| `<output_dir>/logs/*.out`, `*.err`, `<output_dir>/timings.json` | SLURM / submitit, `write_timing_report` | `mbo hpc watch`, `mbo hpc status` |

Environment: `MBO_DEBUG`, `MBO_DIR` / `MBO_USER` (relocate `~/.mbo`),
`MBO_LOG_RETENTION_DAYS`, `MBO_LOG_KEEP_RECENT`, `MBO_MEM_LOG_INTERVAL`,
`MBO_MEM_LOG_EVERY`, `MBO_MEM_WARN_PCT`.
