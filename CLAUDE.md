# Vehicle Counter

Windows desktop app (PyQt6 + Ultralytics YOLO) that detects, tracks and counts vehicles crossing
**multiple** user-drawn, named, directional lines in recorded videos. It also saves a snapshot of
each vehicle into one folder. It supports a batch queue, custom YOLO weights,
configurable target classes, a live annotated preview, and CSV/XLSX export. See README.md for
user-facing docs.

## Commands
```powershell
.\.venv\Scripts\python main.py                    # run the app
.\.venv\Scripts\python -m pytest tests -q         # unit tests (geometry, multi-line counter, snapshots, exporter)
.\.venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
```
Use the project `.venv` (Python 3.14.0). Do not use the system Python.

## Environment facts
- Dependencies are pinned in requirements.txt. torch/torchvision are the **CUDA 13.2 builds**
  (`2.15.0+cu132`), which are not on PyPI. `cu132` is the only index with torch 2.15 wheels for
  cp314, so the earlier cu126/cu128/cu130 indexes don't work.
- Dev machine: RTX 4060 Laptop GPU, driver supports CUDA 13.5. CUDA is verified working. A CPU-only
  machine needs the `+cu132` suffixes removed.
- `yolov8n.pt` auto-downloads into the project root (main.py does `os.chdir` to the root). Weights
  and `config.json` are in .gitignore. This is not a git repo yet.

## Architecture
- `main.py`: QApplication, dark theme, global `sys.excepthook` that shows a dialog instead of aborting.
- `core/video_worker.py`: `BatchWorker(QThread)`, the central pipeline. It loads the model once,
  loops over jobs, and emits signals (queued to the GUI thread). It never touches widgets. Pause
  uses QMutex + QWaitCondition, stop is a flag checked per frame, and headless skips drawing and
  `frame_ready`. It crops snapshots from the **raw** frame and hands them to one `SnapshotWriter`
  per batch. It calls `writer.flush()` before emitting job_finished/job_cancelled, so every
  `ev["snapshot"]` path exists. One failed video is marked Failed and the batch continues. `QImage`s must be
  `.copy()`'d before crossing threads.
- `core/detector.py`: `Detector` wraps `YOLO.track(persist=True, ...)`. It filters by class ids at
  inference, falls back to CPU on CUDA runtime errors, and `reset_tracker()` calls `tracker.reset()`
  between videos. `boxes.id` can be None early on, which is handled.
- `core/tracker.py`: `LineCounter(lines: list[LineConfig], ...)` has one shared per-track
  history and N `Gate`s. Dedupe state is **per line**: `TrackState.counted[line_id]` and
  `cooldown_until[line_id]`. It takes a majority vote on class, resets history after a long gap,
  and purges stale tracks. `counts_dict()` is `{line_id: {class: {A, B}}}`. After `update()`,
  `newly_reliable` lists the tracks that just reached `reliable_frames`, which drives the `veh_`
  snapshots.
- `core/snapshots.py`: `SnapshotWriter` uses a daemon thread and a bounded `queue.Queue`.
  `submit()` crops (bbox ± padding, clamped, `.copy()`), reserves a unique name **in memory**
  (the folder is listed once; clashes get `_2`, `_3`) and returns the path immediately. It writes
  with `cv2.imencode` + `ndarray.tofile` because `cv2.imwrite` fails on non-ASCII Windows paths.
- `utils/helpers.py`: pure geometry (cross products, segment intersection, `crossing_direction`).
  Unit-tested.
- `core/models.py`: `LineConfig` (stored **normalized 0..1**; also `name`, `color`, `label_a/b`,
  `line_id`), `VideoJob` (has `job_id` and `lines: list`),
  `VideoMeta`, and status/mode constants. `core/config.py`: `AppConfig` persisted to `config.json`.
- `gui/`: `main_window.py` (queue table, preview, tally, export), `roi_dialog.py` (line editor
  canvas), `settings_dialog.py` (model/classes/thresholds; loads `model.names` in a QThread),
  `styles.py` (dark QSS). `roi_dialog.py` is the multi-line editor (`LinesCanvas` + side panel).
- `utils/exporter.py`: pandas + openpyxl. Sheets/CSVs: Summary (one row per video × line), Events
  (with `snapshot_file` as an XLSX hyperlink, plus `snapshot_path`) and Videos (run metadata). `utils/video_meta.py`: OpenCV probing.

## Counting semantics (keep consistent when editing)
- Line P1→P2, D = P2−P1, normal N = (−D.y, D.x). **Direction A = motion along +N, B = along −N.**
  Swap exchanges P1/P2.
- A crossing needs opposite sides of the line **and** the motion segment intersecting the finite
  segment. A point sitting exactly on the line is not counted until it leaves it.
- The default anchor point is bbox bottom-center (`anchor` setting; "center" is the alternative).
- Selected classes are stored by **name** in config, so they survive switching models.
- Lines are independent: a track counts at most once per direction **per line**, with a per-line
  cooldown. Modes: A_ONLY = "Forward", B_ONLY = "Reverse", BOTH = "Bi-directional".
- Job "Crossings" (`result["total"]`) is the sum over all lines, so one vehicle crossing two
  lines adds 2.
- Config `default_lines` (a list) replaced `default_line`. `AppConfig.load()` migrates the old
  key.
- cv2.putText is ASCII-only, so HUD text goes through `_ascii()` in video_worker. The Qt line
  editor renders Unicode normally.

## Status
Multi-line counting and snapshots were added on 2026-12-07:
- 32 pytest tests pass.
- A headless end-to-end run (stub detector, synthetic video, 3 lines incl. an A_ONLY filter, a
  corrupt file, a re-run for the `_2` suffix) produced exact per-line counts and 8 snapshots.
- An offscreen GUI run (mouse-drawn lines, side-panel edits, QThread batch, tally tree, events
  table, export) finished with no exceptions.
- The real YOLO pipeline runs on GPU.
- Not verified: a manual session on a real screen, and real traffic footage.

## Gotchas
- Never destroy a running QThread (settings loader keeps strong refs in `ModelNamesLoader._alive`).
- Don't pass `half=` to `model.track`; this Ultralytics version warns it is deprecated.
- Test helpers (synthetic-video worker test with a `StubDetector` monkeypatched over
  `core.video_worker.Detector`, offscreen GUI test) were temporary scratchpad scripts, not in
  the repo. Recreate them if needed. YOLO does not detect plain synthetic rectangles, so
  end-to-end count checks need the stub.
- Smoke-test sandbox runs write a `config.json` and `yolov8n.pt` into the project root; delete the
  config afterward so defaults aren't polluted.
