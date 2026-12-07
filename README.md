# Vehicle Counter

Windows desktop app (PyQt6 + Ultralytics YOLO + ByteTrack/BoT-SORT) that detects, tracks and
counts vehicles crossing **multiple user-drawn directional lines** in recorded videos, saves a
clean snapshot of every vehicle, and exports per-line results to CSV/Excel. Videos are processed
as a batch.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python main.py
```

### GPU
`requirements.txt` pins the CUDA 13.2 build of torch (needs an NVIDIA driver that supports CUDA
13.2 or newer; check with `nvidia-smi`). On a machine without an NVIDIA GPU, remove the
`+cu132` suffixes from `torch`/`torchvision` and drop `--extra-index-url` to get the CPU build.
Other CUDA versions: see https://pytorch.org/get-started/locally/.

The app auto-detects CUDA and falls back to CPU (also mid-run, if the GPU errors out).
The device in use is shown in the status bar.

## Workflow
1. **Settings**: pick `yolov8n/s/m.pt` (auto-downloaded on first use) or browse to your own
   `.pt` weights. The class list is read from `model.names`; tick the classes to count
   (**Vehicles preset** matches COCO vehicles or keywords like jeep/tricycle/van/e-bike in custom
   models). Tune confidence/IoU, tracker, inference size and the crossing point.
2. **Add Videos** (`.mp4 .avi .mov .mkv`), or drag files/folders onto the window.
3. **Set Lines** (or double-click a row) opens the multi-line editor:
   - Drag on empty image space to add a line. Each new line gets a name ("Line N") and a colour.
   - Drag the P1/P2 handles to adjust an endpoint, or drag the line body to move it. Click a line
     to select it; **Del** removes it.
   - In the side panel, set the selected line's **name** (e.g. "Line 1 - Downtown"), what to
     **count** (*Forward (A only)*, *Reverse (B only)*, *Bi-directional* with separate A/B
     tallies), the **direction labels** (e.g. A = Northbound, B = Southbound; presets are
     available) and the **colour**. **Swap direction** flips which side is A.
   - Optionally apply the lines to all queued videos, or save them as the default for new
     videos. Lines are stored normalized, so they work across resolutions.
4. **Snapshots**: tick *Save vehicle snapshots* and choose a **Snapshot folder** in the
   Processing panel. All images go into that single folder (see below).
5. **Start Batch**. Pause/Resume and Stop are available. **Headless** skips preview rendering
   for speed and can be toggled while running.
   - The preview shows every line with its name, colour and A/B arrows, the tracked boxes
     (`#id class conf`) and a **scoreboard** with each line's per-direction tallies.
   - The *Live tally* panel shows per-line and per-class counts.
   - The *Crossing events* table lists Time, Line, Direction, Class, Track ID and Snapshot.
     Double-click a row to open its image.
6. **Export CSV / Excel**. The workbook has three sheets; CSV export writes the same three
   tables as `<name>_summary.csv`, `<name>_events.csv` and `<name>_videos.csv`.
   - **Summary**: one row per video × line, with A/B labels and counts, the total, and
     per-class columns (`car`, `car_A`, `car_B`, …).
   - **Events**: every crossing, with time, frame, line, direction (+ label), class, track ID,
     confidence and the **snapshot file**. In Excel the file name is a clickable link.
   - **Videos**: per-video run metadata (model, device, fps, processing time, snapshot folder).

## Vehicle snapshots
- Crops come from the raw frame (no overlays), using the bbox plus a padding margin (default
  12 px, clamped to the frame).
- Two kinds are saved:
  - **One per counted crossing**:
    `{line}_{direction label}_id{track}_{class}_{video}_f{frame}.jpg`, e.g.
    `Line-1-Downtown_Northbound_id5_car_traffic01_f001234.jpg`. The event log links to this
    file.
  - **One per unique vehicle**, taken once the track has been seen in N frames (default 5):
    `veh_id{track}_{class}_{video}_f{frame}.jpg`.
- Existing files are never overwritten. A clashing name gets `_2`, `_3`, …
- Writing happens on a separate thread with a bounded queue, so disk I/O doesn't slow down
  inference. Each video's pending images are flushed before its results are published.
- Padding, JPEG quality, the unique-vehicle snapshot and the "reliably tracked" frame count
  are in **Settings → Vehicle snapshots**.
Settings persist in `config.json` next to `main.py`.

## Counting math (`utils/helpers.py`)
- Line P1→P2, D = P2 − P1, normal **N = (−D.y, D.x)**. Direction **A** = motion along +N,
  **B** = along −N (the A/B arrows in the editor and preview show this).
- For each track, the anchor point (bbox bottom-center by default) moves C₍t−1₎ → C₍t₎,
  V = C₍t₎ − C₍t−1₎. A crossing requires the two points to be on opposite sides
  (sign of cross(D, C − P1)) **and** the motion segment to intersect the finite segment P1P2.
  Direction = sign(V · N).
- Every line is tested independently against the same motion segment. A track ID counts at most
  once per direction **per line**, and each line has its own short cooldown against jitter, so
  crossing one line never blocks or duplicates a count on another. A vehicle crossing three
  lines is counted once on each. The class is the majority vote over the track's lifetime.

## Project layout
```
main.py                 entry point, theme, global exception dialog
gui/main_window.py      queue, preview, tallies, controls, export
gui/roi_dialog.py       interactive multi-line editor (names, directions, labels, colours)
gui/settings_dialog.py  model/classes/thresholds
core/detector.py        YOLO load + track() with class filter, device selection
core/tracker.py         per-track history, multi-line crossing detection, tallies, events
core/snapshots.py       async snapshot writer (crop + padding, unique names, JPEG)
core/video_worker.py    QThread batch pipeline + annotation
core/config.py          config.json persistence
utils/                  geometry, exporter, video probing
tests/                  pytest: geometry, multi-line counter, snapshots, exporter/config
```

Run tests: `.\.venv\Scripts\python -m pytest tests`
