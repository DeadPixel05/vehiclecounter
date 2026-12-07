# Vehicle Counter

Windows desktop app (PyQt6 + Ultralytics YOLO + ByteTrack/BoT-SORT) that detects, tracks and
counts vehicles crossing a user-drawn directional line in recorded videos, with batch
processing and CSV/Excel export.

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
3. **Set Line** (or double-click a row): drag on the first frame to draw P1→P2, drag the handles
   to adjust, choose *Direction A only / B only / Both*, **Swap** to flip sides. Optionally apply
   to all queued videos or save as the default for new videos. Lines are stored normalized, so
   they work across resolutions.
4. **Start Batch**. Pause/Resume and Stop are available; **Headless** skips preview rendering for
   speed and can be toggled while running.
5. **Export CSV / Excel**: summary per video (model, timestamp, totals, per-class and
   per-direction counts) plus a detailed event log (video time, frame, track ID, class,
   direction, confidence).

Settings persist in `config.json` next to `main.py`.

## Counting math (`utils/helpers.py`)
- Line P1→P2, D = P2 − P1, normal **N = (−D.y, D.x)**. Direction **A** = motion along +N,
  **B** = along −N (the A/B arrows in the editor and preview show this).
- For each track, the anchor point (bbox bottom-center by default) moves C₍t−1₎ → C₍t₎,
  V = C₍t₎ − C₍t−1₎. A crossing requires the two points to be on opposite sides
  (sign of cross(D, C − P1)) **and** the motion segment to intersect the finite segment P1P2.
  Direction = sign(V · N).
- Each track ID counts at most once per direction, with a short cooldown against jitter on the
  line. Class is the majority vote over the track's lifetime.

## Project layout
```
main.py                 entry point, theme, global exception dialog
gui/main_window.py      queue, preview, tallies, controls, export
gui/roi_dialog.py       interactive line/direction editor
gui/settings_dialog.py  model/classes/thresholds
core/detector.py        YOLO load + track() with class filter, device selection
core/tracker.py         per-track history, crossing detection, tallies, events
core/video_worker.py    QThread batch pipeline + annotation
core/config.py          config.json persistence
utils/                  geometry, exporter, video probing
tests/                  pytest geometry/counter tests
```

Run tests: `.\.venv\Scripts\python -m pytest tests`
