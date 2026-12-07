"""Background batch-processing thread.

Threading model
---------------
All heavy work (decoding, YOLO inference, tracking, drawing) happens in
``BatchWorker.run()`` on a ``QThread``. The worker never touches widgets; it
communicates only through Qt signals. Because the signals are emitted from the
worker thread and the receiving slots live on GUI objects (main thread), Qt
automatically uses *queued connections*: arguments are copied into the GUI
thread's event loop, so the UI stays responsive and no locking is needed on the
GUI side.

Vehicle snapshots are cropped here from the *raw* frame and handed to a
``SnapshotWriter`` thread, so JPEG encoding and disk writes never stall
inference. The writer is flushed before a job's results are emitted, so every
snapshot path in the event log points at an existing file.

Pause/resume uses a QMutex + QWaitCondition: the worker blocks on the
condition between frames while paused; ``resume()`` / ``stop()`` wake it.
Stop is cooperative: a flag checked once per frame.
"""
from __future__ import annotations

import time
import traceback
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QMutex, QMutexLocker, QThread, QWaitCondition, pyqtSignal
from PyQt6.QtGui import QImage

from core.detector import Detector, ModelLoadError, device_description
from core.models import LineConfig, copy_lines, hex_to_bgr
from core.snapshots import SnapshotWriter, crossing_filename, vehicle_filename
from core.tracker import DIR_A, DIR_B, Gate, LineCounter
from utils.helpers import arrow_points, label_point

PREVIEW_MAX_FPS = 25.0        # GUI frame emission cap
PREVIEW_MAX_WIDTH = 1280      # downscale preview frames to save signal bandwidth
FLASH_FRAMES = 8
MAX_CONSECUTIVE_READ_FAILS = 30


class JobSpec:
    """Immutable description of one job handed to the worker."""

    def __init__(self, job_id: int, path: str, name: str, lines: List[LineConfig],
                 fps: float, frame_count: int):
        self.job_id = job_id
        self.path = path
        self.name = name
        self.lines = copy_lines(lines)
        self.fps = fps
        self.frame_count = frame_count


def _class_color(class_id: int) -> Tuple[int, int, int]:
    """Deterministic, well-separated BGR color per class id."""
    palette = [(255, 160, 50), (60, 200, 255), (90, 220, 120), (230, 90, 230),
               (80, 120, 255), (255, 220, 80), (180, 130, 255), (100, 255, 220),
               (255, 120, 140), (170, 200, 90)]
    return palette[class_id % len(palette)]


def _ascii(text: str) -> str:
    """cv2.putText only renders ASCII; map common arrows, drop the rest."""
    text = str(text).replace("→", "->").replace("←", "<-").replace("↑", "^").replace("↓", "v")
    return text.encode("ascii", "replace").decode("ascii")


class BatchWorker(QThread):
    # --- signals (all delivered to the GUI thread via queued connections) ---
    model_loaded = pyqtSignal(str)                    # device description
    job_started = pyqtSignal(int)                     # job_id
    progress = pyqtSignal(int, int, float)            # job_id, percent, processing fps
    frame_ready = pyqtSignal(QImage)                  # annotated preview frame
    counts_updated = pyqtSignal(int, dict)            # job_id, {line_id: {class: {A:n, B:n}}}
    crossing_event = pyqtSignal(int, dict)            # job_id, event dict
    snapshot_saved = pyqtSignal(int, int)             # job_id, snapshots queued for this job
    job_finished = pyqtSignal(int, dict, list)        # job_id, result summary, events
    job_cancelled = pyqtSignal(int, dict, list)       # job_id, partial summary, events
    job_failed = pyqtSignal(int, str)                 # job_id, error message
    log = pyqtSignal(str)
    fatal_error = pyqtSignal(str)                     # batch could not start
    batch_finished = pyqtSignal()

    def __init__(self, jobs: List[JobSpec], settings: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.jobs = jobs
        self.settings = dict(settings)
        self.headless = bool(settings.get("headless", False))
        self._stop = False
        self._paused = False
        self._mutex = QMutex()
        self._cond = QWaitCondition()
        self.writer: Optional[SnapshotWriter] = None

    # ------------------------------------------------------------ controls
    # These are called from the GUI thread; shared flags are guarded by the mutex.
    def pause(self) -> None:
        with QMutexLocker(self._mutex):
            self._paused = True

    def resume(self) -> None:
        with QMutexLocker(self._mutex):
            self._paused = False
            self._cond.wakeAll()

    def stop(self) -> None:
        with QMutexLocker(self._mutex):
            self._stop = True
            self._paused = False
            self._cond.wakeAll()

    def set_headless(self, value: bool) -> None:
        self.headless = bool(value)  # simple bool assignment is atomic in CPython

    @property
    def is_paused(self) -> bool:
        return self._paused

    def _check_pause_stop(self) -> bool:
        """Block while paused. Returns True if a stop was requested."""
        self._mutex.lock()
        try:
            while self._paused and not self._stop:
                self._cond.wait(self._mutex)
            return self._stop
        finally:
            self._mutex.unlock()

    # ----------------------------------------------------------------- run
    def run(self) -> None:
        s = self.settings
        try:
            self.log.emit(f"Loading model {s['model_path']} ...")
            detector = Detector(s["model_path"], s.get("device", "auto"),
                                s.get("tracker", "bytetrack.yaml"), s.get("imgsz", 640))
        except ModelLoadError as e:
            self.fatal_error.emit(str(e))
            self.batch_finished.emit()
            return
        except Exception as e:
            self.fatal_error.emit(f"Unexpected error loading model:\n{e}")
            self.batch_finished.emit()
            return

        class_ids = detector.class_ids_for(s.get("selected_classes", []))
        if not class_ids:
            self.fatal_error.emit("None of the selected classes exist in this model.\n"
                                  "Open Settings and choose target classes.")
            self.batch_finished.emit()
            return

        if s.get("snapshots_enabled") and s.get("snapshot_dir"):
            try:
                self.writer = SnapshotWriter(s["snapshot_dir"], int(s.get("snapshot_padding", 12)),
                                             int(s.get("snapshot_quality", 90)))
                self.log.emit(f"Saving vehicle snapshots to {self.writer.folder}")
            except OSError as e:
                self.fatal_error.emit(f"Cannot use snapshot folder:\n{s['snapshot_dir']}\n\n{e}")
                self.batch_finished.emit()
                return

        self.model_loaded.emit(device_description(detector.device))
        self.log.emit(f"Model ready on {device_description(detector.device)}; "
                      f"classes: {', '.join(detector.names[c] for c in class_ids)}")

        try:
            for job in self.jobs:
                if self._check_pause_stop():
                    break
                try:
                    self._process_job(job, detector, class_ids)
                except Exception as e:
                    # One bad video must never take down the batch or the GUI.
                    tb = traceback.format_exc(limit=3)
                    self.log.emit(f"[{job.name}] failed: {e}\n{tb}")
                    self.job_failed.emit(job.job_id, str(e))
        finally:
            if self.writer is not None:
                self.writer.flush()
                self._report_snapshot_errors()
                self.log.emit(f"Snapshots written this batch: {self.writer.saved}")
                self.writer.close()

        self.batch_finished.emit()

    def _report_snapshot_errors(self) -> None:
        if self.writer is None:
            return
        errs = self.writer.take_new_errors()
        for e in errs[:5]:
            self.log.emit(f"Snapshot write failed: {e}")
        if len(errs) > 5:
            self.log.emit(f"... and {len(errs) - 5} more snapshot write failures")

    # ------------------------------------------------------------ per video
    def _process_job(self, job: JobSpec, detector: Detector, class_ids: List[int]) -> None:
        s = self.settings
        conf = float(s.get("conf", 0.35))
        iou = float(s.get("iou", 0.45))
        writer = self.writer
        save_unique = bool(s.get("snapshot_unique", True))

        cap = cv2.VideoCapture(job.path)
        try:
            if not cap.isOpened():
                raise RuntimeError("Cannot open video file")
            if not job.lines:
                raise RuntimeError("No counting lines defined")
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or job.fps or 30.0
            if fps <= 0 or fps > 1000:
                fps = 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) or job.frame_count

            # First frame tells us the true size if the container lied.
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Cannot decode any frame")
            h, w = frame.shape[:2]

            detector.reset_tracker()  # fresh track IDs per video
            counter = LineCounter(job.lines, w, h, detector.names, fps,
                                  anchor=s.get("anchor", "bottom"), video_name=job.name,
                                  reliable_frames=int(s.get("snapshot_min_frames", 5)))

            self.job_started.emit(job.job_id)
            self.log.emit(f"[{job.name}] processing {w}x{h} @ {fps:.2f} fps, "
                          f"{total_frames} frames, {len(job.lines)} line(s)")

            started_at = datetime.now()
            t0 = time.perf_counter()
            last_emit = 0.0
            last_progress = 0.0
            proc_fps = 0.0
            frame_idx = 0
            processed = 0
            fails = 0
            flash_until: Dict[int, int] = {}       # line_id -> frame
            counted_flash: Dict[int, int] = {}     # track_id -> frame
            vehicles: List[dict] = []
            snaps = 0
            cancelled = False

            while True:
                if self._check_pause_stop():
                    cancelled = True
                    break

                if frame is None:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        # Corrupt frame or end of stream. Keep trying a few
                        # times if we're not near the reported end.
                        fails += 1
                        frame_idx += 1
                        if total_frames and frame_idx >= total_frames:
                            break
                        if fails >= MAX_CONSECUTIVE_READ_FAILS:
                            if total_frames and frame_idx < total_frames * 0.98:
                                self.log.emit(f"[{job.name}] stopped at frame {frame_idx}: "
                                              f"too many unreadable frames")
                            break
                        frame = None
                        continue
                fails = 0

                tick = time.perf_counter()
                dets = detector.track(frame, class_ids, conf, iou)
                events = counter.update(frame_idx, dets)
                processed += 1

                # --- snapshots (crop from the raw frame before any drawing)
                if writer is not None and (events or (save_unique and counter.newly_reliable)):
                    by_id = {d.track_id: d for d in dets}
                    if save_unique:
                        for tid in counter.newly_reliable:
                            d = by_id.get(tid)
                            st = counter.tracks.get(tid)
                            if d is None or st is None:
                                continue
                            cname = counter.class_name(st.class_id)
                            path = writer.submit(frame, d.box, vehicle_filename(
                                tid, cname, job.name, frame_idx))
                            if path:
                                snaps += 1
                                vehicles.append({"video": job.name, "track_id": tid,
                                                 "class_name": cname, "frame": frame_idx,
                                                 "snapshot": path})
                    for ev in events:
                        d = by_id.get(ev["track_id"])
                        if d is None:
                            continue
                        ev["snapshot"] = writer.submit(frame, d.box, crossing_filename(
                            ev["line_name"], ev["direction_label"], ev["track_id"],
                            ev["class_name"], job.name, frame_idx))
                        if ev["snapshot"]:
                            snaps += 1
                    self.snapshot_saved.emit(job.job_id, snaps)

                if events:
                    for ev in events:
                        flash_until[ev["line_id"]] = frame_idx + FLASH_FRAMES
                        counted_flash[ev["track_id"]] = frame_idx + FLASH_FRAMES * 2
                        self.crossing_event.emit(job.job_id, dict(ev))
                    self.counts_updated.emit(job.job_id, counter.counts_dict())

                # Exponential moving average of processing speed
                dt = time.perf_counter() - tick
                inst = 1.0 / dt if dt > 0 else 0.0
                proc_fps = inst if proc_fps == 0 else 0.9 * proc_fps + 0.1 * inst

                now = time.perf_counter()
                if not self.headless and now - last_emit >= 1.0 / PREVIEW_MAX_FPS:
                    last_emit = now
                    annotated = self._annotate(frame, dets, counter, detector.names,
                                               frame_idx, flash_until, counted_flash)
                    self.frame_ready.emit(self._to_qimage(annotated))

                if now - last_progress >= 0.25:
                    last_progress = now
                    pct = int(100 * frame_idx / total_frames) if total_frames else 0
                    self.progress.emit(job.job_id, min(pct, 99), proc_fps)
                    self._report_snapshot_errors()

                frame_idx += 1
                frame = None

            # Every linked snapshot must exist before results are published.
            if writer is not None:
                writer.flush()
                self._report_snapshot_errors()

            elapsed = time.perf_counter() - t0
            result = {
                "video": job.name,
                "path": job.path,
                "model": s.get("model_path", ""),
                "device": detector.device,
                "processed_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
                "duration_s": round(frame_idx / fps, 2),
                "frames": frame_idx,
                "frames_processed": processed,
                "resolution": f"{w}x{h}",
                "video_fps": round(fps, 3),
                "processing_time_s": round(elapsed, 1),
                "num_lines": len(counter.gates),
                "conf": conf,
                "iou": iou,
                "tracker": s.get("tracker", ""),
                "total": counter.total,
                "total_A": counter.total_a,
                "total_B": counter.total_b,
                "lines": counter.lines_summary(),
                "counts": counter.counts_dict(),
                "vehicles": vehicles,
                "snapshots_saved": snaps,
                "snapshot_dir": writer.folder if writer is not None else "",
                "status": "Cancelled" if cancelled else "Completed",
            }
            self.counts_updated.emit(job.job_id, counter.counts_dict())
            if cancelled:
                self.log.emit(f"[{job.name}] cancelled at frame {frame_idx}; "
                              f"partial crossings {counter.total}")
                self.job_cancelled.emit(job.job_id, result, list(counter.events))
            else:
                self.progress.emit(job.job_id, 100, proc_fps)
                per_line = ", ".join(f"{ln['name']}: {ln['total']}" for ln in result["lines"])
                self.log.emit(f"[{job.name}] done in {elapsed:.1f}s: {per_line}"
                              + (f"; {snaps} snapshots" if writer is not None else ""))
                self.job_finished.emit(job.job_id, result, list(counter.events))
        finally:
            cap.release()

    # ------------------------------------------------------------- drawing
    @staticmethod
    def _to_qimage(frame: np.ndarray) -> QImage:
        h, w = frame.shape[:2]
        if w > PREVIEW_MAX_WIDTH:
            scale = PREVIEW_MAX_WIDTH / w
            frame = cv2.resize(frame, (PREVIEW_MAX_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        # .copy() detaches the QImage from the numpy buffer, which is freed
        # when this function returns - required before crossing threads.
        return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()

    def _annotate(self, frame: np.ndarray, dets, counter: LineCounter, names: Dict[int, str],
                  frame_idx: int, flash_until: Dict[int, int],
                  counted_flash: Dict[int, int]) -> np.ndarray:
        img = frame.copy()
        h, w = img.shape[:2]
        scale = max(w, h) / 1280.0
        thick = max(1, int(round(2 * scale)))
        font_scale = 0.5 * max(scale, 0.6)

        # --- counting lines + direction arrows
        for g in counter.gates:
            draw_line(img, g, flashing=frame_idx <= flash_until.get(g.line_id, -1), scale=scale)

        # --- boxes
        for d in dets:
            x1, y1, x2, y2 = map(int, d.box)
            just_counted = counted_flash.get(d.track_id, -1) >= frame_idx
            color = (0, 255, 0) if just_counted else _class_color(d.class_id)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thick + (2 if just_counted else 0))
            label = _ascii(f"#{d.track_id} {names.get(d.class_id, d.class_id)} {d.conf:.2f}")
            (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            ty = max(y1, th + 4)
            cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 4, ty), color, -1)
            cv2.putText(img, label, (x1 + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        (0, 0, 0), 1, cv2.LINE_AA)
            ax, ay = counter.anchor_point(d.box)
            cv2.circle(img, (int(ax), int(ay)), max(2, thick + 1), color, -1)

        # Purge expired flash markers
        for tid in [t for t, until in counted_flash.items() if until < frame_idx]:
            del counted_flash[tid]

        # --- scoreboard overlay
        draw_tally(img, counter, scale)
        return img


def draw_line(img: np.ndarray, gate: Gate, flashing: bool = False, scale: float = 1.0) -> None:
    """Draw one counting gate in its color with name label and A/B arrows."""
    cfg = gate.cfg
    p1, p2 = gate.p1, gate.p2
    thick = max(2, int(round(3 * scale)))
    color = hex_to_bgr(cfg.color)
    pt1 = (int(p1[0]), int(p1[1]))
    pt2 = (int(p2[0]), int(p2[1]))
    if flashing:
        cv2.line(img, pt1, pt2, (255, 255, 255), thick * 4, cv2.LINE_AA)
    cv2.line(img, pt1, pt2, (0, 255, 0) if flashing else color, thick * (2 if flashing else 1),
             cv2.LINE_AA)
    cv2.circle(img, pt1, thick * 2, (255, 255, 255), -1)
    cv2.circle(img, pt2, thick * 2, (255, 255, 255), -1)

    fs = 0.55 * max(scale, 0.7)
    # Name tag near P1
    name = _ascii(cfg.name)
    (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    nx, ny = pt1[0] + 8, pt1[1] - 8
    nx = min(max(nx, 0), img.shape[1] - tw - 6)
    ny = min(max(ny, th + 6), img.shape[0] - 2)
    cv2.rectangle(img, (nx - 3, ny - th - 5), (nx + tw + 3, ny + 4), color, -1)
    cv2.putText(img, name, (nx, ny), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)

    arrow_len = 55 * scale
    for sign, direction in ((1, DIR_A), (-1, DIR_B)):
        enabled = cfg.direction_enabled(direction)
        start, end = arrow_points(p1, p2, sign, arrow_len)
        if enabled:
            cv2.arrowedLine(img, (int(start[0]), int(start[1])), (int(end[0]), int(end[1])),
                            color, thick, cv2.LINE_AA, tipLength=0.3)
        lp = label_point(p1, p2, sign, arrow_len + 16 * scale)
        text = _ascii(cfg.label_for(direction))
        (lw, lh), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        org = (int(lp[0] - lw / 2), int(lp[1] + lh / 2))
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (255, 255, 255) if enabled else (130, 130, 130), 1, cv2.LINE_AA)


def draw_tally(img: np.ndarray, counter: LineCounter, scale: float = 1.0) -> None:
    """HUD scoreboard: one row per line with independent per-direction tallies."""
    rows: List[Tuple[str, Optional[Tuple[int, int, int]]]] = [
        (f"TOTAL CROSSINGS: {counter.total}", None)]
    for g in counter.gates:
        t = counter.line_totals(g.line_id)
        parts = []
        if g.cfg.direction_enabled(DIR_A):
            parts.append(f"{g.cfg.label_for(DIR_A)} {t[DIR_A]}")
        if g.cfg.direction_enabled(DIR_B):
            parts.append(f"{g.cfg.label_for(DIR_B)} {t[DIR_B]}")
        if len(parts) > 1:
            parts.append(f"total {t['total']}")
        rows.append((_ascii(f"{g.name}:  " + "  |  ".join(parts)), hex_to_bgr(g.cfg.color)))

    fs = 0.55 * max(scale, 0.7)
    lh = int(22 * max(scale, 0.7))
    sw = int(12 * max(scale, 0.7))  # color swatch size
    widths = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0] for t, _ in rows]
    bw = max(widths) + 30 + sw
    bh = lh * len(rows) + 12
    x0, y0 = 10, 10
    x1, y1 = min(x0 + bw, img.shape[1] - 1), min(y0 + bh, img.shape[0] - 1)
    roi = img[y0:y1, x0:x1]
    if roi.size:
        dark = np.full_like(roi, 20)
        cv2.addWeighted(dark, 0.65, roi, 0.35, 0, dst=roi)
    for i, (t, swatch) in enumerate(rows):
        y = y0 + lh * (i + 1)
        tx = x0 + 10
        if swatch is not None:
            cv2.rectangle(img, (tx, y - sw), (tx + sw, y), swatch, -1)
            tx += sw + 8
        color = (0, 255, 255) if i == 0 else (235, 235, 235)
        cv2.putText(img, t, (tx, y), cv2.FONT_HERSHEY_SIMPLEX, fs, color, 1, cv2.LINE_AA)
