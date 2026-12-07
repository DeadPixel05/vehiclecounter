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
from core.models import LineConfig, MODE_A_ONLY, MODE_B_ONLY, MODE_BOTH
from core.tracker import DIR_A, DIR_B, LineCounter
from utils.helpers import arrow_points, label_point

PREVIEW_MAX_FPS = 25.0        # GUI frame emission cap
PREVIEW_MAX_WIDTH = 1280      # downscale preview frames to save signal bandwidth
FLASH_FRAMES = 8
MAX_CONSECUTIVE_READ_FAILS = 30


class JobSpec:
    """Immutable description of one job handed to the worker."""

    def __init__(self, job_id: int, path: str, name: str, line: LineConfig,
                 fps: float, frame_count: int):
        self.job_id = job_id
        self.path = path
        self.name = name
        self.line = line.copy()
        self.fps = fps
        self.frame_count = frame_count


def _class_color(class_id: int) -> Tuple[int, int, int]:
    """Deterministic, well-separated BGR color per class id."""
    palette = [(255, 160, 50), (60, 200, 255), (90, 220, 120), (230, 90, 230),
               (80, 120, 255), (255, 220, 80), (180, 130, 255), (100, 255, 220),
               (255, 120, 140), (170, 200, 90)]
    return palette[class_id % len(palette)]


class BatchWorker(QThread):
    # --- signals (all delivered to the GUI thread via queued connections) ---
    model_loaded = pyqtSignal(str)                    # device description
    job_started = pyqtSignal(int)                     # job_id
    progress = pyqtSignal(int, int, float)            # job_id, percent, processing fps
    frame_ready = pyqtSignal(QImage)                  # annotated preview frame
    counts_updated = pyqtSignal(int, dict)            # job_id, {class: {A:n, B:n}}
    crossing_event = pyqtSignal(int, dict)            # job_id, event dict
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

        self.model_loaded.emit(device_description(detector.device))
        self.log.emit(f"Model ready on {device_description(detector.device)}; "
                      f"classes: {', '.join(detector.names[c] for c in class_ids)}")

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

        self.batch_finished.emit()

    # ------------------------------------------------------------ per video
    def _process_job(self, job: JobSpec, detector: Detector, class_ids: List[int]) -> None:
        s = self.settings
        conf = float(s.get("conf", 0.35))
        iou = float(s.get("iou", 0.45))

        cap = cv2.VideoCapture(job.path)
        try:
            if not cap.isOpened():
                raise RuntimeError("Cannot open video file")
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
            counter = LineCounter(job.line, w, h, detector.names, fps,
                                  anchor=s.get("anchor", "bottom"), video_name=job.name)

            self.job_started.emit(job.job_id)
            self.log.emit(f"[{job.name}] processing {w}x{h} @ {fps:.2f} fps, "
                          f"{total_frames} frames")

            started_at = datetime.now()
            t0 = time.perf_counter()
            last_emit = 0.0
            last_progress = 0.0
            proc_fps = 0.0
            frame_idx = 0
            processed = 0
            fails = 0
            flash_until = -1
            counted_flash: Dict[int, int] = {}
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

                if events:
                    flash_until = frame_idx + FLASH_FRAMES
                    for ev in events:
                        counted_flash[ev["track_id"]] = frame_idx + FLASH_FRAMES * 2
                        self.crossing_event.emit(job.job_id, ev)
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

                frame_idx += 1
                frame = None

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
                "direction_mode": job.line.mode,
                "conf": conf,
                "iou": iou,
                "tracker": s.get("tracker", ""),
                "total": counter.total,
                "total_A": counter.total_a,
                "total_B": counter.total_b,
                "counts": counter.counts_dict(),
                "status": "Cancelled" if cancelled else "Completed",
            }
            self.counts_updated.emit(job.job_id, counter.counts_dict())
            if cancelled:
                self.log.emit(f"[{job.name}] cancelled at frame {frame_idx}; "
                              f"partial total {counter.total}")
                self.job_cancelled.emit(job.job_id, result, list(counter.events))
            else:
                self.progress.emit(job.job_id, 100, proc_fps)
                self.log.emit(f"[{job.name}] done: {counter.total} vehicles in {elapsed:.1f}s")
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
                  frame_idx: int, flash_until: int, counted_flash: Dict[int, int]) -> np.ndarray:
        img = frame.copy()
        h, w = img.shape[:2]
        scale = max(w, h) / 1280.0
        thick = max(1, int(round(2 * scale)))
        font_scale = 0.5 * max(scale, 0.6)

        # --- counting line + direction arrows
        draw_line(img, counter.p1, counter.p2, counter.mode, flashing=frame_idx <= flash_until,
                  scale=scale)

        # --- boxes
        for d in dets:
            x1, y1, x2, y2 = map(int, d.box)
            just_counted = counted_flash.get(d.track_id, -1) >= frame_idx
            color = (0, 255, 0) if just_counted else _class_color(d.class_id)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thick + (2 if just_counted else 0))
            label = f"#{d.track_id} {names.get(d.class_id, d.class_id)} {d.conf:.2f}"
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

        # --- tally overlay
        draw_tally(img, counter, scale)
        return img


def draw_line(img: np.ndarray, p1, p2, mode: str, flashing: bool = False, scale: float = 1.0) -> None:
    """Draw the counting gate, A/B labels and arrows for enabled directions."""
    thick = max(2, int(round(3 * scale)))
    color = (0, 255, 255) if not flashing else (0, 255, 0)
    pt1 = (int(p1[0]), int(p1[1]))
    pt2 = (int(p2[0]), int(p2[1]))
    if flashing:
        cv2.line(img, pt1, pt2, (255, 255, 255), thick * 4, cv2.LINE_AA)
    cv2.line(img, pt1, pt2, color, thick * (2 if flashing else 1), cv2.LINE_AA)
    cv2.circle(img, pt1, thick * 2, (255, 255, 255), -1)
    cv2.circle(img, pt2, thick * 2, (255, 255, 255), -1)

    arrow_len = 60 * scale
    fs = 0.8 * max(scale, 0.6)
    for sign, letter, enabled in ((1, "A", mode in (MODE_A_ONLY, MODE_BOTH)),
                                  (-1, "B", mode in (MODE_B_ONLY, MODE_BOTH))):
        start, end = arrow_points(p1, p2, sign, arrow_len)
        if enabled:
            cv2.arrowedLine(img, (int(start[0]), int(start[1])), (int(end[0]), int(end[1])),
                            (0, 200, 255) if sign > 0 else (255, 140, 0), thick, cv2.LINE_AA,
                            tipLength=0.3)
        lp = label_point(p1, p2, sign, arrow_len + 18 * scale)
        cv2.putText(img, letter, (int(lp[0]) - 8, int(lp[1]) + 8), cv2.FONT_HERSHEY_SIMPLEX,
                    fs, (255, 255, 255) if enabled else (120, 120, 120), max(1, thick - 1),
                    cv2.LINE_AA)


def draw_tally(img: np.ndarray, counter: LineCounter, scale: float = 1.0) -> None:
    counts = counter.counts_dict()
    lines = [f"TOTAL: {counter.total}   A: {counter.total_a}   B: {counter.total_b}"]
    for cname in sorted(counts):
        c = counts[cname]
        lines.append(f"{cname}: {c[DIR_A] + c[DIR_B]}  (A {c[DIR_A]} / B {c[DIR_B]})")
    fs = 0.55 * max(scale, 0.7)
    lh = int(22 * max(scale, 0.7))
    widths = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0] for t in lines]
    bw = max(widths) + 20
    bh = lh * len(lines) + 12
    x0, y0 = 10, 10
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + bw, y0 + bh), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, dst=img)
    for i, t in enumerate(lines):
        color = (0, 255, 255) if i == 0 else (235, 235, 235)
        cv2.putText(img, t, (x0 + 10, y0 + lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, fs, color,
                    1, cv2.LINE_AA)
