"""Asynchronous vehicle snapshot (crop) writer.

The processing thread calls :meth:`SnapshotWriter.submit` with the *raw*
frame and a bounding box. The crop (bbox + padding, clamped to the frame) is
cut and copied immediately, a unique filename is reserved **in memory**, and
the crop is queued for a dedicated writer thread that JPEG-encodes it and
writes it to disk. ``submit`` returns the final path at once, so crossing
events can reference the file before it is written.

* JPEG encoding plus disk I/O never block inference. ``queue.put`` blocks only
  if the bounded queue is full (backpressure, no lost images).
* ``cv2.imencode`` + ``ndarray.tofile`` is used instead of ``cv2.imwrite``,
  which silently fails on Windows paths containing non-ASCII characters.
* Uniqueness: the folder is listed once at start-up; every reserved name is
  remembered, and collisions get ``_2``, ``_3``... suffixes.
"""
from __future__ import annotations

import os
import queue
import re
import threading
from typing import List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

QUEUE_SIZE = 256
_SAFE = re.compile(r"[^A-Za-z0-9_-]+")


def safe_part(text: object, max_len: int = 40, fallback: str = "x") -> str:
    """Make a filename-safe token: spaces -> '-', other unsafe chars dropped."""
    s = str(text).strip().replace(" ", "-")
    s = s.replace("→", "-to-").replace("←", "-from-")
    s = _SAFE.sub("", s)
    s = re.sub(r"-{2,}", "-", s).strip("-_")
    return s[:max_len] or fallback


def crossing_filename(line_name: str, direction_label: str, track_id: int, class_name: str,
                      video: str, frame: int) -> str:
    stem = os.path.splitext(os.path.basename(video))[0]
    return (f"{safe_part(line_name)}_{safe_part(direction_label, 24)}_id{int(track_id)}_"
            f"{safe_part(class_name, 24)}_{safe_part(stem, 48, 'video')}_f{int(frame):06d}.jpg")


def vehicle_filename(track_id: int, class_name: str, video: str, frame: int) -> str:
    stem = os.path.splitext(os.path.basename(video))[0]
    return (f"veh_id{int(track_id)}_{safe_part(class_name, 24)}_"
            f"{safe_part(stem, 48, 'video')}_f{int(frame):06d}.jpg")


def crop_with_padding(frame: np.ndarray, box: Sequence[float], padding: int) -> Optional[np.ndarray]:
    """Cut bbox +/- padding (clamped to the frame). Returns a detached copy or None."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, int(np.floor(x1)) - padding)
    y1 = max(0, int(np.floor(y1)) - padding)
    x2 = min(w, int(np.ceil(x2)) + padding)
    y2 = min(h, int(np.ceil(y2)) + padding)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return frame[y1:y2, x1:x2].copy()


class SnapshotWriter:
    def __init__(self, folder: str, padding: int = 12, quality: int = 90):
        self.folder = os.path.abspath(folder)
        os.makedirs(self.folder, exist_ok=True)
        self.padding = int(padding)
        self.quality = int(quality)
        try:
            self._reserved: Set[str] = {n.lower() for n in os.listdir(self.folder)}
        except OSError:
            self._reserved = set()
        self._q: "queue.Queue[Optional[Tuple[str, np.ndarray]]]" = queue.Queue(maxsize=QUEUE_SIZE)
        self._lock = threading.Lock()
        self.saved = 0
        self.errors: List[str] = []
        self._reported_errors = 0
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="SnapshotWriter", daemon=True)
        self._thread.start()

    # ----------------------------------------------------------- producer
    def reserve(self, filename: str) -> str:
        """Return a unique full path for ``filename`` (in-memory check only)."""
        base, ext = os.path.splitext(filename)
        name, n = filename, 1
        while name.lower() in self._reserved:
            n += 1
            name = f"{base}_{n}{ext}"
        self._reserved.add(name.lower())
        return os.path.join(self.folder, name)

    def submit(self, frame: np.ndarray, box: Sequence[float], filename: str) -> str:
        """Queue a crop of ``box`` from ``frame``. Returns the path ('' if not saved)."""
        if self._closed:
            return ""
        crop = crop_with_padding(frame, box, self.padding)
        if crop is None:
            return ""
        path = self.reserve(filename)
        self._q.put((path, crop))  # blocks only if the writer is far behind
        return path

    def flush(self) -> None:
        """Block until every queued snapshot has been written."""
        self._q.join()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._q.put(None)
        self._thread.join(timeout=30)

    def take_new_errors(self) -> List[str]:
        with self._lock:
            new = self.errors[self._reported_errors:]
            self._reported_errors = len(self.errors)
        return new

    # ----------------------------------------------------------- consumer
    def _run(self) -> None:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                path, crop = item
                try:
                    ok, buf = cv2.imencode(".jpg", crop, params)
                    if not ok:
                        raise RuntimeError("JPEG encoding failed")
                    buf.tofile(path)
                    with self._lock:
                        self.saved += 1
                except Exception as e:  # keep the writer alive no matter what
                    with self._lock:
                        self.errors.append(f"{os.path.basename(path)}: {e}")
            finally:
                self._q.task_done()
