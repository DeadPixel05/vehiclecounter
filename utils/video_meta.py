"""Lightweight video probing via OpenCV."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from core.models import VideoMeta


def probe_video(path: str) -> VideoMeta:
    meta = VideoMeta()
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            meta.error = "Cannot open video"
            return meta
        meta.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        meta.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        meta.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if meta.fps <= 0 or meta.fps > 1000:
            meta.fps = 30.0
        meta.frame_count = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), 0)
        meta.duration_s = meta.frame_count / meta.fps if meta.fps else 0.0
        ok, frame = cap.read()
        if not ok or frame is None:
            meta.error = "Cannot decode first frame"
            return meta
        if meta.width == 0 or meta.height == 0:
            meta.height, meta.width = frame.shape[:2]
        meta.readable = True
        return meta
    finally:
        cap.release()


def read_first_frame(path: str, max_tries: int = 30) -> Optional[np.ndarray]:
    """Return the first decodable BGR frame (skips a few corrupt leading frames)."""
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return None
        for _ in range(max_tries):
            ok, frame = cap.read()
            if ok and frame is not None:
                return frame
        return None
    finally:
        cap.release()


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds or 0))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
