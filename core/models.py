"""Plain data containers shared between GUI and worker threads."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

# Direction modes
MODE_A_ONLY = "A_ONLY"
MODE_B_ONLY = "B_ONLY"
MODE_BOTH = "BOTH"
MODE_LABELS = {
    MODE_A_ONLY: "Direction A only",
    MODE_B_ONLY: "Direction B only",
    MODE_BOTH: "Both directions",
}

# Job status values
STATUS_PENDING = "Pending"
STATUS_PROCESSING = "Processing"
STATUS_PAUSED = "Paused"
STATUS_COMPLETED = "Completed"
STATUS_FAILED = "Failed"
STATUS_CANCELLED = "Cancelled"

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


@dataclass
class LineConfig:
    """Counting line in *normalized* (0..1) frame coordinates.

    Normalized storage means one line can be applied to every video in the
    queue regardless of resolution.
    """
    x1: float
    y1: float
    x2: float
    y2: float
    mode: str = MODE_BOTH

    def to_pixels(self, width: int, height: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return ((self.x1 * width, self.y1 * height), (self.x2 * width, self.y2 * height))

    def swapped(self) -> "LineConfig":
        return LineConfig(self.x2, self.y2, self.x1, self.y1, self.mode)

    def copy(self) -> "LineConfig":
        return LineConfig(self.x1, self.y1, self.x2, self.y2, self.mode)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Optional[Dict[str, Any]]) -> Optional["LineConfig"]:
        if not d:
            return None
        try:
            return LineConfig(float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"]),
                              str(d.get("mode", MODE_BOTH)))
        except (KeyError, TypeError, ValueError):
            return None


@dataclass
class VideoMeta:
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frame_count: int = 0
    duration_s: float = 0.0
    readable: bool = False
    error: str = ""


@dataclass
class VideoJob:
    path: str
    job_id: int = 0
    meta: VideoMeta = field(default_factory=VideoMeta)
    line: Optional[LineConfig] = None
    status: str = STATUS_PENDING
    progress: int = 0
    total: int = 0
    error: str = ""
    # Populated when processing finishes (see VideoWorker result dict)
    result: Optional[Dict[str, Any]] = None
    events: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def name(self) -> str:
        return os.path.basename(self.path)
