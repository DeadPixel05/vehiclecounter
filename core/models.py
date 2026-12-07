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
    MODE_A_ONLY: "Forward (A only)",
    MODE_B_ONLY: "Reverse (B only)",
    MODE_BOTH: "Bi-directional",
}

# Distinct line colors (hex, RGB). Index i is used for the i-th line drawn.
LINE_COLORS = ["#22d3ee", "#f472b6", "#a3e635", "#fb923c", "#a78bfa",
               "#facc15", "#34d399", "#f87171", "#60a5fa", "#e879f9"]

# Job status values
STATUS_PENDING = "Pending"
STATUS_PROCESSING = "Processing"
STATUS_PAUSED = "Paused"
STATUS_COMPLETED = "Completed"
STATUS_FAILED = "Failed"
STATUS_CANCELLED = "Cancelled"

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


def hex_to_bgr(color: str) -> Tuple[int, int, int]:
    """'#rrggbb' -> (b, g, r) for OpenCV. Falls back to cyan on bad input."""
    try:
        c = color.lstrip("#")
        r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
        return (b, g, r)
    except (ValueError, IndexError, AttributeError):
        return (238, 211, 34)


@dataclass
class LineConfig:
    """Counting line in *normalized* (0..1) frame coordinates.

    Normalized storage means one line set can be applied to every video in
    the queue regardless of resolution.

    Direction A = motion along +N, B = along -N, where N = (-D.y, D.x) and
    D = P2 - P1. ``label_a`` / ``label_b`` are user-facing names for those
    directions (e.g. "Northbound").
    """
    x1: float
    y1: float
    x2: float
    y2: float
    mode: str = MODE_BOTH
    name: str = "Line 1"
    color: str = LINE_COLORS[0]
    label_a: str = "A"
    label_b: str = "B"
    line_id: int = 1

    def to_pixels(self, width: int, height: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return ((self.x1 * width, self.y1 * height), (self.x2 * width, self.y2 * height))

    def swapped(self) -> "LineConfig":
        c = self.copy()
        c.x1, c.y1, c.x2, c.y2 = self.x2, self.y2, self.x1, self.y1
        return c

    def copy(self) -> "LineConfig":
        return LineConfig(**asdict(self))

    def label_for(self, direction: str) -> str:
        return (self.label_a if direction == "A" else self.label_b) or direction

    def direction_enabled(self, direction: str) -> bool:
        if self.mode == MODE_A_ONLY:
            return direction == "A"
        if self.mode == MODE_B_ONLY:
            return direction == "B"
        return True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Optional[Dict[str, Any]]) -> Optional["LineConfig"]:
        if not d:
            return None
        try:
            mode = str(d.get("mode", MODE_BOTH))
            if mode not in MODE_LABELS:
                mode = MODE_BOTH
            line_id = int(d.get("line_id", 1) or 1)
            return LineConfig(
                float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"]), mode,
                name=str(d.get("name") or f"Line {line_id}"),
                color=str(d.get("color") or LINE_COLORS[(line_id - 1) % len(LINE_COLORS)]),
                label_a=str(d.get("label_a") or "A"),
                label_b=str(d.get("label_b") or "B"),
                line_id=line_id)
        except (KeyError, TypeError, ValueError):
            return None


def lines_from_dicts(items: Any) -> List[LineConfig]:
    """Parse a list of line dicts, dropping invalid ones and fixing duplicate ids."""
    out: List[LineConfig] = []
    if not isinstance(items, list):
        return out
    used = set()
    for d in items:
        ln = LineConfig.from_dict(d) if isinstance(d, dict) else None
        if ln is None:
            continue
        if ln.line_id in used:
            ln.line_id = max(used) + 1
        used.add(ln.line_id)
        out.append(ln)
    return out


def copy_lines(lines: List[LineConfig]) -> List[LineConfig]:
    return [ln.copy() for ln in lines]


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
    lines: List[LineConfig] = field(default_factory=list)
    status: str = STATUS_PENDING
    progress: int = 0
    total: int = 0
    error: str = ""
    # Populated when processing finishes (see BatchWorker result dict)
    result: Optional[Dict[str, Any]] = None
    events: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def name(self) -> str:
        return os.path.basename(self.path)
