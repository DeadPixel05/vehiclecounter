"""Persistent user configuration stored in config.json next to main.py."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field, asdict, fields
from typing import Any, Dict, List, Optional

from core.models import LineConfig


def app_dir() -> str:
    """Directory holding config.json (exe dir when frozen, else project root)."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


CONFIG_PATH = os.path.join(app_dir(), "config.json")

DEFAULT_MODELS = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"]
DEFAULT_VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck"]
# Substrings used by the "Vehicles preset" button to match custom datasets.
VEHICLE_KEYWORDS = ["car", "truck", "bus", "motor", "bike", "bicycle", "van", "jeep",
                    "tricycle", "trike", "vehicle", "taxi", "suv", "pickup", "lorry",
                    "trailer", "scooter", "e-bike", "ebike", "tuk", "rickshaw"]


@dataclass
class AppConfig:
    model_path: str = "yolov8n.pt"
    # Stored by *name* so selection survives switching to a model with
    # different class IDs.
    selected_classes: List[str] = field(default_factory=lambda: list(DEFAULT_VEHICLE_CLASSES))
    conf: float = 0.35
    iou: float = 0.45
    tracker: str = "bytetrack.yaml"   # or "botsort.yaml"
    device: str = "auto"              # "auto", "cpu", "cuda:0"...
    imgsz: int = 640
    anchor: str = "bottom"            # "bottom" (bbox bottom-center) or "center"
    headless: bool = False
    last_video_dir: str = ""
    last_export_dir: str = ""
    last_model_dir: str = ""
    default_line: Optional[Dict[str, Any]] = None

    @property
    def default_line_cfg(self) -> Optional[LineConfig]:
        return LineConfig.from_dict(self.default_line)

    def save(self, path: str = CONFIG_PATH) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str = CONFIG_PATH) -> "AppConfig":
        cfg = cls()
        if not os.path.exists(path):
            return cfg
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return cfg
        valid = {f.name for f in fields(cls)}
        for k, v in data.items():
            if k in valid:
                setattr(cfg, k, v)
        # Sanity clamps
        cfg.conf = min(max(float(cfg.conf), 0.01), 0.99)
        cfg.iou = min(max(float(cfg.iou), 0.01), 0.99)
        if cfg.tracker not in ("bytetrack.yaml", "botsort.yaml"):
            cfg.tracker = "bytetrack.yaml"
        if cfg.anchor not in ("bottom", "center"):
            cfg.anchor = "bottom"
        return cfg

    def snapshot(self) -> Dict[str, Any]:
        """Immutable-ish copy handed to the worker thread."""
        return asdict(self)
