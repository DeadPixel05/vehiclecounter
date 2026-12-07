"""YOLO model loading and tracked inference with dynamic class filtering."""
from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional

import numpy as np

from core.tracker import Detection


class ModelLoadError(Exception):
    pass


def resolve_device(pref: str = "auto") -> str:
    """Pick 'cuda:0' when available (and requested/auto), else 'cpu'."""
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
    except Exception:  # torch missing or broken CUDA install
        cuda_ok = False
    pref = (pref or "auto").strip().lower()
    if pref == "cpu":
        return "cpu"
    if pref.startswith("cuda") or pref == "auto":
        if cuda_ok:
            return pref if pref.startswith("cuda") else "cuda:0"
        return "cpu"
    return "cpu"


def device_description(device: str) -> str:
    if device.startswith("cuda"):
        try:
            import torch
            idx = int(device.split(":")[1]) if ":" in device else 0
            return f"GPU: {torch.cuda.get_device_name(idx)}"
        except Exception:
            return "GPU (CUDA)"
    return "CPU"


class Detector:
    """Thin wrapper around ``ultralytics.YOLO`` tracking."""

    SUPPORTED_TASKS = ("detect", "segment")

    def __init__(self, model_path: str, device: str = "auto", tracker: str = "bytetrack.yaml",
                 imgsz: int = 640):
        self.model_path = model_path
        self.device = resolve_device(device)
        self.tracker = tracker
        self.imgsz = int(imgsz)
        self.model = self._load(model_path)
        self.names: Dict[int, str] = {int(k): str(v) for k, v in dict(self.model.names).items()}

    # ------------------------------------------------------------------ load
    @staticmethod
    def _load(model_path: str):
        if not model_path:
            raise ModelLoadError("No model selected.")
        is_builtin = os.path.basename(model_path) == model_path and model_path.startswith("yolo")
        if not is_builtin and not os.path.isfile(model_path):
            raise ModelLoadError(f"Model file not found:\n{model_path}")
        if not model_path.lower().endswith(".pt"):
            raise ModelLoadError("Model must be a PyTorch .pt weights file.")
        try:
            from ultralytics import YOLO
            model = YOLO(model_path)
        except Exception as e:  # corrupt file, wrong format, download failure...
            raise ModelLoadError(f"Failed to load model '{model_path}':\n{e}") from e
        task = getattr(model, "task", "detect")
        if task not in Detector.SUPPORTED_TASKS:
            raise ModelLoadError(f"Model task '{task}' is not supported. "
                                 f"Use a detection (or segmentation) YOLO model.")
        if not getattr(model, "names", None):
            raise ModelLoadError("Model has no class names (model.names is empty).")
        return model

    @staticmethod
    def read_names(model_path: str) -> Dict[int, str]:
        """Load a model just to read its class dictionary (used by settings)."""
        m = Detector._load(model_path)
        return {int(k): str(v) for k, v in dict(m.names).items()}

    def class_ids_for(self, class_names: Iterable[str]) -> List[int]:
        wanted = {c.strip().lower() for c in class_names}
        return [cid for cid, name in self.names.items() if name.lower() in wanted]

    # --------------------------------------------------------------- tracking
    def reset_tracker(self) -> None:
        """Clear ByteTrack/BoT-SORT state so IDs don't leak between videos."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is None:
            return
        trackers = getattr(predictor, "trackers", None)
        if not trackers:
            return
        try:
            for t in trackers:
                t.reset()
        except Exception:
            # Fallback: removing the attribute forces Ultralytics to rebuild
            # fresh trackers on the next persist=True call.
            try:
                delattr(predictor, "trackers")
            except Exception:
                pass

    def track(self, frame: np.ndarray, classes: Optional[List[int]], conf: float, iou: float) -> List[Detection]:
        """Run detection + tracking on one BGR frame.

        Returns only detections that already have a track ID (ByteTrack assigns
        IDs after a track is confirmed, so ``boxes.id`` can be None early on).
        """
        try:
            results = self._run(frame, classes, conf, iou)
        except RuntimeError as e:
            # Seamless CPU fallback if the GPU runs out of memory / errors out.
            if self.device != "cpu" and ("cuda" in str(e).lower() or "cudnn" in str(e).lower()):
                self.device = "cpu"
                self.reset_tracker()
                results = self._run(frame, classes, conf, iou)
            else:
                raise

        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or boxes.id is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int)
        cls = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        return [Detection(int(ids[i]), int(cls[i]), float(confs[i]), tuple(map(float, xyxy[i])))
                for i in range(len(ids))]

    def _run(self, frame, classes, conf, iou):
        return self.model.track(
            frame,
            persist=True,               # keep tracker state between calls
            tracker=self.tracker,
            classes=classes or None,    # dynamic class filtering at NMS level
            conf=conf,
            iou=iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
