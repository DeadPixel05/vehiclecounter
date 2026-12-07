"""Model / class / threshold settings dialog."""
from __future__ import annotations

import os
from typing import Dict, Optional

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                             QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                             QListWidgetItem, QMessageBox, QPushButton, QSlider, QSpinBox, QVBoxLayout,
                             QWidget)

from core.config import AppConfig, DEFAULT_MODELS, DEFAULT_VEHICLE_CLASSES, VEHICLE_KEYWORDS
from core.detector import Detector, ModelLoadError, resolve_device, device_description


class ModelNamesLoader(QThread):
    """Loads a model off the GUI thread (may download weights) to read model.names."""
    loaded = pyqtSignal(str, dict)   # model_path, {id: name}
    failed = pyqtSignal(str, str)    # model_path, error

    # Keep strong refs so a running QThread is never garbage-collected mid-run
    # (destroying a running QThread aborts the process).
    _alive: set = set()

    def __init__(self, model_path: str):
        super().__init__()
        self.model_path = model_path
        ModelNamesLoader._alive.add(self)
        self.finished.connect(lambda: ModelNamesLoader._alive.discard(self))

    def run(self) -> None:
        try:
            names = Detector.read_names(self.model_path)
            self.loaded.emit(self.model_path, names)
        except ModelLoadError as e:
            self.failed.emit(self.model_path, str(e))
        except Exception as e:
            self.failed.emit(self.model_path, f"Unexpected error: {e}")


# Cache of model_path -> names so re-opening settings is instant.
_NAMES_CACHE: Dict[str, Dict[int, str]] = {}


def cached_names(model_path: str) -> Optional[Dict[int, str]]:
    return _NAMES_CACHE.get(model_path)


class SliderWithValue(QWidget):
    """Horizontal slider mapping 1..99 to 0.01..0.99, with a live value label."""

    def __init__(self, value: float, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(1, 99)
        self.slider.setValue(int(round(value * 100)))
        self.label = QLabel()
        self.label.setMinimumWidth(40)
        self.label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.label)
        self.slider.valueChanged.connect(self._update)
        self._update()

    def _update(self):
        self.label.setText(f"{self.value():.2f}")

    def value(self) -> float:
        return self.slider.value() / 100.0


class SettingsDialog(QDialog):
    def __init__(self, cfg: AppConfig, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Detection Settings")
        self.resize(560, 680)
        self.cfg = cfg
        self.names: Dict[int, str] = {}
        self._loading_path: Optional[str] = None

        root = QVBoxLayout(self)

        # ------------------------------------------------------------ model
        g_model = QGroupBox("Model weights")
        fl = QFormLayout(g_model)
        row = QHBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.setEditable(False)
        for m in DEFAULT_MODELS:
            self.model_combo.addItem(m, m)
        if cfg.model_path and cfg.model_path not in DEFAULT_MODELS:
            self._add_custom_item(cfg.model_path)
        idx = self.model_combo.findData(cfg.model_path)
        self.model_combo.setCurrentIndex(idx if idx >= 0 else 0)
        browse = QPushButton("Browse .pt…")
        browse.clicked.connect(self._browse_model)
        row.addWidget(self.model_combo, 1)
        row.addWidget(browse)
        fl.addRow("Model:", row)
        self.model_status = QLabel()
        self.model_status.setObjectName("muted")
        self.model_status.setWordWrap(True)
        fl.addRow("", self.model_status)

        self.device_combo = QComboBox()
        self.device_combo.addItem("Auto (GPU if available)", "auto")
        self.device_combo.addItem("CPU", "cpu")
        if resolve_device("cuda:0") != "cpu":
            self.device_combo.addItem("CUDA GPU 0", "cuda:0")
        i = self.device_combo.findData(cfg.device)
        self.device_combo.setCurrentIndex(max(i, 0))
        fl.addRow("Device:", self.device_combo)
        detected = QLabel(f"Detected: {device_description(resolve_device('auto'))}")
        detected.setObjectName("muted")
        fl.addRow("", detected)
        root.addWidget(g_model)

        # ---------------------------------------------------------- classes
        g_cls = QGroupBox("Target classes (from model.names)")
        vl = QVBoxLayout(g_cls)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter classes…")
        self.search.textChanged.connect(self._filter)
        vl.addWidget(self.search)
        self.class_list = QListWidget()
        self.class_list.itemChanged.connect(self._update_count)
        vl.addWidget(self.class_list, 1)
        btns = QHBoxLayout()
        for text, fn in (("Select all", lambda: self._set_all(True)),
                         ("Select none", lambda: self._set_all(False)),
                         ("Vehicles preset", self._vehicle_preset)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            btns.addWidget(b)
        btns.addStretch()
        self.count_label = QLabel()
        self.count_label.setObjectName("muted")
        btns.addWidget(self.count_label)
        vl.addLayout(btns)
        root.addWidget(g_cls, 1)

        # ------------------------------------------------------- thresholds
        g_thr = QGroupBox("Detection & tracking")
        fl2 = QFormLayout(g_thr)
        self.conf_slider = SliderWithValue(cfg.conf)
        self.iou_slider = SliderWithValue(cfg.iou)
        fl2.addRow("Confidence:", self.conf_slider)
        fl2.addRow("IoU (NMS):", self.iou_slider)
        self.tracker_combo = QComboBox()
        self.tracker_combo.addItem("ByteTrack", "bytetrack.yaml")
        self.tracker_combo.addItem("BoT-SORT", "botsort.yaml")
        self.tracker_combo.setCurrentIndex(max(self.tracker_combo.findData(cfg.tracker), 0))
        fl2.addRow("Tracker:", self.tracker_combo)
        self.imgsz_combo = QComboBox()
        for s in (320, 480, 640, 800, 960, 1280):
            self.imgsz_combo.addItem(str(s), s)
        self.imgsz_combo.setCurrentIndex(max(self.imgsz_combo.findData(int(cfg.imgsz)), 0))
        fl2.addRow("Inference size:", self.imgsz_combo)
        self.anchor_combo = QComboBox()
        self.anchor_combo.addItem("Bounding-box bottom center (recommended)", "bottom")
        self.anchor_combo.addItem("Bounding-box center", "center")
        self.anchor_combo.setCurrentIndex(max(self.anchor_combo.findData(cfg.anchor), 0))
        fl2.addRow("Crossing point:", self.anchor_combo)
        root.addWidget(g_thr)

        # -------------------------------------------------------- snapshots
        g_snap = QGroupBox("Vehicle snapshots")
        fl3 = QFormLayout(g_snap)
        self.pad_spin = QSpinBox()
        self.pad_spin.setRange(0, 100)
        self.pad_spin.setSuffix(" px")
        self.pad_spin.setValue(int(cfg.snapshot_padding))
        fl3.addRow("Padding around box:", self.pad_spin)
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(50, 100)
        self.quality_spin.setValue(int(cfg.snapshot_quality))
        fl3.addRow("JPEG quality:", self.quality_spin)
        self.unique_cb = QCheckBox("Also save one snapshot per unique vehicle (veh_…)")
        self.unique_cb.setChecked(bool(cfg.snapshot_unique))
        fl3.addRow("", self.unique_cb)
        self.minframes_spin = QSpinBox()
        self.minframes_spin.setRange(1, 60)
        self.minframes_spin.setSuffix(" frames")
        self.minframes_spin.setValue(int(cfg.snapshot_min_frames))
        self.minframes_spin.setToolTip("A track must be seen this many times before its "
                                       "unique-vehicle snapshot is taken (filters flicker)")
        self.unique_cb.toggled.connect(self.minframes_spin.setEnabled)
        self.minframes_spin.setEnabled(self.unique_cb.isChecked())
        fl3.addRow("Reliably tracked after:", self.minframes_spin)
        hint = QLabel("A snapshot is also saved for every counted line crossing. "
                      "The folder is chosen in the main window.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        fl3.addRow(hint)
        root.addWidget(g_snap)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
                              QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        self.ok_button = bb.button(QDialogButtonBox.StandardButton.Save)
        root.addWidget(bb)

        self.model_combo.currentIndexChanged.connect(lambda _: self._load_names())
        self._load_names()

    # ------------------------------------------------------------- model
    def _add_custom_item(self, path: str) -> int:
        idx = self.model_combo.findData(path)
        if idx >= 0:
            return idx
        self.model_combo.addItem(f"Custom: {os.path.basename(path)}", path)
        idx = self.model_combo.count() - 1
        self.model_combo.setItemData(idx, path, Qt.ItemDataRole.ToolTipRole)
        return idx

    def _browse_model(self):
        start = self.cfg.last_model_dir or os.path.expanduser("~")
        path, _ = QFileDialog.getOpenFileName(self, "Select YOLO weights", start,
                                              "PyTorch weights (*.pt)")
        if not path:
            return
        self.cfg.last_model_dir = os.path.dirname(path)
        self.model_combo.setCurrentIndex(self._add_custom_item(path))

    def current_model(self) -> str:
        return self.model_combo.currentData()

    def _load_names(self):
        path = self.current_model()
        if path in _NAMES_CACHE:
            self._on_names(path, _NAMES_CACHE[path])
            return
        self.class_list.clear()
        self.names = {}
        self._loading_path = path
        self.ok_button.setEnabled(False)
        self.model_status.setText(f"Loading {os.path.basename(path)} … "
                                  f"(default models download on first use)")
        loader = ModelNamesLoader(path)
        loader.loaded.connect(self._on_names)
        loader.failed.connect(self._on_failed)
        loader.start()

    def _on_names(self, path: str, names: dict):
        _NAMES_CACHE[path] = names
        if path != self.current_model():
            return  # user already picked something else
        self.names = names
        self.model_status.setText(f"Loaded: {len(names)} classes")
        self.ok_button.setEnabled(True)
        self._populate()

    def _on_failed(self, path: str, err: str):
        if path != self.current_model():
            return
        self.model_status.setText("Failed to load model.")
        self.ok_button.setEnabled(False)
        QMessageBox.warning(self, "Model error", err)

    # ----------------------------------------------------------- classes
    def _populate(self):
        self.class_list.blockSignals(True)
        self.class_list.clear()
        selected = {c.lower() for c in self.cfg.selected_classes}
        any_checked = False
        for cid in sorted(self.names):
            name = self.names[cid]
            it = QListWidgetItem(f"{cid}: {name}")
            it.setData(Qt.ItemDataRole.UserRole, name)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            checked = name.lower() in selected
            any_checked |= checked
            it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            self.class_list.addItem(it)
        self.class_list.blockSignals(False)
        if not any_checked:
            self._vehicle_preset()
        self._filter(self.search.text())
        self._update_count()

    def _set_all(self, value: bool):
        self.class_list.blockSignals(True)
        for i in range(self.class_list.count()):
            it = self.class_list.item(i)
            if not it.isHidden():
                it.setCheckState(Qt.CheckState.Checked if value else Qt.CheckState.Unchecked)
        self.class_list.blockSignals(False)
        self._update_count()

    def _vehicle_preset(self):
        """COCO vehicle classes, or keyword match for custom datasets."""
        names = [self.class_list.item(i).data(Qt.ItemDataRole.UserRole).lower()
                 for i in range(self.class_list.count())]
        exact = set(DEFAULT_VEHICLE_CLASSES)
        use_exact = any(n in exact for n in names)
        self.class_list.blockSignals(True)
        for i, n in enumerate(names):
            hit = (n in exact) if use_exact else any(k in n for k in VEHICLE_KEYWORDS)
            self.class_list.item(i).setCheckState(Qt.CheckState.Checked if hit else Qt.CheckState.Unchecked)
        self.class_list.blockSignals(False)
        self._update_count()

    def _filter(self, text: str):
        t = text.strip().lower()
        for i in range(self.class_list.count()):
            it = self.class_list.item(i)
            it.setHidden(bool(t) and t not in it.text().lower())

    def _checked_names(self):
        return [self.class_list.item(i).data(Qt.ItemDataRole.UserRole)
                for i in range(self.class_list.count())
                if self.class_list.item(i).checkState() == Qt.CheckState.Checked]

    def _update_count(self, *_):
        n = len(self._checked_names())
        self.count_label.setText(f"{n} of {self.class_list.count()} selected")

    # ------------------------------------------------------------ accept
    def _accept(self):
        checked = self._checked_names()
        if self.names and not checked:
            QMessageBox.warning(self, "No classes", "Select at least one target class.")
            return
        self.cfg.model_path = self.current_model()
        if checked:
            self.cfg.selected_classes = checked
        self.cfg.conf = self.conf_slider.value()
        self.cfg.iou = self.iou_slider.value()
        self.cfg.tracker = self.tracker_combo.currentData()
        self.cfg.imgsz = int(self.imgsz_combo.currentData())
        self.cfg.device = self.device_combo.currentData()
        self.cfg.anchor = self.anchor_combo.currentData()
        self.cfg.snapshot_padding = self.pad_spin.value()
        self.cfg.snapshot_quality = self.quality_spin.value()
        self.cfg.snapshot_unique = self.unique_cb.isChecked()
        self.cfg.snapshot_min_frames = self.minframes_spin.value()
        try:
            self.cfg.save()
        except OSError as e:
            QMessageBox.warning(self, "Save failed", f"Could not write config.json:\n{e}")
        self.accept()
