"""Interactive multi-line counting-gate editor.

The canvas shows the first frame letterboxed into the widget. All stored
coordinates are normalized (0..1) relative to the *frame*, and converted to
widget pixels only for painting/hit-testing, so resizing the dialog never
distorts the lines.

Interaction
-----------
* Drag on empty image space to create a new line (P1 at press, P2 at release).
* Drag a P1/P2 handle to move that endpoint; drag the line body to move it.
* Click a line to select it; Delete removes the selected line.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (QBrush, QColor, QFont, QFontMetrics, QIcon, QImage, QPainter, QPen,
                         QPixmap, QPolygonF)
from PyQt6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox,
                             QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                             QListWidgetItem, QMessageBox, QPushButton, QSplitter, QVBoxLayout,
                             QWidget)

from core.models import (LINE_COLORS, LineConfig, MODE_A_ONLY, MODE_B_ONLY, MODE_BOTH, MODE_LABELS,
                         copy_lines)

HANDLE_RADIUS = 7
HIT_RADIUS = 14
MIN_LINE_PX = 10
MAX_LINES = 20

DIRECTION_PRESETS = [
    ("Northbound", "Southbound"),
    ("Southbound", "Northbound"),
    ("Eastbound", "Westbound"),
    ("Westbound", "Eastbound"),
    ("Inbound", "Outbound"),
    ("Outbound", "Inbound"),
    ("Left-to-Right", "Right-to-Left"),
    ("Entering", "Exiting"),
    ("A", "B"),
]


def bgr_to_pixmap(frame: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    h, w = rgb.shape[:2]
    img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(img)


def color_icon(color: str) -> QIcon:
    pm = QPixmap(14, 14)
    pm.fill(QColor(color))
    return QIcon(pm)


def _dist_to_segment(p: QPointF, a: QPointF, b: QPointF) -> float:
    dx, dy = b.x() - a.x(), b.y() - a.y()
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.hypot(p.x() - a.x(), p.y() - a.y())
    t = max(0.0, min(1.0, ((p.x() - a.x()) * dx + (p.y() - a.y()) * dy) / l2))
    return math.hypot(p.x() - (a.x() + t * dx), p.y() - (a.y() + t * dy))


class LinesCanvas(QWidget):
    lines_changed = pyqtSignal()
    selection_changed = pyqtSignal(int)  # index or -1

    def __init__(self, frame: np.ndarray, lines: List[LineConfig], parent=None):
        super().__init__(parent)
        self.pixmap = bgr_to_pixmap(frame)
        self.frame_w = frame.shape[1]
        self.frame_h = frame.shape[0]
        self.setMinimumSize(640, 360)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.lines: List[LineConfig] = copy_lines(lines)
        self.selected: int = 0 if self.lines else -1
        # Drag state: (kind, index) with kind in "p1", "p2", "new", "move"
        self._drag: Optional[Tuple[str, int]] = None
        self._move_origin: Optional[Tuple[Tuple[float, float], LineConfig]] = None

    # ------------------------------------------------------ coordinates
    def image_rect(self) -> QRectF:
        """Letterboxed rectangle where the frame is drawn."""
        w, h = self.width(), self.height()
        s = min(w / self.frame_w, h / self.frame_h)
        dw, dh = self.frame_w * s, self.frame_h * s
        return QRectF((w - dw) / 2, (h - dh) / 2, dw, dh)

    def to_widget(self, p: Tuple[float, float]) -> QPointF:
        r = self.image_rect()
        return QPointF(r.x() + p[0] * r.width(), r.y() + p[1] * r.height())

    def to_norm(self, pt: QPointF) -> Tuple[float, float]:
        r = self.image_rect()
        x = (pt.x() - r.x()) / r.width()
        y = (pt.y() - r.y()) / r.height()
        return (min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))

    def _ends(self, ln: LineConfig) -> Tuple[QPointF, QPointF]:
        return self.to_widget((ln.x1, ln.y1)), self.to_widget((ln.x2, ln.y2))

    # ------------------------------------------------------------ state
    def next_line(self, x: float, y: float) -> LineConfig:
        lid = max((ln.line_id for ln in self.lines), default=0) + 1
        return LineConfig(x, y, x, y, MODE_BOTH, name=f"Line {lid}",
                          color=LINE_COLORS[(lid - 1) % len(LINE_COLORS)], line_id=lid)

    def current(self) -> Optional[LineConfig]:
        return self.lines[self.selected] if 0 <= self.selected < len(self.lines) else None

    def select(self, idx: int) -> None:
        idx = idx if 0 <= idx < len(self.lines) else -1
        if idx != self.selected:
            self.selected = idx
            self.selection_changed.emit(idx)
        self.update()

    def delete_selected(self) -> None:
        if self.current() is None:
            return
        del self.lines[self.selected]
        self.selected = min(self.selected, len(self.lines) - 1)
        self.selection_changed.emit(self.selected)
        self.lines_changed.emit()
        self.update()

    def clear_all(self) -> None:
        self.lines.clear()
        self.selected = -1
        self.selection_changed.emit(-1)
        self.lines_changed.emit()
        self.update()

    def swap_selected(self) -> None:
        ln = self.current()
        if ln is not None:
            self.lines[self.selected] = ln.swapped()
            self.lines_changed.emit()
            self.update()

    # ------------------------------------------------------------ mouse
    def _hit_handle(self, pos: QPointF) -> Optional[Tuple[str, int]]:
        order = ([self.selected] if self.selected >= 0 else []) + \
                [i for i in range(len(self.lines)) if i != self.selected]
        for i in order:
            a, b = self._ends(self.lines[i])
            for name, p in (("p1", a), ("p2", b)):
                if math.hypot(p.x() - pos.x(), p.y() - pos.y()) <= HIT_RADIUS:
                    return name, i
        return None

    def _hit_line(self, pos: QPointF) -> int:
        best, best_d = -1, HIT_RADIUS * 0.8
        for i, ln in enumerate(self.lines):
            a, b = self._ends(ln)
            d = _dist_to_segment(pos, a, b)
            if d <= best_d:
                best, best_d = i, d
        return best

    def mousePressEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton:
            return
        self.setFocus()
        pos = e.position()
        hit = self._hit_handle(pos)
        if hit:
            self._drag = hit
            self.select(hit[1])
            return
        li = self._hit_line(pos)
        if li >= 0:
            self.select(li)
            self._drag = ("move", li)
            self._move_origin = (self.to_norm(pos), self.lines[li].copy())
            return
        if not self.image_rect().contains(pos):
            return
        if len(self.lines) >= MAX_LINES:
            return
        x, y = self.to_norm(pos)
        self.lines.append(self.next_line(x, y))
        self._drag = ("new", len(self.lines) - 1)
        self.select(len(self.lines) - 1)

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._drag is None:
            over = self._hit_handle(pos) or self._hit_line(pos) >= 0
            self.setCursor(Qt.CursorShape.SizeAllCursor if over else Qt.CursorShape.CrossCursor)
            return
        kind, i = self._drag
        ln = self.lines[i]
        n = self.to_norm(pos)
        if kind == "p1":
            ln.x1, ln.y1 = n
        elif kind in ("p2", "new"):
            ln.x2, ln.y2 = n
        elif kind == "move" and self._move_origin:
            (ox, oy), orig = self._move_origin
            dx, dy = n[0] - ox, n[1] - oy
            # Keep both endpoints inside the frame.
            dx = min(max(dx, -min(orig.x1, orig.x2)), 1 - max(orig.x1, orig.x2))
            dy = min(max(dy, -min(orig.y1, orig.y2)), 1 - max(orig.y1, orig.y2))
            ln.x1, ln.y1, ln.x2, ln.y2 = orig.x1 + dx, orig.y1 + dy, orig.x2 + dx, orig.y2 + dy
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton or self._drag is None:
            return
        kind, i = self._drag
        self._drag = None
        self._move_origin = None
        a, b = self._ends(self.lines[i])
        if math.hypot(a.x() - b.x(), a.y() - b.y()) < MIN_LINE_PX:
            if kind == "new":
                del self.lines[i]  # a click, not a drag: discard
                self.selected = len(self.lines) - 1
                self.selection_changed.emit(self.selected)
        self.update()
        self.lines_changed.emit()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_selected()
        else:
            super().keyPressEvent(e)

    # ------------------------------------------------------------ paint
    def paintEvent(self, _):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        qp.fillRect(self.rect(), QColor("#000000"))
        r = self.image_rect()
        qp.drawPixmap(r, self.pixmap, QRectF(self.pixmap.rect()))

        if not self.lines:
            qp.setPen(QColor("#facc15"))
            qp.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
            qp.drawText(r.adjusted(0, 10, 0, 0), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                        "Click and drag to draw a counting line (P1 → P2). Draw as many as you need.")
            return

        # Unselected first, selected on top.
        order = [i for i in range(len(self.lines)) if i != self.selected]
        if self.selected >= 0:
            order.append(self.selected)
        for i in order:
            self._paint_line(qp, self.lines[i], i == self.selected)

    def _paint_line(self, qp: QPainter, ln: LineConfig, selected: bool):
        a, b = self._ends(ln)
        color = QColor(ln.color)
        if selected:
            qp.setPen(QPen(QColor(255, 255, 255, 200), 9))
            qp.drawLine(a, b)
        qp.setPen(QPen(QColor(0, 0, 0, 160), 7))
        qp.drawLine(a, b)
        qp.setPen(QPen(color, 4 if selected else 3))
        qp.drawLine(a, b)

        # Normal N = (-dy, dx) (widget space == frame space up to uniform scale)
        dx, dy = b.x() - a.x(), b.y() - a.y()
        ln_len = math.hypot(dx, dy)
        if ln_len > 1e-6:
            nx, ny = -dy / ln_len, dx / ln_len
            mid = QPointF((a.x() + b.x()) / 2, (a.y() + b.y()) / 2)
            arrow_len = max(35.0, min(80.0, ln_len * 0.3))
            for sign, d in ((1, "A"), (-1, "B")):
                enabled = ln.direction_enabled(d)
                end = QPointF(mid.x() + sign * nx * arrow_len, mid.y() + sign * ny * arrow_len)
                if enabled:
                    self._arrow(qp, mid, end, color)
                lp = QPointF(mid.x() + sign * nx * (arrow_len + 22), mid.y() + sign * ny * (arrow_len + 22))
                text = d if ln.label_for(d) == d else f"{d}: {ln.label_for(d)}"
                self._badge(qp, lp, text, color if enabled else QColor("#4b5563"))

        # Handles
        if selected:
            for p, txt in ((a, "P1"), (b, "P2")):
                qp.setPen(QPen(QColor("#000"), 2))
                qp.setBrush(QBrush(QColor("#ffffff")))
                qp.drawEllipse(p, HANDLE_RADIUS, HANDLE_RADIUS)
                qp.setPen(QColor("#ffffff"))
                qp.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
                qp.drawText(p + QPointF(10, 16), txt)
        else:
            qp.setPen(Qt.PenStyle.NoPen)
            qp.setBrush(QBrush(color))
            qp.drawEllipse(a, 4, 4)
            qp.drawEllipse(b, 4, 4)

        # Name tag at P1
        font = QFont("Segoe UI", 10, QFont.Weight.Bold)
        qp.setFont(font)
        fm = QFontMetrics(font)
        tw, th = fm.horizontalAdvance(ln.name) + 10, fm.height() + 4
        tag = QRectF(a.x() + 10, a.y() - th - 8, tw, th)
        qp.setPen(Qt.PenStyle.NoPen)
        qp.setBrush(QBrush(color))
        qp.drawRoundedRect(tag, 4, 4)
        qp.setPen(QColor("#000000"))
        qp.drawText(tag, Qt.AlignmentFlag.AlignCenter, ln.name)

    @staticmethod
    def _arrow(qp: QPainter, start: QPointF, end: QPointF, color: QColor):
        pen = QPen(color, 4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        qp.setPen(pen)
        qp.drawLine(start, end)
        ang = math.atan2(end.y() - start.y(), end.x() - start.x())
        size = 14
        p1 = QPointF(end.x() - size * math.cos(ang - 0.45), end.y() - size * math.sin(ang - 0.45))
        p2 = QPointF(end.x() - size * math.cos(ang + 0.45), end.y() - size * math.sin(ang + 0.45))
        qp.setBrush(QBrush(color))
        qp.setPen(Qt.PenStyle.NoPen)
        qp.drawPolygon(QPolygonF([end, p1, p2]))

    @staticmethod
    def _badge(qp: QPainter, center: QPointF, text: str, color: QColor):
        font = QFont("Segoe UI", 9, QFont.Weight.Bold)
        fm = QFontMetrics(font)
        w, h = max(fm.horizontalAdvance(text) + 14, 24), fm.height() + 6
        rect = QRectF(center.x() - w / 2, center.y() - h / 2, w, h)
        qp.setPen(QPen(QColor(0, 0, 0, 180), 1))
        qp.setBrush(QBrush(color))
        qp.drawRoundedRect(rect, h / 2, h / 2)
        qp.setPen(QColor("#ffffff") if color.lightness() < 150 else QColor("#000000"))
        qp.setFont(font)
        qp.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


class RoiDialog(QDialog):
    """Multi-line editor. After exec(): ``lines``, ``apply_to_all``, ``as_default``."""

    def __init__(self, frame: np.ndarray, lines: List[LineConfig], video_name: str,
                 queue_size: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Counting lines: {video_name}")
        self.resize(1360, 800)
        self._loading = False
        root = QVBoxLayout(self)

        self.canvas = LinesCanvas(frame, lines)

        # ---------------- side panel
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(6, 0, 0, 0)

        lst_box = QGroupBox("Lines")
        ll = QVBoxLayout(lst_box)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._on_list_row)
        ll.addWidget(self.list)
        lrow = QHBoxLayout()
        self.del_btn = QPushButton("Delete")
        self.del_btn.clicked.connect(self.canvas.delete_selected)
        clear_btn = QPushButton("Clear all")
        clear_btn.clicked.connect(self.canvas.clear_all)
        lrow.addWidget(self.del_btn)
        lrow.addWidget(clear_btn)
        ll.addLayout(lrow)
        sl.addWidget(lst_box, 1)

        self.edit_box = QGroupBox("Selected line")
        fl = QFormLayout(self.edit_box)
        self.name_edit = QLineEdit()
        self.name_edit.setMaxLength(40)
        self.name_edit.textEdited.connect(self._on_name)
        fl.addRow("Name:", self.name_edit)

        self.mode_combo = QComboBox()
        for m in (MODE_A_ONLY, MODE_B_ONLY, MODE_BOTH):
            self.mode_combo.addItem(MODE_LABELS[m], m)
        self.mode_combo.currentIndexChanged.connect(self._on_mode)
        fl.addRow("Count:", self.mode_combo)

        self.label_a = QLineEdit()
        self.label_a.setMaxLength(24)
        self.label_a.setPlaceholderText("A")
        self.label_a.textEdited.connect(self._on_labels)
        self.label_b = QLineEdit()
        self.label_b.setMaxLength(24)
        self.label_b.setPlaceholderText("B")
        self.label_b.textEdited.connect(self._on_labels)
        fl.addRow("Direction A (+N):", self.label_a)
        fl.addRow("Direction B (−N):", self.label_b)

        self.preset_combo = QComboBox()
        self.preset_combo.addItem("Label preset…", None)
        for a, b in DIRECTION_PRESETS:
            self.preset_combo.addItem(f"A = {a},  B = {b}", (a, b))
        self.preset_combo.activated.connect(self._on_preset)
        fl.addRow("", self.preset_combo)

        brow = QHBoxLayout()
        self.color_btn = QPushButton("Color…")
        self.color_btn.clicked.connect(self._on_color)
        self.swap_btn = QPushButton("⇄ Swap direction")
        self.swap_btn.setToolTip("Exchange P1/P2, which flips the normal so A and B trade sides")
        self.swap_btn.clicked.connect(self.canvas.swap_selected)
        brow.addWidget(self.color_btn)
        brow.addWidget(self.swap_btn)
        fl.addRow(brow)
        sl.addWidget(self.edit_box)

        help_lbl = QLabel("Drag on empty image space to add a line. Drag P1/P2 handles to adjust, "
                          "or drag the line body to move it. Del removes the selected line.\n"
                          "Direction A = moving toward the side the A arrow points to. Each line "
                          "counts independently; a vehicle is counted at most once per direction "
                          "per line.")
        help_lbl.setObjectName("muted")
        help_lbl.setWordWrap(True)
        sl.addWidget(help_lbl)

        opts = QGroupBox("Apply")
        ol = QVBoxLayout(opts)
        self.apply_all = QCheckBox(f"Apply to all queued videos ({queue_size})")
        self.apply_all.setEnabled(queue_size > 1)
        self.save_default = QCheckBox("Use as default for newly added videos")
        ol.addWidget(self.apply_all)
        ol.addWidget(self.save_default)
        sl.addWidget(opts)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.canvas)
        split.addWidget(side)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)
        split.setSizes([1000, 340])
        root.addWidget(split, 1)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        self.ok_btn = bb.button(QDialogButtonBox.StandardButton.Ok)
        root.addWidget(bb)

        self.canvas.lines_changed.connect(self._refresh)
        self.canvas.selection_changed.connect(lambda _: self._refresh())
        self._refresh()

    # ------------------------------------------------------------- sync
    def _refresh(self):
        """Rebuild the list and editors from canvas state."""
        self._loading = True
        try:
            lines = self.canvas.lines
            self.list.clear()
            for ln in lines:
                it = QListWidgetItem(color_icon(ln.color),
                                     f"{ln.name}   ·   {MODE_LABELS.get(ln.mode, ln.mode)}")
                self.list.addItem(it)
            self.list.setCurrentRow(self.canvas.selected)
            ln = self.canvas.current()
            self.edit_box.setEnabled(ln is not None)
            self.del_btn.setEnabled(ln is not None)
            if ln is not None:
                self.name_edit.setText(ln.name)
                self.mode_combo.setCurrentIndex(self.mode_combo.findData(ln.mode))
                self.label_a.setText(ln.label_a)
                self.label_b.setText(ln.label_b)
                self.color_btn.setIcon(color_icon(ln.color))
            else:
                for w in (self.name_edit, self.label_a, self.label_b):
                    w.clear()
            self.ok_btn.setEnabled(bool(lines))
        finally:
            self._loading = False

    def _update_list_item(self):
        ln = self.canvas.current()
        it = self.list.item(self.canvas.selected)
        if ln is not None and it is not None:
            it.setText(f"{ln.name}   ·   {MODE_LABELS.get(ln.mode, ln.mode)}")
            it.setIcon(color_icon(ln.color))
        self.canvas.update()

    def _on_list_row(self, row: int):
        if not self._loading:
            self.canvas.select(row)

    def _on_name(self, text: str):
        ln = self.canvas.current()
        if ln is not None:
            ln.name = text.strip() or f"Line {ln.line_id}"
            self._update_list_item()

    def _on_mode(self, _):
        ln = self.canvas.current()
        if ln is not None and not self._loading:
            ln.mode = self.mode_combo.currentData()
            self._update_list_item()

    def _on_labels(self, _=None):
        ln = self.canvas.current()
        if ln is not None:
            ln.label_a = self.label_a.text().strip() or "A"
            ln.label_b = self.label_b.text().strip() or "B"
            self.canvas.update()

    def _on_preset(self, idx: int):
        data = self.preset_combo.itemData(idx)
        self.preset_combo.setCurrentIndex(0)
        if not data:
            return
        self.label_a.setText(data[0])
        self.label_b.setText(data[1])
        self._on_labels()

    def _on_color(self):
        ln = self.canvas.current()
        if ln is None:
            return
        c = QColorDialog.getColor(QColor(ln.color), self, "Line color")
        if c.isValid():
            ln.color = c.name()
            self.color_btn.setIcon(color_icon(ln.color))
            self._update_list_item()

    def _accept(self):
        names = [ln.name.strip().lower() for ln in self.canvas.lines]
        dups = sorted({n for n in names if names.count(n) > 1})
        if dups:
            ans = QMessageBox.question(
                self, "Duplicate line names",
                "Several lines share a name (" + ", ".join(dups) + "). Counts stay separate, "
                "but reports will be harder to read.\n\nKeep these names?")
            if ans != QMessageBox.StandardButton.Yes:
                return
        self.accept()

    # ------------------------------------------------------------ results
    @property
    def lines(self) -> List[LineConfig]:
        return copy_lines(self.canvas.lines)

    @property
    def apply_to_all(self) -> bool:
        return self.apply_all.isChecked()

    @property
    def as_default(self) -> bool:
        return self.save_default.isChecked()
