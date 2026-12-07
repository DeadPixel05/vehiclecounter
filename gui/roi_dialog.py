"""Interactive counting-line editor.

The canvas shows the first frame letterboxed into the widget. All stored
coordinates are normalized (0..1) relative to the *frame*, and converted to
widget pixels only for painting/hit-testing, so resizing the dialog never
distorts the line.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import (QButtonGroup, QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout,
                             QLabel, QPushButton, QRadioButton, QVBoxLayout, QWidget, QGroupBox)

from core.models import LineConfig, MODE_A_ONLY, MODE_B_ONLY, MODE_BOTH, MODE_LABELS

HANDLE_RADIUS = 7
HIT_RADIUS = 14
MIN_LINE_PX = 10


def bgr_to_pixmap(frame: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    h, w = rgb.shape[:2]
    img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(img)


class LineCanvas(QWidget):
    line_changed = pyqtSignal()

    def __init__(self, frame: np.ndarray, line: Optional[LineConfig], parent=None):
        super().__init__(parent)
        self.pixmap = bgr_to_pixmap(frame)
        self.frame_w = frame.shape[1]
        self.frame_h = frame.shape[0]
        self.setMinimumSize(640, 360)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        # Normalized endpoints
        self.p1: Optional[Tuple[float, float]] = (line.x1, line.y1) if line else None
        self.p2: Optional[Tuple[float, float]] = (line.x2, line.y2) if line else None
        self.mode = line.mode if line else MODE_BOTH
        self._drag: Optional[str] = None  # "p1", "p2", or "new"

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

    # ------------------------------------------------------------ state
    def has_line(self) -> bool:
        return self.p1 is not None and self.p2 is not None

    def line_config(self) -> Optional[LineConfig]:
        if not self.has_line():
            return None
        return LineConfig(self.p1[0], self.p1[1], self.p2[0], self.p2[1], self.mode)

    def set_mode(self, mode: str):
        self.mode = mode
        self.update()

    def swap(self):
        if self.has_line():
            self.p1, self.p2 = self.p2, self.p1
            self.update()
            self.line_changed.emit()

    def clear(self):
        self.p1 = self.p2 = None
        self.update()
        self.line_changed.emit()

    # ------------------------------------------------------------ mouse
    def _hit(self, pos: QPointF) -> Optional[str]:
        if not self.has_line():
            return None
        for name, p in (("p1", self.p1), ("p2", self.p2)):
            wp = self.to_widget(p)
            if math.hypot(wp.x() - pos.x(), wp.y() - pos.y()) <= HIT_RADIUS:
                return name
        return None

    def mousePressEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton:
            return
        pos = e.position()
        hit = self._hit(pos)
        if hit:
            self._drag = hit
        else:
            if not self.image_rect().contains(pos):
                return
            # Start a new line: P1 at press, P2 follows the mouse.
            self.p1 = self.to_norm(pos)
            self.p2 = self.p1
            self._drag = "new"
        self.update()

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._drag is None:
            self.setCursor(Qt.CursorShape.SizeAllCursor if self._hit(pos) else Qt.CursorShape.CrossCursor)
            return
        n = self.to_norm(pos)
        if self._drag == "p1":
            self.p1 = n
        else:
            self.p2 = n
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton or self._drag is None:
            return
        self._drag = None
        if self.has_line():
            a, b = self.to_widget(self.p1), self.to_widget(self.p2)
            if math.hypot(a.x() - b.x(), a.y() - b.y()) < MIN_LINE_PX:
                self.p1 = self.p2 = None  # a click, not a drag: discard
        self.update()
        self.line_changed.emit()

    # ------------------------------------------------------------ paint
    def paintEvent(self, _):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        qp.fillRect(self.rect(), QColor("#000000"))
        r = self.image_rect()
        qp.drawPixmap(r, self.pixmap, QRectF(self.pixmap.rect()))

        if not self.has_line():
            qp.setPen(QColor("#facc15"))
            qp.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
            qp.drawText(r.adjusted(0, 10, 0, 0), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                        "Click and drag to draw the counting line (P1 → P2)")
            return

        a, b = self.to_widget(self.p1), self.to_widget(self.p2)
        # Line
        qp.setPen(QPen(QColor(0, 0, 0, 160), 7))
        qp.drawLine(a, b)
        qp.setPen(QPen(QColor("#22d3ee"), 3))
        qp.drawLine(a, b)

        # Normal N = (-dy, dx) (widget space == frame space up to uniform scale)
        dx, dy = b.x() - a.x(), b.y() - a.y()
        ln = math.hypot(dx, dy)
        if ln > 1e-6:
            nx, ny = -dy / ln, dx / ln
            mid = QPointF((a.x() + b.x()) / 2, (a.y() + b.y()) / 2)
            arrow_len = max(40.0, min(90.0, ln * 0.35))
            for sign, letter, color, enabled in (
                    (1, "A", QColor("#fb923c"), self.mode in (MODE_A_ONLY, MODE_BOTH)),
                    (-1, "B", QColor("#3b82f6"), self.mode in (MODE_B_ONLY, MODE_BOTH))):
                end = QPointF(mid.x() + sign * nx * arrow_len, mid.y() + sign * ny * arrow_len)
                if enabled:
                    self._arrow(qp, mid, end, color)
                lp = QPointF(mid.x() + sign * nx * (arrow_len + 20), mid.y() + sign * ny * (arrow_len + 20))
                self._badge(qp, lp, letter, color if enabled else QColor("#4b5563"))

        # Handles
        for p, txt in ((a, "P1"), (b, "P2")):
            qp.setPen(QPen(QColor("#000"), 2))
            qp.setBrush(QBrush(QColor("#ffffff")))
            qp.drawEllipse(p, HANDLE_RADIUS, HANDLE_RADIUS)
            qp.setPen(QColor("#ffffff"))
            qp.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            qp.drawText(p + QPointF(10, -10), txt)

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
        qp.setPen(Qt.PenStyle.NoPen)
        qp.setBrush(QBrush(color))
        qp.drawEllipse(center, 13, 13)
        qp.setPen(QColor("#ffffff"))
        qp.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        qp.drawText(QRectF(center.x() - 13, center.y() - 13, 26, 26), Qt.AlignmentFlag.AlignCenter, text)


class RoiDialog(QDialog):
    """Returns (line_config, apply_to_all, save_as_default) via properties after exec()."""

    def __init__(self, frame: np.ndarray, line: Optional[LineConfig], video_name: str,
                 queue_size: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Counting line: {video_name}")
        self.resize(1100, 760)
        root = QVBoxLayout(self)

        self.canvas = LineCanvas(frame, line)
        root.addWidget(self.canvas, 1)

        help_lbl = QLabel("Drag on the image to draw the line. Drag the P1/P2 handles to adjust. "
                          "Direction A = moving toward the 'A' side, B = toward the 'B' side. "
                          "Use Swap to flip which side is A.")
        help_lbl.setObjectName("muted")
        help_lbl.setWordWrap(True)
        root.addWidget(help_lbl)

        bottom = QHBoxLayout()
        g = QGroupBox("Counting direction")
        gl = QHBoxLayout(g)
        self.mode_group = QButtonGroup(self)
        current_mode = line.mode if line else MODE_BOTH
        for mode in (MODE_A_ONLY, MODE_B_ONLY, MODE_BOTH):
            rb = QRadioButton(MODE_LABELS[mode])
            rb.setProperty("mode", mode)
            rb.setChecked(mode == current_mode)
            self.mode_group.addButton(rb)
            gl.addWidget(rb)
        self.mode_group.buttonClicked.connect(lambda b: self.canvas.set_mode(b.property("mode")))
        bottom.addWidget(g)

        swap = QPushButton("⇄ Swap direction")
        swap.clicked.connect(self.canvas.swap)
        clear = QPushButton("Clear line")
        clear.clicked.connect(self.canvas.clear)
        bottom.addWidget(swap)
        bottom.addWidget(clear)
        bottom.addStretch()

        opts = QVBoxLayout()
        self.apply_all = QCheckBox(f"Apply to all queued videos ({queue_size})")
        self.apply_all.setEnabled(queue_size > 1)
        self.save_default = QCheckBox("Use as default for newly added videos")
        opts.addWidget(self.apply_all)
        opts.addWidget(self.save_default)
        bottom.addLayout(opts)
        root.addLayout(bottom)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        self.ok_btn = bb.button(QDialogButtonBox.StandardButton.Ok)
        root.addWidget(bb)

        self.canvas.line_changed.connect(self._update_ok)
        self._update_ok()

    def _update_ok(self):
        self.ok_btn.setEnabled(self.canvas.has_line())

    @property
    def line(self) -> Optional[LineConfig]:
        return self.canvas.line_config()

    @property
    def apply_to_all(self) -> bool:
        return self.apply_all.isChecked()

    @property
    def as_default(self) -> bool:
        return self.save_default.isChecked()
