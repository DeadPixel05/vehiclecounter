"""Main application window: queue, live preview, tallies, controls."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import tempfile

from PyQt6.QtCore import QSize, Qt, QTimer
from PyQt6.QtGui import QAction, QColor, QImage, QKeySequence, QPixmap
from PyQt6.QtWidgets import (QAbstractItemView, QCheckBox, QFileDialog, QGroupBox, QHBoxLayout,
                             QHeaderView, QLabel, QMainWindow, QMenu, QMessageBox,
                             QPlainTextEdit, QProgressBar, QPushButton, QSizePolicy, QSplitter,
                             QStyle, QTableWidget, QTableWidgetItem, QToolBar, QTreeWidget,
                             QTreeWidgetItem, QVBoxLayout, QWidget)

from core.config import AppConfig
from core.models import (LineConfig, MODE_LABELS, STATUS_CANCELLED, STATUS_COMPLETED, STATUS_FAILED,
                         STATUS_PAUSED, STATUS_PENDING, STATUS_PROCESSING, VIDEO_EXTENSIONS, VideoJob,
                         copy_lines)
from core.video_worker import BatchWorker, JobSpec
from gui.roi_dialog import RoiDialog, color_icon
from gui.settings_dialog import SettingsDialog
from utils.exporter import export_csv, export_xlsx
from utils.video_meta import format_duration, probe_video, read_first_frame

COL_FILE, COL_DUR, COL_RES, COL_LINE, COL_STATUS, COL_PROGRESS, COL_TOTAL = range(7)
HEADERS = ["File", "Duration", "Resolution", "Lines", "Status", "Progress", "Crossings"]
EV_TIME, EV_LINE, EV_DIR, EV_CLASS, EV_TRACK, EV_SNAP = range(6)
EV_HEADERS = ["Time", "Line", "Direction", "Class", "Track ID", "Snapshot"]


def folder_writable(path: str) -> bool:
    if not path:
        return False
    try:
        os.makedirs(path, exist_ok=True)
        with tempfile.TemporaryFile(dir=path):
            pass
        return True
    except OSError:
        return False
STATUS_COLORS = {
    STATUS_PENDING: "#9ca3af", STATUS_PROCESSING: "#60a5fa", STATUS_PAUSED: "#facc15",
    STATUS_COMPLETED: "#34d399", STATUS_FAILED: "#f87171", STATUS_CANCELLED: "#fb923c",
}
RUNNABLE = (STATUS_PENDING, STATUS_FAILED, STATUS_CANCELLED)
MAX_EVENT_ITEMS = 1000


class VideoView(QLabel):
    """QLabel that keeps the latest frame and rescales it on resize."""

    def __init__(self):
        super().__init__()
        self.setObjectName("videoView")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._img: Optional[QImage] = None
        self.show_message("Add videos, draw counting lines, then Start Batch")

    def show_message(self, text: str):
        self._img = None
        self.setPixmap(QPixmap())
        self.setText(text)

    def set_image(self, img: QImage):
        self._img = img
        self._render()

    def _render(self):
        if self._img is None:
            return
        pm = QPixmap.fromImage(self._img).scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                 Qt.TransformationMode.SmoothTransformation)
        self.setPixmap(pm)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._render()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vehicle Counter")
        self.resize(1500, 900)
        self.setAcceptDrops(True)

        self.cfg = AppConfig.load()
        self.jobs: Dict[int, VideoJob] = {}
        self._next_id = 1
        self.worker: Optional[BatchWorker] = None
        self.active_job: Optional[int] = None

        self._build_actions()
        self._build_ui()
        self._update_model_label()
        self._update_actions()
        # Defer torch import (slow) until after the window is painted.
        QTimer.singleShot(50, self._detect_device)

    # ================================================================= UI
    def _build_actions(self):
        st = self.style()
        sp = QStyle.StandardPixmap

        def act(text, icon, slot, shortcut=None, tip=None):
            a = QAction(st.standardIcon(icon), text, self)
            a.triggered.connect(slot)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            a.setToolTip(tip or text)
            return a

        self.act_add = act("Add Videos", sp.SP_DialogOpenButton, self.add_videos_dialog, "Ctrl+O")
        self.act_settings = act("Settings", sp.SP_FileDialogDetailedView, self.open_settings, "Ctrl+,",
                                "Model, target classes, thresholds")
        self.act_line = act("Set Lines", sp.SP_ArrowRight, self.set_line_for_selected, "Ctrl+L",
                            "Draw the counting lines for the selected video")
        self.act_start = act("Start Batch", sp.SP_MediaPlay, self.start_batch, "F5")
        self.act_pause = act("Pause", sp.SP_MediaPause, self.toggle_pause, "F6")
        self.act_stop = act("Stop", sp.SP_MediaStop, self.stop_batch, "Shift+F5")
        self.act_remove = act("Remove Selected", sp.SP_TrashIcon, self.remove_selected, "Del")
        self.act_clear = act("Clear Completed", sp.SP_DialogResetButton, self.clear_completed)
        self.act_csv = act("Export CSV", sp.SP_DialogSaveButton, self.export_csv_dialog)
        self.act_xlsx = act("Export Excel", sp.SP_DialogSaveButton, self.export_xlsx_dialog)

        tb = QToolBar("Main")
        tb.setMovable(False)
        tb.setIconSize(QSize(18, 18))
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        for a in (self.act_add, self.act_settings, self.act_line):
            tb.addAction(a)
        tb.addSeparator()
        for a in (self.act_start, self.act_pause, self.act_stop):
            tb.addAction(a)
        tb.addSeparator()
        for a in (self.act_remove, self.act_clear):
            tb.addAction(a)
        tb.addSeparator()
        for a in (self.act_csv, self.act_xlsx):
            tb.addAction(a)
        self.addToolBar(tb)

    def _build_ui(self):
        # ---- left: preview over queue
        self.view = VideoView()

        self.table = QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(COL_FILE, QHeaderView.ResizeMode.Stretch)
        for c in (COL_DUR, COL_RES, COL_LINE, COL_STATUS, COL_TOTAL):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(COL_PROGRESS, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(COL_PROGRESS, 140)
        self.table.itemSelectionChanged.connect(self._on_selection)
        self.table.cellDoubleClicked.connect(lambda r, c: self.set_line_for_selected())
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)

        queue_box = QGroupBox("Video queue (drag & drop files or folders here)")
        ql = QVBoxLayout(queue_box)
        ql.addWidget(self.table)

        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(self.view)
        left.addWidget(queue_box)
        left.setStretchFactor(0, 3)
        left.setStretchFactor(1, 2)

        # ---- right: tallies, events, options, log
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)

        tally_box = QGroupBox("Live tally")
        tl = QVBoxLayout(tally_box)
        self.current_label = QLabel("—")
        self.current_label.setObjectName("muted")
        self.current_label.setWordWrap(True)
        self.total_label = QLabel("0")
        self.total_label.setObjectName("bigTotal")
        self.total_label.setToolTip("Total crossings on all lines")
        self.tally = QTreeWidget()
        self.tally.setColumnCount(4)
        self.tally.setHeaderLabels(["Line / class", "Dir A", "Dir B", "Total"])
        self.tally.setRootIsDecorated(True)
        self.tally.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2, 3):
            self.tally.header().setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self.tally.setMinimumHeight(150)
        tl.addWidget(self.current_label)
        tl.addWidget(self.total_label)
        tl.addWidget(self.tally)

        ev_box = QGroupBox("Crossing events (double-click to open snapshot)")
        el = QVBoxLayout(ev_box)
        self.events_table = QTableWidget(0, len(EV_HEADERS))
        self.events_table.setHorizontalHeaderLabels(EV_HEADERS)
        self.events_table.verticalHeader().setVisible(False)
        self.events_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.events_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.events_table.setAlternatingRowColors(True)
        eh = self.events_table.horizontalHeader()
        for c in range(len(EV_HEADERS) - 1):
            eh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        eh.setSectionResizeMode(EV_SNAP, QHeaderView.ResizeMode.Stretch)
        self.events_table.cellDoubleClicked.connect(self._open_event_snapshot)
        el.addWidget(self.events_table)

        opt_box = QGroupBox("Processing")
        ol = QVBoxLayout(opt_box)
        self.headless_cb = QCheckBox("Headless / fast mode (no live preview)")
        self.headless_cb.setChecked(self.cfg.headless)
        self.headless_cb.toggled.connect(self._toggle_headless)
        self.snap_cb = QCheckBox("Save vehicle snapshots")
        self.snap_cb.setChecked(self.cfg.snapshots_enabled)
        self.snap_cb.toggled.connect(self._toggle_snapshots)
        snap_row = QHBoxLayout()
        self.snap_dir_btn = QPushButton("Snapshot folder…")
        self.snap_dir_btn.clicked.connect(self.choose_snapshot_dir)
        self.snap_open_btn = QPushButton("Open")
        self.snap_open_btn.clicked.connect(self.open_snapshot_dir)
        snap_row.addWidget(self.snap_dir_btn)
        snap_row.addWidget(self.snap_open_btn)
        snap_row.addStretch()
        self.snap_dir_label = QLabel()
        self.snap_dir_label.setObjectName("muted")
        self.snap_dir_label.setWordWrap(True)
        self.model_label = QLabel()
        self.model_label.setObjectName("muted")
        self.model_label.setWordWrap(True)
        ol.addWidget(self.headless_cb)
        ol.addWidget(self.snap_cb)
        ol.addLayout(snap_row)
        ol.addWidget(self.snap_dir_label)
        ol.addWidget(self.model_label)
        self._update_snapshot_label()

        log_box = QGroupBox("Log")
        lgl = QVBoxLayout(log_box)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(2000)
        lgl.addWidget(self.log_view)

        rsplit = QSplitter(Qt.Orientation.Vertical)
        rsplit.addWidget(tally_box)
        rsplit.addWidget(ev_box)
        rsplit.addWidget(log_box)
        rsplit.setStretchFactor(0, 3)
        rsplit.setStretchFactor(1, 2)
        rsplit.setStretchFactor(2, 1)
        rl.addWidget(opt_box)
        rl.addWidget(rsplit, 1)

        main = QSplitter(Qt.Orientation.Horizontal)
        main.addWidget(left)
        main.addWidget(right)
        main.setStretchFactor(0, 3)
        main.setStretchFactor(1, 1)
        main.setSizes([1080, 420])
        container = QWidget()
        cl = QHBoxLayout(container)
        cl.setContentsMargins(8, 8, 8, 8)
        cl.addWidget(main)
        self.setCentralWidget(container)

        sb = self.statusBar()
        self.device_label = QLabel("Device: detecting…")
        self.fps_label = QLabel("")
        self.snap_count_label = QLabel("")
        sb.addPermanentWidget(self.snap_count_label)
        sb.addPermanentWidget(self.fps_label)
        sb.addPermanentWidget(self.device_label)

    # ============================================================ helpers
    def log(self, msg: str):
        self.log_view.appendPlainText(msg)

    def _detect_device(self):
        from core.detector import device_description, resolve_device
        self.device_label.setText(f"Device: {device_description(resolve_device(self.cfg.device))}")

    def _update_model_label(self):
        classes = ", ".join(self.cfg.selected_classes) or "(none)"
        self.model_label.setText(
            f"Model: {os.path.basename(self.cfg.model_path)}\nClasses: {classes}\n"
            f"conf {self.cfg.conf:.2f} · IoU {self.cfg.iou:.2f} · "
            f"{self.cfg.tracker.replace('.yaml', '')} · imgsz {self.cfg.imgsz}")

    def _update_snapshot_label(self):
        d = self.cfg.snapshot_dir
        if not self.cfg.snapshots_enabled:
            self.snap_dir_label.setText("Snapshots off")
        else:
            self.snap_dir_label.setText(f"→ {d}" if d else "⚠ No snapshot folder chosen yet")
        self.snap_dir_label.setToolTip(d)
        self.snap_open_btn.setEnabled(bool(d) and os.path.isdir(d))

    def choose_snapshot_dir(self) -> bool:
        start = self.cfg.snapshot_dir or self.cfg.last_video_dir or os.path.expanduser("~")
        d = QFileDialog.getExistingDirectory(self, "Folder for vehicle snapshots", start)
        if not d:
            return False
        if not folder_writable(d):
            QMessageBox.warning(self, "Folder not writable", f"Cannot write to:\n{d}")
            return False
        self.cfg.snapshot_dir = os.path.normpath(d)
        self._save_cfg()
        self._update_snapshot_label()
        self.log(f"Snapshot folder: {self.cfg.snapshot_dir}")
        return True

    def open_snapshot_dir(self):
        d = self.cfg.snapshot_dir
        if d and os.path.isdir(d):
            os.startfile(d)

    def _toggle_snapshots(self, on: bool):
        self.cfg.snapshots_enabled = on
        self._save_cfg()
        self._update_snapshot_label()

    def _open_event_snapshot(self, row: int, _col: int):
        it = self.events_table.item(row, EV_SNAP)
        path = it.data(Qt.ItemDataRole.UserRole) if it else ""
        if path and os.path.isfile(path):
            os.startfile(path)
        elif path:
            self.statusBar().showMessage(f"Snapshot not found (yet): {path}", 4000)

    @property
    def running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _update_actions(self):
        run = self.running
        has_jobs = bool(self.jobs)
        for a in (self.act_add, self.act_settings, self.act_line, self.act_remove, self.act_clear):
            a.setEnabled(not run)
        self.snap_cb.setEnabled(not run)
        self.snap_dir_btn.setEnabled(not run)
        self.act_line.setEnabled(not run and has_jobs)
        self.act_start.setEnabled(not run and any(j.status in RUNNABLE for j in self.jobs.values()))
        self.act_pause.setEnabled(run)
        self.act_stop.setEnabled(run)
        has_results = any(j.result for j in self.jobs.values())
        self.act_csv.setEnabled(has_results)
        self.act_xlsx.setEnabled(has_results)
        if not run:
            self.act_pause.setText("Pause")

    def _row_of(self, job_id: int) -> int:
        for r in range(self.table.rowCount()):
            it = self.table.item(r, COL_FILE)
            if it and it.data(Qt.ItemDataRole.UserRole) == job_id:
                return r
        return -1

    def _job_at_row(self, row: int) -> Optional[VideoJob]:
        it = self.table.item(row, COL_FILE)
        return self.jobs.get(it.data(Qt.ItemDataRole.UserRole)) if it else None

    def _selected_jobs(self) -> List[VideoJob]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [j for j in (self._job_at_row(r) for r in rows) if j]

    @staticmethod
    def _line_text(lines: List[LineConfig]) -> str:
        if not lines:
            return "⚠ Not set"
        return "1 line" if len(lines) == 1 else f"{len(lines)} lines"

    @staticmethod
    def _line_tip(lines: List[LineConfig]) -> str:
        return "\n".join(f"{ln.name}: {MODE_LABELS.get(ln.mode, ln.mode)} "
                         f"(A = {ln.label_a}, B = {ln.label_b})" for ln in lines)

    def _refresh_row(self, job: VideoJob):
        r = self._row_of(job.job_id)
        if r < 0:
            return
        li = self.table.item(r, COL_LINE)
        li.setText(self._line_text(job.lines))
        li.setToolTip(self._line_tip(job.lines))
        li.setForeground(QColor("#e5e7eb" if job.lines else "#facc15"))
        st = self.table.item(r, COL_STATUS)
        st.setText(job.status)
        st.setForeground(QColor(STATUS_COLORS.get(job.status, "#e5e7eb")))
        st.setToolTip(job.error)
        self.table.item(r, COL_TOTAL).setText(str(job.total) if job.result or job.total else "—")
        bar: QProgressBar = self.table.cellWidget(r, COL_PROGRESS)
        if bar:
            bar.setValue(job.progress)

    # ============================================================== queue
    def add_videos_dialog(self):
        exts = " ".join(f"*{e}" for e in VIDEO_EXTENSIONS)
        paths, _ = QFileDialog.getOpenFileNames(self, "Add videos", self.cfg.last_video_dir or "",
                                                f"Videos ({exts});;All files (*)")
        if paths:
            self.cfg.last_video_dir = os.path.dirname(paths[0])
            self._save_cfg()
            self.add_videos(paths)

    def add_videos(self, paths: List[str]):
        existing = {os.path.normcase(os.path.abspath(j.path)) for j in self.jobs.values()}
        default_lines = self.cfg.default_lines_cfg
        added = 0
        for p in paths:
            key = os.path.normcase(os.path.abspath(p))
            if key in existing or not p.lower().endswith(VIDEO_EXTENSIONS):
                continue
            existing.add(key)
            meta = probe_video(p)
            jid = self._next_id
            self._next_id += 1
            job = VideoJob(path=p, job_id=jid, meta=meta, lines=copy_lines(default_lines))
            if not meta.readable:
                job.status = STATUS_FAILED
                job.error = meta.error
            self.jobs[jid] = job
            self._append_row(jid, job)
            added += 1
            if not meta.readable:
                self.log(f"Cannot read {job.name}: {meta.error}")
        if added:
            self.log(f"Added {added} video(s).")
        self._update_actions()

    def _append_row(self, jid: int, job: VideoJob):
        r = self.table.rowCount()
        self.table.insertRow(r)
        it = QTableWidgetItem(job.name)
        it.setData(Qt.ItemDataRole.UserRole, jid)
        it.setToolTip(job.path)
        self.table.setItem(r, COL_FILE, it)
        m = job.meta
        self.table.setItem(r, COL_DUR, QTableWidgetItem(format_duration(m.duration_s) if m.readable else "—"))
        self.table.setItem(r, COL_RES, QTableWidgetItem(
            f"{m.width}×{m.height} @ {m.fps:.0f}fps" if m.readable else "—"))
        self.table.setItem(r, COL_LINE, QTableWidgetItem())
        self.table.setItem(r, COL_STATUS, QTableWidgetItem())
        self.table.setItem(r, COL_TOTAL, QTableWidgetItem())
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        self.table.setCellWidget(r, COL_PROGRESS, bar)
        self._refresh_row(job)

    def remove_selected(self):
        if self.running:
            return
        for job in self._selected_jobs():
            self.table.removeRow(self._row_of(job.job_id))
            del self.jobs[job.job_id]
        self._update_actions()

    def clear_completed(self):
        if self.running:
            return
        for jid in [k for k, j in self.jobs.items() if j.status == STATUS_COMPLETED]:
            self.table.removeRow(self._row_of(jid))
            del self.jobs[jid]
        self._update_actions()

    def _reset_selected(self):
        for job in self._selected_jobs():
            if job.meta.readable:
                job.status, job.progress, job.total, job.error = STATUS_PENDING, 0, 0, ""
                job.result, job.events = None, []
                self._refresh_row(job)
        self._update_actions()

    def _table_menu(self, pos):
        if self.running or not self._selected_jobs():
            return
        menu = QMenu(self)
        menu.addAction("Set counting lines…", self.set_line_for_selected)
        menu.addAction("Reset to Pending", self._reset_selected)
        menu.addSeparator()
        menu.addAction("Remove", self.remove_selected)
        menu.exec(self.table.viewport().mapToGlobal(pos))

    # drag & drop -------------------------------------------------------
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and not self.running:
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = []
        for url in e.mimeData().urls():
            p = url.toLocalFile()
            if os.path.isdir(p):
                for root, _, files in os.walk(p):
                    paths += [os.path.join(root, f) for f in sorted(files)
                              if f.lower().endswith(VIDEO_EXTENSIONS)]
            elif p.lower().endswith(VIDEO_EXTENSIONS):
                paths.append(p)
        if paths:
            self.add_videos(paths)
        else:
            self.statusBar().showMessage("No supported video files dropped "
                                         f"({', '.join(VIDEO_EXTENSIONS)})", 4000)

    # ============================================================ dialogs
    def open_settings(self):
        dlg = SettingsDialog(self.cfg, self)
        if dlg.exec():
            self._update_model_label()
            self._detect_device()
            self.log("Settings saved.")

    def set_line_for_selected(self):
        if self.running or not self.jobs:
            return
        sel = self._selected_jobs()
        job = next((j for j in sel if j.meta.readable), None)
        if job is None:
            job = next((j for j in self.jobs.values() if j.meta.readable), None)
        if job is None:
            QMessageBox.warning(self, "No readable video", "None of the queued videos can be read.")
            return
        frame = read_first_frame(job.path)
        if frame is None:
            QMessageBox.warning(self, "Read error", f"Could not read a frame from {job.name}.")
            return
        others = [j for j in self.jobs.values() if j.status != STATUS_PROCESSING]
        start_lines = job.lines or self.cfg.default_lines_cfg
        dlg = RoiDialog(frame, start_lines, job.name, len(others), self)
        if not dlg.exec() or not dlg.lines:
            return
        lines = dlg.lines
        targets = others if dlg.apply_to_all else ([j for j in sel if j.meta.readable] or [job])
        for j in targets:
            j.lines = copy_lines(lines)
            self._refresh_row(j)
        if dlg.as_default:
            self.cfg.default_lines = [ln.to_dict() for ln in lines]
            self._save_cfg()
        self.log(f"{len(lines)} counting line(s) [{', '.join(ln.name for ln in lines)}] "
                 f"set for {len(targets)} video(s).")

    # ========================================================== batch run
    def start_batch(self):
        if self.running:
            return
        if not self.cfg.model_path or not self.cfg.selected_classes:
            QMessageBox.information(self, "Settings required", "Choose a model and target classes first.")
            self.open_settings()
            if not self.cfg.selected_classes:
                return
        runnable = [(jid, j) for jid, j in self.jobs.items() if j.status in RUNNABLE and j.meta.readable]
        if not runnable:
            QMessageBox.information(self, "Nothing to do", "No pending videos in the queue.")
            return
        missing = [j for _, j in runnable if not j.lines]
        if missing:
            names = "\n".join(f"• {j.name}" for j in missing[:10])
            more = f"\n… and {len(missing) - 10} more" if len(missing) > 10 else ""
            if len(missing) == len(runnable):
                QMessageBox.warning(self, "Counting lines required",
                                    f"Draw counting lines before starting (Set Lines).\n\n{names}{more}")
                return
            ans = QMessageBox.question(
                self, "Counting lines missing",
                f"These videos have no counting lines and will be skipped:\n\n{names}{more}\n\nContinue?")
            if ans != QMessageBox.StandardButton.Yes:
                return
            runnable = [(jid, j) for jid, j in runnable if j.lines]

        if self.cfg.snapshots_enabled and not folder_writable(self.cfg.snapshot_dir):
            QMessageBox.information(self, "Snapshot folder",
                                    "Choose the folder where vehicle snapshots will be saved\n"
                                    "(or untick \"Save vehicle snapshots\").")
            if not self.choose_snapshot_dir():
                return

        # Order jobs by their current table position.
        runnable.sort(key=lambda t: self._row_of(t[0]))
        specs = []
        for jid, j in runnable:
            j.status, j.progress, j.total, j.error, j.result, j.events = STATUS_PENDING, 0, 0, "", None, []
            self._refresh_row(j)
            specs.append(JobSpec(jid, j.path, j.name, j.lines, j.meta.fps, j.meta.frame_count))

        settings = self.cfg.snapshot()
        settings["headless"] = self.headless_cb.isChecked()
        settings["snapshots_enabled"] = self.snap_cb.isChecked()
        self.snap_count_label.setText("")
        self.worker = BatchWorker(specs, settings, self)
        w = self.worker
        # Signals emitted in the worker thread are queued onto this (GUI) thread.
        w.model_loaded.connect(lambda d: self.device_label.setText(f"Device: {d}"))
        w.job_started.connect(self._on_job_started)
        w.progress.connect(self._on_progress)
        w.frame_ready.connect(self.view.set_image)
        w.counts_updated.connect(self._on_counts)
        w.crossing_event.connect(self._on_event)
        w.snapshot_saved.connect(self._on_snapshots)
        w.job_finished.connect(self._on_job_finished)
        w.job_cancelled.connect(self._on_job_cancelled)
        w.job_failed.connect(self._on_job_failed)
        w.log.connect(self.log)
        w.fatal_error.connect(self._on_fatal)
        w.batch_finished.connect(self._on_batch_finished)
        w.start()
        self.log(f"Batch started: {len(specs)} video(s).")
        if settings["headless"]:
            self.view.show_message("Headless mode: live preview disabled")
        self._update_actions()

    def toggle_pause(self):
        if not self.running:
            return
        job = self.jobs.get(self.active_job) if self.active_job else None
        if self.worker.is_paused:
            self.worker.resume()
            self.act_pause.setText("Pause")
            if job:
                job.status = STATUS_PROCESSING
        else:
            self.worker.pause()
            self.act_pause.setText("Resume")
            if job:
                job.status = STATUS_PAUSED
        if job:
            self._refresh_row(job)

    def stop_batch(self):
        if self.running:
            self.worker.stop()
            self.act_stop.setEnabled(False)
            self.act_pause.setEnabled(False)
            self.log("Stopping…")

    def _toggle_headless(self, on: bool):
        self.cfg.headless = on
        self._save_cfg()
        if self.worker:
            self.worker.set_headless(on)
        if on and self.running:
            self.view.show_message("Headless mode: live preview disabled")

    # ---------------------------------------------------- worker slots
    def _on_job_started(self, jid: int):
        self.active_job = jid
        job = self.jobs.get(jid)
        if not job:
            return
        job.status = STATUS_PROCESSING
        self._refresh_row(job)
        self.events_table.setRowCount(0)
        self._show_counts(job.name, [ln.to_dict() for ln in job.lines], {})
        r = self._row_of(jid)
        if r >= 0:
            self.table.scrollToItem(self.table.item(r, COL_FILE))

    def _on_progress(self, jid: int, pct: int, fps: float):
        job = self.jobs.get(jid)
        if job:
            job.progress = pct
            bar = self.table.cellWidget(self._row_of(jid), COL_PROGRESS)
            if bar:
                bar.setValue(pct)
        self.fps_label.setText(f"{fps:.1f} FPS")

    def _on_counts(self, jid: int, counts: dict):
        job = self.jobs.get(jid)
        if not job:
            return
        job.total = sum(v.get("A", 0) + v.get("B", 0)
                        for per_line in counts.values() for v in per_line.values())
        self.table.item(self._row_of(jid), COL_TOTAL).setText(str(job.total))
        self._show_counts(job.name, [ln.to_dict() for ln in job.lines], counts)

    def _on_snapshots(self, jid: int, n: int):
        self.snap_count_label.setText(f"Snapshots: {n}")

    def _on_event(self, jid: int, ev: dict, colors: Optional[Dict[int, str]] = None):
        if colors is None:
            job = self.jobs.get(jid)
            colors = {ln.line_id: ln.color for ln in job.lines} if job else {}
        t = self.events_table
        t.insertRow(0)
        snap = ev.get("snapshot", "") or ""
        values = (ev.get("timestamp_hms", ""), ev.get("line_name", ""),
                  f"{ev.get('direction_label', '')} ({ev.get('direction', '')})",
                  ev.get("class_name", ""), str(ev.get("track_id", "")),
                  os.path.basename(snap) if snap else "—")
        for c, v in enumerate(values):
            it = QTableWidgetItem(v)
            if c == EV_LINE and ev.get("line_id") in colors:
                it.setIcon(color_icon(colors[ev["line_id"]]))
            if c == EV_SNAP:
                it.setData(Qt.ItemDataRole.UserRole, snap)
                it.setToolTip(snap)
            if c == EV_TIME:
                it.setToolTip(f"frame {ev.get('frame', '')}")
            t.setItem(0, c, it)
        if t.rowCount() > MAX_EVENT_ITEMS:
            t.setRowCount(MAX_EVENT_ITEMS)

    def _finish_job(self, jid: int, result: dict, events: list, status: str):
        job = self.jobs.get(jid)
        if not job:
            return
        job.result, job.events, job.status = result, events, status
        job.total = result.get("total", 0)
        if status == STATUS_COMPLETED:
            job.progress = 100
        self._refresh_row(job)
        self._update_actions()

    def _on_job_finished(self, jid, result, events):
        self._finish_job(jid, result, events, STATUS_COMPLETED)

    def _on_job_cancelled(self, jid, result, events):
        self._finish_job(jid, result, events, STATUS_CANCELLED)

    def _on_job_failed(self, jid: int, err: str):
        job = self.jobs.get(jid)
        if job:
            job.status, job.error = STATUS_FAILED, err
            self._refresh_row(job)

    def _on_fatal(self, msg: str):
        QMessageBox.critical(self, "Cannot start batch", msg)
        self.log(f"ERROR: {msg}")

    def _on_batch_finished(self):
        w = self.worker
        if w is not None:
            w.wait(2000)
            w.deleteLater()
        self.worker = None
        self.active_job = None
        self.fps_label.setText("")
        done = sum(1 for j in self.jobs.values() if j.status == STATUS_COMPLETED)
        self.log(f"Batch finished. {done} completed.")
        self.statusBar().showMessage("Batch finished", 5000)
        self._update_actions()

    # ------------------------------------------------------- tally view
    def _show_counts(self, name: str, lines: List[dict], counts: dict):
        """Render per-line tallies. ``lines``: dicts with line_id/name/color/labels/mode;
        ``counts``: {line_id: {class: {"A": n, "B": n}}}."""
        self.current_label.setText(f"{name}  ·  {len(lines)} line(s)")
        expanded = {self.tally.topLevelItem(i).data(0, Qt.ItemDataRole.UserRole)
                    for i in range(self.tally.topLevelItemCount())
                    if self.tally.topLevelItem(i).isExpanded()}
        self.tally.clear()
        grand = 0
        center = Qt.AlignmentFlag.AlignCenter
        for ln in lines:
            lid = ln.get("line_id")
            per = counts.get(lid, {}) or {}
            a = sum(v.get("A", 0) for v in per.values())
            b = sum(v.get("B", 0) for v in per.values())
            grand += a + b
            mode = ln.get("mode", "")
            la, lb = ln.get("label_a", "A"), ln.get("label_b", "B")
            top = QTreeWidgetItem([ln.get("name", f"Line {lid}"), f"{la}: {a}", f"{lb}: {b}",
                                   str(a + b)])
            top.setData(0, Qt.ItemDataRole.UserRole, lid)
            top.setIcon(0, color_icon(ln.get("color", "#22d3ee")))
            top.setToolTip(0, MODE_LABELS.get(mode, mode))
            dim = QColor("#6b7280")
            if mode == "B_ONLY":
                top.setForeground(1, dim)
            if mode == "A_ONLY":
                top.setForeground(2, dim)
            for c in (1, 2, 3):
                top.setTextAlignment(c, center)
            f = top.font(0)
            f.setBold(True)
            for c in range(4):
                top.setFont(c, f)
            for cname in sorted(per):
                ca, cb = per[cname].get("A", 0), per[cname].get("B", 0)
                ch = QTreeWidgetItem([cname, str(ca), str(cb), str(ca + cb)])
                for c in (1, 2, 3):
                    ch.setTextAlignment(c, center)
                top.addChild(ch)
            self.tally.addTopLevelItem(top)
            top.setExpanded(lid in expanded or not expanded)
        self.total_label.setText(str(grand))

    def _on_selection(self):
        """When idle, show the selected job's stored results in the tally panel."""
        if self.running:
            return
        sel = self._selected_jobs()
        if len(sel) == 1 and sel[0].result:
            j = sel[0]
            lines = j.result.get("lines", [])
            self._show_counts(j.name, lines, j.result.get("counts", {}))
            colors = {ln.get("line_id"): ln.get("color", "#22d3ee") for ln in lines}
            self.events_table.setRowCount(0)
            self.events_table.setUpdatesEnabled(False)
            for ev in j.events[-MAX_EVENT_ITEMS:]:
                self._on_event(j.job_id, ev, colors)  # inserts at top -> newest first
            self.events_table.setUpdatesEnabled(True)
            n = j.result.get("snapshots_saved", 0)
            self.snap_count_label.setText(f"Snapshots: {n}" if j.result.get("snapshot_dir") else "")

    # ============================================================= export
    def _export_results(self):
        jobs = sorted((j for j in self.jobs.values() if j.result),
                      key=lambda j: self._row_of(j.job_id))
        return [(j.result, j.events) for j in jobs]

    def _ask_export_path(self, title: str, filt: str, ext: str) -> Optional[str]:
        start = os.path.join(self.cfg.last_export_dir or os.path.expanduser("~"), f"vehicle_counts{ext}")
        path, _ = QFileDialog.getSaveFileName(self, title, start, filt)
        if path:
            self.cfg.last_export_dir = os.path.dirname(path)
            self._save_cfg()
        return path or None

    def export_csv_dialog(self):
        results = self._export_results()
        if not results:
            return
        path = self._ask_export_path("Export CSV", "CSV files (*.csv)", ".csv")
        if not path:
            return
        try:
            files = export_csv(results, path)
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return
        self.log("Exported: " + ", ".join(files))
        QMessageBox.information(self, "Export complete", "Saved:\n" + "\n".join(files))

    def export_xlsx_dialog(self):
        results = self._export_results()
        if not results:
            return
        path = self._ask_export_path("Export Excel", "Excel workbook (*.xlsx)", ".xlsx")
        if not path:
            return
        try:
            out = export_xlsx(results, path)
        except PermissionError:
            QMessageBox.critical(self, "Export failed", "The file is open in another program. "
                                                        "Close it and try again.")
            return
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return
        self.log(f"Exported: {out}")
        QMessageBox.information(self, "Export complete", f"Saved:\n{out}")

    # ============================================================ shutdown
    def _save_cfg(self):
        try:
            self.cfg.save()
        except OSError as e:
            self.log(f"Could not save config: {e}")

    def closeEvent(self, e):
        if self.running:
            ans = QMessageBox.question(self, "Processing in progress",
                                       "A batch is running. Stop it and exit?")
            if ans != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            self.worker.stop()
            # The worker checks the stop flag once per frame; give the current
            # inference call time to finish so the thread exits cleanly.
            if not self.worker.wait(15000):
                self.worker.terminate()
                self.worker.wait(2000)
        self._save_cfg()
        e.accept()
