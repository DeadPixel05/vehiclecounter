"""Main application window: queue, live preview, tallies, controls."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

from PyQt6.QtCore import QSize, Qt, QTimer
from PyQt6.QtGui import QAction, QColor, QImage, QKeySequence, QPixmap
from PyQt6.QtWidgets import (QAbstractItemView, QCheckBox, QFileDialog, QGroupBox, QHBoxLayout,
                             QHeaderView, QLabel, QListWidget, QMainWindow, QMenu, QMessageBox,
                             QPlainTextEdit, QProgressBar, QSizePolicy, QSplitter, QStyle,
                             QTableWidget, QTableWidgetItem, QToolBar, QVBoxLayout, QWidget)

from core.config import AppConfig
from core.models import (LineConfig, MODE_LABELS, STATUS_CANCELLED, STATUS_COMPLETED, STATUS_FAILED,
                         STATUS_PAUSED, STATUS_PENDING, STATUS_PROCESSING, VIDEO_EXTENSIONS, VideoJob)
from core.video_worker import BatchWorker, JobSpec
from gui.roi_dialog import RoiDialog
from gui.settings_dialog import SettingsDialog
from utils.exporter import export_csv, export_xlsx
from utils.video_meta import format_duration, probe_video, read_first_frame

COL_FILE, COL_DUR, COL_RES, COL_LINE, COL_STATUS, COL_PROGRESS, COL_TOTAL = range(7)
HEADERS = ["File", "Duration", "Resolution", "Line", "Status", "Progress", "Total"]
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
        self.show_message("Add videos, draw a counting line, then Start Batch")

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
        self.act_line = act("Set Line", sp.SP_ArrowRight, self.set_line_for_selected, "Ctrl+L",
                            "Draw the counting line for the selected video")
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
        self.dir_label = QLabel("A: 0    B: 0")
        self.tally = QTableWidget(0, 4)
        self.tally.setHorizontalHeaderLabels(["Class", "Dir A", "Dir B", "Total"])
        self.tally.verticalHeader().setVisible(False)
        self.tally.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tally.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tally.setMinimumHeight(150)
        tl.addWidget(self.current_label)
        tl.addWidget(self.total_label)
        tl.addWidget(self.dir_label)
        tl.addWidget(self.tally)

        ev_box = QGroupBox("Crossing events")
        el = QVBoxLayout(ev_box)
        self.events_list = QListWidget()
        el.addWidget(self.events_list)

        opt_box = QGroupBox("Processing")
        ol = QVBoxLayout(opt_box)
        self.headless_cb = QCheckBox("Headless / fast mode (no live preview)")
        self.headless_cb.setChecked(self.cfg.headless)
        self.headless_cb.toggled.connect(self._toggle_headless)
        self.model_label = QLabel()
        self.model_label.setObjectName("muted")
        self.model_label.setWordWrap(True)
        ol.addWidget(self.headless_cb)
        ol.addWidget(self.model_label)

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

    @property
    def running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _update_actions(self):
        run = self.running
        has_jobs = bool(self.jobs)
        for a in (self.act_add, self.act_settings, self.act_line, self.act_remove, self.act_clear):
            a.setEnabled(not run)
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
    def _line_text(line: Optional[LineConfig]) -> str:
        return MODE_LABELS.get(line.mode, line.mode) if line else "⚠ Not set"

    def _refresh_row(self, job: VideoJob):
        r = self._row_of(job.job_id)
        if r < 0:
            return
        self.table.item(r, COL_LINE).setText(self._line_text(job.line))
        self.table.item(r, COL_LINE).setForeground(QColor("#e5e7eb" if job.line else "#facc15"))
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
        default_line = self.cfg.default_line_cfg
        added = 0
        for p in paths:
            key = os.path.normcase(os.path.abspath(p))
            if key in existing or not p.lower().endswith(VIDEO_EXTENSIONS):
                continue
            existing.add(key)
            meta = probe_video(p)
            jid = self._next_id
            self._next_id += 1
            job = VideoJob(path=p, job_id=jid, meta=meta,
                           line=default_line.copy() if default_line else None)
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
        menu.addAction("Set counting line…", self.set_line_for_selected)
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
        dlg = RoiDialog(frame, job.line, job.name, len(others), self)
        if not dlg.exec() or dlg.line is None:
            return
        line = dlg.line
        targets = others if dlg.apply_to_all else ([j for j in sel if j.meta.readable] or [job])
        for j in targets:
            j.line = line.copy()
            self._refresh_row(j)
        if dlg.as_default:
            self.cfg.default_line = line.to_dict()
            self._save_cfg()
        self.log(f"Counting line ({MODE_LABELS[line.mode]}) set for {len(targets)} video(s).")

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
        missing = [j for _, j in runnable if j.line is None]
        if missing:
            names = "\n".join(f"• {j.name}" for j in missing[:10])
            more = f"\n… and {len(missing) - 10} more" if len(missing) > 10 else ""
            if len(missing) == len(runnable):
                QMessageBox.warning(self, "Counting line required",
                                    f"Draw a counting line before starting (Set Line).\n\n{names}{more}")
                return
            ans = QMessageBox.question(
                self, "Counting line missing",
                f"These videos have no counting line and will be skipped:\n\n{names}{more}\n\nContinue?")
            if ans != QMessageBox.StandardButton.Yes:
                return
            runnable = [(jid, j) for jid, j in runnable if j.line is not None]

        # Order jobs by their current table position.
        runnable.sort(key=lambda t: self._row_of(t[0]))
        specs = []
        for jid, j in runnable:
            j.status, j.progress, j.total, j.error, j.result, j.events = STATUS_PENDING, 0, 0, "", None, []
            self._refresh_row(j)
            specs.append(JobSpec(jid, j.path, j.name, j.line, j.meta.fps, j.meta.frame_count))

        settings = self.cfg.snapshot()
        settings["headless"] = self.headless_cb.isChecked()
        self.worker = BatchWorker(specs, settings, self)
        w = self.worker
        # Signals emitted in the worker thread are queued onto this (GUI) thread.
        w.model_loaded.connect(lambda d: self.device_label.setText(f"Device: {d}"))
        w.job_started.connect(self._on_job_started)
        w.progress.connect(self._on_progress)
        w.frame_ready.connect(self.view.set_image)
        w.counts_updated.connect(self._on_counts)
        w.crossing_event.connect(self._on_event)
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
        self.events_list.clear()
        self._show_counts(job.name, {}, job.line.mode if job.line else "")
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
        job.total = sum(v.get("A", 0) + v.get("B", 0) for v in counts.values())
        self.table.item(self._row_of(jid), COL_TOTAL).setText(str(job.total))
        self._show_counts(job.name, counts, job.line.mode if job.line else "")

    def _on_event(self, jid: int, ev: dict):
        arrow = "→ A" if ev["direction"] == "A" else "→ B"
        self.events_list.insertItem(0, f"{ev['timestamp_hms']}  #{ev['track_id']:<5} "
                                       f"{ev['class_name']:<12} {arrow}  (frame {ev['frame']})")
        while self.events_list.count() > MAX_EVENT_ITEMS:
            self.events_list.takeItem(self.events_list.count() - 1)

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
    def _show_counts(self, name: str, counts: dict, mode: str):
        self.current_label.setText(f"{name}  ·  {MODE_LABELS.get(mode, '')}")
        ta = sum(v.get("A", 0) for v in counts.values())
        tb = sum(v.get("B", 0) for v in counts.values())
        self.total_label.setText(str(ta + tb))
        self.dir_label.setText(f"Direction A: {ta}     Direction B: {tb}")
        self.tally.setRowCount(0)
        for cname in sorted(counts):
            a, b = counts[cname].get("A", 0), counts[cname].get("B", 0)
            r = self.tally.rowCount()
            self.tally.insertRow(r)
            for c, v in enumerate((cname, a, b, a + b)):
                it = QTableWidgetItem(str(v))
                if c:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tally.setItem(r, c, it)

    def _on_selection(self):
        """When idle, show the selected job's stored results in the tally panel."""
        if self.running:
            return
        sel = self._selected_jobs()
        if len(sel) == 1 and sel[0].result:
            j = sel[0]
            self._show_counts(j.name, j.result.get("counts", {}), j.line.mode if j.line else "")
            self.events_list.clear()
            for ev in j.events[-MAX_EVENT_ITEMS:]:
                self._on_event(j.job_id, ev)  # inserts at top -> newest first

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
