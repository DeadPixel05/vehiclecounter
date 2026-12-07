"""Dark theme: Fusion palette + QSS stylesheet."""
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QApplication

ACCENT = "#3b82f6"

STYLESHEET = f"""
QWidget {{ font-family: 'Segoe UI'; font-size: 10pt; color: #e5e7eb; }}
QMainWindow, QDialog {{ background: #111827; }}
QToolBar {{ background: #0f172a; border: none; border-bottom: 1px solid #1f2937; spacing: 4px; padding: 4px; }}
QToolButton {{ background: transparent; border-radius: 6px; padding: 6px 10px; color: #e5e7eb; }}
QToolButton:hover {{ background: #1f2937; }}
QToolButton:pressed, QToolButton:checked {{ background: #374151; }}
QToolButton:disabled {{ color: #6b7280; }}
QPushButton {{ background: #1f2937; border: 1px solid #374151; border-radius: 6px; padding: 6px 14px; }}
QPushButton:hover {{ background: #273449; border-color: {ACCENT}; }}
QPushButton:pressed {{ background: #374151; }}
QPushButton:disabled {{ color: #6b7280; border-color: #1f2937; }}
QPushButton#primary {{ background: {ACCENT}; border: 1px solid {ACCENT}; color: white; font-weight: 600; }}
QPushButton#primary:hover {{ background: #2563eb; }}
QGroupBox {{ border: 1px solid #1f2937; border-radius: 8px; margin-top: 14px; padding: 10px 8px 8px 8px; background: #0f172a; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #9ca3af; font-weight: 600; }}
QTableWidget, QListWidget, QPlainTextEdit, QTreeWidget {{ background: #0b1220; border: 1px solid #1f2937; border-radius: 6px;
    gridline-color: #1f2937; selection-background-color: #1e3a8a; alternate-background-color: #0f172a; }}
QHeaderView::section {{ background: #111827; color: #9ca3af; border: none; border-bottom: 1px solid #1f2937; padding: 6px; font-weight: 600; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: #0b1220; border: 1px solid #374151; border-radius: 6px; padding: 4px 8px; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: #0b1220; selection-background-color: #1e3a8a; }}
QSlider::groove:horizontal {{ height: 6px; background: #1f2937; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 16px; margin: -6px 0; border-radius: 8px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 3px; }}
QProgressBar {{ background: #1f2937; border: none; border-radius: 4px; text-align: center; color: #e5e7eb; height: 14px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QStatusBar {{ background: #0f172a; color: #9ca3af; border-top: 1px solid #1f2937; }}
QSplitter::handle {{ background: #1f2937; }}
QLabel#videoView {{ background: #000; border: 1px solid #1f2937; border-radius: 8px; color: #6b7280; }}
QLabel#bigTotal {{ font-size: 28pt; font-weight: 700; color: #facc15; }}
QLabel#muted {{ color: #9ca3af; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 16px; height: 16px; }}
QScrollBar:vertical {{ background: #0b1220; width: 10px; }}
QScrollBar::handle:vertical {{ background: #374151; border-radius: 5px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QMenu {{ background: #111827; border: 1px solid #374151; }}
QMenu::item:selected {{ background: #1e3a8a; }}
"""


def apply_dark_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    c = QColor
    pal.setColor(QPalette.ColorRole.Window, c("#111827"))
    pal.setColor(QPalette.ColorRole.WindowText, c("#e5e7eb"))
    pal.setColor(QPalette.ColorRole.Base, c("#0b1220"))
    pal.setColor(QPalette.ColorRole.AlternateBase, c("#0f172a"))
    pal.setColor(QPalette.ColorRole.ToolTipBase, c("#1f2937"))
    pal.setColor(QPalette.ColorRole.ToolTipText, c("#e5e7eb"))
    pal.setColor(QPalette.ColorRole.Text, c("#e5e7eb"))
    pal.setColor(QPalette.ColorRole.Button, c("#1f2937"))
    pal.setColor(QPalette.ColorRole.ButtonText, c("#e5e7eb"))
    pal.setColor(QPalette.ColorRole.Highlight, c("#1e3a8a"))
    pal.setColor(QPalette.ColorRole.HighlightedText, c("#ffffff"))
    pal.setColor(QPalette.ColorRole.Link, c(ACCENT))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, c("#6b7280"))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, c("#6b7280"))
    app.setPalette(pal)
    app.setStyleSheet(STYLESHEET)
