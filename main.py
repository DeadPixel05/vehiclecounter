"""Vehicle Counter: application entry point."""
from __future__ import annotations

import os
import sys
import traceback


def _setup_paths() -> None:
    root = os.path.dirname(os.path.abspath(__file__))
    if root not in sys.path:
        sys.path.insert(0, root)
    # Ultralytics downloads default weights (yolov8n.pt, ...) into the CWD;
    # keep them next to the app instead of wherever it was launched from.
    os.chdir(root)


def main() -> int:
    _setup_paths()

    from PyQt6.QtWidgets import QApplication, QMessageBox
    from gui.styles import apply_dark_theme
    from gui.main_window import MainWindow

    if sys.platform == "win32":
        try:  # own taskbar group/icon instead of python.exe's
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("vehiclecounter.app")
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("Vehicle Counter")
    apply_dark_theme(app)

    def excepthook(exc_type, exc, tb):
        # Uncaught exceptions in GUI slots would otherwise abort the app
        # (PyQt6 calls qFatal). Show them and keep running.
        msg = "".join(traceback.format_exception(exc_type, exc, tb))
        sys.__stderr__.write(msg)
        try:
            QMessageBox.critical(None, "Unexpected error", f"{exc_type.__name__}: {exc}\n\n{msg[-1500:]}")
        except Exception:
            pass

    sys.excepthook = excepthook

    win = MainWindow()
    win.show()
    # Allow passing video paths on the command line.
    files = [a for a in sys.argv[1:] if os.path.isfile(a)]
    if files:
        win.add_videos(files)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
