"""Launch a Qt test script on macOS, where the OS can deactivate background windows.

Qt dispatches shortcuts to the active window, even when QTest specifies a
target widget. Keep focus inside the test process when another app owns the
desktop. This never changes the foreground app or handles a shortcut itself.
"""
import os
import runpy
import sys
import warnings
from functools import wraps

# The upstream suites exercise 1600 x 960 windows. Allow them to fit a 13" desktop.
if __name__ == "__main__" and sys.argv[1].endswith(("round4_check.py", "display_check.py")):
    os.environ.setdefault("QT_SCALE_FACTOR", "0.75")

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget


def activate(target):
    if (isinstance(target, QWidget) and target.isVisible()
            and QApplication.activeWindow() is not target.window()
            and QApplication.activeModalWidget() in (None, target.window())
            and QApplication.activePopupWidget() is None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            QApplication.setActiveWindow(target.window())


def with_focus(send):
    @wraps(send)
    def deliver(target, *args, **kwargs):
        activate(target)
        return send(target, *args, **kwargs)
    return deliver


if __name__ == "__main__":
    for name in ("keyClick", "keyClicks", "keyPress", "keyRelease", "mouseClick", "mousePress", "mouseMove", "mouseDClick"):
        setattr(QTest, name, with_focus(getattr(QTest, name)))
    sys.argv.pop(0)
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        # Tests without app.exec() don't emit aboutToQuit. Drain tile and
        # thumbnail reads before zarr shuts down its asyncio loop.
        slides = sys.modules.get("workbench.slides")
        if slides is not None:
            slides.shutdown()
