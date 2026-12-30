"""The session log (workbench/sessionlog.py) in the running app, on CMU-1-Small-Region.svs: a file per session in the
data folder's logs/ with a header (this computer); a slide shown with its size and pixel size; its annotations loaded;
a click on a toolbar button (by its name) and on the slide (where, which tool); a tool change; Ctrl+= as a shortcut
with the keyboard focus, the edit by its undo name and the message shown; a Ctrl key no shortcut took; typed text not
recorded; a menu item chosen; a message box opened (with its text) and closed; an error in an interface slot and in a
worker thread, in full, shown as a red notice that stays until dismissed; "Can't…" messages in amber; Help >
Copy this session's log; the last line of a session that ended, and the next session noticing one that didn't.
argv: project root."""
import io
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
if not os.environ.get("DIVA_DATA"):
    os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_log_")
import shapely  # noqa: E402
from PySide6.QtCore import QEventLoop, QPoint, QPointF, Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLineEdit, QMenu, QMessageBox  # noqa: E402

from workbench import sessionlog, theme  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


def text():
    return sessionlog.path().read_text(encoding="utf-8")


def lines_since(mark):
    return text()[mark:]


app = QApplication.instance() or QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1400, 900); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
v = win.viewer; v.animate = False
p = sessionlog.path()
check("a log file for this session in the data folder's logs/", p is not None and p.exists() and
      p.parent == Path(os.environ["DIVA_DATA"]) / "logs", p)
head = text()
check("its header: DIVA and Python versions, this computer's memory and graphics", "[start] DIVA" in head and
      "Python" in head and "this computer:" in head, head[:400])

sl = next(s for n in DATABASE for s in folder_slides(n) if s.name == "CMU-1-Small-Region.svs")
m0 = len(text())
win.open_slide(sl); wait(500); v.fit(); wait(100)
got = lines_since(m0)
check("a slide shown: its name, size and pixel size", "[slide] shown: CMU-1-Small-Region.svs" in got and
      f"{sl.width:,} x {sl.height:,} px" in got and f"{sl.mpp} µm/px" in got, got[-600:])
check("its annotations loaded: the size and pixel size they were given", "[annos] loaded: CMU-1-Small-Region.svs"
      in got and f"size ({sl.width}, {sl.height})" in got, got[-600:])

# a toolbar button acts on the press (a touchpad tap's release can come late, or off the button)
def press_release(b, at):
    QTest.mousePress(b, Qt.LeftButton, Qt.NoModifier, b.rect().center()); wait(20)
    was = win.viewer._tool
    QTest.mouseRelease(b, Qt.LeftButton, Qt.NoModifier, at); wait(30)
    return was


tb = {k: next(b for b in win.tool_buttons if b.toolTip().startswith(k)) for k in ("Pan", "Zoom to region", "Select")}
was = press_release(tb["Zoom to region"], QPoint(10, -120))
check("a tool button acts on the press", was == "zoombox" and win.viewer._tool == "zoombox" and
      tb["Zoom to region"].isChecked() and not tb["Zoom to region"].isDown(), (was, win.viewer._tool))
QTest.mouseClick(tb["Pan"], Qt.LeftButton); wait(30)
press_release(tb["Pan"], tb["Pan"].rect().center())
check("... a full click too, staying on", win.viewer._tool == "pan" and tb["Pan"].isChecked())
log_now = lambda: sessionlog.path().read_text(encoding="utf-8")  # noqa: E731
check("each button release is logged: where, how long, what it did",
      "[release] button 'Zoom to region': after " in log_now() and "px off it, acted on the press" in log_now(),
      log_now()[-600:])
shot = win.screenshot_button
QTest.mousePress(shot, Qt.LeftButton); wait(20)
QTest.mouseRelease(shot, Qt.LeftButton, Qt.NoModifier, QPoint(10, -120)); wait(30)
check("... a release off an ordinary button says it wasn't counted", "NOT counted: let go off the button" in log_now(),
      log_now()[-400:])

# a click on a toolbar button, a tool change, a click on the slide
btn = next(b for b in win.tool_buttons if b.toolTip().startswith("Select"))
m0 = len(text())
QTest.mouseClick(btn, Qt.LeftButton); wait(50)
doc = win.tools.annotate.doc
W, H = sl.width, sl.height
a = doc.add(shapely.box(W * .3, H * .3, W * .6, H * .6), "rectangle", layer=0)
win.tools.annotate.set_active(0); wait(30)
pt = v.mapFromScene(QPointF(W * .6, H * .45))
QTest.mouseClick(v.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(pt.x(), pt.y())); wait(50)
got = lines_since(m0)
check("a click on a toolbar button, by its name", "[click] click on button 'Select'" in got, got)
check("the tool change", "[tool] select" in got, got)
check("a click on the slide: where (slide px) and with which tool", "[click] click on the slide at (" in got and
      "tool select" in got, got)

# Ctrl+= : the shortcut, where the keyboard focus was, the edit and the message
v.setFocus(); wait(20)
m0 = len(text())
QTest.keyClick(v.viewport(), Qt.Key_Equal, Qt.ControlModifier); wait(60)
got = lines_since(m0)
check("Ctrl+= logged as a shortcut, with the widget that had the keyboard focus", "[shortcut] Ctrl+=" in got and
      "keyboard focus on" in got, got)
check("... the edit, by its undo name", "[edit] CMU-1-Small-Region.svs: expand 1 annotation" in got, got)
check("... and the message shown", "[message] 1 annotation expanded" in got, got)
m0 = len(text())
QTest.keyClick(v.viewport(), Qt.Key_K, Qt.ControlModifier); wait(30)
got = lines_since(m0)
check("a Ctrl key no shortcut took: logged as such, with the focus", "[key] Ctrl+K (no shortcut took it)" in got, got)
search = win.findChild(QLineEdit)
m0 = len(text())
QTest.keyClicks(search, "secret"); wait(30)
check("typed text is not recorded", "secret" not in lines_since(m0) and "[key] S" not in lines_since(m0),
      lines_since(m0))
search.clear()

# panning with Space, and what the log says of it: a line per drag, one per hold of Space
from PySide6.QtCore import QEvent as _E, QPointF as _P  # noqa: E402
from PySide6.QtGui import QMouseEvent as _M  # noqa: E402
_v = win.viewer; _vp = _v.viewport()


def mouse(t, x, y, b, bs):
    QApplication.sendEvent(_vp, _M(t, _P(x, y), _P(_vp.mapToGlobal(QPoint(x, y))), b, bs, Qt.NoModifier))


for tool, press in (("point", _E.MouseButtonPress), ("select", _E.MouseButtonDblClick)):
    _v.set_tool(tool); _v.setFocus(); _v.zoom_to_mag(20); wait(50)
    m0, x0 = len(text()), _v.horizontalScrollBar().value()
    QTest.keyPress(_v, Qt.Key_Space)
    mouse(press, 500, 400, Qt.LeftButton, Qt.LeftButton)
    closed = _vp.cursor().shape() == Qt.ClosedHandCursor
    for x in (470, 440, 400):
        mouse(_E.MouseMove, x, 400, Qt.NoButton, Qt.LeftButton)
    mouse(_E.MouseButtonRelease, 400, 400, Qt.LeftButton, Qt.NoButton); wait(30)
    QTest.keyRelease(_v, Qt.Key_Space); wait(30)
    got = lines_since(m0)
    check(f"Space + drag pans with the {tool} tool" + (" (a quick second press too)" if tool == "select" else ""),
          closed and _v.horizontalScrollBar().value() - x0 == 100, _v.horizontalScrollBar().value() - x0)
    check("... logged: the drag, how far the view went, and what arrived while Space was held",
          "[drag] left button with Space, tool " + tool in got and "pointer -100, +0" in got and "view -100, +0" in got
          and "[space] held" in got and "1 presses" in got, got)
m0 = len(text())
QTest.keyPress(_v, Qt.Key_Space); mouse(_E.MouseMove, 300, 300, Qt.NoButton, Qt.NoButton)
mouse(_E.MouseMove, 340, 300, Qt.NoButton, Qt.NoButton); QTest.keyRelease(_v, Qt.Key_Space); wait(30)
check("... Space held and moved with no press reaching the slide says so", "0 presses, 2 pointer moves (40 screen px)"
      in lines_since(m0), lines_since(m0))
m0, x0, y0 = len(text()), _v.horizontalScrollBar().value(), _v.verticalScrollBar().value()
QTest.keyPress(_v, Qt.Key_Space)
for x, y in ((600, 400), (560, 390), (500, 370)):
    mouse(_E.MouseMove, x, y, Qt.NoButton, Qt.NoButton)
QTest.keyRelease(_v, Qt.Key_Space); wait(30)
moved = (_v.horizontalScrollBar().value() - x0, _v.verticalScrollBar().value() - y0)
check("Space + moving the pointer, no button, pans", moved == (100, 30), moved)
check("... and the log says how far the view went", "view -100, -30" in lines_since(m0), lines_since(m0))
m0 = len(text())
QTest.keyPress(_v, Qt.Key_Space); wait(620); QTest.keyRelease(_v, Qt.Key_Space); wait(30)
parts = lines_since(m0).split("pointer went: ")[-1].split()
check("... and quarter by quarter what arrived against how far Windows' pointer went",
      len(parts) >= 3 and all(x.split("/")[0] == "0" for x in parts), lines_since(m0))
mouse(_E.MouseMove, 300, 300, Qt.NoButton, Qt.NoButton)
check("... and without Space the pointer moves nothing", _v.horizontalScrollBar().value() - x0 == 100)

_m1 = len(text())
_v.AFTER_S = 0.6
QTest.keyPress(_v, Qt.Key_Space); wait(40); QTest.keyRelease(_v, Qt.Key_Space); wait(30)
mouse(_E.MouseMove, 320, 320, Qt.NoButton, Qt.NoButton)
QTest.mouseClick(_v.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(320, 320)); wait(900)
check("after Space is let go, what arrives is logged for a while", "[after space] 0." in lines_since(_m1) and
      "1 presses reached the slide" in lines_since(_m1), lines_since(_m1)[-500:])

# a menu item and a message box
menu = QMenu("Test menu", win)
menu.addAction("Try this")
menu.popup(win.mapToGlobal(QPoint(200, 200))); wait(100)
m0 = len(text())
r = menu.actionGeometry(menu.actions()[0])
QTest.mouseClick(menu, Qt.LeftButton, Qt.NoModifier, r.center()); wait(50)
check("a menu item chosen", "[menu] 'Try this' in 'Test menu'" in lines_since(m0), lines_since(m0))
box = QMessageBox(QMessageBox.Warning, "Not much memory free", "Only 1 GB is free right now.", parent=win)
m0 = len(text())
box.show(); wait(80); box.close(); wait(50)
got = lines_since(m0)
# On macOS QMessageBox ignores the title (the system shows the app name).
title = box.windowTitle() if sys.platform == "darwin" else "Not much memory free"
check("a message box opened (with its text) and closed", f"[window] opened '{title}': Only 1 GB is free"
      in got and f"[window] closed '{title}'" in got, got)

# errors: in an interface slot and in a worker thread (their usual printout goes to a buffer here)
real_err = sys.stderr
sys.stderr = io.StringIO()
m0 = len(text())
QTimer.singleShot(0, lambda: 1 / 0); wait(80)
t = threading.Thread(target=lambda: [][1], name="test-worker"); t.start(); t.join(); wait(80)
sys.stderr = real_err
got = lines_since(m0)
check("an error in an interface slot: in full (traceback)", "[ERROR] ZeroDivisionError" in got and
      "Traceback (most recent call last)" in got, got)
check("an error in a worker thread: in full, with the thread", "[ERROR] in thread test-worker: IndexError" in got, got)
check("errors show as a red notice that stays (with Open log)", "Something went wrong" in win.st_msg.text() and
      "Open log" in win.st_msg.text(), win.st_msg.text())
win.notify("Something else", 100); wait(250)
check("... other messages don't replace it; Dismiss clears it", "Something went wrong" in win.st_msg.text(),
      win.st_msg.text())
win._error_link("hide"); wait(20)
check("... Dismiss clears it", win.st_msg.text() == "")
win.notify("Can't contract further: it would disappear", 2500)
check("'Can't…' messages show in amber and stay longer", theme.WARN in win.st_msg.styleSheet()
      and win._msg_timer.interval() >= 6000, (win.st_msg.styleSheet(), win._msg_timer.interval()))
win.notify("Copied 1 annotation", 2000)
check("... other messages as before", win.st_msg.styleSheet() == "")

win.copy_log(); wait(30)
check("Help > Copy this session's log puts it on the clipboard", "[start] DIVA" in QApplication.clipboard().text())
acts = [a.text() for m in win.findChildren(QMenu) for a in m.actions()]
check("Help menu: Open session log, Open log folder, Copy this session's log", all(
    x in acts for x in ("Open session log", "Open log folder", "Copy this session's log")), acts)

sessionlog.end()
check("a session that ended says so on its last line", text().rstrip().endswith(sessionlog.ENDED))
d = Path(tempfile.mkdtemp(prefix="diva_logs_"))
(d / "session 2026-01-01 000000.log").write_text("x [start] DIVA\nx [click] something\n", encoding="utf-8")
prev = sessionlog._previous(d)
(d / "session 2026-01-02 000000.log").write_text("x [start] DIVA\nx [end] session ended\n", encoding="utf-8")
os.utime(d / "session 2026-01-02 000000.log", (time.time() + 5, time.time() + 5))
check("the next session notices whether the last one ended normally", prev == ("session 2026-01-01 000000.log", False)
      and sessionlog._previous(d) == ("session 2026-01-02 000000.log", True), (prev, sessionlog._previous(d)))
for k in range(sessionlog.KEEP + 3):
    q = d / f"session 2025-01-{k + 1:02d} 000000.log"
    q.write_text("x", encoding="utf-8")
    os.utime(q, (1_000_000 + k, 1_000_000 + k))
sessionlog._prune(d, keep=None)
check(f"only the newest {sessionlog.KEEP} logs are kept", len(list(d.glob("session *.log"))) == sessionlog.KEEP)

win._store.flush() if win._store else None
ok = sum(r[1] for r in res)
for name, good, info in res:
    print(("PASS " if good else "FAIL ") + name + (f"  [{info}]" if info != "" and not good else ""))
print(f"{ok}/{len(res)} passed")
win.close()
