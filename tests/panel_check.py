"""Hiding the side panels (panel_toggle.py): the round buttons on the panels' inner edges (gray slivers in the gaps to the toolbars, whole under the pointer), the rails, View >
Database panel (Ctrl+[) / Tool panel (Ctrl+]), the viewer growing, the bottom row staying lined up with the
viewer, the state remembered. Puts back the remembered state."""
import os
import sys
import tempfile
os.environ.setdefault("DIVA_DATA", tempfile.mkdtemp())
sys.path.insert(0, sys.argv[1])
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from workbench import theme
from workbench.dialogs import settings
from workbench.app import MainWindow
from workbench.viewer import MARGIN
from workbench import panel_toggle

st = settings()
kept = {k: st.value(k) for k in ("view/hide_database", "view/hide_tools", "view/hide_toolbars")}
for k in kept:
    st.remove(k)
app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(400)
res = []
L, R = win.panel_toggles["left"], win.panel_toggles["right"]
root = win.centralWidget()


def geo(w):
    return w.geometry().translated(w.parentWidget().mapTo(root, QPoint(0, 0)))


def settle(ms=250):
    QTest.qWait(ms)


def viewer_rect():
    return geo(win.viewer)


def in_gap(t):
    """The button is centered in the gap between its panel (or rail) and the side toolbar, and at rest only the gap
    shows: its visible part starts at the panel's edge and ends at the toolbar's."""
    b = t.button
    bg = geo(b)
    side = min((win.huds[0], win.huds[2]), key=lambda h: abs(geo(h).center().x() - bg.center().x()))
    sg, eg = geo(side), geo(t.rail if t.hidden() else t.panel)
    s0, s1 = (eg.right() + 1, sg.left()) if t.side == "left" else (sg.right() + 1, eg.left())
    m = b.mask().boundingRect().translated(bg.topLeft())
    centred = abs((bg.x() + bg.width() / 2) - (s0 + s1) / 2) <= 0.5
    ok = (not b.front and centred and m.left() == s0 and m.right() == s1 - 1 and s1 - s0 >= 4
          and not bg.intersects(geo(win.huds[1])))
    return ok, f"gap {s0}-{s1}, shows {m.left()}-{m.right()}, button {bg.x()}+{bg.width()}"


def hover_check(t):
    """The pointer on the sliver: the whole button, in front; off it: back to the sliver."""
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QEnterEvent
    b = t.button
    c = QPointF(b.strip[0] + b.strip[1] / 2, b.height() / 2)
    QApplication.sendEvent(b, QEnterEvent(c, b.mapToGlobal(c), b.mapToGlobal(c)))
    settle(200)
    whole = b.front and b.mask().isEmpty() and b._hover > 0.99
    QApplication.sendEvent(b, QEvent(QEvent.Leave))
    settle(200)
    back = not b.front and b.mask().boundingRect().width() == b.strip[1] and b._hover < 0.01
    return whole and back, f"whole {whole}, back {back}"


def aligned():
    vx = viewer_rect().x()
    sx = win.st_slide.mapTo(root, win.st_slide.rect().topLeft()).x()
    return sx == vx + MARGIN, f"viewer {vx}, info {sx}"


try:
    v0 = viewer_rect()
    for t, side in ((L, "left"), (R, "right")):
        b = geo(t.button)
        pg = geo(t.panel)
        edge = pg.right() + 1 if side == "left" else pg.left()
        res.append((f"{side}: button shown on the panel's inner edge, halfway down the viewer",
                    t.button.isVisible() and b.left() < edge < b.right() and abs(b.center().y() - v0.center().y()) <= 1,
                    f"button {b.getRect()}, edge {edge}"))
        ok, note = in_gap(t)
        res.append((f"{side}: button centered in the gap to its side toolbar, only the gap showing", ok, note))
        ok, note = hover_check(t)
        res.append((f"{side}: pointer on the sliver brings the whole button to the front, off it back", ok, note))
        res.append((f"{side}: points the way the panel goes, tooltip says hide",
                    t.button.pointing_left == (side == "left") and t.button.toolTip().startswith("Hide"), t.button.toolTip()))
    res.append(("View menu: Database panel and Tools panel, ticked, Ctrl+[ / Ctrl+]",
                L.action.text() == "Database panel" and R.action.text() == "Tools panel" and
                L.action.isChecked() and R.action.isChecked() and L.action.shortcut() == QKeySequence("Ctrl+[")
                and R.action.shortcut() == QKeySequence("Ctrl+]") and L.action in win.view_menu.actions(), ""))

    # click the left button: the database goes, a rail stays, the viewer grows
    w_before = win.slides.width()
    QTest.mouseClick(L.button, Qt.LeftButton, pos=L.button.rect().center())
    settle()
    v1 = viewer_rect()
    res.append(("click: database panel hidden, its rail shown, menu unticked",
                L.hidden() and not win.slides.isVisible() and L.rail.isVisible() and not L.action.isChecked(), ""))
    res.append(("the viewer takes the room (all but the rail)", v1.width() >= v0.width() + w_before - panel_toggle.RAIL - 2,
                f"{v0.width()} -> {v1.width()}"))
    b = geo(L.button)
    res.append(("the button stays, on the rail's edge, pointing back, tooltip says show",
                L.button.isVisible() and b.left() >= 0 and b.left() < geo(L.rail).right() + 1 < b.right()
                and not L.button.pointing_left and L.button.toolTip().startswith("Show"), b.getRect()))
    ok, note = in_gap(L)
    res.append(("on the rail, centered in the gap too", ok, note))
    ok, note = aligned()
    res.append(("bottom row still starts at the viewer's edge", ok, note))
    res.append(("remembered", st.value("view/hide_database") in (True, "true"), st.value("view/hide_database")))

    # Ctrl+[ brings it back at its width
    QTest.keyClick(win, Qt.Key_BracketLeft, Qt.ControlModifier)
    settle()
    res.append(("Ctrl+[: shown again at the same width, rail gone, menu ticked",
                not L.hidden() and win.slides.isVisible() and not L.rail.isVisible() and abs(win.slides.width() - w_before) <= 1
                and L.action.isChecked(), f"{w_before} -> {win.slides.width()}"))
    ok, note = aligned()
    res.append(("bottom row lined up again", ok, note))

    # the tool panel by its menu entry, then both hidden
    R.action.trigger()
    settle()
    res.append(("Tool panel menu entry: hidden, rail on the right, button pointing back",
                R.hidden() and R.rail.isVisible() and R.button.pointing_left and in_gap(R)[0], in_gap(R)[1]))
    QTest.mouseClick(L.button, Qt.LeftButton, pos=L.button.rect().center())
    settle()
    v2 = viewer_rect()
    res.append(("both hidden: the viewer nearly the window's width", v2.width() >= win.width() - 2 * (panel_toggle.RAIL + 2),
                f"{v2.width()} of {win.width()}"))
    res.append(("both buttons shown", L.button.isVisible() and R.button.isVisible(), ""))

    # a new window starts the way the last one was left
    win2 = MainWindow(); win2.resize(1200, 800); win2.show(); QTest.qWaitForWindowExposed(win2); settle()
    res.append(("remembered for the next start (both hidden)",
                win2.panel_toggles["left"].hidden() and win2.panel_toggles["right"].hidden()
                and not win2.slides.isVisible() and not win2.tools.isVisible(), ""))
    win2.close()
    win.activateWindow(); QTest.qWaitForWindowActive(win)      # shortcuts go to the window in use
    QTest.mouseClick(L.button, Qt.LeftButton, pos=L.button.rect().center())
    QTest.keyClick(win, Qt.Key_BracketRight, Qt.ControlModifier)
    settle()
    res.append(("back to both shown", not L.hidden() and not R.hidden() and win.slides.isVisible() and win.tools.isVisible(),
                f"{L.hidden()} {R.hidden()} {win.slides.isVisible()} {win.tools.isVisible()}"))

    # nothing in the Workflows menu is cut off: at its narrowest, every tab with every section open (the chat
    # with a picture attached and a long status). A page can't scroll sideways, so wider contents would be lost.
    from PySide6.QtWidgets import QSplitter, QWidget
    from workbench.widgets import FoldSection, Page
    split = win.findChild(QSplitter)
    split.setSizes([300, 2000, 1])                 # as narrow as the splitter lets the right panel be
    chat = win.tools.explore.chat
    cut = []

    def look(where):
        QTest.qWait(60)
        for page in win.tools.tabs.currentWidget().findChildren(Page) + (
                [win.tools.tabs.currentWidget()] if isinstance(win.tools.tabs.currentWidget(), Page) else []):
            if not page.isVisible():
                continue
            vp = page.viewport()
            for w in page.widget().findChildren(QWidget):
                if w.isVisible() and not w.visibleRegion().isEmpty():
                    right = w.mapTo(vp, w.rect().topRight()).x()
                    if right > vp.width():
                        cut.append(f"{where}: {type(w).__name__} {getattr(w, 'text', lambda: '')()!r} ends at {right} of {vp.width()}")
            need = page.widget().minimumSizeHint().width()
            if need > vp.width():
                cut.append(f"{where}: the page needs {need} px of {vp.width()}")

    for i in range(win.tools.tabs.count()):
        win.tools.tabs.setCurrentIndex(i)
        name = win.tools.tabs.tabText(i)
        folds = win.tools.tabs.currentWidget().findChildren(FoldSection)
        look(name)
        for f in folds:
            f.set_open(True)
            if f.title_text == "LLM assistant":
                chat.db_box.setChecked(True)
                chat.view_btn.setChecked(True)
                chat.status.setText("Claude: claude-opus-5-5-with-a-very-long-model-name (on this computer)")
            look(f"{name} / {f.title_text}")
    res.append(("the Workflows menu: nothing cut off at its narrowest, on any tab, with any section open",
                not cut, "; ".join(cut[:4])))
    chat.db_box.setChecked(False)
    chat.view_btn.setChecked(False)
    win.tools.tabs.setCurrentIndex(0)
    split.setSizes([300, 1000, 320])
    settle()

    # View > Toolbars (Ctrl+\\): the three floating toolbars, with a slide open
    from _start import open_samples
    open_samples(win, ("CMU-1-Small-Region.svs",)); settle(800)
    ta = win.toolbars_action
    res.append(("View > Toolbars, ticked, Ctrl+\\; the toolbars shown with a slide open",
                ta in win.view_menu.actions() and ta.isChecked() and ta.shortcut() == QKeySequence("Ctrl+\\")
                and all(h.isVisible() for h in win.huds), [h.isVisible() for h in win.huds]))
    QTest.keyClick(win, Qt.Key_Backslash, Qt.ControlModifier)
    settle()
    res.append(("Ctrl+\\: all three hidden, unticked, remembered",
                not any(h.isVisible() for h in win.huds) and not ta.isChecked()
                and st.value("view/hide_toolbars") in (True, "true"), [h.isVisible() for h in win.huds]))
    win._set_open_state(True); settle()                         # (what opening a slide does)
    res.append(("still hidden with the slide open", not any(h.isVisible() for h in win.huds), ""))
    ta.trigger()
    settle()
    res.append(("menu entry: shown again", ta.isChecked() and all(h.isVisible() for h in win.huds),
                [h.isVisible() for h in win.huds]))
finally:
    for k, v in kept.items():
        if v is None:
            st.remove(k)
        else:
            st.setValue(k, v)

for n, ok, note in res:
    print("PASS" if ok else "FAIL", n, note)
sys.exit(0 if all(r[1] for r in res) else 1)
