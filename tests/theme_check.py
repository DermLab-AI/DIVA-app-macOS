"""The dark / light switch, in the running app: the button at the top right switches at once (the open slide stays
open), the choice is saved, the window's colors, the stylesheet, icons, per-widget styles and list items follow,
the canvas follows, and switching back gives the dark theme exactly as before. Saves a picture of each theme to the
output folder. argv: project root, output folder."""
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp(prefix="diva_theme_out_"))
out.mkdir(parents=True, exist_ok=True)
if not os.environ.get("DIVA_DATA"):
    os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_theme_")))
from PySide6.QtCore import QEventLoop, QSettings, QTimer, qInstallMessageHandler  # noqa: E402
from PySide6.QtGui import QColor, QPalette, QPixmap  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QComboBox, QLabel  # noqa: E402

from workbench import dialogs, icons, theme  # noqa: E402
from leave import leave  # noqa: E402

settings_file = Path(os.environ["DIVA_DATA"]) / "test-preferences.ini"
dialogs.settings = lambda: QSettings(str(settings_file), QSettings.IniFormat)
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


check("both themes have the same tokens", theme.DARK.keys() == theme.LIGHT.keys())
check("without an app it falls back to dark", theme.system_mode() == "dark")



def ratio(a, b):
    """WCAG contrast of two opaque colors."""
    def lum(c):
        c = QColor(c)
        v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in (c.redF(), c.greenF(), c.blueF())]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


# what is highlighted can be seen, and read
for mode, T in theme.MODES.items():
    for fill, least, behind in (("BG_HOVER", 1.18, ("BG_DEEP", "BG_PANEL", "BG_RAISED", "HUD_BG")),
                                ("ROW_HOVER", 1.2, ("ROW", "ROW_ALT", "BG_RAISED")),
                                ("SELECTED", 1.4, ("BG_PANEL", "BG_RAISED", "ROW", "ROW_ALT")),
                                ("TOGGLE_ON", 1.6, ("HUD_BG",)), ("TOGGLE_ON", 1.25, ("BG_HOVER",))):
        low = {b: round(ratio(T[fill], T[b]), 2) for b in behind}
        check(f"{mode}: {fill} stands out", min(low.values()) >= least, low)
    low = {f"{a} on {b}": round(ratio(T[a], T[b]), 2) for a, b in (
        ("SELECTED_TEXT", "SELECTED"), ("TEXT", "TOGGLE_ON"), ("TEXT_DIM", "BG_HOVER"), ("TEXT_FAINT", "BG_HOVER"),
        ("TEXT_FAINT", "BG_PANEL"), ("TEXT_FAINT", "BG_DEEP"), ("ACCENT_BRIGHT", "ACCENT_SOFT"), ("TEXT", "TAB_FILL"))}
    check(f"{mode}: text on it reads (4.5:1)", min(low.values()) >= 4.5, low)

# the style must also load for someone with an accent or an apostrophe in their Windows name (its pictures are in their
# temp folder)
odd = Path(tempfile.mkdtemp(prefix="diva_theme_")) / "Jos\u00e9 O'Neil"
odd.mkdir()
tempfile.tempdir, usual = str(odd), tempfile.gettempdir()
said = []
qInstallMessageHandler(lambda _kind, _context, text: said.append(text))
app = QApplication.instance() or QApplication([]); theme.apply(app)
probe = QComboBox(); probe.ensurePolished()
check("the style loads with an accent and an apostrophe in the temp folder's path", not said, said[:3])
urls = set(re.findall(r"url\((.*?)\)", app.styleSheet()))
check("... its pictures are found, and the folder's path isn't in it", len(urls) == 4 and str(odd.name) not in app.styleSheet()
      and all(not QPixmap(u).isNull() for u in urls), sorted(urls))
qInstallMessageHandler(None)
tempfile.tempdir = usual
WINDOWS = ["dark"]; theme.system_mode = lambda: WINDOWS[0]      # Windows' own setting, pretended
check("a new user follows Windows", theme.saved_pref() == "system" and theme.saved_mode() == "dark")
WINDOWS[0] = "light"; check("...whichever it is", theme.saved_mode() == "light"); WINDOWS[0] = "dark"
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

win = MainWindow(); win.resize(1500, 920); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
by = {s.name: s for n in DATABASE for s in folder_slides(n)}
sl = by["CMU-1-Small-Region.svs"]
win.open_slide(sl); wait(1200)
win.viewer.fit(); wait(400)
win.grab().save(str(out / "theme-dark.png"))

b = win.theme_button
check("the switch is in the menu row", b.parent() is win.menuWidget() and b.isVisible())
check("in the dark theme it offers the light one", b.toolTip() == "Switch to light theme", b.toolTip())
probe = QLabel("probe"); theme.styled(probe, "color: @TEXT_FAINT;")
icon_before = b.icon().cacheKey()
hud_icon = win.icc_button.icon().cacheKey()
kept = [i.cacheKey() for i in win._icc_icons]
dark_qss = app.styleSheet()
chosen = [it.data(256).name for it in win.slides.list.selectedItems()]

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QSplitter  # noqa: E402
during = []
real_switch = theme.switch
theme.switch = lambda *a: (during.append((app.overrideCursor() is not None and app.overrideCursor().shape() == Qt.WaitCursor,
                                          b.isDown())), real_switch(*a))
sizes = [s.sizes() for s in win.findChildren(QSplitter)]
size = win.size()
b.click()
check("while it switches: the busy pointer, and the button lit", during == [(True, True)], during)
check("and both are gone after", app.overrideCursor() is None and not b.isDown())
theme.switch = real_switch
wait(500)
check("the panels keep their sizes", [s.sizes() for s in win.findChildren(QSplitter)] == sizes and win.size() == size)
check("one click: light", theme.MODE == "light")
check("saved: light, as a choice that differs from Windows", theme.saved_pref() == "light")
check("the slide stays open", win.active is sl)
check("the slide list keeps its selection", chosen and [it.data(256).name for it in win.slides.list.selectedItems()] == chosen, chosen)
check("window colors follow", app.palette().color(QPalette.Window) == QColor(theme.LIGHT["BG"]))
check("the stylesheet follows", theme.LIGHT["BG_PANEL"] in app.styleSheet() and theme.DARK["BG_PANEL"] not in app.styleSheet())
check("per-widget styles follow", theme.LIGHT["TEXT_FAINT"] in probe.styleSheet(), probe.styleSheet())
check("the switch now offers the dark theme, and says it is Windows'", b.toolTip() == ("Switch to dark theme (as macOS)" if sys.platform == "darwin" else "Switch to dark theme (as Windows)") and b.icon().cacheKey() != icon_before, b.toolTip())
check("toolbar icons are redrawn", win.icc_button.icon().cacheKey() != hud_icon)
check("kept-aside icons are redrawn", all(i.cacheKey() != k for i, k in zip(win._icc_icons, kept)))
check("the canvas follows", theme.CANVAS == theme.LIGHT["CANVAS"])
win.grab().save(str(out / "theme-light.png"))
# every right-hand tab in light, side by side in one picture
from PySide6.QtWidgets import QTabWidget  # noqa: E402
from PySide6.QtGui import QPainter, QPixmap  # noqa: E402
tabs = next(t for t in win.findChildren(QTabWidget) if t.objectName() == "rightTabs")
shots = []
for i in range(tabs.count()):
    tabs.setCurrentIndex(i); wait(400)
    shots.append(tabs.grab())
sheet = QPixmap(sum(s.width() for s in shots), max(s.height() for s in shots))
sheet.fill(QColor(theme.BG))
p = QPainter(sheet); x = 0
for s in shots:
    p.drawPixmap(x, 0, s); x += s.width()
p.end()
sheet.save(str(out / "theme-light-tabs.png"))
tabs.setCurrentIndex(0); wait(200)

b.click(); wait(500)
check("and back: dark", theme.MODE == "dark")
check("going back to the theme Windows uses is System again", theme.saved_pref() == "system")
check("dark is exactly as before", app.styleSheet() == dark_qss)
check("no token is left light", all(getattr(theme, k) == v for k, v in theme.DARK.items()))

# View > Theme: System / Light / Dark, the current choice ticked
vt = next(a for a in win.view_menu.actions() if a.text() == "Theme").menu()
acts = {a.text().split(" ")[0]: a for a in vt.actions()}
vt.aboutToShow.emit()
check("View > Theme lists System, Light, Dark", list(acts) == ["System", "Light", "Dark"], list(acts))
check("System is ticked for a new user, and says what it gives",
      acts["System"].isChecked() and acts["System"].text() == "System (now dark)", acts["System"].text())
acts["Light"].trigger(); wait(500)
check("Light from the menu", theme.MODE == "light" and theme.saved_pref() == "light" and acts["Light"].isChecked() and not acts["System"].isChecked())
check("the button follows the menu", b.toolTip() == ("Switch to dark theme (as macOS)" if sys.platform == "darwin" else "Switch to dark theme (as Windows)"), b.toolTip())
WINDOWS[0] = "light"; win._system_theme_changed(); wait(100)
check("a chosen theme ignores a change in Windows", theme.MODE == "light" and theme.saved_pref() == "light")
acts["Dark"].trigger(); wait(500)
check("Dark from the menu", theme.MODE == "dark" and theme.saved_pref() == "dark" and acts["Dark"].isChecked())
check("the button offers light, which is Windows' now", b.toolTip() == ("Switch to light theme (as macOS)" if sys.platform == "darwin" else "Switch to light theme (as Windows)"), b.toolTip())
acts["System"].trigger(); wait(500)
check("System follows Windows (light now)", theme.MODE == "light" and theme.saved_pref() == "system" and acts["System"].isChecked())
WINDOWS[0] = "dark"; win._system_theme_changed(); wait(500)
check("and follows it live when it changes", theme.MODE == "dark" and theme.saved_pref() == "system")
check("a click on the button from System is a choice, not System", (b.click(), wait(500), theme.saved_pref())[2] == "light")
b.click(); wait(500)
check("the next click is System again", theme.saved_pref() == "system" and theme.MODE == "dark")
check("dark is still exactly as before", app.styleSheet() == dark_qss)

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info not in ("", None) else ""))

print("pictures:", out)
sys.stdout.flush()
leave(0)
