"""Slide search box (left panel): typing filters the selected folders' slides by name, format, scanner,
status or folder; several words must all match; the count badge; Esc and the clear button; the
"no matches" line and Search all folders; Enter/Down to the first match and Enter to open it; Ctrl+F;
the filter kept when folders change; hidden slides never selected; Show in database clears it.
argv: project root, output folder."""
import os
import sys
import tempfile

sys.path.insert(0, sys.argv[1])
os.environ["DIVA_DATA"] = tempfile.mkdtemp(prefix="diva_search_")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import theme  # noqa: E402
from workbench.app import MainWindow  # noqa: E402

app = QApplication([])
theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(300)
db, res = win.slides, []
S, L = db.search, db.list


def check(name, ok, note=""):
    res.append((name, bool(ok), note))


def names():
    return [s.name for s in db.visible_slides()]


def type_(text):
    if sys.platform == "darwin":
        # Activation can clear a selection. Establish focus before selecting the old query.
        from _macos import activate
        activate(S)
    S.setFocus()
    S.selectAll()
    QTest.keyClicks(S, text)
    QTest.qWait(30)


db.select_folder(["Sample slides"])                       # everything
all_names = names()
total = L.count()
check("starts with every slide listed and no filter", len(all_names) == total > 10 and db.count.text() == str(total),
      db.count.text())

type_("cmu")
got = names()
check("typing filters by name, case-insensitive", got and all("cmu" in n.lower() for n in got)
      and len(got) == sum("cmu" in n.lower() for n in all_names), got)
check("count badge shows matches of total", db.count.text() == f"{len(got)} of {total}", db.count.text())

type_("CMU svs")
got = names()
check("several words: slides matching all of them", got and all("cmu" in n.lower() and n.lower().endswith(".svs")
                                                                 for n in got), (S.text(), got))

type_("dicom")                                           # format / folder name, not in the file names
got = names()
check("matches the format or folder too (DICOM slides by 'dicom')", len(got) >= 3, got)

type_("ome-tiff")
check("matches the folder name (OME-TIFF)", names() and all(n.lower().endswith((".ome.tiff", ".ome.tif"))
                                                             for n in names()), names())

# the filter stays while switching folders
type_("leica")
db.select_folder(["Sample slides", "SVS"]); QTest.qWait(30)
check("filter kept when another folder is selected (SVS has no Leica)", names() == [] and db.no_match.isVisible(),
      names())
check("no-match line says so and offers the other folders",
      "No slides in this folder match" in db.no_match_text.text() and "in other folders" in db.no_match_text.text()
      and db.search_all.isVisible(), db.no_match_text.text())
db.search_all.click(); QTest.qWait(30)
got = names()
check("Search all folders shows the matches anywhere", got and all("leica" in n.lower() for n in got) and
      not db.no_match.isVisible(), got)

type_("zzzz-nothing")
check("nothing anywhere: no 'search all' button", db.no_match.isVisible() and not db.search_all.isVisible(),
      db.no_match_text.text())

# Esc and the clear button
QTest.keyClick(S, Qt.Key_Escape); QTest.qWait(30)
check("Esc clears the search", S.text() == "" and len(names()) == L.count() and not db.no_match.isVisible())
type_("cmu-3"); db.search_clear.trigger(); QTest.qWait(30)
check("the clear (x) button empties it and shows everything again", not db.search_clear.isVisible() and len(names()) == L.count() and db.count.text() == str(L.count()))

# selection never includes hidden slides
db.select_folder(["Sample slides"])
L.selectAll(); type_("cmu-1")
check("hidden slides are dropped from the selection", all("cmu-1" in s.name.lower() for s in db.selected_slides())
      and db.selected_slides(), [s.name for s in db.selected_slides()])

# Enter: to the first match; Enter in the list opens it
type_("cmu-3")
QTest.keyClick(S, Qt.Key_Return); QTest.qWait(30)
first = db.visible_slides()[0]
check("Enter in the search box goes to the first match", L.hasFocus() and db.selected_slides() == [first],
      [s.name for s in db.selected_slides()])
before = len(win.open_slides)
QTest.keyClick(L, Qt.Key_Return)
for _ in range(200):                                   # (its file is read in the background)
    if win.active is first:
        break
    QTest.qWait(50)
check("Enter in the list opens it", len(win.open_slides) == before + 1 and win.active is first,
      getattr(win.active, "name", None))
type_("svs")
QTest.keyClick(S, Qt.Key_Down); QTest.qWait(30)
check("Down in the search box goes to the first match too", L.hasFocus() and len(db.selected_slides()) == 1)

# Ctrl+F from elsewhere in the window
win.viewer.setFocus(); QTest.qWait(20)
QTest.keyClick(win, Qt.Key_F, Qt.ControlModifier); QTest.qWait(30)
check("Ctrl+F puts the cursor in the search box, text selected", S.hasFocus() and S.selectedText() == S.text() != "",
      (S.hasFocus(), S.selectedText()))

# "Open all" in the folder menu counts only the matches
from workbench import widgets as WG  # noqa: E402
shown = []


class _M:
    def __init__(self, m):
        self.m = m

    def exec(self, *a):
        shown.append([x.text() for x in self.m.actions()])


orig = WG._menu
WG._menu = lambda *a: _M(orig(*a))
db.select_folder(["Sample slides"])
type_("cmu-1.svs")
db._folder_menu(db.tree.visualItemRect(db.tree.topLevelItem(0)).center())
WG._menu = orig
n = len(db.visible_slides())
check("folder menu's Open all counts only the matches", shown and any(t in (f"Open all {n} slides", "Open slide")
                                                                      for t in shown[0]), shown[0][:5] if shown else "")

# Show in database (slide tab menu) clears a search that hides the slide
type_("zzzz")
win.reveal_in_database(win.active)
check("Show in database clears a search hiding the slide", S.text() == "" and win.active in db.visible_slides(),
      S.text())

# pictures of the panel: filtered, and nothing matching here (for a look by eye)
from pathlib import Path  # noqa: E402
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
out.mkdir(parents=True, exist_ok=True)
db.select_folder(["Sample slides"]); type_("cmu svs"); QTest.qWait(300)
db.grab().save(str(out / "search_filtered.png"))
db.select_folder(["Sample slides", "SVS"]); type_("leica"); QTest.qWait(100)
db.grab().save(str(out / "search_no_match.png"))

for name, ok, note in res:
    print("PASS" if ok else "FAIL", name, "" if ok else note)
print(f"{sum(o for _, o, _ in res)}/{len(res)} passed")
sys.exit(0 if all(o for _, o, _ in res) else 1)
