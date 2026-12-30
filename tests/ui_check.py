"""Menus, pickers and routes (0.20.0): the Models window (every model by type: search, rename, delete several, undo,
open); the Analyze window, the Analysis menu
with every saved model (untrained ones grayed, saying why); Edit lists what can be done to the selection (grayed
without one); the Jobs menu holds only jobs; Help > Keyboard shortcuts; Review's delete button and Del key; the
keyboard focus ring (Tab shows it, a click does not); file dialogs remember their folder. argv: project root."""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
if not os.environ.get("DIVA_DATA"):
    os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_ui_")))
from PySide6.QtCore import QEventLoop, QSettings, QTimer, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMenuBar  # noqa: E402
import numpy as np  # noqa: E402
import shapely.geometry as sg  # noqa: E402

from workbench import dialogs, theme  # noqa: E402
from leave import leave  # noqa: E402

settings_file = Path(os.environ["DIVA_DATA"]) / "test-preferences.ini"
dialogs.settings = lambda: QSettings(str(settings_file), QSettings.IniFormat)
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


app = QApplication.instance() or QApplication([]); theme.apply(app)
from workbench.app import MainWindow  # noqa: E402
from workbench import chrome  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

win = MainWindow(); win.resize(1500, 920); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
by = {s.name: s for n in DATABASE for s in folder_slides(n)}
sl = by["CMU-1-Small-Region.svs"]
win.open_slide(sl); wait(1000)
tr = win.tools.ai

# ---- the Models window
tr.new_model("quick"); tr._finish_rename()
tr.new_model("deep"); tr._finish_rename()
m_old, m_new = tr.models[0], tr.models[1]
m_old.update(trained=True, head={"w": np.zeros(1)}, trained_at=time.time() - 86400, metrics={"accuracy": 0.912})
m_old["name"] = "Tumor vs stroma"
tr._rebuild()
check("the line under the name doesn't repeat a name that says the type", tr.model is m_new, tr.type_label.text())
tr.set_model(0); wait(100)
check("... and shows it when the name doesn't", tr.type_label.text() == "Area classifier", tr.type_label.text())
for k in range(3):
    tr.new_model("quick"); tr._finish_rename()
tr.close_model(); wait(50); tr.open_btn.click(); wait(200)
mw = tr.models_window
check("Open a model… opens the Models window", mw is not None and mw.isVisible())
names = lambda: [it.text(0) for it in mw._rows() if not it.isHidden()]
pick = lambda *ms: ([it.setSelected(False) for it in mw._rows()], [mw._item(m).setSelected(True) for m in ms])
check("it lists every model, the last trained first", len(names()) == 5 and names()[0] == "Tumor vs stroma", names())
row = mw._item(m_old)
check("... with its type, state and score", [row.text(c) for c in (1, 2, 3)] == ["Area classifier", "Trained", "91%"])
kinds = {mw.types.topLevelItem(i).data(0, Qt.UserRole): mw.types.topLevelItem(i) for i in range(mw.types.topLevelItemCount())}
check("a category for each type, with counts; no detection", list(kinds) == [None, "quick", "deep", "phenotype"]
      and kinds["quick"].text(0) == "Area classifier  (4)", [k.text(0) for k in kinds.values()])
pick(m_old)
mw.types.setCurrentItem(kinds["deep"]); wait(50)
check("a category shows only its models, and hidden ones can't be acted on", names() == [m_new["name"]]
      and not mw.selected() and not mw.delete_btn.isEnabled())
mw.types.setCurrentItem(kinds[None])
mw.search.setText("tumor")
check("search narrows the list", names() == ["Tumor vs stroma"], names())
mw.search.clear()
if len(sys.argv) > 2:
    mw.grab().save(str(Path(sys.argv[2]) / "models_window.png"))
mw._item(m_old).setText(0, "Tumor map"); wait(100)
check("renaming in the list renames the model", m_old["name"] == "Tumor map" and "Tumor map" in names())
asked = []
was_ask, chrome.ask = chrome.ask, lambda *a, **k: asked.append(a[2]) or True
extra = [m for m in tr.models if m is not m_old and m is not m_new][:2]
order = list(tr.models)
pick(*extra)
QTest.keyClick(mw.list, Qt.Key_Delete); wait(100)
check("Delete removes all the selected ones, asked once", len(tr.models) == 3 and len(asked) == 1 and "2 models" in asked[0]
      and len(names()) == 3, (len(tr.models), asked))
win.undo(); wait(100)
check("one undo brings them back in place", [id(m) for m in tr.models] == [id(m) for m in order] and len(names()) == 5)
chrome.ask = was_ask
pick(m_new)
mw.open_btn.click(); wait(100)
check("Open opens the model and closes the window", tr.model is m_new and not mw.isVisible())

# ---- the Analyze window
from workbench import analyze as AZ  # noqa: E402
entries = win.analyses([sl])
ready = [e["name"] for e in entries if e["group"] == AZ.READY]
saved = [e for e in entries if e["group"] == AZ.SAVED]
check("Analyze…: Find tissue, Find nuclei and Quantify, then every saved model, the open one first",
      ready == ["Find tissue", "Find nuclei", "Quantify"] and saved[0]["name"] == m_new["name"]
      and len(saved) == len(tr.models), [e["name"] for e in entries])
dlg = AZ.AnalyzeDialog([sl], entries, None, win)
dlg.show(); wait(200)
gray = [it for it in dlg.rows if it.text(1) == "Train it first"]
check("... untrained ones grayed, saying why", gray and not any(it.flags() & Qt.ItemIsEnabled for it in gray), len(gray))
check("... the first one is picked, and the button says it runs", dlg.chosen()["key"] == "tissue" and dlg.ok.text() == "Run")
dlg.list.setCurrentItem(dlg.rows[1])
check("... one with settings of its own says Next…", dlg.ok.text() == "Next…", dlg.ok.text())
row = next(it for it in dlg.rows if it.text(0) == m_old["name"])
dlg.list.setCurrentItem(row)
check("... a trained model can be run", dlg.ok.isEnabled() and dlg.chosen()["name"] == m_old["name"])
dlg.grab().save(str(Path(sys.argv[2] if len(sys.argv) > 2 else ".") / "analyze.png"))
dlg.close()
many = AZ.AnalyzeDialog([sl, sl], entries, ("model", m_old["id"]), win)
check("... several slides: the title and button say how many; what was picked last is picked again",
      many.windowTitle() == "Analyze 2 slides" and many.ok.text() == "Run on 2 slides"
      and many.chosen()["name"] == m_old["name"], (many.windowTitle(), many.ok.text()))
bar = win.menuWidget().findChild(QMenuBar)
check("menu bar is visible and every menu has space", bar.isVisible()
      and all(bar.rect().contains(bar.actionGeometry(a)) for a in bar.actions()))
titles = [a.text() for a in bar.actions()]
check("menu row: File, Edit, View, Analysis, Jobs, Help", titles == ["File", "Edit", "View", "Analysis", "Jobs", "Help"], titles)
win.slides.list.clearSelection()
win._fill_analysis_menu()
texts = [a.text() for a in win.analysis_menu.actions() if not a.isSeparator()]
check("Analysis: Analyze… (the open slide), Analysis runs…", texts == ["Analyze…", "Analysis runs…"], texts)
win._fill_jobs_menu()
texts = [a.text() for a in win.jobs_menu.actions() if not a.isSeparator()]
check("Jobs holds only jobs", not any(t.startswith(("Quantify", "Analysis runs", "Exports")) for t in texts), texts)

# ---- Edit: the selection's commands
win._fill_edit_menu()
ed = [a for a in win.edit_menu.actions() if not a.isSeparator()]
txt = [a.text().split("\t")[0] for a in ed]
check("Edit without a selection: Cut, Copy, Paste, Duplicate, Select all, Delete shown, grayed",
      all(x in txt for x in ("Cut", "Copy", "Paste", "Duplicate", "Delete")) and
      not any(a.isEnabled() for a in ed if a.text().split("\t")[0] in ("Cut", "Copy", "Duplicate", "Delete")), txt)
check("... between Undo / Redo and Preferences", txt[0] == "Undo" and txt[1] == "Redo" and txt[-1] == "Preferences…", txt)
doc = win.annotation_doc(sl)
doc.add(sg.box(300, 300, 900, 800)); doc.add(sg.box(1000, 300, 1500, 800)); doc.changed(); wait(200)
win.tools.annotate.table.selectAll(); wait(200)
win._fill_edit_menu()
ed = {a.text().split("\t")[0]: a for a in win.edit_menu.actions() if not a.isSeparator()}
check("Edit with shapes selected: Cut, Copy, Duplicate, Expand, Contract, Merge, Delete enabled",
      all(ed.get(k) is not None and ed[k].isEnabled() for k in ("Cut", "Copy", "Duplicate", "Expand", "Contract"))
      and any(k.startswith("Merge") and ed[k].isEnabled() for k in ed)
      and any(k.startswith("Delete") and ed[k].isEnabled() for k in ed), list(ed))
win._fill_edit_menu()                                      # filled again: no duplicates
n = [a.text() for a in win.edit_menu.actions()].count(next(a.text() for a in win.edit_menu.actions() if a.text().startswith("Cut")))
check("... filling it again doesn't pile up entries", n == 1, n)
ed[next(k for k in ed if k.startswith("Delete"))].trigger(); wait(200)
check("... and its Delete deletes the selected shapes", not doc.layers[doc.active].annos, len(doc.layers[doc.active].annos))

# ---- Help > Keyboard shortcuts
help_menu = next(a.menu() for a in bar.actions() if a.text() == "Help")
act = next((a for a in help_menu.actions() if a.text() == "Keyboard shortcuts"), None)
check("Help has Keyboard shortcuts", act is not None)
if act is not None:
    act.trigger(); wait(600)
    g = getattr(win, "guide_window", None)
    check("... it opens the user guide", g is not None and g.isVisible())
    if g is not None:
        g.close()

# ---- Review: a visible delete, and Del
rv = win.tools.results
check("Review: a delete button in the Runs header, grayed with no runs, saying why",
      rv.delete_btn is not None and not rv.delete_btn.isEnabled() and "No results" in rv.delete_btn.toolTip(),
      rv.delete_btn.toolTip())

# ---- keyboard focus ring
tabs = win.tools.tabs
tabs.setCurrentIndex(1); wait(200)
win.activateWindow(); wait(200)
b = tr.add_class_btn
if sys.platform == "darwin":
    from _macos import activate
    activate(b)
b.setFocus(Qt.TabFocusReason); wait(150)
check("Tab focus shows a ring on an icon button", b.hasFocus() and b.property("kbFocus") is True, (b.hasFocus(), b.property("kbFocus")))
b.clearFocus(); wait(100)
check("... gone when focus leaves", not b.property("kbFocus"))
# Live Preview is hidden until the model has been trained. Click a visible control.
cb = tr.classes_step.head
check("the control for the mouse focus test is visible and enabled", cb.isVisible() and cb.isEnabled())
win.activateWindow(); wait(150)
QTest.mouseClick(cb, Qt.LeftButton); wait(200)
check("a click's focus shows no ring", cb.hasFocus() and not cb.property("kbFocus"), (cb.hasFocus(), cb.property("kbFocus")))
cb.click(); wait(200)  # restore the fold
cb.clearFocus()

# ---- file dialogs remember their folder
d1 = Path(tempfile.mkdtemp(prefix="diva_ui_folder_"))
check("a kind never used opens in Documents (or the given default)",
      dialogs.last_folder("csv") == str(Path.home() / "Documents") and dialogs.last_folder("csv", d1) == str(d1))
dialogs.remember_folder("csv", d1 / "out.csv")
check("... then where the last file of that kind went", dialogs.last_folder("csv") == str(d1), dialogs.last_folder("csv"))
check("... other kinds keep their own", dialogs.last_folder("models") != str(d1))

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  [{info}]"))
print(f"{sum(ok for _n, ok, _i in res)}/{len(res)} passed")
sys.stdout.flush()
leave(0 if all(ok for _n, ok, _i in res) else 1)
