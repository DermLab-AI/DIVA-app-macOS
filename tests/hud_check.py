"""The left toolbar's toggles grayed out when they have nothing to show, and the Live Preview's switches (the left
toolbar's button, the Train tab's button, View > Live Preview), in the running app on CMU-1-Small-Region.svs:
a slide with no annotations, cells or results grays those three out (clicks do nothing, the tooltip says why, the
on / off state kept); a shape, a cell and a result each bring theirs back, and deleting the shape grays it out
again; without a model in the Train tab the Live Preview can't be opened (both buttons, the menu item, Ctrl+L);
with one, the three switches are one (each opens and closes the box and shows it in the others), the Train tab's
line says what it would show; closing the model closes the box. argv: project root."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
if not os.environ.get("DIVA_DATA"):
    os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_hud_")))
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from PySide6.QtCore import QEventLoop, Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as anno, theme  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


def grey(b):
    return b.inert and b.property("unavailable") is True


app = QApplication.instance() or QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1500, 950); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
tab, v = win.tools.ai, win.viewer
v.animate = False
ob, live = win.overlay_buttons, win.live_button

check("no model open at the start: View > Live Preview can't be chosen", not win.live_preview.isEnabled())
sl = next(s for n in DATABASE for s in folder_slides(n) if s.name == "CMU-1-Small-Region.svs")
win.open_slide(sl); wait(800)

# ---- nothing to show yet
check("a slide with no annotations, cells or results: those toggles grayed out",
      grey(ob["annotations"]) and grey(ob["detections"]) and grey(ob["tissue"]),
      [(k, ob[k].inert, ob[k].property("unavailable")) for k in ("annotations", "detections", "tissue")])
check("... the slide label and overview stay available", not ob["label"].inert)
check("... each tooltip says why (none on this slide)", all("None on this slide" in ob[k].toolTip()
      for k in ("annotations", "detections", "tissue")), ob["detections"].toolTip())
was = ob["annotations"].isChecked()
QTest.mouseClick(ob["annotations"], Qt.LeftButton); wait(50)
check("... a click on a grayed-out toggle does nothing", ob["annotations"].isChecked() == was)

# ---- something to show
doc = win.annotation_doc(sl)
layer = anno.Layer("Tissue", "#e0524f")
layer.annos.append(anno.Annotation(anno.polygonal(shapely.box(1000, 1000, 1400, 1400)), "rect"))
doc.layers = [layer]
doc.changed(layer); wait(50)
check("a shape on the slide: Annotations available again, with its usual tooltip",
      not ob["annotations"].inert and ob["annotations"].toolTip().startswith("Annotations\nShow or hide"),
      ob["annotations"].toolTip())
layer.annos.clear(); doc.changed(layer); wait(50)
check("... its last shape deleted: grayed out again, still on (as it was)", grey(ob["annotations"]) and
      ob["annotations"].isChecked() == was)
win.add_detected_cells(win.active, np.array([2000.0]), np.array([1500.0]), np.array([1.0])); wait(300)
check("a cell added: Cells available", not ob["detections"].inert)

# ---- right-click on Annotations / Cells: shading inside them on or off (remembered; put back after)
from workbench import dialogs  # noqa: E402
_was = {k: dialogs.settings().value(f"view/fill_{k}", True, type=bool) for k in ("annotations", "detections")}
check("Annotations and Cells: right-click for shading (tooltip says so)",
      all(ob[k].contextMenuPolicy() == Qt.CustomContextMenu and "Right-click: shading" in win._hud_avail[k]["tip"]
          for k in ("annotations", "detections")), win._hud_avail["annotations"]["tip"])
win.set_fill("annotations", False); win.set_fill("detections", False); wait(50)
check("shading off: shapes outlined only and cells as rings, on the GPU layer and the CPU path alike",
      not v.annotations.fill and not v.cell_fill and (v.gpu is None or (not v.gpu.anno_fill and not v.gpu.cell_fill)))
check("... remembered for the next session", dialogs.settings().value("view/fill_annotations", True, type=bool) is False
      and dialogs.settings().value("view/fill_detections", True, type=bool) is False)
win.set_fill("annotations", True); win.set_fill("detections", True); wait(50)
check("... and back on", v.annotations.fill and v.cell_fill and (v.gpu is None or (v.gpu.anno_fill and v.gpu.cell_fill)))
for _k, _v in _was.items():
    win.set_fill(_k, _v)
r_ = win.run_store.start(win._cell_key(sl), "pca", "test", {})
win.run_store.finish(r_["id"])
win._overlays[r_["id"]] = {"image": np.zeros((4, 4, 4), np.uint8), "px": sl.width / 4, "name": "test",
                           "profile_id": None}
win._show_result(sl); wait(50)
check("an analysis result: Analysis results available", not ob["tissue"].inert)

# ---- the Live Preview without a model
win.tools.tabs.setCurrentWidget(tab); wait(100)
check("no model: the Live Preview button grayed out, saying to open a model", grey(live) and
      "Open a model" in live.toolTip() and not win.live_preview.isEnabled(), live.toolTip())
QTest.mouseClick(live, Qt.LeftButton); wait(50)
win.live_preview.trigger(); wait(50)
QTest.keyClick(win, Qt.Key_L, Qt.ControlModifier); wait(50)
check("... a click, the menu item and Ctrl+L leave the box closed", not v.tuning_visible)

# ---- with a model: three switches, one box
tab.new_model("quick"); wait(50)
tab._finish_rename(); wait(50)
check("a model open: the left toolbar's button, the menu item and the Train tab's button available",
      not live.inert and win.live_preview.isEnabled() and tab.preview_btn.isEnabled() and
      tab.preview_btn.text() == "Live Preview")
check("... the Train tab keeps its own Live Preview button for later, with Run (nothing is trained yet)",
      not tab.run_step.isVisibleTo(tab) and "part of the slide" in tab.preview_hint.text(), tab.preview_hint.text())
QTest.mouseClick(live, Qt.LeftButton); wait(100)
check("the left toolbar's button opens the box; the Train tab's button shows it on, its line gone",
      v.tuning_visible and live.isChecked() and win.live_preview.isChecked() and tab.preview_btn.isChecked() and
      not tab.preview_hint.isVisibleTo(tab))
tab.preview_btn.click(); wait(100)
check("the Train tab's button closes it, and the others show it off", not v.tuning_visible and not live.isChecked()
      and not win.live_preview.isChecked())
win.live_preview.trigger(); wait(100)
check("View > Live Preview opens it, and both buttons show it on", v.tuning_visible and live.isChecked() and
      tab.preview_btn.isChecked())
v.tuningClosed.emit(); wait(100)
check("the box's × closes it, and both buttons show it off", not v.tuning_visible and not live.isChecked() and
      not tab.preview_btn.isChecked())
tab.preview_btn.click(); wait(100)
tab.close_model(); wait(100)
check("closing the model closes the box and grays the Live Preview out again", not v.tuning_visible and
      grey(live) and not win.live_preview.isEnabled() and not live.isChecked())

win.close()
ok = sum(r[1] for r in res)
for name, good, info in res:
    print(("PASS " if good else "FAIL ") + name + (f"  [{info}]" if info != "" and not good else ""))
print(f"{ok}/{len(res)} passed")
