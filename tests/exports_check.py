"""The exports log, basics only: a screenshot and a GeoJSON export are logged (when, what, slide, file); the log
is in the database (still there when it is opened again); Jobs > Exports… lists them newest first; a file moved
or deleted since is marked so. argv: project root."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_exports_")))
import shapely  # noqa: E402
from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as A, exports, theme  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


app = QApplication.instance() or QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1400, 900); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
check("the exports log opens with the database, empty", exports.LOG is not None and exports.LOG.rows() == [])
menu = __import__("PySide6.QtWidgets", fromlist=["QMenu"]).QMenu()
win._fill_export_menu(menu)
entries = [a.text() for a in menu.actions()]
check("File > Export has Export history…", "Export history…" in entries, entries)

by = {s.name: s for n in DATABASE for s in folder_slides(n)}
sl = by["CMU-1-Small-Region.svs"]
win.open_slide(sl); wait(800)
shot = win.save_screenshot(); wait(50)
rows = exports.LOG.rows()
check("a screenshot is logged: kind, the slide, its file", shot is not None and len(rows) == 1
      and rows[0]["kind"] == "Screenshot" and rows[0]["slides"] == [sl.name] and rows[0]["paths"] == [str(shot)],
      rows[:1])

win._shape_drawn(shapely.box(100, 100, 300, 300), "rectangle"); wait(50)
L = win.tools.annotate
out = Path(tempfile.mkdtemp(prefix="diva_exports_out_")) / "tumour.geojson"
L.export_geojson(L.doc.layers[0], str(out)); wait(50)
rows = exports.LOG.rows()
check("a GeoJSON export is logged, newest first", len(rows) == 2 and rows[0]["kind"] == "GeoJSON"
      and rows[0]["paths"] == [str(out)] and L.doc.layers[0].name in rows[0]["title"], rows[:1])

win.show_exports_window(); wait(100)
ew = win.exports_window
check("Jobs > Exports… lists both, newest first", ew.list.topLevelItemCount() == 2
      and ew.list.topLevelItem(0).text(1).startswith("GeoJSON") and "tumour.geojson" in ew.list.topLevelItem(0).text(3),
      [ew.list.topLevelItem(i).text(1) for i in range(ew.list.topLevelItemCount())])
out.unlink()
ew.refresh(); wait(20)
check("... a file deleted since is marked so", "moved or deleted" in ew.list.topLevelItem(0).text(3)
      and "moved or deleted" not in ew.list.topLevelItem(1).text(3), ew.list.topLevelItem(0).text(3))
ew.close()

win._store.flush()
st = A.AnnotationStore(A.database_path())
again = exports.ExportLog(st)
check("the log is in the database: both there when it is opened again",
      [r["kind"] for r in again.rows()] == ["GeoJSON", "Screenshot"], [r["kind"] for r in again.rows()])
st.close()

ok = sum(r[1] for r in res)
for name, good, info in res:
    print(("PASS " if good else "FAIL ") + name + (f"  [{info}]" if info != "" and not good else ""))
print(f"{ok}/{len(res)} passed")
win.close()
