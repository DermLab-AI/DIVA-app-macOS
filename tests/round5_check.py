"""Checks: Label tab (annotation layers + cells, split), and evenly spaced right-panel tabs."""
import sys
sys.path.insert(0, sys.argv[1])
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_round5_")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QFont, QFontMetrics
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit, QSplitter
from workbench import theme
from workbench.app import MainWindow
app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(300)
L = win.tools.annotate
res = []

# --- even tab spacing: equal empty space between consecutive labels
tb = win.tools.tabs.tabBar()
f = QFont(tb.font()); f.setWeight(QFont.Medium); fm = QFontMetrics(f)
spans = []
for i in range(tb.count()):
    r = tb.tabRect(i); w = fm.horizontalAdvance(tb.tabText(i))
    spans.append((r.center().x() - w / 2, r.center().x() + w / 2))
gaps = [round(spans[i + 1][0] - spans[i][1]) for i in range(len(spans) - 1)]
res.append(("gaps between tab labels are equal", max(gaps) - min(gaps) <= 2, gaps))
res.append(("tabs fill the bar", abs(tb.tabRect(tb.count() - 1).right() + 1 - tb.width()) <= 1, f"{tb.tabRect(tb.count()-1).right()+1} / {tb.width()}"))
for i in range(tb.count()):
    win.tools.tabs.setCurrentIndex(i); QTest.qWait(250)
    for _ in range(40):                       # a busy machine can delay the 200 ms slide: wait until it ends
        if tb._anim.state() != tb._anim.State.Running:
            break
        QTest.qWait(25)
    u = tb._rect; r = tb.tabRect(i)
    if abs(u.center().x() - r.center().x()) > 1:
        res.append((f"outline centered on tab {i}", False, f"{u.center().x()} vs {r.center().x()}"))
res.append(("outline centered on each tab", all("outline centered on tab" not in n for n, *_ in res), ""))
win.tools.tabs.setCurrentIndex(0); QTest.qWait(250)

# --- structure
res.append(("annotations and cells in a splitter", isinstance(L.split, QSplitter) and L.split.count() == 2, ""))
res.append(("no Positive / Negative buttons (shapes have no sign; Alt cuts)", not hasattr(L, "pos_btn") and not hasattr(L, "neg_btn"), ""))
res.append(("no slide open: no layer dropdown or cell text, the tab says to open a slide",
            L.layer_row.isHidden() and not L.empty.isHidden() and "Open a slide" in L.empty.text()
            and L.cells.isHidden() and not L.add_class_btn.isEnabled() and not L.anno_head.button.isEnabled(), L.empty.text()))

# a document with known areas (mpp 1: 1e6 px² = 1 mm²), like a busy real slide
import math, random
from workbench import annotations as A
A.START_LAYERS = (("Tumor", "#e0524f"), ("Stroma", "#66bb6a"), ("Necrosis", "#f0a030"))   # written for slides that started with these
_doc = A.AnnotationDoc(mpp=1.0, slide_name="test")
def _sq(area_mm2, i):
    side = math.sqrt(area_mm2 * 1e6)
    return A.rectangle(i * 3000, 0, i * 3000 + side, side)
_rng = random.Random(7)
_specs = [(True, 0.42), (True, 0.31), (False, 0.05), (True, 0.18), (False, 0.02)] +          [(_rng.random() > 0.18, round(_rng.lognormvariate(-4.2, 0.9), 4) + 0.0005) for _ in range(143)]
for i, (_pos, ar) in enumerate(_specs):
    _doc.add(_sq(ar, i), "rectangle", layer=0)
for i, (_pos, ar) in enumerate([(True, 0.66), (True, 0.27), (False, 0.03)]):
    _doc.add(_sq(ar, i), "rectangle", layer=1)
_doc.add(_sq(0.09, 0), "ellipse", layer=2)
_doc.active = 0
L.set_document(_doc)

def rows():
    return [tuple(L.table.item(r, c).text() for c in range(2)) for r in range(L.table.rowCount())]

n_tumor = len(L.layers[0].annos)
res.append(("table shows only the active layer (many rows)", len(rows()) == n_tumor > 100 and rows()[:3] == [("1", "420,000.0"), ("2", "310,000.0"), ("3", "50,000.0")], rows()[:3]))
res.append(("no icons in the table", all(L.table.item(r, c).icon().isNull() for r in range(5) for c in range(2)), ""))
res.append(("compact rows", L.table.rowHeight(0) <= 24, L.table.rowHeight(0)))
heads = [L.table.horizontalHeaderItem(c).text() for c in range(L.anno_model.columnCount())]
res.append(("columns: #, area in µm², perimeter in µm (no sign column)", heads == ["#", "AREA µm²", "PERIM µm"], heads))
_g0 = _doc.layers[0].annos[0].geom
res.append(("perimeter column: the outline length in µm, sortable", L.table.item(0, 2).text() == f"{_g0.length:,.1f}"
            and L.anno_model.headerData(2, Qt.Horizontal, Qt.TextAlignmentRole) == int(Qt.AlignCenter),
            L.table.item(0, 2).text()))
res.append(("area title centered", L.anno_model.headerData(1, Qt.Horizontal, Qt.TextAlignmentRole) == int(Qt.AlignCenter), ""))
from workbench.label_tab import AreaDelegate
res.append(("area numbers drawn lined up on the decimal point", isinstance(L.table.itemDelegateForColumn(1), AreaDelegate)
            and L.anno_model.int_w and L.anno_model.int_w.replace(",", "").isdigit(), (L.anno_model.int_w, L.anno_model.frac_w)))
res.append(("rows in two alternating grays", L.table.alternatingRowColors()
            and L.table.palette().alternateBase().color() != L.table.palette().base().color(),
            (L.table.palette().base().color().name(), L.table.palette().alternateBase().color().name())))
L.table.horizontalHeader().setSortIndicator(1, Qt.DescendingOrder)
areas = [float(r[1].replace(",", "")) for r in rows()]
res.append(("sort by area", areas == sorted(areas, reverse=True), areas[:4]))
L.table.horizontalHeader().setSortIndicator(0, Qt.DescendingOrder)
res.append(("sort by number", [r[0] for r in rows()][:2] == [str(n_tumor), str(n_tumor - 1)], ""))
L.table.horizontalHeader().setSortIndicator(0, Qt.AscendingOrder)
L.layer_combo.setCurrentIndex(1); L.layer_combo.activated.emit(1)
res.append(("switching layer swaps the table", L.active == 1 and len(rows()) == 3, rows()))
res.append(("no summary line under the dropdown", not hasattr(L, "layer_summary"), ""))

# --- add + rename a layer (rename happens in the dropdown)
L.add_layer(); QTest.qWait(50)
le = L.layer_combo.lineEdit()
le.selectAll(); QTest.keyClicks(le, "Invasive margin"); QTest.keyClick(le, Qt.Key_Return); QTest.qWait(80)
res.append(("plus adds a layer, rename in dropdown, it becomes active",
            L.layers[-1].name == "Invasive margin" and L.active == 3 and L.layer_combo.currentText() == "Invasive margin"
            and not L.layer_combo.isEditable(), L.layer_combo.currentText()))
res.append(("empty layer shows a hint", L.empty.isVisibleTo(L) and not L.table.isVisibleTo(L), ""))

# --- delete + move, on the Tumor layer
L.set_active(0)
L.table.clearSelection(); L.table.selectRow(1)
L.delete_selected_annotations()
res.append(("Delete removes the selected annotation", len(L.layers[0].annos) == n_tumor - 1 and rows()[1][1] == "50,000.0", rows()[:3]))
names = [e[0] for e in L.layer_menu_entries() if e]
res.append(("layer options menu", names[:3] == ["Rename layer", "Change color…", "Hide layer"] and names[-2].startswith("Delete layer")
            and names[-1].startswith("Delete all"), names))
L.table.clearSelection(); L.table.selectRow(0)
names = [e[0] for e in L.anno_menu_entries() if e]
res.append(("annotation menu", names == ["Zoom to annotation", "Move to layer", "Merge into one annotation", "Delete"], names))
L.table.clearSelection(); L.table.selectRow(0)
L.move_selected(2)
res.append(("move to layer works", len(L.layers[0].annos) == n_tumor - 2 and len(L.layers[2].annos) == 2, ""))

# --- cells (the real class list is tested in cells_check; here: the empty state with no slide open)
# (until DIVA detects cells there is nothing to point to: the Cells menu with Add demo cells went in 0.12.5)
res.append(("no cells: a count of 0; the class list and Add class follow whether a slide is open",
            L.cell_count.text() == "0" and L.cells.isHidden() == (not L.slide_open)
            and L.add_class_btn.isEnabled() == L.slide_open, (L.cell_count.text(), L.slide_open)))
# --- a big layer: one more shape, and selecting many, stay quick (the table only draws the rows on screen)
import time as _t
import numpy as _np
_rng = _np.random.default_rng(5)
_doc = A.AnnotationDoc(None, None, 0.5)
_lay = _doc.layers[0]
for _i in range(3000):
    _lay.annos.append(A.Annotation(A.ellipse(_rng.random() * 40000, _rng.random() * 30000, 300, 200)))
_lay.changed()
L.set_document(_doc); QTest.qWait(30)
# time the table's own update (adding the shape to the layer's region, ~0.1 s at 3,000, and redrawing are apart)
_rebuild, _tr = L._rebuild_layers, [0.0]
def _timed():
    _a = _t.perf_counter(); _rebuild(); _tr[0] += _t.perf_counter() - _a
L._rebuild_layers = _timed
_t0 = _t.perf_counter(); _doc.add(A.ellipse(5, 5, 50, 50)); QApplication.processEvents(); _dt = _t.perf_counter() - _t0
L._rebuild_layers = _rebuild
res.append(("3,000 shapes on a layer: drawing one more updates the table quickly", _tr[0] < 0.06 and L.table.rowCount() == 3001,
            f"table {_tr[0] * 1000:.0f} ms (whole edit incl. the region and redraw {_dt * 1000:.0f} ms)"))
_sel = _lay.annos[::3]
_t0 = _t.perf_counter(); L.select_annotations(_sel, 0); QApplication.processEvents(); _dt = _t.perf_counter() - _t0
res.append(("... selecting 1,000 scattered shapes is quick and exact", _dt < 0.4 and
            [id(a) for a in L.selected_annotations()] == [id(a) for a in _sel], f"{_dt * 1000:.0f} ms"))
# fits the panel
res.append(("label tab fits the panel", L.minimumSizeHint().width() <= 250, L.minimumSizeHint().width()))
# every tab fits the panel at its narrowest (nothing cut off on a small screen), the Train tab with a model open
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from _start import open_model
open_model(win); QApplication.processEvents()
_tabs = win.tools.tabs
_wide = {_tabs.tabText(i): _tabs.widget(i).widget().minimumSizeHint().width() if hasattr(_tabs.widget(i), "widget")
         else _tabs.widget(i).minimumSizeHint().width() for i in range(_tabs.count())}
res.append(("every tab fits the panel at its narrowest (250 px)", max(_wide.values()) <= 250, _wide))
for n, ok, note in res:
    print("PASS" if ok else "FAIL", n, note)
sys.exit(0 if all(r[1] for r in res) else 1)
