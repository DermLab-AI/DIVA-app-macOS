"""The exports log: every file DIVA writes out of itself (aligned images, CSV tables, GeoJSON, models,
screenshots) with when, what, the slides it came from and where it went, kept in DIVA's database (`exports`),
so "where did I export that?" always has an answer. File > Export > Export history… lists them; double-click shows the file in
Explorer.

`LOG` is the open log (the main window sets it); `record(...)` does nothing without one, so code that writes
an export just calls it."""
import json
import time
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QHBoxLayout, QHeaderView, QTreeWidget, QTreeWidgetItem, QVBoxLayout

from . import sessionlog, theme
from .chrome import PanelDialog

_SCHEMA = """
CREATE TABLE IF NOT EXISTS exports (
    id INTEGER PRIMARY KEY, at REAL, kind TEXT, title TEXT, paths TEXT, slides TEXT);
"""
LOG = None                       # the open ExportLog (set by the main window), or None


class ExportLog:
    """The exports, newest last, kept in memory too. `listeners`: f() after a new one."""

    def __init__(self, store):
        self.store = store
        store.db.executescript(_SCHEMA)
        rows = store.db.execute("SELECT id, at, kind, title, paths, slides FROM exports ORDER BY id").fetchall()
        self._rows = [{"id": i, "at": at, "kind": k, "title": t, "paths": json.loads(p or "[]"),
                       "slides": json.loads(s or "[]")} for i, at, k, t, p, s in rows]
        self._next = (self._rows[-1]["id"] + 1) if self._rows else 1
        self.listeners = []

    def record(self, kind, title, paths, slides=()):
        """One export: `kind` (e.g. "Quantify CSV"), `title` (what it is), `paths` (the files written),
        `slides` (the names of the slides it came from)."""
        r = {"id": self._next, "at": time.time(), "kind": kind, "title": title,
             "paths": [str(Path(p)) for p in paths], "slides": [str(s) for s in slides]}
        self._next += 1
        self._rows.append(r)
        self.store.submit([("INSERT INTO exports (id, at, kind, title, paths, slides) VALUES (?, ?, ?, ?, ?, ?)",
                            (r["id"], r["at"], kind, title, json.dumps(r["paths"]), json.dumps(r["slides"])))],
                          versioned=False)
        sessionlog.log("export", f"{kind}: {title} -> " + ", ".join(r["paths"][:3])
                       + (f" and {len(r['paths']) - 3} more" if len(r["paths"]) > 3 else ""))
        for f in list(self.listeners):
            f()
        return r

    def forget(self, names):
        """Slides deleted for good: take their names out of the log, and rows that were only about them."""
        kept = []
        for r in self._rows:
            left = [n for n in r["slides"] if n not in names]
            if r["slides"] and not left:
                continue
            r["slides"] = left
            kept.append(r)
        self._rows = kept
        for f in list(self.listeners):
            f()

    def rows(self):
        """Every export, newest first."""
        return list(reversed(self._rows))


def record(kind, title, paths, slides=()):
    """Log an export in the open log (nothing without one)."""
    if LOG is not None:
        try:
            return LOG.record(kind, title, paths, slides)
        except Exception as e:                      # the export itself worked: never fail it over the log
            sessionlog.log("export", f"couldn't log an export: {e}")
    return None


def show_in_explorer(paths):
    """The first of `paths` that still exists, selected in Explorer (else its folder, if that exists).
    Returns False when none of them is there any more."""
    import subprocess
    import sys
    for p in map(Path, paths):
        if p.exists():
            if sys.platform == "darwin":
                subprocess.Popen(["/usr/bin/open", "-R", str(p)])
            elif sys.platform == "win32":
                subprocess.Popen(["explorer", "/select,", str(p)])
            else:
                from PySide6.QtCore import QUrl
                from PySide6.QtGui import QDesktopServices
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.parent)))
            return True
    for p in map(Path, paths):
        if p.parent.is_dir():
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.parent)))
            return True
    return False


def _where(r):
    """A row's Where column: the file's name, or how many files in which folder."""
    ps = [Path(p) for p in r["paths"]]
    if not ps:
        return ""
    if len(ps) == 1:
        return str(ps[0])
    folders = {p.parent for p in ps}
    return f"{len(ps)} files in {ps[0].parent}" if len(folders) == 1 else f"{len(ps)} files"


class ExportsWindow(PanelDialog):
    """File > Export > Export history…: every export, newest first: when, what, the slides, where. Double-click (or Show in
    folder) shows the file in Explorer; a file moved or deleted since is marked so."""

    def __init__(self, log, parent=None):
        from .widgets import button, data_table, label
        super().__init__(parent, resizable=True)
        self.log = log
        self.setWindowTitle("Export history")
        self.setModal(False)
        self.resize(860, 380)
        v = QVBoxLayout(self.body)
        v.setContentsMargins(14, 4, 14, 14)
        v.setSpacing(8)
        self.count = label("", "dim")
        v.addWidget(self.count)
        self.list = data_table(QTreeWidget())
        self.list.setHeaderLabels(["WHEN", "WHAT", "SLIDES", "WHERE"])
        self.list.setRootIsDecorated(False)
        self.list.setIndentation(0)
        hd = self.list.header()
        for i in range(3):
            hd.setSectionResizeMode(i, QHeaderView.ResizeToContents)
        hd.setSectionResizeMode(3, QHeaderView.Stretch)
        self.list.itemDoubleClicked.connect(lambda it, _c: self._show(it))
        self.list.itemSelectionChanged.connect(self._sync)
        v.addWidget(self.list, 1)
        row = QHBoxLayout()
        self.b_show = button("Show in folder")
        self.b_show.setToolTip("Show in folder\nReveal the exported file")
        self.b_show.clicked.connect(lambda: self._show(self.list.currentItem()))
        row.addWidget(self.b_show)
        row.addStretch()
        close = button("Close", primary=True)
        close.clicked.connect(self.close)
        row.addWidget(close)
        v.addLayout(row)
        log.listeners.append(self.refresh)
        self.refresh()

    def refresh(self):
        self.list.clear()
        rows = self.log.rows()
        dim = QColor(theme.TEXT_FAINT)
        for r in rows:
            slides = r["slides"]
            st = (slides[0] if len(slides) == 1 else f"{len(slides)} slides" if slides else "")
            gone = r["paths"] and not any(Path(p).exists() for p in r["paths"])
            where = _where(r) + ("  (moved or deleted)" if gone else "")
            it = QTreeWidgetItem([time.strftime("%Y-%m-%d %H:%M", time.localtime(r["at"])),
                                  f"{r['kind']}: {r['title']}", st, where])
            it.setData(0, Qt.UserRole, r["id"])
            it.setToolTip(2, "\n".join(slides[:30]) + (f"\nand {len(slides) - 30} more" if len(slides) > 30 else ""))
            it.setToolTip(3, "\n".join(r["paths"][:30]))
            if gone:
                for c in range(4):
                    it.setForeground(c, dim)
            self.list.addTopLevelItem(it)
        n = len(rows)
        self.count.setText(f"{n} export{'s' if n != 1 else ''}" if n else "Nothing exported yet")
        self._sync()

    def _sync(self):
        self.b_show.setEnabled(self.list.currentItem() is not None)

    def _show(self, it):
        if it is None:
            return
        rid = it.data(0, Qt.UserRole)
        r = next((x for x in self.log.rows() if x["id"] == rid), None)
        if r is not None and not show_in_explorer(r["paths"]):
            self.count.setText("That file and its folder are gone (moved or deleted)")
