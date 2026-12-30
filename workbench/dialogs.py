"""Branded dialogs and window chrome, replacing Qt's stock versions."""
# Modified for the macOS port to fit the two-line logo in About.
import ctypes
import os
import sys

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (QCheckBox, QDialog, QHBoxLayout, QLabel, QSpinBox,
                               QVBoxLayout)

from . import icons, theme
from . import widgets
from .chrome import PanelDialog
from .branding import APP_FULL_NAME, APP_NAME, APP_VERSION


def dark_title_bar(window):
    """Ask Windows to draw this window's title bar in dark mode (Windows 10 1809+ and 11)."""
    if sys.platform != "win32":
        return
    try:
        hwnd = int(window.winId())
        dwm = ctypes.windll.dwmapi
        on = ctypes.c_int(1)
        for attr in (20, 19):   # DWMWA_USE_IMMERSIVE_DARK_MODE (20; 19 on older Windows 10 builds)
            if dwm.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(on), ctypes.sizeof(on)) == 0:
                break
        # Windows 11 only: match the caption color to the menu bar (COLORREF is 0x00BBGGRR)
        r, g, b = (int(theme.BG_DEEP[i:i + 2], 16) for i in (1, 3, 5))
        caption = ctypes.c_int(b << 16 | g << 8 | r)
        dwm.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption), ctypes.sizeof(caption))
    except Exception:
        pass


from .startup import set_app_id  # noqa: E402,F401


class AboutDialog(PanelDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("dialog")
        self.setWindowTitle(f"About {APP_NAME}")
        self.setFixedWidth(448)                       # 420 + the shadow
        v = QVBoxLayout(self.body)
        v.setContentsMargins(28, 4, 28, 22)
        v.setSpacing(0)

        mark = QLabel()
        mark.setPixmap(icons.wordmark(296 if sys.platform == "darwin" else 220))
        mark.setAlignment(Qt.AlignCenter)
        v.addWidget(mark)
        v.addSpacing(12)
        full = widgets.label(APP_FULL_NAME, "dim")
        full.setAlignment(Qt.AlignCenter)
        v.addWidget(full)
        v.addSpacing(18)
        v.addWidget(widgets.divider())
        v.addSpacing(14)

        g, _ = widgets.kv([("Version", APP_VERSION), ("License", "Apache-2.0"),
                          ("Typeface", "Inter (SIL Open Font License)"), ("Icons", "Lucide (ISC License)")])
        v.addLayout(g)
        v.addSpacing(20)

        row = QHBoxLayout()
        row.addStretch()
        ok = widgets.button("Close", primary=True)
        ok.setMinimumWidth(96)
        ok.clicked.connect(self.accept)
        ok.setDefault(True)
        row.addWidget(ok)
        v.addLayout(row)

    def showEvent(self, e):
        dark_title_bar(self)
        super().showEvent(e)


# ---------------------------------------------------------------- preferences
def settings():
    """DIVA's saved preferences (the registry on Windows, a .plist / .ini file elsewhere)."""
    if os.environ.get("DIVA_DEMO") == "1" and os.environ.get("DIVA_DATA"):
        return QSettings(os.path.join(os.environ["DIVA_DATA"], "preferences.ini"), QSettings.IniFormat)
    return QSettings(APP_NAME, APP_NAME)


# ---- file dialogs: Windows' own, opening where that kind of file was last opened or saved
def last_folder(kind, default=None):
    """The folder a `kind` of file ("csv", "annotations", "slides", "icc", ...) was last used in, else
    `default`, else Documents."""
    from pathlib import Path
    v = settings().value(f"folders/{kind}", "") or ""
    if v and Path(v).is_dir():
        return v
    if default and Path(default).is_dir():
        return str(default)
    docs = Path.home() / "Documents"
    return str(docs if docs.is_dir() else Path.home())


def remember_folder(kind, path):
    from pathlib import Path
    if path:
        p = Path(path)
        settings().setValue(f"folders/{kind}", str(p if p.is_dir() else p.parent))


def open_file(parent, title, kind, filters, default=None):
    """A file to open ("" when canceled)."""
    from PySide6.QtWidgets import QFileDialog
    path, _ = QFileDialog.getOpenFileName(parent, title, last_folder(kind, default), filters)
    remember_folder(kind, path)
    return path


def open_files(parent, title, kind, filters, default=None):
    from PySide6.QtWidgets import QFileDialog
    paths, _ = QFileDialog.getOpenFileNames(parent, title, last_folder(kind, default), filters)
    if paths:
        remember_folder(kind, paths[0])
    return paths


def save_file(parent, title, kind, name, filters, default=None):
    """Where to save `name` ("" when canceled)."""
    from pathlib import Path
    from PySide6.QtWidgets import QFileDialog
    path, _ = QFileDialog.getSaveFileName(parent, title, str(Path(last_folder(kind, default)) / name), filters)
    remember_folder(kind, path)
    return path


def pick_folder(parent, title, kind, default=None):
    from PySide6.QtWidgets import QFileDialog
    path = QFileDialog.getExistingDirectory(parent, title, last_folder(kind, default))
    remember_folder(kind, path)
    return path


def carry_over_old_settings():
    """The first start under the name DIVA: copy what DEMN had saved (preferences, last startup time, sort orders)."""
    new = settings()
    if new.value("migrated_from_demn", False, type=bool):
        return
    old = QSettings("DEMN", "DEMN")
    if not new.allKeys():
        for k in old.allKeys():
            new.setValue(k, old.value(k))
    new.setValue("migrated_from_demn", True)


VIEWER_DEFAULTS = {"tile_cache_mb": 0, "reduce_while_moving": True, "prefetch_ahead": True}


def viewer_prefs():
    """Viewer preferences, with defaults. tile_cache_mb 0 means: sized from the computer's memory."""
    st = settings()
    out = {}
    for k, default in VIEWER_DEFAULTS.items():
        v = st.value(f"viewer/{k}", default)
        out[k] = (str(v).lower() in ("true", "1")) if isinstance(default, bool) else int(v)
    return out


def save_viewer_prefs(prefs):
    st = settings()
    for k, v in prefs.items():
        st.setValue(f"viewer/{k}", v)


class PreferencesDialog(PanelDialog):
    """Viewer settings: tile memory, reduced detail while moving, prefetching ahead while panning."""

    def __init__(self, prefs, auto_mb, parent=None, gpu=False):
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} preferences")
        v = QVBoxLayout(self.body)
        v.setContentsMargins(20, 4, 20, 16)
        v.setSpacing(12)
        v.addWidget(widgets.label("SLIDE VIEWER", "sectionTitle"))
        row = QHBoxLayout()
        row.setSpacing(8)
        tile_key = widgets.label("Tile memory", "kvKey")
        row.addWidget(tile_key)
        self.cache = QSpinBox()
        self.cache.lineEdit().setTextMargins(7, 0, 0, 0)     # the style sheet's padding misses spin boxes
        self.cache.setRange(0, 16384)
        self.cache.setSingleStep(256)
        self.cache.setSuffix(" MB")
        self.cache.setSpecialValueText(f"Automatic ({auto_mb:,} MB)")
        self.cache.setValue(prefs["tile_cache_mb"])
        self.cache.setToolTip("Tile memory\nAutomatic: about 1/8 of this computer's")
        row.addWidget(self.cache, 1)
        v.addLayout(row)
        self.reduce = QCheckBox("Reduce detail while moving")
        self.reduce.setToolTip("Reduce detail\nSharp again when still. Smoother on slow computers")
        self.reduce.setChecked(prefs["reduce_while_moving"])
        v.addWidget(self.reduce)
        self.reduce.setVisible(not gpu)               # only the processor's drawing reduces detail
        self.ahead = QCheckBox("Load ahead in the direction of panning")
        self.ahead.setToolTip("Load ahead\nTiles in the direction you pan")
        self.ahead.setChecked(prefs["prefetch_ahead"])
        v.addWidget(self.ahead)
        v.addSpacing(4)
        from .assistant import PrefsSection
        v.addWidget(widgets.label("LLM ASSISTANT", "sectionTitle"))
        self.assistant = PrefsSection()
        v.addWidget(self.assistant)
        keys = [tile_key] + self.assistant.keys        # one label column for both sections
        width = max(k.sizeHint().width() for k in keys)
        for k in keys:
            k.setFixedWidth(width)
        v.addSpacing(4)
        from .chrome import _buttons                  # Cancel, then Save on the right, as in every DIVA dialog
        row, _save, _cancel = _buttons(self, "Save")
        v.addLayout(row)

    def accept(self):
        try:
            self.assistant.save()
        except OSError as e:
            self.assistant.hint.setText(f"The key couldn't be saved: {e}")
            return
        super().accept()

    def values(self):
        return {"tile_cache_mb": self.cache.value(), "reduce_while_moving": self.reduce.isChecked(),
                "prefetch_ahead": self.ahead.isChecked()}

    def showEvent(self, e):
        super().showEvent(e)
        dark_title_bar(self)
        self.body.setFocusPolicy(Qt.ClickFocus)       # no field lit up as focused when it opens
        self.body.setFocus()
