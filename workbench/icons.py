"""Icons: the Lucide line-icon set (ISC license, see assets/icons/LICENSE-lucide.txt).

Icons are SVGs recolored at load time, so every icon shares the same grid,
stroke weight and corner style. Use `icon()` for buttons (normal, hover and
checked colors) and `pixmap()` for a single color.
"""
# Modified for the macOS port to load the Finder icon and theme-specific logos.
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QDir, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from . import theme
from .branding import MAC_BRAND, MAC_ICON

ICON_DIR = Path(__file__).parent / "assets" / "icons"
STROKE = "1.75"   # Lucide's default is 2; slightly finer reads better at 16-18 px

# app name -> Lucide file name
NAMES = {
    "home": "house", "view": "eye", "annotate": "pencil", "classify": "network", "quantify": "crosshair",
    "analyze": "chart-column", "settings": "settings",
    "pan": "hand", "point": "cell-points", "brush": "paintbrush", "lasso": "lasso-shapes", "sort": "arrow-up-down", "trash": "trash-2", "select": "mouse-pointer-2", "label": "tag", "wand": "wand-sparkles-left", "rect": "square", "oval": "circle", "freehand": "pencil", "ruler": "ruler", "columns": "columns-3",
    "poly": "pentagon", "folder_plus": "folder-plus", "tune": "scan-eye", "zoombox": "scan-search",
    "zoom_in": "zoom-in", "zoom_out": "zoom-out", "fit": "maximize",
    "icc": "contrast", "minimap": "picture-in-picture-2",
    "layers": "layers", "cells": "cell-dots", "shapes": "shapes", "eye": "eye", "eye_off": "eye-off",
    "folder": "folder", "plus": "plus", "play": "play", "slide": "image", "search": "search",
    "percent": "percent", "grid": "grid-3x3", "embedded": "grid-3x3", "check": "check", "chevron_down": "chevron-down", "chevron_right": "chevron-right", "chevron_left": "chevron-left", "chevron_up": "chevron-up", "more": "ellipsis", "close": "x",
}


@lru_cache(maxsize=None)
def _svg(name):
    text = (ICON_DIR / f"{NAMES.get(name, name)}.svg").read_text(encoding="utf-8")
    return text.replace('stroke-width="2"', f'stroke-width="{STROKE}"')


def pixmap(name, color, size=18, scale=2, stroke=None):
    svg = _svg(name).replace("currentColor", QColor(color).name())
    if stroke:
        svg = svg.replace(f'stroke-width="{STROKE}"', f'stroke-width="{stroke}"')
    pm = QPixmap(size * scale, size * scale)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    QSvgRenderer(QByteArray(svg.encode())).render(p, QRectF(0, 0, size * scale, size * scale))
    p.end()
    pm.setDevicePixelRatio(scale)
    return pm


# When two tokens share a color, the role an icon color is taken for (for redrawing it in another theme).
PREFERRED_ROLES = ("TEXT", "TEXT_DIM", "TEXT_FAINT", "TEXT_OFF", "ACCENT_BRIGHT", "TOOL_ON", "ICC_ON", "OK", "WARN", "ERROR",
                   "ACCENT_TEXT", "SELECTED_TEXT", "HUD_BG")

# icon cacheKey -> how it was made, with its colors as theme roles where they are theme colors
_MADE = {}


def _role(color):
    """The theme token `color` is the value of, or the color itself when it is no theme color."""
    if not color:
        return color
    c = QColor(color).name()
    for k in PREFERRED_ROLES + tuple(theme.MODES[theme.MODE]):
        v = getattr(theme, k, None)
        if isinstance(v, str) and v.startswith("#") and len(v) == 7 and v.lower() == c:
            return "@" + k
    return color


def _value(role):
    return getattr(theme, role[1:]) if isinstance(role, str) and role.startswith("@") else role


def refresh(widget):
    """Redraw the icons of `widget` (a button, a tab bar, a widget's actions) in the current theme's colors.
    Only icons made by icon() change; others are left as they are."""
    from PySide6.QtWidgets import QAbstractButton, QTabBar

    def again(ic):
        made = _MADE.get(ic.cacheKey()) if ic is not None and not ic.isNull() else None
        return icon(made[0], made[1], *(_value(r) for r in made[2:])) if made else None

    if isinstance(widget, QAbstractButton):
        new = again(widget.icon())
        if new is not None:
            widget.setIcon(new)
    if isinstance(widget, QTabBar):
        for i in range(widget.count()):
            new = again(widget.tabIcon(i))
            if new is not None:
                widget.setTabIcon(i, new)
    for act in widget.actions():
        new = again(act.icon())
        if new is not None:
            act.setIcon(new)


def recolored(ic):
    """`ic` (made by icon()) drawn again in the current theme's colors: for icons kept aside to swap in later."""
    made = _MADE.get(ic.cacheKey())
    return icon(made[0], made[1], *(_value(r) for r in made[2:])) if made else ic


def icon(name, size=18, color=None, on_color=None, hover_color=None, badge=None):
    """Button icon: `color` normally, `hover_color` on hover, `on_color` when checked; `badge`: a small dot
    of that color at the top right (a state worth noticing, e.g. settings kept but paused).
    It follows theme switches (see refresh) when its colors are theme colors."""
    color = color or theme.TEXT_DIM
    on_color = on_color or theme.TEXT
    hover_color = hover_color or (on_color if on_color != theme.ACCENT_BRIGHT else theme.TEXT)
    roles = (_role(color), _role(on_color), _role(hover_color), _role(badge))

    def pm(c):
        out = pixmap(name, c, size)
        if badge:
            p = QPainter(out)
            p.setRenderHint(QPainter.Antialiasing)
            r = size * 0.16
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.HUD_BG))                 # a dark ring so the dot reads over the icon
            p.drawEllipse(QRectF(size - 2 * r - 2.5, 0, 2 * r + 2.5, 2 * r + 2.5))
            p.setBrush(QColor(badge))
            p.drawEllipse(QRectF(size - 2 * r - 1.25, 1.25, 2 * r, 2 * r))
            p.end()
        return out
    ic = QIcon()
    ic.addPixmap(pm(color), QIcon.Normal, QIcon.Off)
    ic.addPixmap(pm(hover_color), QIcon.Active, QIcon.Off)
    ic.addPixmap(pm(on_color), QIcon.Normal, QIcon.On)
    ic.addPixmap(pm(on_color), QIcon.Active, QIcon.On)
    ic.addPixmap(pm(on_color), QIcon.Selected, QIcon.Off)      # in a selected row (Qt would tint it otherwise)
    ic.addPixmap(pm(on_color), QIcon.Selected, QIcon.On)
    _MADE[ic.cacheKey()] = (name, size) + roles
    return ic


def _save(name, color, size, stroke=None):
    """A picture for the stylesheet, as what goes in its url(). It's found through a search path, not by its full path: that
    has the person's name in it, and Qt can't read a stylesheet with an accent or an apostrophe in a path."""
    folder, file = tempfile.gettempdir(), f"pathology_workbench_{name}_{QColor(color).name()[1:]}.png"
    pixmap(name, color, size, scale=2, stroke=stroke).save(os.path.join(folder, file))
    QDir.setSearchPaths("divaicons", [folder])
    return f"divaicons:{file}"


def checkmark_file():
    """Checkmark image for the stylesheet's checked boxes."""
    return _save("check", theme.ACCENT_TEXT, 14, stroke="3")


def chevron_file(direction="down"):
    """Chevron image for combo boxes and tree branches."""
    return _save(f"chevron_{direction}", theme.TEXT_DIM, 12, stroke="2.25")


BRAND_DIR = Path(__file__).parent / "assets" / "brand"


SMALL_ICON = 64          # up to this size the icon is the mark alone (ring and star): the name can't be read there


def app_icon():
    """The window / taskbar icon: at small sizes the mark drawn for them (mark-small.png: the A and its star, flat and
    large in the tile, so it stays clear at 16-48 px), the wordmark on a tile (emblem.png) at large ones
    (128 px and up, e.g. Alt+Tab's big icons). Every size Windows asks for at 100-225 % scaling is there (36 px
    included), so Windows never resizes one itself."""
    if sys.platform == "darwin":
        return QIcon(str(MAC_ICON))
    small = QPixmap(str(BRAND_DIR / "mark-small.png"))
    big = QPixmap(str(BRAND_DIR / "emblem.png"))
    ic = QIcon()
    for s in (16, 20, 24, 32, 36, 40, 48, 64, 128, 256):
        src = small if s <= SMALL_ICON else big
        ic.addPixmap(src.scaled(QSize(s, s), Qt.KeepAspectRatio, Qt.SmoothTransformation))
    return ic


def wordmark(width, scale=2):
    """Render the macOS artwork for the current theme, or the original desktop wordmark."""
    if sys.platform == "darwin":
        src = QPixmap(str(MAC_BRAND / f"logo-{theme.MODE}.svg"))
    else:
        src = QPixmap(str(BRAND_DIR / "wordmark.png"))
    pm = src.scaledToWidth(round(width * scale), Qt.SmoothTransformation)
    pm.setDevicePixelRatio(scale)
    return pm


