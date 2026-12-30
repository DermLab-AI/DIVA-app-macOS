"""Finder layout for dmgbuild, run from the repository root."""
from pathlib import Path

base = Path.cwd() / "build/macos"
files = [str(base / "DIVA.app")]
symlinks = {"Applications": "/Applications"}
icon = str(base / "DIVA.app/Contents/Resources/DIVA.icns")
background = str(base / "install.png")
window_rect = ((170, 140), (660, 412))
icon_locations = {"DIVA.app": (154, 199), "Applications": (506, 199)}
icon_size = 112
text_size = 14
filesystem = "HFS+"
format = "ULFO"
