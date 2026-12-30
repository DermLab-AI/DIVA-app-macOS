"""Product name and version, in one place.

Change APP_NAME / APP_FULL_NAME here to rebrand the whole app.
"""
from pathlib import Path
import sys

# The macOS port uses the same icon for Finder, the DMG and the running app.
MAC_BRAND = Path(__file__).parent / "assets" / "brand" / "macos"
MAC_ICON = MAC_BRAND / "emblem.png"


def mac_launcher():
    """Return this bundle's native entry point, or None in a source checkout."""
    if sys.platform == "darwin":
        contents = Path(__file__).resolve().parents[3]
        entry = contents / "MacOS/DIVA"
        if contents.name == "Contents" and contents.parent.suffix == ".app" and entry.is_file():
            return entry
    return None


APP_NAME = "DIVA"
APP_FULL_NAME = "Pathology Digital Image Viewer & Analyzer"
APP_VERSION = "1.2.0"
