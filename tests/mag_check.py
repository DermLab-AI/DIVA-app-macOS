"""Scan magnification of every sample slide (RealSlide._set_magnification): read from the file where it
says (Aperio, OME, MRXS, NDPI, SCN, and DICOM ObjectiveLensPower through wsidicom), estimated as
10 / pixel size where it doesn't (3DHISTECH's 0.121 um/px is its "82x"), the pixel size trusted over
the file for a resampled image (Leica-4), 20x when nothing is known; the bottom row lists the
magnification only when the file records it (otherwise just the pixel size);
and the same magnification shows tissue at the same physical size on every slide.

    .venv\\Scripts\\python tests\\mag_check.py <project root> <output folder>
"""
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(ROOT))
from _start import ome_sample
import os as _os  # noqa: E402
import tempfile as _tempfile  # noqa: E402
if not _os.environ.get("DIVA_DATA"):               # never the person's own data (Documents/DIVA)
    _os.environ["DIVA_DATA"] = _tempfile.mkdtemp(prefix="diva_mag_")

from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication([])
from workbench import slides as wsi  # noqa: E402
from workbench.app import MainWindow  # noqa: E402

FAILS = 0


def check(ok, what, detail=""):
    global FAILS
    print(f"{'PASS' if ok else 'FAIL'} {what} {detail}".rstrip(), flush=True)
    FAILS += not ok


# name: (magnification, where from)
WANT = {
    "CMU-1-Small-Region.svs": (20, "file"), "CMU-1.svs": (20, "file"), "CMU-3.svs": (20, "file"),
    "JP2K-33003-1.svs": (40, "file"),
    "JP2K-33003-1-v2": (40, "file"),            # DICOM ObjectiveLensPower (OpenSlide doesn't pass it on)
    "3DHISTECH-1": (82, "pixel size"),          # 0.1213 um/px: 3DHISTECH's "82x"
    "Hamamatsu-2": (44, "pixel size"),
    "Leica-4": (10, "file, resampled"),         # says 40x, pixels are 1.05 um (a 40x scan shrunk 4x)
    ome_sample(1): (20, "file"), ome_sample(2): (40, "file"),
    "CMU-1-Saved-1_2.mrxs": (20, "file"), "CMU-1.ndpi": (20, "file"), "Hamamatsu-2.ndpi": (40, "file"),
    "Leica-1.scn": (20, "file"), "Philips-1.tiff": (44, "pixel size"),
    "CMU-1.tiff": (20, "default"),              # no real pixel size in the file
}
seen = set()
for g, _ in wsi.SAMPLE_GROUPS:
    for s in wsi.scan_folder(wsi.SAMPLE_DIR / g):
        if s.name not in WANT:
            continue
        s.open()
        seen.add(s.name)
        mag, src = WANT[s.name]
        check(s.base_mag == mag and s.mag_source == src, f"{s.name}: {mag}x from {src}",
              f"got {s.base_mag:g}x from {s.mag_source}")
        text = s.magnification_text()
        want_text = (f"{mag}×" if src == "file" else
                     f"resampled from a {s.recorded_mag:g}× scan" if src == "file, resampled" else "")
        check(text == want_text, f"{s.name}: bottom row shows the magnification only when the file records it",
              repr(text))
        if s.mpp:
            # the same magnification shows tissue at the same size: um per screen point at 40x close to 0.25
            um = s.mpp * s.base_mag / 40
            check(abs(um / 0.25 - 1) < 0.15, f"{s.name}: at 40x one screen point is ~0.25 um", f"{um:.3f} um")
check(seen == set(WANT), "every sample slide checked", sorted(set(WANT) - seen))

info = MainWindow.slide_info
for name, has, lacks in (("3DHISTECH-1", "0.121 µm/px", "×"), ("Leica-4", "1.051 µm/px     resampled from a 40× scan", "10×"),
                         ("CMU-1.svs", "0.499 µm/px     20×", "~"), ("CMU-1.tiff", "pixel size unknown", "×")):
    s = next(x for g, _ in wsi.SAMPLE_GROUPS for x in wsi.scan_folder(wsi.SAMPLE_DIR / g) if x.name == name)
    s.open()
    text = info(s).replace(f"{s.width:,} × {s.height:,}", "")       # the size in pixels has a × too
    check(has in text and lacks not in text, f"{name}: bottom row shows '{has}', no '{lacks}'", info(s))

print("DONE", "all passed" if not FAILS else f"{FAILS} failed")
sys.exit(1 if FAILS else 0)
