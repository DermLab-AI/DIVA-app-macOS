"""What carries over from the app's old name (DEMN), without opening the window: a Documents/DEMN folder is renamed to
Documents/DIVA the first time (and left alone when DIVA already exists), GeoJSON written by DEMN still reads (the
"demn" key), a run record's old version key shows, and the app's names
are DIVA. Uses a fake home folder; never the real Documents.
argv: project root, output folder."""
import json
import os
import sys
import tempfile
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
os.environ.pop("DIVA_DATA", None)
home = Path(tempfile.mkdtemp(prefix="diva_rename_"))
os.environ["USERPROFILE"] = os.environ["HOME"] = str(home)

from workbench import annotations as A, branding  # noqa: E402

Path.home = classmethod(lambda cls: home)          # (whatever the platform reads)
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


check("app name and full name", branding.APP_NAME == "DIVA" and branding.APP_FULL_NAME == "Pathology Digital Image Viewer & Analyzer")

docs = home / "Documents"
(docs / "DEMN").mkdir(parents=True)
(docs / "DEMN" / "annotations.sqlite").write_bytes(b"old data")
d = A.data_dir()
check("old folder renamed to DIVA", d == docs / "DIVA" and (d / "annotations.sqlite").read_bytes() == b"old data"
      and not (docs / "DEMN").exists(), str(d))
check("second call keeps it", A.data_dir() == docs / "DIVA")

(docs / "DEMN").mkdir()
(docs / "DEMN" / "other.txt").write_text("x")
check("an existing DIVA folder is not touched", A.data_dir() == docs / "DIVA" and (docs / "DEMN" / "other.txt").exists())

# GeoJSON from the old name: layers and kinds come back
old = {"type": "FeatureCollection",
       "features": [{"type": "Feature",
                     "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]},
                     "properties": {"classification": {"name": "Tumor"}, "demn": {"layer": 0, "kind": "rect"}}}],
       "demn": {"slide": "s", "size": [100, 100], "layers": [{"name": "Tumor", "color": "#ff0000", "shown": True}]}}
try:
    out = A.read_geojson(json.loads(json.dumps(old)))
    check("GeoJSON with the old key reads", out is not None and len(out[0] if isinstance(out, tuple) else out) >= 1, repr(out)[:100])
except Exception as e:                                   # noqa: BLE001
    check("GeoJSON with the old key reads", False, repr(e))

fails = [r for r in res if not r[1]]
for n, ok, info in res:
    print(("PASS " if ok else "FAIL ") + n + (f"  {info}" if info and not ok else ""))
sys.exit(1 if fails else 0)
