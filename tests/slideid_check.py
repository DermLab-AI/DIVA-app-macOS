"""Slide IDs in the database, basics only, without the window: an older database (things filed under path keys) is
converted once to the slide entries' sequential IDs (a full copy kept first): annotations, layers, cells, results,
a model's training slides, embeddings files; results of a permanently deleted entry that shared its path with a later
one are left out; new and copied entries get the next IDs; deleting a slide for good removes its results and
embeddings too. argv: project root."""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
tmp = Path(tempfile.mkdtemp(prefix="diva_slideid_"))
os.environ["DIVA_DATA"] = str(tmp)
import numpy as np  # noqa: E402

from workbench import annotations as anno, cells as C, features, library as L, tissue_model as tm  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


root = Path(sys.argv[1])
svs = next((root / "data" / "sample-slides").rglob("CMU-1-Small-Region.svs"))
old = anno.AnnotationStore.slide_key(svs)                     # the path key older databases used

# ---- an older database: one live entry (id 2) and a permanently deleted one (id 1) for the same file
st = anno.AnnotationStore(anno.database_path())
db = st.db
db.executescript(L.SCHEMA)
features.FeatureStore(st)
C.CellStore(st)
tm.ModelStore(st)
t_old, t_new = time.time() - 1000, time.time() - 100
db.execute("INSERT INTO library_folders (id, parent, name, added) VALUES (1, NULL, 'Old', 0)")
db.execute("INSERT INTO library_slides (id, folder, path, name, anno_key, added, deleted) VALUES (1,1,?,?,?,?,1)",
           (str(svs), svs.name, old, t_old))
db.execute("INSERT INTO library_slides (id, folder, path, name, anno_key, added) VALUES (2,1,?,?,?,?)",
           (str(svs), svs.name, old, t_new))
db.execute("INSERT OR REPLACE INTO meta VALUES ('library_seeded', 1)")
db.execute("INSERT INTO slides (key, path, name, width, height, mpp) VALUES (?,?,?,1,1,0.5)", (old, str(svs), svs.name))
db.execute("INSERT INTO layers (id, slide, name, color, shown, position) VALUES (7, ?, 'Tumor', '#e0524f', 1, 0)", (old,))
db.execute("INSERT INTO annotations (id, slide, layer_id, positive, kind, geom) VALUES (9, ?, 7, 1, 'polygon', NULL)", (old,))
for mid, created in ((1, t_old + 1), (2, t_new + 1)):         # one result before entry 2 was added, one after
    db.execute("INSERT INTO feature_maps (id, slide, created, px, w, h, image) VALUES (?,?,?,1,1,1,NULL)",
               (mid, old, created))
db.execute("INSERT INTO tissue_models (id, name, params) VALUES (1, 'm', ?)", (json.dumps({"slides": [old]}),))
ed = features.emb_dir(1.0)
ed.mkdir(parents=True, exist_ok=True)
for ext in (".f16", ".npz"):
    (ed / (features._safe(old) + ext)).write_bytes(b"x")

lib = L.Library(st)
new = L.slide_id(2)
one = lambda q, *a: db.execute(q, a).fetchone()  # noqa: E731
check("converted: the entry's key is its ID", one("SELECT anno_key FROM library_slides WHERE id=2")[0] == "2"
      and one("SELECT anno_key FROM library_slides WHERE id=1")[0] == "1")
check("... annotations, layers and the slide row filed under it", one("SELECT slide FROM layers WHERE id=7")[0] == new
      and one("SELECT slide FROM annotations WHERE id=9")[0] == new and one("SELECT 1 FROM slides WHERE key=?", new))
check("... the later entry's result kept, the deleted entry's earlier result left out",
      one("SELECT slide, deleted_version FROM feature_maps WHERE id=2") == (new, None)
      and one("SELECT deleted_version FROM feature_maps WHERE id=1")[0] is not None)
check("... the model's training slides", json.loads(one("SELECT params FROM tissue_models WHERE id=1")[0])["slides"]
      == [new])
check("... the embeddings files renamed", (ed / "2.f16").exists() and (ed / "2.npz").exists()
      and not (ed / (features._safe(old) + ".f16")).exists())
check("... a full copy kept first", (tmp / "annotations.before-slide-ids.sqlite").exists())
s2 = next(s for s in lib.all_slides() if s.lib_id == 2)
check("the library entry carries it", s2.anno_key == new)

# ---- new and copied entries: the next IDs
node = lib.new_folder(None, "New")
other = next((root / "data" / "sample-slides").rglob("JP2K-33003-1.svs"))
added, _c, _s = lib.add_files(node, [str(other)])
cp = lib.copy_slides([s2], node)[0]
check("a new entry and a copy get the next IDs, in order", [added[0].anno_key, cp.anno_key] == ["3", "4"],
      [added[0].anno_key, cp.anno_key])

# ---- deleting for good: results and embeddings go too
st.flush()
lib.trash_slides([s2])
lib.delete_slides([s2])
st.flush()
check("deleted for good: its results and embeddings go too",
      one("SELECT id FROM feature_maps WHERE id=2") is None and not (ed / "2.f16").exists())
v = one("SELECT value FROM meta WHERE key='version'")[0]
L.migrate_slide_ids(st)
check("the conversion runs once only", one("SELECT value FROM meta WHERE key='version'")[0] == v)
st.close()

ok = sum(r[1] for r in res)
for name, good, info in res:
    print(("PASS " if good else "FAIL ") + name + (f"  [{info}]" if info != "" and not good else ""))
print(f"{ok}/{len(res)} passed")
