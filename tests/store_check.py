"""Step 1 validation: SQLite + WKB store, versions, soft deletes, concurrent reader, export, masks, patch table.
argv: project root. Uses a temporary DIVA_DATA folder."""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

root = sys.argv[1]
sys.path.insert(0, root)
tmp = Path(tempfile.mkdtemp(prefix="diva_store_"))
os.environ["DIVA_DATA"] = str(tmp)
import numpy as np
import shapely
from workbench import annotations as A
A.START_LAYERS = (("Tumor", "#e0524f"), ("Stroma", "#66bb6a"), ("Necrosis", "#f0a030"))   # written for slides that started with these

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def rows(db, sql, *a):
    return db.execute(sql, a).fetchall()


store = A.AnnotationStore(A.database_path())


def save(st, d):
    """Queue a save and wait for the writer; returns the version on disk."""
    st.save(d)
    st.flush()
    return st.version()


check("WAL mode is on", rows(store.db, "PRAGMA journal_mode")[0][0].lower() == "wal")
slide = tmp / "a" / "CMU-1.svs"
doc = store.load(slide, 0.5, "CMU-1.svs", (46000, 32914))
check("new slide: default layers, nothing saved", [l.name for l in doc.layers] == ["Tumor", "Stroma", "Necrosis"]
      and doc.count() == 0 and store.version() == 0)
check("saving an untouched document writes nothing", store.save(doc) is False and save(store, doc) == 0)

# ---- add, save, exact round trip
doc.add(A.ellipse(5000, 5000, 2000, 2000), "ellipse")
doc.cut(0, A.ellipse(5000, 5000, 800, 800))          # a ring: one shape with a hole
outer = doc.layers[0].annos[0]
inner = doc.add(A.ellipse(9000, 5000, 800, 800), "ellipse")
rect = doc.add(A.rectangle(9000, 1000, 12000, 3000), "rectangle", layer=1)
v1 = save(store, doc)
check("first save -> version 1, ids assigned", v1 == 1 and all(a.id for a in (outer, inner, rect)), v1)
again = A.AnnotationStore(A.database_path()).load(slide, 0.5, "CMU-1.svs", (46000, 32914))
check("reload: same layers and shapes", [(l.name, [a.kind for a in l.annos]) for l in again.layers] ==
      [(l.name, [a.kind for a in l.annos]) for l in doc.layers])
check("WKB round trip is exact (no rounding)", all(shapely.equals_exact(a.geom, b.geom, 0) for la, lb in
      zip(doc.layers, again.layers) for a, b in zip(la.annos, lb.annos)))
check("reloaded ring keeps its hole", len(again.layers[0].annos[0].geom.interiors) == 1)
check("slide size and pixel size recorded", rows(store.db, "SELECT width, height, mpp FROM slides")[0] == (46000, 32914, 0.5))

# ---- edits: reshape, move, rename, delete, layer delete
inner = doc.edit_shapes(0, [inner], lambda g: shapely.affinity.translate(g, 100, 0), "move")[0]
v2 = save(store, doc)
ch = store.changes_since(v1)
check("reshaped: new version, reported as changed", v2 == 2 and [r[0] for r in ch["changed"]] == [inner.id]
      and ch["deleted"] == [], ch)
doc.layers[0].annos.remove(inner)
doc.layers[2].annos.append(inner)
doc.layers[1].name = "Stroma (edited)"
doc.changed()
v3 = save(store, doc)
lay_of = rows(store.db, "SELECT layer_id FROM annotations WHERE id=?", inner.id)[0][0]
check("move to another layer saved", lay_of == doc.layers[2].id)
check("layer rename saved", rows(store.db, "SELECT name FROM layers WHERE id=?", doc.layers[1].id)[0][0] == "Stroma (edited)")
doc.layers[1].annos.remove(rect)
doc.changed()
v4 = save(store, doc)
r = rows(store.db, "SELECT deleted_version, geom IS NOT NULL FROM annotations WHERE id=?", rect.id)[0]
check("delete is a soft delete (row kept, marked)", r == (v4, 1), r)
check("live() leaves deleted rows out", rect.id not in [x[0] for x in store.live(doc.slide_key)])
ch = store.changes_since(v3)
check("changes_since reports the deletion", ch["deleted"] == [rect.id] and ch["changed"] == [] and ch["version"] == v4, ch)
gone = doc.layers.pop(2)
doc.active = 0
doc.changed()
v5 = save(store, doc)
check("deleting a layer soft-deletes it and its annotations",
      rows(store.db, "SELECT deleted_version FROM layers WHERE id=?", gone.id)[0][0] == v5 and
      rows(store.db, "SELECT deleted_version FROM annotations WHERE id=?", inner.id)[0][0] == v5)
re = A.AnnotationStore(A.database_path()).load(slide, 0.5)
check("reload after layer delete: 2 layers, deleted one stays gone", [l.name for l in re.layers] == ["Tumor", "Stroma (edited)"])

# ---- keys, read-only, failed save
k1, k2 = A.AnnotationStore.slide_key(tmp / "a" / "x.svs"), A.AnnotationStore.slide_key(tmp / "b" / "x.svs")
check("same file name in two folders: different keys", k1 != k2 and k1.startswith("x.svs#"), (k1, k2))
ro = A.AnnotationStore(A.database_path(), readonly=True)
try:
    ro.save(doc)
    check("read-only store refuses to save", False)
except RuntimeError:
    check("read-only store refuses to save", True)
try:
    ro.db.execute("UPDATE meta SET value=0")
    check("read-only connection can't write", False)
except Exception:
    check("read-only connection can't write", True)
ro.close()
before = store.version()
newa = doc.add(A.rectangle(100, 100, 400, 400), "rectangle")
store._fail_next = True                          # the next transaction fails as if the disk had
queued = store.save(doc)
newb = doc.add(A.rectangle(500, 100, 800, 400), "rectangle")
store.save(doc)                                  # queued behind the failing one: must be dropped, then resent
store.flush()
check("a failed write: version unchanged, error kept", queued and store.failed() is not None and store.version() == before,
      store.failed())
try:
    store.save(doc)
    check("saving is refused until recover()", False)
except A.SaveError:
    check("saving is refused until recover()", True)
err = store.recover()
check("recover(): documents unsaved again, unsaved rows lose their ids",
      err is not None and doc.dirty and newa.id is None and newb.id is None and store.failed() is None)
after = save(store, doc)
ids = [r[0] for r in store.live(doc.slide_key)]
check("the next save writes everything since the last good one", after == before + 1 and newa.id in ids and newb.id in ids)
check("no duplicate rows after the retry",
      len(ids) == len(set(ids)) == doc.count() and rows(store.db, "SELECT count(*) FROM annotations WHERE id IN (?,?)",
                                                         newa.id, newb.id)[0][0] == 2)

# ---- a second process reads while this one writes
reader_py = tmp / "reader.py"
reader_py.write_text(f'''
import sys, time, json
sys.path.insert(0, {root!r})
from workbench import annotations as A
s = A.AnnotationStore(A.database_path(), readonly=True)
key = sys.argv[1]; base_v, base_n = int(sys.argv[2]), int(sys.argv[3])
reads = bad = errors = 0; seen = set(); t_end = time.time() + 4
while time.time() < t_end:
    try:
        with s.snapshot():
            v = s.version(); n = len(s.live(key))
        reads += 1; seen.add(v)
        if n != base_n + (v - base_v):            # the writer adds exactly one annotation per version
            bad += 1
    except Exception as e:
        errors += 1
print(json.dumps({{"reads": reads, "bad": bad, "errors": errors, "versions": len(seen)}}))
''', encoding="utf-8")
base_v, base_n = store.version(), len(store.live(doc.slide_key))
proc = subprocess.Popen([sys.executable, str(reader_py), doc.slide_key, str(base_v), str(base_n)],
                        stdout=subprocess.PIPE, text=True, env=dict(os.environ))
time.sleep(0.8)
save_ms = []
t_end = time.time() + 2.5
i = 0
while time.time() < t_end:
    doc.add(A.ellipse(20000 + 37 * i, 20000, 300, 200), "ellipse")
    t0 = time.perf_counter()
    store.save(doc)                                      # what the interface thread pays
    save_ms.append((time.perf_counter() - t0) * 1000)
    store.flush()                                        # one version per save, as the reader expects
    i += 1
out, _ = proc.communicate(timeout=30)
rep = json.loads(out.strip().splitlines()[-1])
check("concurrent reader: many reads, no errors, always a consistent snapshot",
      rep["reads"] > 50 and rep["errors"] == 0 and rep["bad"] == 0 and rep["versions"] > 10, rep)
save_ms.sort()
wal_kb = Path(str(A.database_path()) + "-wal").stat().st_size // 1024
check("interface never waits for the disk (each save() call < 20 ms)", save_ms[-1] < 20,
      f"{len(save_ms)} saves, median {save_ms[len(save_ms) // 2]:.1f} ms, worst {save_ms[-1]:.1f} ms, log {wal_kb} KB")
store.close()
wal = Path(str(A.database_path()) + "-wal")
check("closing folds the log into the database", not wal.exists() or wal.stat().st_size == 0,
      wal.stat().st_size if wal.exists() else "gone")
re2 = A.AnnotationStore(A.database_path())
check("reopened after close: every save is there", len(re2.live(doc.slide_key)) == doc.count())
re2.close()

# ---- speed: 300 shapes
s2 = A.AnnotationStore(tmp / "speed.sqlite")
d2 = s2.load(tmp / "speed.svs", 0.5)
import random
random.seed(1)
for i in range(300):
    d2.add(A.ellipse(random.uniform(0, 4e4), random.uniform(0, 3e4), random.uniform(300, 2000), random.uniform(300, 2000)),
           "ellipse", layer=i % 3)
t0 = time.perf_counter(); s2.save(d2); t_save = (time.perf_counter() - t0) * 1000
t0 = time.perf_counter(); s2.flush(); t_write = (time.perf_counter() - t0) * 1000
t0 = time.perf_counter(); d3 = A.AnnotationStore(tmp / "speed.sqlite").load(tmp / "speed.svs", 0.5); t_load = (time.perf_counter() - t0) * 1000
check("300 shapes: save (interface part), write (background) and load fast", t_save < 30 and t_load < 60,
      f"save {t_save:.1f} ms, written {t_write:.1f} ms later, load {t_load:.1f} ms")
d2.layers[0].annos[0].geom = shapely.affinity.translate(d2.layers[0].annos[0].geom, 50, 0)
d2.changed()
t0 = time.perf_counter(); s2.save(d2); t_small = (time.perf_counter() - t0) * 1000
check("one edit among 300: small save", t_small < 15, f"{t_small:.1f} ms")
s2.close()

# ---- GeoJSON export round trip
gj = d2.to_geojson()
back = A.AnnotationDoc()
back.from_geojson(json.loads(json.dumps(gj)))
check("GeoJSON export reads back with the same areas",
      [round(l.area()) for l in back.layers] == [round(l.area()) for l in d2.layers])

# ---- older annotations' negative shapes: cut into their layer's shapes when the database is opened
mig = tmp / "legacy.sqlite"
s4 = A.AnnotationStore(mig)
d4 = s4.load(tmp / "legacy.svs", 0.5, "legacy.svs", (20000, 20000))
big = d4.add(A.ellipse(5000, 5000, 2000, 2000), "ellipse")
hole = d4.add(A.ellipse(5000, 5000, 800, 800), "ellipse")
apart = d4.add(A.rectangle(9000, 9000, 9500, 9500), "rectangle")
whole = d4.add(A.rectangle(12000, 12000, 12400, 12400), "rectangle", layer=1)
eater = d4.add(A.rectangle(11900, 11900, 12500, 12500), "rectangle", layer=1)
s4.save(d4); s4.flush(); s4.close()
import sqlite3
con = sqlite3.connect(str(mig))
con.execute("UPDATE annotations SET positive=0 WHERE id IN (?, ?)", (hole.id, eater.id))   # as an older DIVA saved them
con.execute("UPDATE meta SET value=1 WHERE key='schema'")
con.commit(); con.close()
want0 = A.ellipse(5000, 5000, 2000, 2000).difference(A.ellipse(5000, 5000, 800, 800)).area
s5 = A.AnnotationStore(mig)
live = {r[0]: r for r in s5.live()}
check("opening an older database: its negative shapes are gone, cut into their layer's shapes",
      hole.id not in live and eater.id not in live and big.id in live and len(live[big.id][4].interiors) == 1
      and abs(live[big.id][4].area - want0) < 1e-6 * want0, sorted(live))
check("... shapes they didn't touch unchanged, ones they covered completely removed",
      apart.id in live and shapely.equals_exact(live[apart.id][4], apart.geom, 0) and whole.id not in live)
check("... after a full copy of the database is kept beside it",
      (tmp / "legacy.before-negatives.sqlite").exists()
      and sqlite3.connect(str(tmp / "legacy.before-negatives.sqlite")).execute(
          "SELECT count(*) FROM annotations WHERE positive=0 AND deleted_version IS NULL").fetchone()[0] == 2)
check("... as one new dataset version, schema 2",
      s5.version() == 2 and rows(s5.db, "SELECT value FROM meta WHERE key='schema'")[0][0] == 2, s5.version())
d5 = s5.load(tmp / "legacy.svs", 0.5)
check("... and the layers cover what they did (shapes minus negatives)",
      abs(d5.layers[0].area() - (want0 + apart.geom.area)) < 1e-6 * want0 and d5.layers[1].area() == 0)
s5.close()
s6 = A.AnnotationStore(mig)
check("... once only (opening again changes nothing)", s6.version() == 2)
s6.close()
oldjson = {"type": "FeatureCollection", "features": [
    {"type": "Feature", "geometry": shapely.geometry.mapping(A.ellipse(0, 0, 100, 100)),
     "properties": {"classification": {"name": "Tumor"}, "diva": {"layer": 0, "positive": True, "kind": "ellipse"}}},
    {"type": "Feature", "geometry": shapely.geometry.mapping(A.ellipse(0, 0, 40, 40)),
     "properties": {"classification": {"name": "Tumor"}, "diva": {"layer": 0, "positive": False, "kind": "ellipse"}}}]}
gd = A.AnnotationDoc()
gd.from_geojson(oldjson)
check("an older DIVA GeoJSON export: its negative shapes become holes too",
      len(gd.layers[0].annos) == 1 and len(gd.layers[0].annos[0].geom.interiors) == 1)

# ---- masks (a fresh ring: the document above was edited)
md = A.AnnotationDoc()
md.add(A.ellipse(5000, 5000, 2000, 2000), "ellipse")
md.cut(0, A.ellipse(5000, 5000, 800, 800))
lm = A.label_map(md.layers, 2000, 2000, 6000, 6000, 20)
c = lm.shape[0] // 2
check("label map: band = 1, hole and outside = IGNORE (255)", lm[c, c] == A.IGNORE and lm[c, int(c * 0.35)] == 1
      and lm[0, 0] == A.IGNORE, (lm[c, c], lm[c, int(c * 0.35)], lm[0, 0]))
lm0 = A.label_map(md.layers, 2000, 2000, 6000, 6000, 20, unlabelled=0)
check("unlabeled=0 makes unannotated pixels background", lm0[0, 0] == 0 and lm0[c, int(c * 0.35)] == 1)
check("µm/px -> downsample", A.downsample_for(0.25, 1.0) == 4.0 and A.downsample_for(0.5, 2.0) == 4.0
      and A.downsample_for(None, 1.0) == 1.0)

# ---- patch table vs exact coverage
W, H = 46000, 32914
t0 = time.perf_counter()
pt = A.patch_table(d2.layers, W, H, patch=256, downsample=2, min_coverage=0.5)
t_pt = (time.perf_counter() - t0) * 1000
check("patch table for a whole slide is quick", t_pt < 300, f"{t_pt:.0f} ms, {len(pt['x'])} patches")
regions = [l.region() for l in d2.layers]
# exact coverage, "later layer wins", for a sample of patches
exact_err = []
rng = np.random.default_rng(0)
for i in rng.choice(len(pt["x"]), size=min(60, len(pt["x"])), replace=False):
    x, y = int(pt["x"][i]), int(pt["y"][i])
    b = shapely.box(x, y, x + 512, y + 512)
    covered = shapely.Polygon()
    ex = []
    for g in reversed(regions):                          # later layers first, then earlier ones under them
        part = g.intersection(b).difference(covered)
        ex.append(part.area / 512 ** 2)
        covered = covered.union(g.intersection(b))
    ex = ex[::-1]
    exact_err.append(np.abs(np.array(ex) - pt["coverage"][i]).max())
check("patch coverage within 0.1 of exact geometry", max(exact_err) < 0.1,
      f"mean {np.mean(exact_err):.3f}, worst {max(exact_err):.3f}")
check("patch labels = layer covering most", np.array_equal(pt["label"], pt["coverage"].argmax(1) + 1)
      and pt["coverage"].max(1).min() >= 0.5)
mm = A.downsample_for(0.5, 1.0)
pt2 = A.patch_table(d2.layers, W, H, patch=224, downsample=mm)
check("patch table at a chosen µm/px", len(pt2["x"]) > 0 and int(pt2["x"][1] - pt2["x"][0]) % 448 == 0 if len(pt2["x"]) > 1 else True)

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info != "" else ""))
print(f"{sum(ok for _, ok, _ in res)} pass, {sum(not ok for _, ok, _ in res)} fail")
