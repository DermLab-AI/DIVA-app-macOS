"""Deleting a slide in two steps, in the running app (its own data folder, copies of a small sample slide with
annotations, cells, an analysis run, a result picture, a label, an alignment, an export, embeddings and a thumbnail).
Step one, Move to Trash, keeps all of it and Restore brings it back as it was (its alignment hidden meanwhile); a file
that is in the Trash comes in as a new slide when added. Step two, deleting from the Trash, asks first, waits for jobs
using the slide, and removes all of it from the database and from memory, leaving the other slide's data alone; adding
the file again is a fresh slide with a new ID, also after a restart. The image files are never touched.
argv: project root, output folder."""
import os
import shutil
import sys
import tempfile
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
os.environ["DIVA_DATA"] = data = tempfile.mkdtemp(prefix="diva_trash_")
import numpy as np  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from workbench import annotations as A, exports, library as L, slides as wsi, theme  # noqa: E402
from workbench.app import MainWindow  # noqa: E402
from leave import leave  # noqa: E402

app = QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1600, 960); win.show(); QTest.qWaitForWindowExposed(win); QTest.qWait(300)
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


sample = next((root / "data" / "sample-slides").rglob("CMU-1-Small-Region.svs"))
files = Path(tempfile.mkdtemp(prefix="diva_trash_files_"))
a_file, b_file = files / "doomed.svs", files / "keeper.svs"
shutil.copy(sample, a_file); shutil.copy(sample, b_file)

lib, db, store = win.library, win.slides, win._store
folder = lib.roots[0]
(a, b), _c, _s = lib.add_files(folder, [a_file, b_file])
store.flush()
asked = []
answer = [True]
db.confirm = lambda title, text: (asked.append(text), answer[0])[1]


def give(slide):
    """Everything DIVA can keep about a slide."""
    k = slide.anno_key
    win.open_slide(slide); QTest.qWait(400)
    win.annotation_doc(slide).add(A.rectangle(100, 100, 400, 300), "rectangle")
    win.save_annotations(); store.flush()
    win.close_slide(slide); QTest.qWait(50)
    mid = win.feature_store.add_map(k, None, np.zeros((4, 4, 4), np.uint8), 8.0)
    run = win.run_store.start(k, "nuclei", "Nuclei", {})
    win.run_store.finish(run["id"], summary={"n": 1}, objects={"cx": np.array([5.0]), "cy": np.array([6.0])}, map_id=mid)
    win.slide_labels.set([k], "Response", "responder")
    store.submit([("INSERT INTO cell_sets (slide, name, n, created) VALUES (?, 'Cells', 1, 0)", (k,)),
                  ("INSERT INTO cell_areas (set_id, area, n, data) SELECT max(id), 0, 1, x'00' FROM cell_sets", ())])
    d = Path(data) / "embeddings" / "test-model" / "1um"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{k}.f16").write_bytes(b"x"); (d / f"{k}.npz").write_bytes(b"x")
    exports.record("Run CSV", "a run", [files / f"{slide.name}.csv"], [slide.name])
    store.flush()


def has(k):
    """How many rows of each kind the database holds under a slide's key."""
    store.flush()
    q = lambda sql: store.db.execute(sql, (k,)).fetchone()[0]      # noqa: E731
    return {t: q(f"SELECT count(*) FROM {t} WHERE slide=?") for t in
            ("annotations", "layers", "cell_sets", "feature_maps", "analysis_runs", "slide_labels")} | {
        "slides": q("SELECT count(*) FROM slides WHERE key=?")}


def emb(k):
    return (Path(data) / "embeddings" / "test-model" / "1um" / f"{k}.f16").exists()


def total(table):
    return store.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


give(a); give(b)
ka, kb, ida = a.anno_key, b.anno_key, a.lib_id
al = win.align.store.start([{"key": ka, "name": a.name, "path": str(a.path)},
                            {"key": kb, "name": b.name, "path": str(b.path)}], {})
win.align.store.finish(al["id"], {"total": 1}, b"warp")
store.flush()
a.load_previews(full=False); wsi.thumb_cache_put(a)
thumb = wsi._thumb_dir() / f"{wsi._thumb_key(a)}.jpg"
full_a, full_b = has(ka), has(kb)
check("(both slides have annotations, cells, results, a run, a label)", all(full_a.values()) and all(full_b.values()), full_a)
check("(they are aligned, and one has a cached thumbnail)", win.align.store.for_slide(kb) and thumb.exists())

# ---- step one: the Trash
db.trash_slides([a])
check("Move to Trash doesn't ask", not asked and a in lib.trash["slides"])
check("... out of the library's folders", a not in lib.all_slides())
check("... and everything about it is kept", has(ka) == full_a and emb(ka) and thumb.exists(), has(ka))
check("... its alignment isn't offered while it is in there", not win.align.store.for_slide(kb))
check("... its runs aren't listed", not [r for r in win.review.log_rows() if r[1] == "doomed.svs"])

fresh, copies, _s = lib.add_files(folder, [a_file])
store.flush()
check("adding the file while it is in the Trash gives a new slide, not a copy", len(fresh) == 1 and not copies
      and fresh[0].anno_key != ka)
check("... with nothing on it", not any(has(fresh[0].anno_key).values()), has(fresh[0].anno_key))
check("... and the one in the Trash is still there", a in lib.trash["slides"] and has(ka) == full_a)
lib.trash_slides(fresh); lib.delete_slides(fresh); store.flush()

db.restore_slides([a])
check("Restore brings it back with everything", a in lib.all_slides() and has(ka) == full_a)
check("... its alignment too", win.align.store.for_slide(kb))

# ---- step two: from the Trash
db.trash_slides([a])
answer[0] = False; asked.clear()
check("deleting from the Trash asks first", db.delete_slides([a]) is False and len(asked) == 1)
check("... saying what goes and that the file stays", "annotations, cells, results, labels and alignments" in asked[0]
      and "stays on your disk" in asked[0], asked)
check("... Cancel changes nothing", a in lib.trash["slides"] and has(ka) == full_a)

answer[0] = True; asked.clear()
real_busy = db.busy_slides
db.busy_slides = lambda: {"doomed.svs"}
check("a slide with a job running or queued waits", db.delete_slides([a]) is False and not asked
      and a in lib.trash["slides"])
db.busy_slides = real_busy

check("Delete permanently", db.delete_slides([a]) is True)
check("... nothing about it is left in the database", not any(has(ka).values()), has(ka))
check("... its entry neither", store.db.execute("SELECT count(*) FROM library_slides WHERE id=?", (ida,)).fetchone()[0] == 0)
check("... nor its cells' data or its run's objects", total("cell_areas") == 1 and total("analysis_objects") == 1,
      (total("cell_areas"), total("analysis_objects")))
check("... nor the alignment it was in", total("alignments") == 0 and total("alignment_data") == 0)
check("... nor its line in the exports log", [r["slides"] for r in exports.LOG.rows()] == [["keeper.svs"]]
      and total("exports") == 1, [r["slides"] for r in exports.LOG.rows()])
check("... its embeddings and thumbnail are gone", not emb(ka) and not thumb.exists())
check("... and nothing in memory remembers it", not win.run_store.for_slide(ka, done=False)
      and not win.slide_labels.value(ka, "Response") and not win.align.store.for_slide(kb))
check("the other slide's data is untouched", has(kb) == full_b and emb(kb), has(kb))
check("the image file is untouched", a_file.exists() and a_file.stat().st_size == sample.stat().st_size)

# ---- adding it again
(again,), copies, _s = lib.add_files(folder, [a_file])
store.flush()
check("adding it again is a fresh slide: new ID, nothing on it", not copies and again.lib_id > ida
      and not any(has(again.anno_key).values()), (ida, again.lib_id))

# the newest entry deleted, then a restart: its ID must not come back
last = again.lib_id
lib.trash_slides([again]); lib.delete_slides([again]); store.flush()
reopened = L.Library(store, roots=[])
check("after a restart, a deleted slide's ID is not handed out again", reopened._next_slide > last,
      (last, reopened._next_slide))

for name, ok, info in res:
    print(("PASS " if ok else "FAIL ") + name + ("" if ok or info == "" else f"  [{info}]"))
sys.stdout.flush()
win.close()
leave(0 if all(ok for _n, ok, _i in res) else 1)
