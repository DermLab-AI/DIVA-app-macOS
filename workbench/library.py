"""The slide library: folders and slide entries, saved in DIVA's database (the same SQLite file as the
annotations, see annotations.AnnotationStore).

The library is virtual. A slide entry points at an image file wherever it is on disk; folders are only
lists of entries. Adding, moving, copying or deleting entries never touches the files.

- A slide can be in several folders: each extra one is a copy, named "... (copy)", "... (copy 2)", with
  its own annotations (it starts with a snapshot of the original's, then they are independent).
- Every entry has a permanent ID: a number handed out in order (1, 2, 3, ...), never reused, a copy's too.
  Everything DIVA keeps about a slide (annotations, cells, analysis results, embeddings, the slides a tissue
  classifier learns from) is filed under that ID (`anno_key` holds its text form, `slide_id(entry id)`), never
  under the file's path or name, so moving, renaming or adding a file again can't mix slides up. Older databases
  filed things under a key made from the path; they are converted once (`migrate_slide_ids`, a full copy first).
- Deleting takes two steps. Deleting a slide moves it to the Trash, with everything DIVA keeps about it
  untouched, so it can be restored as it was. Deleting it from the Trash (or emptying the Trash) removes the
  entry and everything filed under it from the database (`purge_ops`), its embeddings and its thumbnail; the
  image file is never touched, and adding it again is a new slide. Deleting a folder removes the folder and its
  subfolders at once, and sends their slides to the Trash; restoring a slide whose folder is gone puts
  it in "Restored slides".

The folders are the same dicts the slide panel shows: {"name", "children", "slides", "added", "id"}.
`roots` is the list of top-level folders and `trash` the Trash's own folder dict. Every change is
written through the annotation store's writer thread (the interface never waits for the disk)."""
import time
from pathlib import Path

from . import annotations as anno
from . import slides as wsi

SCHEMA = """
CREATE TABLE IF NOT EXISTS library_folders (
    id INTEGER PRIMARY KEY, parent INTEGER, name TEXT, added REAL, deleted INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS library_slides (
    id INTEGER PRIMARY KEY, folder INTEGER, path TEXT, name TEXT, anno_key TEXT, copy_of INTEGER,
    added REAL, trashed REAL, deleted INTEGER DEFAULT 0);
"""
RESTORED = "Restored slides"


def slide_id(entry_id):
    """A slide entry's ID as DIVA files things under it (annotations, cells, results, embeddings)."""
    return str(int(entry_id))


def _tables(db):
    return {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def purge_ops(db, ids, keys, names):
    """The statements that take slide entries out of the database for good: the entries (`ids`), every row filed
    under their keys (`keys`), the alignments they are in, and their names (`names`: ones no other entry has) in
    the exports log and in saved models' and color profiles' lists of slides. `db` is only read."""
    import json
    tables = _tables(db)
    ops = [("PRAGMA secure_delete=ON", ())]              # freed space is overwritten, not left readable in the file
    for k in keys:
        if "cell_sets" in tables:
            ops += [("DELETE FROM cell_areas WHERE set_id IN (SELECT id FROM cell_sets WHERE slide=?)", (k,)),
                    ("DELETE FROM cell_sets WHERE slide=?", (k,))]
        if "analysis_runs" in tables:
            ops += [("DELETE FROM analysis_objects WHERE run IN (SELECT id FROM analysis_runs WHERE slide=?)", (k,)),
                    ("DELETE FROM analysis_runs WHERE slide=?", (k,))]
        for table in ("annotations", "layers", "feature_maps", "slide_labels"):
            if table in tables:
                ops.append((f"DELETE FROM {table} WHERE slide=?", (k,)))
        ops.append(("DELETE FROM slides WHERE key=?", (k,)))
    if "alignments" in tables:
        for aid, slides in db.execute("SELECT id, slides FROM alignments").fetchall():
            if any(s.get("key") in keys for s in json.loads(slides or "[]")):
                ops += [("DELETE FROM alignment_data WHERE id=?", (aid,)), ("DELETE FROM alignments WHERE id=?", (aid,))]
    if names and "exports" in tables:
        for eid, slides in db.execute("SELECT id, slides FROM exports").fetchall():
            had = json.loads(slides or "[]")
            kept = [n for n in had if n not in names]
            if had and not kept:
                ops.append(("DELETE FROM exports WHERE id=?", (eid,)))
            elif kept != had:
                ops.append(("UPDATE exports SET slides=? WHERE id=?", (json.dumps(kept), eid)))
    for table in ("pca_profiles", "embed_models"):
        if names and table in tables:
            for rid, params in db.execute(f"SELECT id, params FROM {table}").fetchall():
                p = json.loads(params or "{}")
                had = p.get("slides")
                if isinstance(had, list) and any(n in names for n in had if isinstance(n, str)):
                    p["slides"] = [n for n in had if not (isinstance(n, str) and n in names)]
                    ops.append((f"UPDATE {table} SET params=? WHERE id=?", (json.dumps(p), rid)))
    ops += [("DELETE FROM library_slides WHERE id=?", (i,)) for i in ids]
    return ops


def remove_thumbnail(slide):
    """A slide file's cached thumbnail (its picture and name, in DIVA's data folder)."""
    key = wsi._thumb_key(slide)
    if key is None:
        return
    for ext in (".jpg", ".json"):
        try:
            (wsi._thumb_dir() / f"{key}{ext}").unlink(missing_ok=True)
        except OSError:
            pass


def migrate_slide_ids(store):
    """Older databases: everything filed under a slide's path key is filed under its entry's ID instead, in one
    transaction, after a full copy of the database (annotations.before-slide-ids.sqlite); embeddings files are
    renamed. Where a permanently deleted entry and a later one shared a path key, the results and cells made before
    the later entry was added belonged to the deleted one, so they are marked deleted. Once only."""
    db = store.db
    if db.execute("SELECT value FROM meta WHERE key='slide_ids'").fetchone():
        return
    rows = db.execute("SELECT id, anno_key, added, deleted FROM library_slides ORDER BY id").fetchall()
    groups = {}
    for sid, key, added, deleted in rows:
        if key and key != slide_id(sid):
            groups.setdefault(key, []).append((sid, added or 0.0, deleted))
    if groups:
        backup = store.path.with_name(store.path.stem + ".before-slide-ids" + store.path.suffix)
        if not backup.exists():
            import sqlite3
            dst = sqlite3.connect(str(backup))
            try:
                db.backup(dst)
            finally:
                dst.close()
    tables = _tables(db)
    owner, later_added = {}, {}            # old key -> the entry that keeps its data; -> when that entry was added
    for key, g in groups.items():
        live = [r for r in g if not r[2]]
        pick = (live or g)[-1]
        owner[key] = slide_id(pick[0])
        if len(g) > 1:
            later_added[key] = pick[1]
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute("CREATE TEMP TABLE IF NOT EXISTS keymap (old TEXT PRIMARY KEY, new TEXT)")
        db.execute("DELETE FROM keymap")
        db.executemany("INSERT INTO keymap VALUES (?,?)", list(owner.items()))
        v = int(db.execute("SELECT value FROM meta WHERE key='version'").fetchone()[0]) + 1
        for key, t0 in later_added.items():        # a deleted entry's results and cells, not the later entry's
            for table in ("feature_maps", "cell_sets"):
                if table in tables:
                    db.execute(f"UPDATE {table} SET deleted_version=? WHERE slide=? AND created < ? "
                               "AND deleted_version IS NULL", (v, key, t0))
        for table, col in (("slides", "key"), ("layers", "slide"), ("annotations", "slide"), ("cell_sets", "slide"),
                           ("feature_maps", "slide")):
            if table in tables:
                db.execute(f"UPDATE {table} SET {col} = (SELECT new FROM keymap WHERE old = {table}.{col}) "
                           f"WHERE {col} IN (SELECT old FROM keymap)")
        for sid, _key, _a, _d in rows:             # every entry, deleted ones too, carries its own ID
            db.execute("UPDATE library_slides SET anno_key=? WHERE id=?", (slide_id(sid), sid))
        if "tissue_models" in tables:              # the slides each model learns from
            import json
            for mid, params in db.execute("SELECT id, params FROM tissue_models").fetchall():
                p = json.loads(params or "{}")
                if p.get("slides"):
                    p["slides"] = list(dict.fromkeys(owner.get(k, k) for k in p["slides"]))
                    db.execute("UPDATE tissue_models SET params=? WHERE id=?", (json.dumps(p), mid))
        db.execute("UPDATE meta SET value=? WHERE key='version'", (v,))
        db.execute("INSERT OR REPLACE INTO meta VALUES ('slide_ids', 1)")
        db.execute("DROP TABLE keymap")
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
    _rename_embeddings(owner)


def _emb_dirs():
    root = anno.data_dir() / "embeddings"
    return list(root.glob("*/*um")) if root.is_dir() else []


def _rename_embeddings(owner):
    """Embeddings files named after old path keys, renamed to the slide IDs (a cache: a file that can't be renamed
    is made again when needed)."""
    if not owner:
        return
    from .features import _safe
    for d in _emb_dirs():
        for old, new in owner.items():
            for ext in (".f16", ".npz"):
                src, dst = d / (_safe(old) + ext), d / (_safe(new) + ext)
                if src.exists() and not dst.exists():
                    try:
                        src.replace(dst)
                    except OSError:
                        pass


def remove_embeddings(key):
    """A slide's embeddings files at every scale (deleting a slide for good)."""
    from .features import _safe, release_maps
    release_maps()                                     # (Windows can't delete a mapped file)
    for d in _emb_dirs():
        for ext in (".f16", ".npz"):
            try:
                (d / (_safe(key) + ext)).unlink(missing_ok=True)
            except OSError:
                pass


class Library:
    def __init__(self, store, roots=None):
        """`store`: the open AnnotationStore. `roots`: the list to fill with the top-level folders (filled in
        place, so code holding the list sees the library)."""
        self.store = store
        self.roots = roots if roots is not None else []
        self.trash = {"name": "Trash", "children": [], "slides": [], "added": 0.0, "id": None, "trash": True}
        db = store.db
        db.executescript(SCHEMA)
        migrate_slide_ids(store)
        self._folder_by_id = {}
        self._load()

    # ---------------------------------------------------------------- loading
    def _load(self):
        db = self.store.db
        seeded = db.execute("SELECT value FROM meta WHERE key='library_seeded'").fetchone()
        if not seeded:
            self._seed()
        frows = db.execute("SELECT id, parent, name, added FROM library_folders WHERE deleted=0 ORDER BY id").fetchall()
        srows = db.execute("SELECT id, folder, path, name, anno_key, added, trashed, copy_of FROM library_slides "
                           "WHERE deleted=0 ORDER BY id").fetchall()
        self._next_folder = 1 + max([r[0] for r in db.execute("SELECT id FROM library_folders").fetchall()] or [0])
        self._next_slide = 1 + max([r[0] for r in db.execute("SELECT id FROM library_slides").fetchall()] or [0])
        kept = db.execute("SELECT value FROM meta WHERE key='next_slide_id'").fetchone()   # IDs of deleted slides
        if kept:                                                                          # are not handed out again
            self._next_slide = max(self._next_slide, int(kept[0]))
        self.roots.clear()
        self.trash["slides"] = []
        self._folder_by_id = {}
        for fid, parent, name, added in frows:
            self._folder_by_id[fid] = {"name": name, "children": [], "slides": [], "added": added or 0.0, "id": fid,
                                       "parent": parent}
        for node in self._folder_by_id.values():
            parent = self._folder_by_id.get(node["parent"])
            (parent["children"] if parent is not None else self.roots).append(node)
        for sid, folder, path, name, key, added, trashed, copy_of in srows:
            s = self._slide_object(sid, path, name, key, folder, added, trashed)
            s.copy_of = copy_of
            if trashed:
                self.trash["slides"].append(s)
            else:
                node = self._folder_by_id.get(folder)
                if node is None:                                   # its folder is gone: keep it findable
                    node = self._restored_folder(write=True)
                    s.lib_folder = node["id"]
                    self._write([("UPDATE library_slides SET folder=? WHERE id=?", (node["id"], sid))])
                node["slides"].append(s)

    def _seed(self):
        """First run: the sample slides (data/sample-slides) as "Sample slides", a subfolder per format."""
        sample = wsi.sample_database()
        ops = []
        nid = [1 + (self.store.db.execute("SELECT MAX(id) FROM library_folders").fetchone()[0] or 0)]
        sid = [1 + (self.store.db.execute("SELECT MAX(id) FROM library_slides").fetchone()[0] or 0)]

        def put(node, parent):
            fid = nid[0]
            nid[0] += 1
            ops.append(("INSERT INTO library_folders (id, parent, name, added) VALUES (?,?,?,?)",
                        (fid, parent, node["name"], node.get("added") or time.time())))
            for s in node.get("slides", []):
                ops.append(("INSERT INTO library_slides (id, folder, path, name, anno_key, added) VALUES (?,?,?,?,?,?)",
                            (sid[0], fid, str(s.path), s.name, slide_id(sid[0]), time.time())))
                sid[0] += 1
            for child in node.get("children", []):
                put(child, fid)

        if sample:
            put(sample, None)
        ops.append(("INSERT OR REPLACE INTO meta VALUES ('library_seeded', 1)", ()))
        db = self.store.db                                   # once, before anything else uses the database
        db.execute("BEGIN IMMEDIATE")
        try:
            for sql, params in ops:
                db.execute(sql, params)
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise

    def _slide_object(self, sid, path, name, key, folder, added, trashed=None):
        s = wsi.RealSlide(path)
        s.name = name or Path(path).name
        s.lib_id, s.anno_key, s.lib_folder = sid, key, folder
        s.lib_added, s.trashed = added or 0.0, trashed
        return s

    def _write(self, ops, versioned=False):
        self.store.submit(ops, versioned=versioned)

    # ---------------------------------------------------------------- folders
    def folder_of(self, slide):
        """The folder dict a (not trashed) slide entry is in."""
        return self._folder_by_id.get(getattr(slide, "lib_folder", None))

    def new_folder(self, parent=None, name="New folder"):
        """A new folder inside `parent` (a folder dict) or at the top level. Returns its dict."""
        fid = self._next_folder
        self._next_folder += 1
        node = {"name": name, "children": [], "slides": [], "added": time.time(), "id": fid,
                "parent": parent["id"] if parent else None}
        self._folder_by_id[fid] = node
        (parent["children"] if parent else self.roots).append(node)
        self._write([("INSERT INTO library_folders (id, parent, name, added) VALUES (?,?,?,?)",
                      (fid, node["parent"], name, node["added"]))])
        return node

    def rename_folder(self, node, name):
        node["name"] = name
        self._write([("UPDATE library_folders SET name=? WHERE id=?", (name, node["id"]))])

    def delete_folder(self, node):
        """Remove a folder and its subfolders now; their slides go to the Trash. Returns those slides."""
        gone, slides = [], []

        def walk(n):
            gone.append(n)
            slides.extend(n["slides"])
            for c in n["children"]:
                walk(c)

        walk(node)
        parent = self._folder_by_id.get(node.get("parent"))
        siblings = parent["children"] if parent else self.roots
        if node in siblings:
            siblings.remove(node)
        ops = [("UPDATE library_folders SET deleted=1 WHERE id=?", (n["id"],)) for n in gone]
        for n in gone:
            self._folder_by_id.pop(n["id"], None)
            n["slides"] = []
        self._write(ops)
        self.trash_slides(slides, _from_folders=True)
        return slides

    def undelete_folder(self, node, contents):
        """Bring back a folder delete_folder removed. `contents`: [(folder dict, its slides then)], it and every
        folder that was inside it. Slides still in the Trash go back in; ones deleted for good stay gone."""
        for n, _slides in contents:
            self._folder_by_id[n["id"]] = n
        parent = self._folder_by_id.get(node.get("parent"))
        siblings = parent["children"] if parent is not None else self.roots
        if not any(x is node for x in siblings):
            siblings.append(node)
        ops = [("UPDATE library_folders SET deleted=0 WHERE id=?", (n["id"],)) for n, _s in contents]
        if parent is None and node.get("parent") is not None:       # what it was in is gone: now at the top
            node["parent"] = None
            ops.append(("UPDATE library_folders SET parent=NULL WHERE id=?", (node["id"],)))
        self._write(ops)
        self.restore_slides([s for _n, slides in contents for s in slides if s.trashed and
                             any(s is t for t in self.trash["slides"])])

    def _restored_folder(self, write=True):
        node = next((n for n in self.roots if n["name"] == RESTORED), None)
        return node or self.new_folder(None, RESTORED)

    # ---------------------------------------------------------------- slides
    def all_slides(self):
        """Every live (not trashed) entry."""
        out = []

        def walk(n):
            out.extend(n["slides"])
            for c in n["children"]:
                walk(c)

        for r in self.roots:
            walk(r)
        return out

    def _copy_name(self, slide):
        """'name (copy)', then 'name (copy 2)', ... unused among the entries of the same file."""
        import re
        base = re.sub(r" \(copy(?: \d+)?\)$", "", slide.name)
        taken = {s.name for s in self.all_slides() + self.trash["slides"]
                 if str(Path(s.path).resolve()).lower() == str(Path(slide.path).resolve()).lower()}
        name, n = f"{base} (copy)", 2
        while name in taken:
            name, n = f"{base} (copy {n})", n + 1
        return name

    def add_files(self, node, paths, is_slide=wsi.is_slide_file, *, copy_here=False):
        """Add image files to a folder. A file already in that folder is skipped; a file that is elsewhere
        in the library comes in as a copy of that entry (with copies of its annotations: the caller does
        that, see `copies`). Entries in the Trash don't count: their file comes in as a new slide. Returns
        (added entries, [(copy, original)], skipped non-slide paths)."""
        added, copies, skipped = [], [], []
        by_file = {}
        for s in self.all_slides():
            by_file.setdefault(str(Path(s.path).resolve()).lower(), []).append(s)
        here = {str(Path(s.path).resolve()).lower() for s in node["slides"]}
        for p in paths:
            probe = wsi.RealSlide(p)                  # a .dcm file stands for its whole DICOM folder
            key = str(Path(probe.path).resolve()).lower()
            if key in here and not (copy_here and key in by_file):
                continue
            here.add(key)
            others = by_file.get(key, [])
            if others:
                original = min(others, key=lambda s: (s.copy_of is not None, s.lib_id))
                copies.append((self.copy_slides([original], node)[0], original))
                continue
            if not is_slide(probe.path):
                skipped.append(probe)
                continue
            sid = self._next_slide
            self._next_slide += 1
            s = self._slide_object(sid, str(probe.path), probe.name, slide_id(sid), node["id"], time.time())
            node["slides"].append(s)
            added.append(s)
            self._write([("INSERT INTO library_slides (id, folder, path, name, anno_key, added) VALUES (?,?,?,?,?,?)",
                          (sid, node["id"], str(probe.path), s.name, s.anno_key, s.lib_added))])
        return added, copies, skipped

    def move_slides(self, slides, node):
        """Move entries to another folder (only the entry changes). Returns those that moved."""
        moved = []
        for s in slides:
            old = self.folder_of(s)
            if old is node or s.trashed:
                continue
            if old is not None and s in old["slides"]:
                old["slides"].remove(s)
            node["slides"].append(s)
            s.lib_folder = node["id"]
            moved.append(s)
        self._write([("UPDATE library_slides SET folder=? WHERE id=?", (node["id"], s.lib_id)) for s in moved])
        return moved

    def copy_slides(self, slides, node):
        """New entries for the same files in `node`, named '... (copy)'. Their annotations start empty here:
        the caller copies the originals' (MainWindow.copy_slides does). Returns the new entries."""
        out, ops = [], []
        for s in slides:
            sid = self._next_slide
            self._next_slide += 1
            c = self._slide_object(sid, str(s.path), self._copy_name(s), slide_id(sid), node["id"],
                                   time.time())
            c.copy_of = s.lib_id
            node["slides"].append(c)
            out.append(c)
            ops.append(("INSERT INTO library_slides (id, folder, path, name, anno_key, copy_of, added) "
                        "VALUES (?,?,?,?,?,?,?)", (sid, node["id"], str(s.path), c.name, c.anno_key, s.lib_id, c.lib_added)))
        self._write(ops)
        return out

    def relocate(self, slide, new_path):
        """A slide's file has moved (or been renamed) to `new_path`: point its entry there, its copies too, and any
        other missing slide from the same old folder that is now beside it under the same file name. Returns the
        entries changed, `slide` first. Their IDs stay, so their annotations and results stay with them."""
        def same(p):
            return str(Path(p).resolve()).lower()

        old, new = Path(slide.path), Path(new_path)
        everyone = self.all_slides() + self.trash["slides"]
        moves = [(slide, new)] + [(s, new) for s in everyone if s is not slide and same(s.path) == same(old)]
        if same(new.parent) != same(old.parent):
            for s in everyone:
                p = Path(s.path)
                beside = new.parent / p.name
                if same(p) != same(old) and same(p.parent) == same(old.parent) and not p.exists() and beside.exists():
                    moves.append((s, beside))
        ops = []
        for s, p in moves:
            if s.name == Path(s.path).name:                 # named after its file: follow a renamed file
                name = p.name
            else:
                name = s.name
            s.relink(p, name)
            ops.append(("UPDATE library_slides SET path=?, name=? WHERE id=?", (str(s.path), name, s.lib_id)))
        self._write(ops)
        return [s for s, _p in moves]

    def rename_slide(self, slide, name):
        slide.name = name
        self._write([("UPDATE library_slides SET name=? WHERE id=?", (name, slide.lib_id))])

    # ---------------------------------------------------------------- trash
    def trash_slides(self, slides, _from_folders=False):
        """Move entries to the Trash (they keep their folder, to go back to it)."""
        now = time.time()
        ops = []
        for s in slides:
            if s.trashed:
                continue
            node = self.folder_of(s)
            if node is not None and s in node["slides"]:
                node["slides"].remove(s)
            s.trashed = now
            self.trash["slides"].append(s)
            ops.append(("UPDATE library_slides SET trashed=? WHERE id=?", (now, s.lib_id)))
        self._write(ops)
        return slides

    def restore_slides(self, slides):
        """Back from the Trash to their folder, or to "Restored slides" if that folder is gone."""
        ops = []
        for s in slides:
            if not s.trashed:
                continue
            node = self.folder_of(s) or self._restored_folder()
            if s in self.trash["slides"]:
                self.trash["slides"].remove(s)
            s.trashed = None
            s.lib_folder = node["id"]
            node["slides"].append(s)
            ops.append(("UPDATE library_slides SET trashed=NULL, folder=? WHERE id=?", (node["id"], s.lib_id)))
        self._write(ops)

    def delete_slides(self, slides):
        """Remove entries for good: everything filed under them leaves the database (annotations, cells, analysis
        results, labels, the alignments they are in), with their embeddings and thumbnails. The image files are
        untouched."""
        if not slides:
            return
        for s in slides:
            if s in self.trash["slides"]:
                self.trash["slides"].remove(s)
            node = self.folder_of(s)
            if node is not None and s in node["slides"]:
                node["slides"].remove(s)
        left = self.all_slides() + self.trash["slides"]
        keys = {s.anno_key for s in slides} - {s.anno_key for s in left}
        names = {s.name for s in slides} - {s.name for s in left}
        in_use = {str(Path(s.path).resolve()).lower() for s in left}
        self.store.flush()                                 # what is still being written first, then look
        ops = [("INSERT OR REPLACE INTO meta VALUES ('next_slide_id', ?)", (self._next_slide,))]
        ops += purge_ops(self.store.db, [s.lib_id for s in slides], keys, names)
        self._write(ops, versioned=True)
        self.store.flush()
        self.store.checkpoint()                            # and out of the write-ahead log
        for k in keys:
            remove_embeddings(k)
        for s in slides:
            if str(Path(s.path).resolve()).lower() not in in_use:
                remove_thumbnail(s)

    def empty_trash(self):
        gone = list(self.trash["slides"])
        self.delete_slides(gone)
        return gone
