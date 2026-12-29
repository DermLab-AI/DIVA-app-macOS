"""Read-only library context for one question. Never follow paths in the database."""
import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime


def _date(stamp):
    return datetime.fromtimestamp(stamp).isoformat(timespec='minutes') if stamp else None


def _records(db):
    folders = {i: (parent, name) for i, parent, name in db.execute(
        'SELECT id,parent,name FROM library_folders WHERE deleted=0')}
    slides = {}
    for i, key, folder, name, w, h, mpp in db.execute('''
            SELECT l.id,l.anno_key,l.folder,l.name,s.width,s.height,s.mpp FROM library_slides l
            LEFT JOIN slides s ON s.key=l.anno_key WHERE l.deleted=0 AND NOT coalesce(l.trashed,0) ORDER BY l.id'''):
        path, seen = [], set()
        while folder in folders and folder not in seen:
            seen.add(folder)
            folder, part = folders[folder]
            path.append(part)
        row = slides[key] = dict(slide=i, name=name, folder='/'.join(reversed(path)))
        if w and h:
            row.update(pixels=[w, h], um_per_pixel=mpp)
    for key, field, value in db.execute('SELECT slide,field,value FROM slide_labels'):
        if key in slides:
            slides[key].setdefault('labels', {})[field] = value
    yield from slides.values()
    # Separate records so a slide with many runs or layers still fits a short context.
    for key, i, name in db.execute('SELECT slide,id,name FROM layers WHERE deleted_version IS NULL'):
        if key in slides:
            yield dict(layer=i, name=name, slide=slides[key]['slide'], on=slides[key]['name'])
    for key, i, kind, title, status, started in db.execute('''
            SELECT slide,id,kind,title,status,started FROM analysis_runs
            WHERE deleted_version IS NULL ORDER BY id DESC'''):
        if key in slides:
            yield dict(run=i, kind=kind, title=title, status=status, at=_date(started),
                       slide=slides[key]['slide'], on=slides[key]['name'])
    for i, name, params in db.execute('SELECT id,name,params FROM tissue_models WHERE deleted_version IS NULL'):
        p = json.loads(params or '{}')
        yield dict(model=i, name=name, kind=p.get('kind'), trained=bool(p.get('trained')))
    for i, name, kind in db.execute('SELECT id,name,kind FROM embed_models WHERE deleted_version IS NULL'):
        yield dict(explore_model=i, name=name, kind='MIL prediction' if kind == 'prediction' else kind)
    for i, ref, members in db.execute('''SELECT id,reference,slides FROM alignments
            WHERE status='done' AND deleted_version IS NULL ORDER BY id DESC'''):
        names = {s['key']: slides[s['key']]['name'] for s in json.loads(members) if s['key'] in slides}
        if names:
            yield dict(alignment=i, reference=ref if ref in names else None, registered_slides=names)
    for i, at, kind, title, paths, names in db.execute(
            'SELECT id,at,kind,title,paths,slides FROM exports ORDER BY at DESC'):
        yield dict(export=i, at=_date(at), kind=kind, title=title, paths=json.loads(paths), slides=json.loads(names))


def summary(question, budget):
    """Use committed data from one SQLite snapshot. Prefer matching rows if the library won't fit."""
    from .annotations import database_path
    uri = database_path().absolute().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True, timeout=2)) as db:
        db.execute('BEGIN')
        lines = [json.dumps(r, ensure_ascii=False, separators=(',', ':')) for r in _records(db)]
    total = len(lines)
    if sum(len(line) + 1 for line in lines) > budget:
        def words(text):
            return {w.removesuffix('s') for w in re.findall(r'\w+', text.casefold())}
        wanted = words(question) - {'the', 'are', 'and', 'with', 'what', 'which'}
        lines.sort(key=lambda s: len(wanted & words(s)), reverse=True)
    chosen = []
    for line in lines:
        if len(line) + 1 <= budget:
            chosen.append(line)
            budget -= len(line) + 1
    scope = 'Partial: do not infer absence or totals.' if len(chosen) < total else 'All summary rows.'
    return f'DIVA database ({len(chosen)}/{total} rows). {scope}\n' + '\n'.join(chosen)
