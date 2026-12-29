"""Tissue classifiers: a tiny frozen encoder and a per-pixel head trained from annotation layers.

Two kinds of model share all of that: "quick" (the per-cell logistic regression below: seconds, a 4 x 4 pixel
class map) and "deep" (a small U-Net-style decoder on the encoder's three feature maps and the image itself, trained
with PyTorch in its own process, see deep_train.py: on the GPU with CUDA (the training environment .venv-train; no
CUDA, no training); exported to ONNX and run like the encoder: a class for every model pixel, edges that follow the
tissue).

A model is a list of classes, each learning from the annotation layers linked to it (by layer ID: a layer keeps
its ID when renamed or recolored, and different slides may have layers of the same name and color) that are on the
chosen training slides. Unannotated areas are left out. The slide is read at the model's resolution (µm/px); the encoder
(timm's test_convnext, first three stages, ImageNet, Apache-2.0; ONNX, on the GPU through DirectML when it works)
describes every 4 x 4 pixel cell with 104 numbers (its three feature maps brought to the same grid); the head is a
multinomial logistic regression on those numbers, fitted in NumPy / SciPy (seconds, no PyTorch). Validation uses
held-out areas of every slide (or, on request, whole held-out slides). Running a model gives a class map (one class
per cell, lightly smoothed), saved as a read-only analysis result with the class numbers; a class can then be made
into an editable annotation layer."""
import collections
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import shapely
from PySide6.QtCore import QObject, Signal

from . import annotations as anno
from . import area_helper, features
from . import resources, runs, sessionlog

ENCODER = Path(__file__).parent / "assets" / "models" / "tiny_convnext_encoder.onnx"
ENCODER_NAME = "tiny_convnext_encoder"
STRIDE = 4                    # the encoder's finest grid: one cell per 4 x 4 model pixels
TILE = 1024                   # model pixels read and encoded at a time
MARGIN = 64                   # model pixels of context around each tile (dropped after encoding)
DEFAULT_MPP = 2.0
RESOLUTIONS = (1.0, 2.0, 4.0, 8.0)
MAX_PER_CLASS = 60_000        # training cells kept per class (a random sample)
CELL_BYTES = 104 * 4 + 2 + 8  # a training cell held in memory: its features, class and (row, column)
CROP_BYTES = 600_000          # deep: a training crop held in memory (float16 maps, pixels, labels), about
MAX_TILES = 600               # training: at most this many tiles read (the labeled areas are sampled, never all read)
MIN_PLACES = 40               # training: each class's cells come from at least this many tiles where it can (so a
                              # big labeled area gives many places to learn from, not a few full tiles)
SMOOTH = 1.0                  # cells: the class probabilities are smoothed this much before choosing a class
CROP = 256                    # deep: training crops, model px a side (multiple of 16)
CROP_MARGIN = 64              # deep: model px of context read around each crop / tile
CROP_RIM = 16                 # deep: model px of each held-out crop's edge used for neither side
MAX_CROPS = 400               # deep: training crops kept (a random sample beyond this)
MAX_CROP_READS = 2 * MAX_CROPS  # deep: at most this many crops read
DEEP_EPOCHS = 40              # deep: training lasts about this many passes over the planned sample (in steps)
DEEP_CHUNK = 8                # deep: crops sent to the trainer at a time (or after DEEP_CHUNK_S s)
DEEP_CHUNK_S = 1.0
LOG_EVERY = 60.0              # s: the session log notes how a training is doing this often
MAP_PIXELS = 32_000_000       # deep: a slide's class map is at most this many pixels (coarser steps beyond)
# The Train tab's model types: (kind, name, what it does, available yet)
TYPES = [("quick", "Area classifier", "Every small square, trains in seconds", True),
         ("deep", "Area segmentation", "Every pixel, trains in minutes", True),
         ("phenotype", "Cell phenotyping", "Learns from painted nuclei", True)]
DETECTOR_TYPE = ("cells", "Cell/nucleus detection", "Finds nuclei at once, learns from corrected dots", True)
TRAIN_DETECTOR = False        # offer it as a model type too; off: it seldom beat InstanSeg (Analyze… > Find nuclei
if TRAIN_DETECTOR:            # runs that). The code and saved detector models stay
    TYPES.insert(2, DETECTOR_TYPE)
BLOCK = 16                    # cells: validating on areas, the labeled areas are cut into blocks this many cells a side
CHECK_SHARE = 0.15            # training: the share of the planned sample read first as the fixed check set (its
                              # kept-back areas score every point, so the points are comparable)
CHECK_MIN, CHECK_MAX = 4, 60  # ... at least / at most this many tiles (deep: crops, at most 64)
LEVEL_REL = 0.01              # a point counts as improving when the validation loss beats the best by this much
LEVEL_ABS = 5e-4              # (relative), and this much at least: the "improving" / "not improving" shown
EXTRA = 3                     # area classifier: it reads up to this many times the planned sample until Stop
                              # (memory and MAX_TILES still the limits), then refines its fit on what it read
STOP_TEXT = {"levelled": "no longer improving", "limit": "sample limit", "memory": "memory limit", "finish": "finished by you"}
PREVIEW_EVERY = 1.5           # s: training fits a first model on what it has read so far this often (at least)
PREVIEW_PER_CLASS = 15_000    # cells per class those quick fits use (a fixed random part of what has been read)
GAP = 2                       # cells: the rim of each held-out block, used for neither side (training and validation
                              # cells never touch)

_sess = None
_sess_lock = threading.Lock()


def encoder():
    """(ONNX session, device text), made once."""
    global _sess
    with _sess_lock:
        if _sess is None:
            ort = resources.onnxruntime()
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.intra_op_num_threads = resources.cpu_threads()   # (processor only) one core left free
            s, dev = None, "CPU"
            if not os.getenv("DIVA_AREA_CPU") and "DmlExecutionProvider" in ort.get_available_providers():
                try:
                    opts.enable_mem_pattern = False
                    with resources.GPU_LOCK:
                        s = ort.InferenceSession(str(ENCODER), opts, providers=[("DmlExecutionProvider",
                                                                              resources.dml_options())])
                    resources.gpu_run(s, {"x": np.zeros((1, 3, 64, 64), np.float32)})
                    dev = "GPU (DirectML)"
                except Exception as e:
                    s = None
                    resources.gpu_failed("The area models' encoder", e)
            if s is None:
                s = ort.InferenceSession(str(ENCODER), opts, providers=["CPUExecutionProvider"])
            _sess = (s, dev)
        return _sess


def encode(rgb):
    """(h/4, w/4, 104) float32 features of an RGB uint8 image (any size; padded to a multiple of 16)."""
    h, w = rgb.shape[:2]
    H, W = -(-h // 16) * 16, -(-w // 16) * 16
    x = np.zeros((1, 3, H, W), np.float32)
    x[0, :, :h, :w] = rgb.transpose(2, 0, 1) / 255.0
    s, _dev = encoder()
    f4, f8, f16 = resources.gpu_run(s, {"x": x})
    gh, gw = f4.shape[2], f4.shape[3]
    up = lambda f: np.stack([cv2.resize(c, (gw, gh), interpolation=cv2.INTER_LINEAR) for c in f[0]])
    feats = np.concatenate([f4[0], up(f8), up(f16)], 0).transpose(1, 2, 0)
    return np.ascontiguousarray(feats[:-(-h // STRIDE), :-(-w // STRIDE)])


def encode_maps(rgb):
    """The encoder's three feature maps of an RGB uint8 image whose sides are multiples of 16: (f4, f8, f16)."""
    x = (rgb.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
    s, _dev = encoder()
    return resources.gpu_run(s, {"x": np.ascontiguousarray(x)})


# ---------------------------------------------------------------- annotations as labels
def _cf(name):
    return " ".join(str(name).split()).casefold()


def layer_catalog(store, keys):
    """Every live annotation layer of the given slides: [(slide key, layer id, name, color, shapes)], in each
    slide's layer order."""
    if store is None or not keys:
        return []
    keys = list(keys)
    out = []
    with store.snapshot():
        for a in range(0, len(keys), 500):
            part = keys[a:a + 500]
            q = ",".join("?" * len(part))
            out += store.db.execute(
                f"SELECT l.slide, l.id, l.name, l.color, (SELECT COUNT(*) FROM annotations a WHERE a.layer_id = l.id "
                f"AND a.deleted_version IS NULL) FROM layers l WHERE l.deleted_version IS NULL AND l.slide IN ({q}) "
                "ORDER BY l.slide, l.position, l.id", part).fetchall()
    return out


def layer_names(store, keys):
    """Annotation layers with shapes on the given slides, grouped by name (capitals ignored), as a shortcut for
    linking them to a class: [(name, color, number of slides, [layer ids])], most slides first."""
    found = {}
    for slide, lid, name, color, shapes in layer_catalog(store, keys):
        if not shapes:
            continue
        f = found.setdefault(_cf(name), {"name": name, "color": color, "slides": set(), "ids": []})
        f["slides"].add(slide)
        f["ids"].append(int(lid))
    out = [(f["name"], f["color"], len(f["slides"]), f["ids"]) for f in found.values()]
    return sorted(out, key=lambda r: (-r[2], r[0].casefold()))


def class_regions(store, key, class_layers):
    """The labeled areas of one slide: [geometry per class] (EMPTY where it has none), from the layers linked to
    each class (`class_layers`: [layer ids] per class). Where classes overlap, the later class wins (the earlier one
    is cut)."""
    want = {}
    for i, ids in enumerate(class_layers):
        for lid in ids or ():
            want[int(lid)] = i
    with store.snapshot():
        lrows = store.db.execute("SELECT id FROM layers WHERE slide=? AND deleted_version IS NULL", (key,)).fetchall()
        layer_class = {lid: want[lid] for (lid,) in lrows if lid in want}
        rows = store.live(key) if layer_class else []
    parts = [[] for _ in class_layers]
    for _aid, _slide, lid, _kind, g in rows:
        if lid in layer_class:
            parts[layer_class[lid]].append(g)
    geoms = [anno.polygonal(shapely.union_all(p)) if p else anno.EMPTY for p in parts]
    for i in range(len(geoms)):
        later = [g for g in geoms[i + 1:] if not g.is_empty]
        if later and not geoms[i].is_empty:
            geoms[i] = anno.polygonal(geoms[i].difference(shapely.union_all(later)))
    return geoms


def label_summary(store, slides, keys, class_layers):
    """[(per-class labeled area in mm² for each slide)] — what the Train tab shows."""
    out = []
    for s, k in zip(slides, keys):
        try:
            geoms = class_regions(store, k, class_layers)
        except Exception:
            geoms = [anno.EMPTY] * len(class_layers)
        mpp = getattr(s, "mpp", None) or 0.5
        out.append([g.area * mpp * mpp / 1e6 for g in geoms])
    return out


# ---------------------------------------------------------------- reading a slide in tiles
def _tiles(x0, y0, x1, y1, ds):
    """Tile origins and sizes (level-0 px) covering the box, TILE model px each."""
    span = TILE * ds
    for ty in np.arange(y0, y1, span):
        for tx in np.arange(x0, x1, span):
            yield float(tx), float(ty), float(min(span, x1 - tx)), float(min(span, y1 - ty))


def _tile_features(slide, tx, ty, tw, th, ds, mpp):
    """Features of one tile on its cell grid (rows, cols, 104): read with MARGIN model px of context."""
    m = MARGIN * ds
    rgb = features.read_rgb(slide, tx - m, ty - m, tw + 2 * m, th + 2 * m, mpp)
    f = encode(rgb)
    c = MARGIN // STRIDE
    rows, cols = max(1, int(round(th / (ds * STRIDE)))), max(1, int(round(tw / (ds * STRIDE))))
    out = f[c:c + rows, c:c + cols]
    if out.shape[0] < rows or out.shape[1] < cols:
        out = np.pad(out, ((0, rows - out.shape[0]), (0, cols - out.shape[1]), (0, 0)), mode="edge")
    return out


def _none():
    return np.zeros((0, 104), np.float32), np.zeros(0, np.int16), np.zeros((0, 2), np.int32)


def plan_units(slide, geoms, span):
    """Where the labeled areas are, without reading any image: the squares of a grid `span` level-0 px a side
    (from the slide's corner) that touch them, with how much of each class each holds:
    [(x, y, [area per class, level-0 px²])]."""
    shown = [g for g in geoms if not g.is_empty]
    if not shown:
        return []
    union = shapely.union_all(shown)
    bx0, by0, bx1, by1 = union.bounds
    r0, c0 = int(max(0, by0) // span), int(max(0, bx0) // span)
    r1, c1 = int(min(slide.height - 1, by1) // span), int(min(slide.width - 1, bx1) // span)
    if r1 < r0 or c1 < c0:
        return []
    rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
    xs, ys = cc.ravel() * span, rr.ravel() * span
    boxes = shapely.box(xs, ys, xs + span, ys + span)
    shapely.prepare(union)
    hit = shapely.intersects(union, boxes)
    xs, ys, boxes = xs[hit], ys[hit], boxes[hit]
    if not len(boxes):
        return []
    areas = np.stack([shapely.area(shapely.intersection(g, boxes)) if not g.is_empty else np.zeros(len(boxes))
                      for g in geoms], 1)
    return [(float(x), float(y), a) for x, y, a in zip(xs, ys, areas)]


def choose_units(plans, need, cap, rng):
    """Which squares to read: taken in a random order, one slide after another in turn (so every slide gets its
    share), and only while one of the classes in the square still needs more, until every class has `need` or `cap`
    squares are chosen. `plans`: per slide, [(x, y, amount per class)] in the job's own units (cells or crops).
    Returns ([(slide index, x, y)], amount per class still missing)."""
    order = [rng.permutation(len(p)) for p in plans]
    pos = [0] * len(plans)
    left = np.array(need, float)
    out = []
    while len(out) < cap and (left > 0).any():
        moved = False
        for si, p in enumerate(plans):
            while pos[si] < len(p):
                x, y, amt = p[order[si][pos[si]]]
                pos[si] += 1
                if ((amt > 0) & (left > 0)).any():
                    out.append((si, x, y))
                    left -= amt
                    moved = True
                    break
            if len(out) >= cap:
                break
        if not moved:
            break
    return out, np.maximum(left, 0)


def _cell_px(slide, mpp):
    """(level-0 px per model px, level-0 px per cell) of a slide at the model's resolution."""
    smpp = slide.mpp or 0.5
    ds = max(mpp, smpp) / smpp
    return ds, ds * STRIDE


def collect_tile(slide, geoms, mpp, tx, ty, skip=(), limit=None, rng=None):
    """The labeled cells of one tile (TILE model px a side, at (tx, ty), clipped to the slide): (features (n, 104),
    class (n,), (row, column) on the slide's cell grid (n, 2)), or None. Classes in `skip` are left out; `limit`:
    at most about this many cells of each class, in whole BLOCK x BLOCK blocks picked at random (so validation can
    still hold blocks back)."""
    ds, cell = _cell_px(slide, mpp)
    tw, th = min(TILE * ds, slide.width - tx), min(TILE * ds, slide.height - ty)
    if tw <= 0 or th <= 0:
        return None
    box = shapely.box(tx, ty, tx + tw, ty + th)
    rows, cols = max(1, int(round(th / cell))), max(1, int(round(tw / cell)))
    lab = np.full((rows, cols), 255, np.uint8)
    for k, g in enumerate(geoms):
        if k not in skip and not g.is_empty and g.intersects(box):
            m = anno.rasterize(g, tx, ty, tw, th, cell)[:rows, :cols]
            lab[:m.shape[0], :m.shape[1]][m > 0] = k
    keep = lab != 255
    if not keep.any():
        return None
    if limit is not None:
        keep = _some_blocks(lab, keep, limit, rng or np.random.default_rng(0), int(round(ty / cell)),
                            int(round(tx / cell)))
    f = _tile_features(slide, tx, ty, tw, th, ds, mpp)
    rr, cc = np.nonzero(keep)
    rc = np.stack([rr + int(round(ty / cell)), cc + int(round(tx / cell))], 1).astype(np.int32)
    return f[keep].astype(np.float32), lab[keep].astype(np.int16), rc


def _some_blocks(lab, keep, limit, rng, r0, c0):
    """`keep` narrowed to whole blocks (of the slide's BLOCK grid), picked at random, until every class has about
    `limit` cells (a block is taken while one of its classes still has room; cells of a full class are dropped)."""
    rows, cols = lab.shape
    br = (np.arange(rows) + r0) // BLOCK
    bc = (np.arange(cols) + c0) // BLOCK
    bid = (br[:, None] - br[0]) * (bc[-1] - bc[0] + 1) + (bc[None, :] - bc[0])
    ids = np.unique(bid[keep])
    out = np.zeros_like(keep)
    got = {}
    for b in rng.permutation(ids):
        m = keep & (bid == b)
        ks, ns = np.unique(lab[m], return_counts=True)
        room = [k for k in ks if got.get(int(k), 0) < limit]
        if not room:
            continue
        for k, n in zip(ks, ns):
            if got.get(int(k), 0) < limit:
                out |= m & (lab == k)
                got[int(k)] = got.get(int(k), 0) + int(n)
        if all(got.get(int(k), 0) >= limit for k in np.unique(lab[keep])):
            break
    return out


def collect(slide, geoms, mpp, cancel=None, progress=None):
    """Every training cell of one slide where the class layers cover them (all its tiles; training itself reads only
    a sample, see training_plan): (features (n, 104), class (n,), (row, column) on the slide's cell grid (n, 2))."""
    ds, _cell = _cell_px(slide, mpp)
    units = plan_units(slide, geoms, TILE * ds)
    X, Y, RC = [], [], []
    for n, (tx, ty, _a) in enumerate(units):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Canceled")
        r = collect_tile(slide, geoms, mpp, tx, ty)
        if r is not None:
            X.append(r[0]); Y.append(r[1]); RC.append(r[2])
        if progress:
            progress((n + 1) / len(units))
    if not X:
        return _none()
    return np.concatenate(X), np.concatenate(Y), np.concatenate(RC)


def training_plan(model, items, room=None):
    """What training will read, worked out before any image is: the squares to read (sampled from the labeled
    areas: enough of each class, spread over the slides), how much it will hold in memory, and whether the memory
    free now (`room`, bytes; resources.budget() by default) cuts the sample short.
    `items`: [(opened slide, [labeled geometry per class])]. Returns a dict: units [(slide index, x, y)], need
    (amount wanted per class), short (amount per class the labels can't give), bytes, room, cut."""
    nc = len(model["classes"])
    mpp = float(model["mpp"])
    share = float(model.get("val_share", 20)) / 100
    room = resources.budget() if room is None else int(room)
    rng = np.random.default_rng(0)
    if model.get("kind") == "deep":
        fits = int(max(8, room // CROP_BYTES))
        cap = min(MAX_CROP_READS, fits)
        need = [int(np.ceil(1.5 * MAX_CROPS / max(1, nc)))] * nc
        plans = []
        for s, geoms in items:
            ds, _c = _cell_px(s, mpp)
            span = CROP * ds
            plans.append([(x, y, (a >= 0.01 * span * span).astype(float)) for x, y, a in plan_units(s, geoms, span)
                          if a.sum() >= 0.01 * span * span])
        units, short = choose_units(plans, need, cap, rng)
        held = len(units) * CROP_BYTES
        cut = fits < MAX_CROP_READS and len(units) >= cap and bool(short.any())
    else:
        need = [int(np.ceil(MAX_PER_CLASS / max(0.5, 1 - share) * 1.2))] * nc
        per_tile = int(np.ceil(need[0] / MIN_PLACES))
        fits = max(1, room // CELL_BYTES)
        plans = []
        for s, geoms in items:
            ds, cell = _cell_px(s, mpp)
            plans.append([(x, y, np.minimum(a / (cell * cell), per_tile)) for x, y, a in plan_units(s, geoms, TILE * ds)])
        base, short = choose_units(plans, need, MAX_TILES, np.random.default_rng(0))
        # beyond that it reads on while it still improves: up to EXTRA x as much (the same tiles first: the same draws)
        units, _s = choose_units(plans, [EXTRA * k for k in need], MAX_TILES, rng)
        want = float((np.array(need, float) - short).sum())
        held = int(min(want, fits) * CELL_BYTES)
        cut = want > fits
    return {"units": units, "need": need, "short": short, "bytes": held, "room": room, "cut": bool(cut),
            "per_tile": per_tile if model.get("kind") != "deep" else None,
            "base": len(base) if model.get("kind") != "deep" else len(units)}


def _block_draw(si, key):
    """A fixed number in [0, 1) for each block (slide index, block key): the same block always draws the same."""
    z = (key.astype(np.uint64) + np.uint64(si) * np.uint64(0x9E3779B97F4A7C15)) & np.uint64(2 ** 64 - 1)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(2 ** 53)


def split_areas(per_slide, share, nc, masks=False):
    """Validation on areas of every slide: the labeled cells are cut into BLOCK x BLOCK cell blocks of the slide's
    grid, and a block is kept back when its own fixed draw (_block_draw) is under `share`, so about `share` of the
    cells are, and a block stays on the same side however much more training reads (the curve drawn while reading
    checks on the same areas throughout). Then a block more for any class not yet in validation (if the class has
    blocks to spare), and one at least. A held-out block's rim (GAP cells) is used for neither side.
    Returns ([(X, y)] training, [(X, y)] validation) (and, with `masks`, each slide's validation cells as a
    boolean mask)."""
    blocks = []                                    # (slide index, block id, cells, classes, draw)
    ids = []
    with np.errstate(over="ignore"):
        for si, (_X, y, rc) in enumerate(per_slide):
            b = rc // BLOCK
            key = b[:, 0].astype(np.int64) * 1_000_003 + b[:, 1]
            uk, inv = np.unique(key, return_inverse=True)
            ids.append(inv)
            draw = _block_draw(si, uk)
            for j in range(len(uk)):
                m = inv == j
                blocks.append((si, j, int(m.sum()), set(np.unique(y[m]).tolist()), float(draw[j])))
    val = {i for i, b in enumerate(blocks) if b[4] < share}
    for k in range(nc):                            # every class in validation, if it can spare a block
        has = [i for i, b in enumerate(blocks) if k in b[3]]
        if len(has) >= 2 and not any(i in val for i in has):
            val.add(min(has, key=lambda i: blocks[i][4]))
    if not val and len(blocks) >= 2:
        val.add(min(range(len(blocks)), key=lambda i: blocks[i][4]))
    tr, va, ms = [], [], []
    for si, (X, y, rc) in enumerate(per_slide):
        held = np.zeros(len(y), bool)
        for i in val:
            if blocks[i][0] == si:
                held |= ids[si] == blocks[i][1]
        pos = rc % BLOCK
        inner = ((pos >= GAP) & (pos < BLOCK - GAP)).all(1)
        tr.append((X[~held], y[~held]))
        va.append((X[held & inner], y[held & inner]))
        ms.append(held & inner)
    return (tr, va, ms) if masks else (tr, va)


def val_loss_of(head, Xv, yv, y_train, nc):
    """The validation loss `fit` reports (class-balanced by the training counts), for a head on (Xv, yv)."""
    if not len(yv):
        return None
    counts = np.bincount(y_train, minlength=nc).astype(np.float64)
    wc = np.where(counts > 0, len(y_train) / (nc * np.maximum(counts, 1)), 0.0)
    P = predict_proba(head, Xv)
    wv = wc[yv]
    return float(-(wv * np.log(P[np.arange(len(yv)), yv] + 1e-12)).sum() / max(wv.sum(), 1e-9))


# ---------------------------------------------------------------- the head
def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit(X, y, Xv, yv, n_classes, l2=1e-3, maxiter=150, on_step=None, init=None):
    """Multinomial logistic regression (class-balanced) by L-BFGS. `init`: a head to start from (an earlier fit on
    part of the same data, so a refit takes a few steps). Returns (head dict, train losses, val losses)."""
    from scipy.optimize import minimize
    mean, std = X.mean(0), X.std(0) + 1e-6
    Z = ((X - mean) / std).astype(np.float32)
    Zv = ((Xv - mean) / std).astype(np.float32) if len(Xv) else np.zeros((0, X.shape[1]), np.float32)
    d = Z.shape[1]
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    wc = np.where(counts > 0, len(y) / (n_classes * np.maximum(counts, 1)), 0.0)
    w = (wc[y] / wc[y].sum()).astype(np.float32)          # class-balanced weights, summing to 1
    rows = np.arange(len(y))
    last = {}

    def loss_grad(theta):
        Wt = theta[:d * n_classes].reshape(d, n_classes).astype(np.float32)
        b = theta[d * n_classes:].astype(np.float32)
        P = _softmax(Z @ Wt + b)
        ll = float(-(w * np.log(P[rows, y] + 1e-12)).sum())
        P[rows, y] -= 1.0
        G = P * w[:, None]
        gW = (Z.T @ G).astype(np.float64) + l2 * Wt
        loss = ll + 0.5 * l2 * float((Wt.astype(np.float64) ** 2).sum())
        last["loss"], last["data"] = loss, ll
        return loss, np.concatenate([gW.ravel(), G.sum(0).astype(np.float64)])

    def val_loss(theta):
        if not len(yv):
            return None
        Wt = theta[:d * n_classes].reshape(d, n_classes).astype(np.float32)
        P = _softmax(Zv @ Wt + theta[d * n_classes:].astype(np.float32))
        wv = wc[yv]
        return float(-(wv * np.log(P[np.arange(len(yv)), yv] + 1e-12)).sum() / max(wv.sum(), 1e-9))

    train_l, val_l = [], []

    def cb(theta):
        train_l.append(last.get("data", 0.0))         # the data's loss (without the weights' penalty): comparable
        val_l.append(val_loss(theta))
        if on_step:
            on_step(train_l, val_l)

    theta0 = np.zeros(d * n_classes + n_classes)
    if init is not None and init["W"].shape == (d, n_classes):
        theta0 = np.concatenate([init["W"].astype(np.float64).ravel(), init["b"].astype(np.float64)])
    res = minimize(loss_grad, theta0, jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": maxiter})
    th = res.x
    if not train_l:                                    # started at its best (a refit): its losses there
        loss_grad(th)
        train_l.append(float(last["data"]))
        val_l.append(val_loss(th))
    head = {"W": th[:d * n_classes].reshape(d, n_classes).astype(np.float32),
            "b": th[d * n_classes:].astype(np.float32), "mean": mean.astype(np.float32), "std": std.astype(np.float32)}
    return head, train_l, val_l


def predict_proba(head, F):
    """Class probabilities (…, classes) of features (…, 104)."""
    sh = F.shape[:-1]
    Z = (F.reshape(-1, F.shape[-1]) - head["mean"]) / head["std"]
    return _softmax(Z @ head["W"] + head["b"]).reshape(*sh, -1)


def scores(head, X, y, n_classes):
    """{"accuracy", "recall": [per class]} on labeled cells (class-balanced accuracy is the recall mean)."""
    if not len(y):
        return {}
    pred = predict_proba(head, X).argmax(1)
    rec = [float((pred[y == k] == k).mean()) if (y == k).any() else None for k in range(n_classes)]
    return {"accuracy": float((pred == y).mean()), "recall": rec}


# ---------------------------------------------------------------- saved models
_SCHEMA = """
CREATE TABLE IF NOT EXISTS tissue_models (
    id INTEGER PRIMARY KEY, name TEXT, created REAL, changed REAL, params TEXT, head BLOB, deleted_version INTEGER);
"""


def source_image(slide):
    """The underlying image, shared by independent library copies."""
    path = getattr(slide, "path", None)
    return os.path.normcase(str(Path(path).resolve())) if path else id(slide)


def whole_slide_holdout(counts, share):
    """Choose a deterministic holdout that leaves each represented class in training."""
    counts = np.asarray(counts)
    if len(counts) < 2:
        return set()
    total = counts.sum(axis=0)
    order = np.random.default_rng(0).permutation(len(counts))
    target = min(len(counts) - 1, max(1, round(len(counts) * share)))
    selected, used = set(), np.zeros_like(total)
    for i in order:
        held = used + counts[i]
        if counts[i].any() and np.all((held < total) | (total == 0)):
            selected.add(int(i))
            used = held
            if len(selected) == target:
                break
    return selected


def new_model(name):
    return {"id": None, "name": name, "classes": [], "slides": [], "excluded": [], "mpp": DEFAULT_MPP, "val_share": 20, "val_mode": "areas", "kind": "quick", "min_area": 0,
            "trained": False, "metrics": {}, "curve": {"train": [], "val": []}, "encoder": ENCODER_NAME, "head": None}


class ModelStore:
    """Tissue classifiers in DIVA's database (the AnnotationStore's file and writer thread). A model row is
    rewritten whenever the model changes; deleting marks it."""

    PARAMS = ("name", "classes", "slides", "excluded", "mpp", "val_share", "val_mode", "kind", "trained", "stale", "metrics",
              "curve", "encoder", "detector", "min_dist", "min_area", "trained_at", "nucleus_input", "nucleus_mpp", "cutoff",
              "dot_layers")
    HERE = ("slides", "excluded", "dot_layers")      # what belongs to this database: not in write_model's file

    def __init__(self, store):
        self.store = store
        store.db.executescript(_SCHEMA)
        self._next = (store.db.execute("SELECT max(id) FROM tissue_models").fetchone()[0] or 0) + 1

    def all(self):
        with self.store.snapshot():
            rows = self.store.db.execute("SELECT id, params, head FROM tissue_models WHERE deleted_version IS NULL "
                                         "ORDER BY id").fetchall()
        out = []
        for mid, params, head in rows:
            m = new_model("")
            m.update(json.loads(params or "{}"))
            m["id"] = mid
            if m.get("kind", "quick") not in {k for k, *_ in TYPES}:
                continue                         # a type DIVA has no more (stain positivity) or keeps off (detection)
            if head:
                z = np.load(io.BytesIO(head))
                m["head"] = {k: z[k] for k in z.files}
            _check_reading_size(m)
            out.append(m)
        return out

    def save(self, m):
        if m.get("id") is None:
            m["id"], self._next = self._next, self._next + 1
        blob = None
        if m.get("head") is not None:
            buf = io.BytesIO()
            np.savez(buf, **m["head"])
            blob = buf.getvalue()
        params = {k: m[k] for k in self.PARAMS if k in m}
        now = time.time()
        self.store.submit([("INSERT INTO tissue_models (id, name, created, changed, params, head) VALUES (?,?,?,?,?,?) "
                            "ON CONFLICT(id) DO UPDATE SET name=excluded.name, changed=excluded.changed, "
                            "params=excluded.params, head=excluded.head",
                            (m["id"], m["name"], now, now, json.dumps(params), blob))], versioned=False)

    def delete(self, m):
        if m.get("id") is not None:
            self.store.submit([("UPDATE tissue_models SET deleted_version=1 WHERE id=?", (m["id"],))],
                              versioned=False)

    def restore(self, m):
        if m.get("id") is not None:
            self.store.submit([("UPDATE tissue_models SET deleted_version=NULL WHERE id=?", (m["id"],))],
                              versioned=False)


# ---------------------------------------------------------------- a model as a file
def _check_reading_size(m):
    """A nucleus detector trained before 2026-12-22 learned at 0.5 µm/px and now runs at nuclei.USER_MPP: it says it
    needs retraining."""
    if m.get("kind") == "cells" and m.get("trained") and m.get("head") and "mpp" not in m["head"]:
        m["stale"] = True


def model_version(m):
    """A short fingerprint of a model's trained part: the same for the same training, different after
    retraining (a run records it)."""
    import hashlib
    h = hashlib.sha1()
    for k, v in sorted((m.get("head") or {}).items()):
        h.update(k.encode())
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()[:10]


def write_model(m, path):
    """Hand a model to the helper program that runs it (area_run_worker): one .npz, its settings as JSON and its
    trained part's arrays. Slides and layer IDs belong to this database, so they stay out."""
    params = {k: m[k] for k in ModelStore.PARAMS if k in m and k not in ModelStore.HERE}
    params["classes"] = [{"name": c["name"], "color": c["color"]} for c in m.get("classes", [])]
    meta = {"model": params}
    arrays = {"head." + k: np.asarray(v) for k, v in (m.get("head") or {}).items()}
    with open(path, "wb") as f:
        np.savez(f, __diva__=np.array(json.dumps(meta)), **arrays)


def read_model(path):
    """The model in a file made by write_model."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["__diva__"]))
        head = {k[5:]: z[k] for k in z.files if k.startswith("head.")}
    p = meta.get("model") or {}
    if p.get("kind") == "phenotype":
        from . import phenotype
        if p.get("encoder") != phenotype.ENCODER:
            raise ValueError("this version of DIVA doesn't know the phenotyper's network")
    elif p.get("encoder", ENCODER_NAME) != ENCODER_NAME:
        raise ValueError(f"it was made with a different image encoder ({p.get('encoder')})")
    if p.get("kind", "quick") not in {k for k, *_ in TYPES}:
        raise ValueError(f"this version of DIVA doesn't know its type ({p.get('kind')})")
    m = new_model(p.get("name") or Path(path).stem)
    m.update({k: p[k] for k in ModelStore.PARAMS if k in p and k not in ModelStore.HERE})
    m["classes"] = [{"name": str(c["name"]), "color": str(c.get("color") or "#888888"), "auto": True, "layers": []}
                    for c in p.get("classes", [])]
    m["id"], m["slides"], m["excluded"], m["stale"] = None, [], [], False
    if m["kind"] == "phenotype" and (head or p.get("trained")):
        phenotype.validate_head(head, [c["name"] for c in m["classes"]])
    if m["kind"] == "cells" and head:
        from . import nuclei
        nuclei.validate_head(head)
    m["head"] = head or None
    m["trained"] = bool(head) and bool(p.get("trained"))
    _check_reading_size(m)
    return m


# ---------------------------------------------------------------- running a model on a slide
def classify(slide, model, cancel=None, progress=None, region=None):
    """The slide's class map: (cells (h, w) uint8 class index, level-0 px per map cell). Tile by tile: each tile's
    class probabilities, with MARGIN model px of real neighbors around it, are smoothed and decided there, so
    nothing slide-sized is held but the answer; a big slide's map takes a class every few cells (at most
    MAP_PIXELS)."""
    head = model["head"]
    mpp = float(model["mpp"])
    ds, cell = _cell_px(slide, mpp)
    x, y, width, height = region or (0, 0, slide.width, slide.height)
    total = (width / cell) * (height / cell)
    step = max(1, int(np.ceil(np.sqrt(total / MAP_PIXELS))))
    rows, cols = int(np.ceil(height / (cell * step))), int(np.ceil(width / (cell * step)))
    out = np.zeros((rows, cols), np.uint8)
    m, c = MARGIN * ds, MARGIN // STRIDE
    tiles = list(_tiles(x, y, x + width, y + height, ds))
    for n, (tx, ty, tw, th) in enumerate(tiles):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Canceled")
        rgb = features.read_rgb(slide, tx - m, ty - m, tw + 2 * m, th + 2 * m, mpp)
        P = predict_proba(head, encode(rgb))                       # with the margin
        if SMOOTH > 0:
            P = np.stack([cv2.GaussianBlur(P[..., k], (0, 0), SMOOTH) for k in range(P.shape[-1])], -1)
        tr, tc = max(1, int(round(th / cell))), max(1, int(round(tw / cell)))
        P = P[c:c + tr, c:c + tc]
        if P.shape[0] < tr or P.shape[1] < tc:
            P = np.pad(P, ((0, tr - P.shape[0]), (0, tc - P.shape[1]), (0, 0)), mode="edge")
        if step > 1:
            sh, sw = int(np.ceil(tr / step)), int(np.ceil(tc / step))
            P = np.stack([cv2.resize(P[..., k], (sw, sh), interpolation=cv2.INTER_AREA)
                          for k in range(P.shape[-1])], -1)
        lab = P.argmax(-1).astype(np.uint8)
        r0, c0 = int(round((ty - y) / (cell * step))), int(round((tx - x) / (cell * step)))
        h, w = min(lab.shape[0], rows - r0), min(lab.shape[1], cols - c0)
        out[r0:r0 + h, c0:c0 + w] = lab[:h, :w]
        if progress:
            progress((n + 1) / len(tiles))
    return out, cell * step


def run_bytes(model, slide, region=None):
    """About how much memory running `model` on the (opened) slide holds: the map, its picture and what is saved,
    plus a tile's working space."""
    ds, cell = _cell_px(slide, float(model["mpp"]))
    width, height = region[2:] if region is not None else (slide.width, slide.height)
    unit = ds if model.get("kind") == "deep" else cell
    px = min(MAP_PIXELS, (width / unit) * (height / unit))
    return int(px * (1 + 4 + 4 + 1) + 300 * 1024 ** 2)


# ---------------------------------------------------------------- small pieces (a post-processing step)
def piece_cells(min_area, cell_px, slide_mpp):
    """How many map cells a piece may have and still be removed: pieces of `min_area` µm² or smaller go. 0 when
    it is off, or the slide has no pixel size (no µm² to go by). `cell_px`: level-0 px per map cell."""
    a = float(min_area or 0)
    if a <= 0 or not slide_mpp:
        return 0
    return int(a // ((cell_px * slide_mpp) ** 2))


def remove_small(cells, max_cells):
    """A class map with every piece (8-connected) of at most `max_cells` cells given the class of the nearest
    piece that stays: a speck of one class inside another takes that class, a small hole is filled. 255
    (no class) is left as it is. The map itself when there is nothing to remove."""
    if max_cells < 1 or cells.size == 0:
        return cells
    small = np.zeros(cells.shape, bool)
    for k in np.unique(cells):
        if k == 255:
            continue
        n, lab, st, _c = cv2.connectedComponentsWithStats((cells == k).astype(np.uint8), connectivity=8)
        tiny = np.flatnonzero(st[:, cv2.CC_STAT_AREA] <= max_cells)
        tiny = tiny[tiny > 0]
        if len(tiny):
            lut = np.zeros(n, bool)
            lut[tiny] = True
            small |= lut[lab]
    if not small.any() or small.all():                  # nothing to remove, or nothing would be left to fill from
        return cells
    # each removed cell takes the class of the nearest kept cell (OpenCV labels every kept cell, and gives each
    # removed one the label of the kept cell nearest to it)
    _d, lab = cv2.distanceTransformWithLabels(small.astype(np.uint8), cv2.DIST_L2, 5,
                                              labelType=cv2.DIST_LABEL_PIXEL)
    kept = ~small
    lut = np.zeros(int(lab.max()) + 1, np.uint8)
    lut[lab[kept]] = cells[kept]
    out = cells.copy()
    out[small] = lut[lab[small]]
    return out


def map_image(cells, classes):
    """The class map as a picture: (h, w, 4) uint8, each class in its color (opaque)."""
    img = np.zeros(cells.shape + (4,), np.uint8)
    for k, c in enumerate(classes):
        h = c["color"].lstrip("#")
        img[cells == k] = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
    return img


def cells_from_image(img, classes):
    """The class map back from its picture (the saved result), by color; 255 where no class matches."""
    out = np.full(img.shape[:2], 255, np.uint8)
    for k, c in enumerate(classes):
        h = c["color"].lstrip("#")
        rgb = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        out[(img[..., 0] == rgb[0]) & (img[..., 1] == rgb[1]) & (img[..., 2] == rgb[2]) & (img[..., 3] > 0)] = k
    return out


def mask_geometry(mask, px, min_area_px2=0.0):
    """Polygons (slide px, holes kept) of a 0/1 cell mask; `px` slide px per cell; pieces under min_area dropped."""
    m = (mask > 0).astype(np.uint8)
    if not m.any():
        return anno.EMPTY
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    hier = hier[0]
    polys = []
    for i, c in enumerate(cs):
        if hier[i][3] != -1 or len(c) < 3:          # holes are handled with their outer ring
            continue
        outer = (c[:, 0, :].astype(float) + 0.5) * px
        holes = []
        j = hier[i][2]
        while j != -1:
            if len(cs[j]) >= 3:
                holes.append((cs[j][:, 0, :].astype(float) + 0.5) * px)
            j = hier[j][0]
        p = shapely.make_valid(shapely.Polygon(outer, holes))
        p = anno.polygonal(p)
        if not p.is_empty and p.area >= min_area_px2:
            polys.append(p)
    if not polys:
        return anno.EMPTY
    return anno.polygonal(shapely.union_all(polys)).simplify(px * 0.5)


# ---------------------------------------------------------------- deep: training crops, the trainer, the decoder
def crop_at(slide, geoms, mpp, x, y):
    """One training crop (CROP model px a side at (x, y), level-0 px), or None when under 1 % of it is labeled:
    (f4, f8, f16 float16 maps, rgb uint8 (3, C, C), lab uint8 (C, C), 255: unlabeled)."""
    ds, _c = _cell_px(slide, mpp)
    span = CROP * ds
    box = shapely.box(x, y, x + span, y + span)
    lab = np.full((CROP, CROP), 255, np.uint8)
    for k, g in enumerate(geoms):
        if not g.is_empty and g.intersects(box):
            m = anno.rasterize(g, x, y, span, span, ds)[:CROP, :CROP]
            lab[:m.shape[0], :m.shape[1]][m > 0] = k
    if (lab != 255).mean() < 0.01:
        return None
    M = f = CROP_MARGIN
    rgb = features.read_rgb(slide, x - M * ds, y - M * ds, span + 2 * M * ds, span + 2 * M * ds, mpp)
    side = CROP + 2 * M
    if rgb.shape[:2] != (side, side):
        rgb = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA)
    f4, f8, f16 = encode_maps(rgb)
    return (f4[0, :, f // 4:(f + CROP) // 4, f // 4:(f + CROP) // 4].astype(np.float16),
            f8[0, :, f // 8:(f + CROP) // 8, f // 8:(f + CROP) // 8].astype(np.float16),
            f16[0, :, f // 16:(f + CROP) // 16, f // 16:(f + CROP) // 16].astype(np.float16),
            rgb[M:M + CROP, M:M + CROP].transpose(2, 0, 1).copy(), lab)


def train_python():
    """The Python that trains deep models: the training environment's (PyTorch with CUDA, see training_tools.py) when
    it is there, else DIVA's own (whose PyTorch must then have CUDA: the trainers refuse the processor)."""
    from . import training_tools
    return training_tools.python() or sys.executable


_dec = {}
_dec_lock = threading.Lock()


def decoder_session(model):
    """An ONNX session for a deep model's decoder (DirectML on the GPU when it works, else the CPU), made once."""
    data = bytes(np.asarray(model["head"]["decoder"], np.uint8))
    key = (model.get("id"), len(data), hash(data[:4096]), hash(data[-4096:]))
    with _dec_lock:
        if key not in _dec:
            ort = resources.onnxruntime()
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.intra_op_num_threads = resources.cpu_threads()   # (processor only) one core left free
            s = None
            if not os.getenv("DIVA_AREA_CPU") and "DmlExecutionProvider" in ort.get_available_providers():
                opts.enable_mem_pattern = False
                try:
                    with resources.GPU_LOCK:
                        s = ort.InferenceSession(data, opts, providers=[("DmlExecutionProvider",
                                                                         resources.dml_options())])
                except Exception as e:
                    s = None
                    resources.gpu_failed(f"Area segmentation model {model.get('name', '')!r}", e)
            if s is None:
                s = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
            _dec.clear()
            _dec[key] = s
        return _dec[key]


def classify_deep(slide, model, cancel=None, progress=None, region=None):
    """The slide's class map from a deep model: (classes (h, w) uint8, level-0 px per map pixel). A class for every
    model pixel, or every few when the slide is big (at most MAP_PIXELS)."""
    dec = decoder_session(model)
    mpp = float(model["mpp"])
    smpp = slide.mpp or 0.5
    ds = max(mpp, smpp) / smpp
    x0, y0, width, height = region or (0, 0, slide.width, slide.height)
    total = (width / ds) * (height / ds)
    step = max(1, int(np.ceil(np.sqrt(total / MAP_PIXELS))))
    rows, cols = int(np.ceil(height / (ds * step))), int(np.ceil(width / (ds * step)))
    out = np.zeros((rows, cols), np.uint8)
    M = CROP_MARGIN
    tiles = list(_tiles(x0, y0, x0 + width, y0 + height, ds))
    for n, (tx, ty, tw, th) in enumerate(tiles):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Canceled")
        # what the tile covers (a small area, the last row and column: less than a whole one), on the network's grid
        W, H = (min(TILE, 16 * max(1, int(np.ceil(v / ds / 16 - 1e-6)))) for v in (tw, th))
        size = (W + 2 * M, H + 2 * M)
        rgb = features.read_rgb(slide, tx - M * ds, ty - M * ds, size[0] * ds, size[1] * ds, mpp)
        if rgb.shape[1::-1] != size:
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        f4, f8, f16 = encode_maps(rgb)
        x = (rgb.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
        logits = resources.gpu_run(dec, {"f4": f4, "f8": f8, "f16": f16, "x": x})[0][0][:, M:M + H, M:M + W]
        if step > 1:
            small = tuple(TILE // step if v == TILE else -(-v // step) for v in (W, H))
            logits = np.stack([cv2.resize(c, small, interpolation=cv2.INTER_AREA)
                               for c in logits])
        lab = logits.argmax(0).astype(np.uint8)
        r0, c0 = int(round((ty - y0) / (ds * step))), int(round((tx - x0) / (ds * step)))
        h, w = min(lab.shape[0], rows - r0, int(np.ceil(th / (ds * step)))), \
            min(lab.shape[1], cols - c0, int(np.ceil(tw / (ds * step))))
        out[r0:r0 + h, c0:c0 + w] = lab[:h, :w]
        if progress:
            progress((n + 1) / len(tiles))
    return out, ds * step


class DeepTrainer:
    """The deep decoder's trainer (deep_train.py) in its own process, started at once so PyTorch and the graphics card
    get ready while the crops are read. Crops go to it in numbered chunk files as they are read (send); flag files
    steer it (inputs_done, live, preview, finish). Its JSON lines go to `on_line(dict)` from a reader thread."""

    def __init__(self, nc, steps, on_line, n_check=0, init=None):
        """`init`: the weights to start from (torch state bytes; Continue training)."""
        import shutil
        self._rm = shutil.rmtree
        self.tmp = Path(tempfile.mkdtemp(prefix="diva_deep_"))
        self.dst = self.tmp / "decoder.onnx"
        self.nc, self.k, self.last, self.err = nc, 0, {}, []
        script = Path(__file__).with_name("deep_train.py")
        flags = 0x08000000 if os.name == "nt" else 0          # no console window
        args = [train_python(), str(script), str(self.tmp), str(self.dst), str(int(steps)), str(int(n_check))]
        if init is not None:
            w = self.tmp / "init.pt"
            w.write_bytes(bytes(np.asarray(init, np.uint8)))
            args.append(str(w))
        self.proc = subprocess.Popen(args,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=flags)
        threading.Thread(target=lambda: self.err.extend(self.proc.stderr.readlines()), daemon=True).start()

        def read():
            for line in self.proc.stdout:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("done"):
                    self.last = d
                try:
                    on_line(d)
                except Exception as e:                       # (never stop reading its lines)
                    sessionlog.error(f"deep trainer line: {e}", (type(e), e, e.__traceback__))
        self.reader = threading.Thread(target=read, name="deep-trainer-lines", daemon=True)
        self.reader.start()

    def running(self):
        return self.proc.poll() is None

    def send(self, crops):
        """Crops [(f4, f8, f16, rgb, lab, val, id)] as one chunk (written beside, then moved into place)."""
        if not crops:
            return
        self.k += 1
        part, final = self.tmp / f"chunk_{self.k:05d}.part", self.tmp / f"chunk_{self.k:05d}.npz"
        with open(part, "wb") as f:
            np.savez(f, f4=np.stack([c[0] for c in crops]), f8=np.stack([c[1] for c in crops]),
                     f16=np.stack([c[2] for c in crops]), rgb=np.stack([c[3] for c in crops]),
                     lab=np.stack([c[4] for c in crops]), val=np.array([c[5] for c in crops], bool),
                     ids=np.array([c[6] for c in crops], np.int64), n_classes=self.nc)
        os.replace(part, final)

    def flag(self, name, on=True):
        f = self.tmp / name
        if on and not f.exists():
            f.write_text("1")
        elif not on and f.exists():
            try:
                f.unlink()
            except OSError:
                pass

    def result(self):
        """(decoder ONNX bytes, its last line, its weights as torch state bytes or None) once it has ended; an
        error saying why when it failed."""
        self.proc.wait()
        self.reader.join(5)
        if self.proc.returncode != 0 or not self.dst.exists():
            tail = "".join(self.err[-6:]).strip()
            sessionlog.log("job", f"area segmentation trainer stopped (code {self.proc.returncode}):\n"
                                  + "".join(self.err[-60:]).strip())
            if "No module named 'torch'" in tail:
                raise RuntimeError("finish the one-time setup first (Train tab)")
            if self.proc.returncode == 3:
                raise RuntimeError("the training slides have no labeled crops (or every one was kept back)")
            raise RuntimeError(tail.splitlines()[-1] if tail else f"the trainer stopped (code {self.proc.returncode})")
        pt = Path(str(self.dst) + ".pt")
        return self.dst.read_bytes(), self.last, (pt.read_bytes() if pt.exists() else None)

    def close(self):
        if self.running():
            self.proc.kill()
        self.proc.wait()
        self.reader.join(5)
        self._rm(self.tmp, ignore_errors=True)


# ---------------------------------------------------------------- jobs (a worker thread)
class TrainJob(QObject):
    """Train a model on its slides: collect the labeled cells, then fit the head. Signals arrive on the interface
    thread (queued). While it reads it already trains on what it has, so the curve (held-out accuracy against time,
    with the share of the sample read) starts within seconds and `snapshot` carries the model as it is now for the
    Live Preview: the area classifier refits every PREVIEW_EVERY s or so; area segmentation's network trains in its
    own process from the first crops on (see _run_deep). finish_now() stops reading and finishes on what is read.
    update_labels(slide, geoms): labels changed while it trains: the tiles (crops) they touch are read again first,
    so corrections join without a restart. It trains until finish_now() (Stop): it never stops on its own."""
    progress = Signal(str, float)
    stage = Signal(str)                 # the bar's stage: "validation" (reading the areas it is checked on), then
                                        # "training" (reading what it learns from; the bar starts over)
    curve = Signal(object)              # {"t": [s], "read": [share read], "acc": [held-out accuracy]} (+ deep:
                                        # "train", "val": losses)
    snapshot = Signal(object)           # the model so far: area classifier: its head; segmentation: {"decoder": bytes}
    finished = Signal(object)           # {"head", "metrics", "curve", "secs", "device", "cells"}
    failed = Signal(str)

    def __init__(self, model, items, plan=None, resume=False, cache=None):
        """`items`: [(slide, [labeled geometry per class])] (read from the database on the interface thread);
        `plan`: training_plan(model, items), when already worked out. `resume` (Continue training): it starts from
        the model as trained (its head, or its network's weights), its curve carrying on. Either way it trains until
        finish_now() (the Train tab's Stop): nothing stops it on its own.
        `cache` (area classifier, continuing): what the last run read (its "cache" in `finished`): it carries on from
        the next tile it hadn't read, reading again only tiles whose labels changed since; without it (or for other
        slides or settings) it reads from the start."""
        super().__init__()
        self.model, self.items, self.plan = dict(model), list(items), plan
        self.resume = bool(resume and model.get("head") is not None)
        self.cache = cache if self.resume else None
        self.from_cache = False
        self._cancel = threading.Event()
        self._enough = threading.Event()
        self._first_fit = threading.Event()
        self._stop_lock = threading.Lock()
        self._live = threading.Event()
        self._wake = threading.Event()
        self._ulock = threading.Lock()
        self._updates = []
        self.thread = None

    def start(self):
        area_helper.close()                              # (training wants the graphics card's memory)
        self.thread = threading.Thread(target=self._run, name="tissue-train", daemon=True)
        self.thread.start()

    def cancel(self):
        self._cancel.set()

    def finish_now(self):
        """Stop reading and finish on what has been read (the curve shows when that is enough)."""
        with self._stop_lock:
            cancelling = self.model.get("kind") == "deep" and not self._first_fit.is_set()
            (self._cancel if cancelling else self._enough).set()
        self._wake.set()
        return cancelling

    def set_live(self, on):
        """The Live Preview is open (area segmentation then saves snapshots of its network for it). Training ends
        the same way with or without it."""
        (self._live.set if on else self._live.clear)()
        self._wake.set()

    def update_labels(self, slide, geoms):
        """A slide's labeled geometry per class, changed while training (any thread)."""
        with self._ulock:
            self._updates.append((slide, list(geoms)))
        self._wake.set()

    def _take_updates(self, span_of):
        """The changed labels since last asked: [(slide index, [(x, y) units to read again])]. A slide not trained on
        yet is added to the items."""
        with self._ulock:
            ups, self._updates = self._updates, []
        out = []
        for slide, geoms in ups:
            source = source_image(slide)
            si = next((i for i, (s, _g) in enumerate(self.items) if source_image(s) == source), None)
            if si is None:
                slide.open()
                old = [anno.EMPTY] * len(geoms)
                self.items.append((slide, geoms))
                si = len(self.items) - 1
            else:
                slide, old = self.items[si]
                self.items[si] = (slide, geoms)
            diff = [anno.polygonal(o.symmetric_difference(g)) for o, g in zip(old, geoms)]
            changed = anno.polygonal(shapely.union_all([d for d in diff if not d.is_empty])) if any(
                not d.is_empty for d in diff) else anno.EMPTY
            if changed.is_empty:
                continue
            out.append((si, [(x, y) for x, y, _a in plan_units(slide, [changed], span_of(slide))]))
        return out

    def _split(self, per_slide, nc, mpp, chk=None):
        """(training [(X, y)], validation [(X, y)], how it was validated). `chk`: per slide, which cells come from
        the check tiles: the validation is then only theirs (the fixed check set the curve scores on)."""
        share = float(self.model.get("val_share", 20)) / 100
        mode = self.model.get("val_mode", "areas")
        if mode == "off":
            return [d[:2] for d in per_slide], [], "Validation off"
        if mode == "slides":
            val_idx = set(self.model.get("_held_out", ()))
            if not val_idx:
                return [d[:2] for d in per_slide], [], "No separate labeled slides"
            tr = [per_slide[j][:2] for j in range(len(per_slide)) if j not in val_idx]
            va = [per_slide[j][:2] if chk is None else (per_slide[j][0][chk[j]], per_slide[j][1][chk[j]])
                  for j in val_idx]
            return tr, va, f"{len(va)} held-out slide{'s' if len(va) != 1 else ''}"
        tr, va, ms = split_areas(per_slide, share, nc, masks=True)
        if chk is not None:
            va = [(X[m & c], y[m & c]) for (X, y, _rc), m, c in zip(per_slide, ms, chk)]
        block_um = BLOCK * STRIDE * max(mpp, min(s.mpp or 0.5 for s, _g in self.items))
        return tr, va, (f"held-out {block_um:.0f} µm areas of every slide" +
                        ("; only one slide has labels, so not whole slides" if mode == "slides" else ""))

    @staticmethod
    def _per_slide(parts, check=None, keep_empty=False):
        """[(X, y, rc)] of each slide with cells (`parts`: per slide, {unit: (X, y, rc)}); with `check` (a set of
        (slide index, x, y) tiles), also per slide which cells come from those tiles."""
        out = [(np.concatenate([q[0] for q in p.values()]), np.concatenate([q[1] for q in p.values()]),
                np.concatenate([q[2] for q in p.values()])) if p else
               (np.empty((0, 104), np.float32), np.empty(0, np.int64), np.empty((0, 2), np.int64))
               for p in parts if p or keep_empty]
        if check is None:
            return out
        chk = [np.concatenate([np.full(len(q[1]), (si,) + k in check) for k, q in p.items()]) if p else
               np.empty(0, bool) for si, p in enumerate(parts) if p or keep_empty]
        return out, chk

    def _preview(self, parts, nc, mpp, head, check=None):
        """A quick fit on what has been read so far: (head, held-out accuracy, training loss, validation loss), or
        None (not two classes yet, or nothing to check on). `check`: the check tiles, whose kept-back areas alone
        score it (the same areas at every point)."""
        per_slide, chk = self._per_slide(parts, check or set(), self.model.get("val_mode") == "slides")
        if not per_slide:
            return None
        tr, va, _how = self._split(per_slide, nc, mpp, chk if check else None)
        y = np.concatenate([b for _, b in tr]).astype(np.int64)
        yv = np.concatenate([b for _, b in va]).astype(np.int64) if va else np.zeros(0, np.int64)
        if check and len(set(yv.tolist())) < 2:          # the check tiles hold too few classes kept back: all of it
            tr, va, _how = self._split(per_slide, nc, mpp)
            yv = np.concatenate([b for _, b in va]).astype(np.int64) if va else np.zeros(0, np.int64)
        if len(set(y.tolist())) < 2:
            return None
        X = np.concatenate([a for a, _ in tr])
        Xv = np.concatenate([a for a, _ in va]) if va else X[:0]
        X, y = _cap(X, y, nc, np.random.default_rng(2), PREVIEW_PER_CLASS)
        Xv, yv = _cap(Xv, yv, nc, np.random.default_rng(3), PREVIEW_PER_CLASS)    # (the same part every time)

        def step(_tl, _vl):
            if self._cancel.is_set():
                raise RuntimeError("Canceled")
        head, tl, vl = fit(X, y, Xv, yv, nc, maxiter=40 if head is None else 20, on_step=step, init=head)
        return head, scores(head, Xv, yv, nc).get("accuracy"), (tl[-1] if tl else None), (vl[-1] if vl else None)

    def _start_curve(self):
        """The curve to fill in, and the time it starts at: continuing, the model's curve carries on."""
        cv = self.model.get("curve") or {}
        if self.resume and cv.get("t"):
            out = {k: list(cv.get(k) or []) for k in ("t", "read", "acc", "train", "val")}
            if self.model.get("kind") == "deep" and cv.get("checkpoint"):    # (still the saved one until beaten)
                out["checkpoint"] = dict(cv["checkpoint"])
            return out, float(out["t"][-1])
        return {"t": [], "read": [], "acc": [], "train": [], "val": []}, 0.0

    def _start_head(self):
        """The area classifier's fit to start from: the model's, when continuing."""
        h = self.model.get("head") if self.resume else None
        return {k: np.array(v) for k, v in h.items()} if h else None

    def _said(self, t0, curve, start, extra):
        """The log line of a finished training: its best and last points and where the time went. `start`: the
        curve's points from before (continuing)."""
        secs = time.perf_counter() - t0
        first = curve["t"][start] if len(curve["t"]) > start else 0.0
        text, ck = f"{len(curve['t']) - start:,} points", curve.get("checkpoint")
        if ck and curve["t"]:
            which = "training" if ck.get("of") == "train" else "validation"
            v = curve["train" if ck.get("of") == "train" else "val"][-1]
            text += (f", saved at {ck['time'] - first:.0f} s of {curve['t'][-1] - first:.0f} s with {which} loss "
                     f"{ck['loss']:.4g}" + (f", last {v:.4g}" if v is not None else ""))
        sessionlog.log("job", f"training '{self.model.get('name')}' details: {extra}, {text}")
        sessionlog.log("job", f"training '{self.model.get('name')}' steps: "
                              + resources.steps_text(resources.steps_end(), secs))

    def _run(self):
        t0 = time.perf_counter()
        resources.steps_begin()
        try:
            names = [c["name"] for c in self.model["classes"]]
            nc = len(names)
            mpp = float(self.model["mpp"])
            if self._cancel.is_set():
                raise RuntimeError("Canceled")
            if self.model.get("val_mode") == "slides" and "_held_out" not in self.model:
                self.model["_held_out"] = whole_slide_holdout(
                    [[g.area for g in gs] for _s, gs in self.items], self.model.get("val_share", 20) / 100)
            _s, dev = encoder()
            if self.model.get("kind") == "deep":
                return self._run_deep(t0, nc, mpp, dev)
            for s, _g in self.items:
                s.open()
            plan = self.plan or training_plan(self.model, self.items)
            need = np.array(plan["need"], np.int64)
            fits = max(1, plan["room"] // CELL_BYTES)
            got = np.zeros(nc, np.int64)
            rng_tiles = np.random.default_rng(1)
            parts = [{} for _ in self.items]                 # per slide: {(tx, ty): (X, y, rc)}
            units = list(plan["units"])                      # the most it reads (it stops sooner when it stops
            n_base = plan.get("base", len(units))            # improving; `base`: the sample it aims for)
            n_check = int(np.clip(round(CHECK_SHARE * len(units)), CHECK_MIN, CHECK_MAX)) if units else 0
            if self.model.get("val_mode") == "slides":
                vs = self.model.get("_held_out", ())
                first = [u for u in units if u[0] in vs][:(n_check + 1) // 2]
                units = first + [u for u in units if u not in set(first)]
            check = set(units[:n_check])                     # read first: their kept-back areas score every point
            todo = collections.deque(units)
            again = collections.deque()                      # tiles whose labels changed: read first
            n, done = len(todo), 0
            lv = {"best": None, "since": 0, "why": None}     # the validation loss so far: still improving?
            total_need = max(1, int(need.sum()))
            curve, t_off = self._start_curve()
            n_start = len(curve["t"])
            st = {"head": self._start_head(), "last": time.perf_counter(), "cost": 0.0, "changed": False}
            c = self.cache
            if (c is not None and c.get("mpp") == mpp and c.get("nc") == nc and len(c["slides"]) == len(self.items)
                    and all(a is b for a, (b, _g) in zip(c["slides"], self.items))):
                # the tiles the last run read, kept: carry on from the next one it hadn't read
                self.from_cache = True
                units, check, n_check = list(c["units"]), set(c["check"]), c["n_check"]
                parts = [dict(p) for p in c["parts"]]
                done = int(c["done"])
                n = len(units)
                todo = collections.deque(units[done:])
                for p in parts:
                    for _X, yy, _rc in p.values():
                        got += np.bincount(yy, minlength=nc)[:nc]
                for i, (s_, geoms) in enumerate(list(self.items)):     # labels changed since: those tiles again
                    old = c["geoms"][i]
                    if any(shapely.to_wkb(a) != shapely.to_wkb(b) for a, b in zip(old, geoms)):
                        self.items[i] = (s_, old)
                        self.update_labels(s_, geoms)

            def read_share():
                return float(np.minimum(got, need).sum()) / total_need

            def point(force=False):
                """A quick fit on what is read so far: a curve point and a snapshot for the Live Preview."""
                if not force and time.perf_counter() - st["last"] < max(PREVIEW_EVERY, 3 * st["cost"]):
                    return
                if done < min(n_check, n) and not self._enough.is_set():
                    return                                   # the check set isn't all read yet
                c0 = time.perf_counter()
                pv = self._preview(parts, nc, mpp, st["head"], check)
                st["last"] = time.perf_counter()
                st["cost"] = st["last"] - c0
                if pv is not None:
                    st["head"], st["changed"] = pv[0], False
                    curve["t"].append(t_off + time.perf_counter() - t0)
                    curve["read"].append(read_share())
                    curve["acc"].append(pv[1])
                    curve["train"].append(pv[2])
                    curve["val"].append(pv[3])
                    self.curve.emit(copy.deepcopy(curve))
                    self.snapshot.emit({k: np.array(v) for k, v in pv[0].items()})
                    v = pv[3]
                    if v is not None and (lv["best"] is None or v < lv["best"] - max(LEVEL_REL * lv["best"], LEVEL_ABS)):
                        lv["best"], lv["since"] = v, 0
                    elif v is not None:
                        lv["best"], lv["since"] = min(lv["best"], v), lv["since"] + 1

            span_of = lambda s: TILE * _cell_px(s, mpp)[0]
            while True:
                if self._cancel.is_set():
                    raise RuntimeError("Canceled")
                for si, where in self._take_updates(span_of):   # changed labels: those tiles again, first
                    while len(parts) < len(self.items):
                        parts.append({})
                    for xy in where:
                        old = parts[si].pop(xy, None)
                        if old is not None:
                            got -= np.bincount(old[1], minlength=nc)[:nc]
                        again.append((si,) + xy)
                    st["changed"] = True
                    lv["since"] = 0                          # new labels: give them a chance
                now = curve["acc"][-1] if curve["acc"] else None
                so_far = f", {now * 100:.1f}%" if now is not None else ""
                trend = "not improving" if lv["since"] >= 2 else "improving"
                if again:
                    si, tx, ty = again.popleft()
                    self.progress.emit(f"Learning your change{so_far}", -1.0)
                    full = set()
                elif todo and not (self._enough.is_set() and curve["acc"]):
                    si, tx, ty = todo.popleft()
                    done += 1
                    if done <= n_check:                      # the bar, red: the validation areas
                        if done == 1:
                            self.stage.emit("validation")
                        self.progress.emit(f"Reading validation areas {done}/{min(n_check, n)}",
                                           done / max(1, min(n_check, n)))
                    else:                                    # then, gray and from 0: the training tiles
                        if done == n_check + 1 or not st.get("staged"):
                            self.stage.emit("training")
                            st["staged"] = True
                        k, of = done - n_check, max(1, n - n_check)
                        self.progress.emit(f"Reading training tiles {k}/{of}, {trend}{so_far}", k / of)
                    full = {k for k in range(nc) if got[k] >= EXTRA * need[k]}   # plenty of these: left out
                elif self._enough.is_set():                 # Stop: finish on what is read
                    if st["changed"] or not curve["acc"]:
                        point(force=True)
                    break
                else:                                       # all read: it goes on refining its fit (and takes
                    self.progress.emit(f"All tiles read, {trend}{so_far}", -1.0)   # label changes) until Stop
                    point()
                    self._wake.wait(0.25)
                    self._wake.clear()
                    continue
                point()
                s, geoms = self.items[si]
                r = collect_tile(s, geoms, mpp, tx, ty, skip=full, limit=plan.get("per_tile"), rng=rng_tiles)
                if r is not None:
                    old = parts[si].get((tx, ty))
                    if old is not None:
                        got -= np.bincount(old[1], minlength=nc)[:nc]
                    parts[si][(tx, ty)] = r
                    got += np.bincount(r[1], minlength=nc)[:nc]
                if not again and st["changed"]:
                    point(force=True)                       # corrections show at once
                if todo and got.sum() >= fits:
                    lv["why"] = "memory"
                    todo.clear()
            per_slide = self._per_slide(parts, keep_empty=self.model.get("val_mode") == "slides")
            if not any(len(y) for _, y, _ in per_slide):
                raise RuntimeError("the training slides have no annotations in the layers linked to the classes")
            have = set(np.concatenate([y for _X, y, _rc in per_slide]).tolist())
            if len(have) < 2:
                raise RuntimeError("at least two classes need labeled areas")
            rng = np.random.default_rng(0)
            # validation: areas of every slide (blocks, the same ones the curve checked on), or whole held-out slides
            tr, va, how = self._split(per_slide, nc, mpp)
            X = np.concatenate([a for a, _ in tr]); y = np.concatenate([b for _, b in tr]).astype(np.int64)
            Xv = np.concatenate([a for a, _ in va]) if va else X[:0]
            yv = np.concatenate([b for _, b in va]).astype(np.int64) if va else y[:0]
            X, y = _cap(X, y, nc, rng)
            Xv, yv = _cap(Xv, yv, nc, rng)
            self.progress.emit(f"Fitting the classifier on {len(y):,} labeled cells", -1.0)

            def step(tl, vl):
                self.progress.emit(f"Fitting the classifier on {len(y):,} labeled cells", -1.0)
                if self._cancel.is_set():
                    raise RuntimeError("Canceled")
            head, tl, vl = fit(X, y, Xv, yv, nc, on_step=step, init=st["head"])
            met = scores(head, Xv, yv, nc)
            met["validated_on"] = how
            met["cells"] = {"train": int(len(y)), "val": int(len(yv))}
            why = "finish" if self._enough.is_set() else lv["why"] or "limit"
            met["stopped"] = why
            met["read_tiles"] = done
            curve["stop"] = [why]
            if "accuracy" in met:                            # the last point: the final model, on the check set
                ps, chk = self._per_slide(parts, check, self.model.get("val_mode") == "slides")
                _t, vac, _h = self._split(ps, nc, mpp, chk)
                yc = np.concatenate([b for _, b in vac]).astype(np.int64) if vac else np.zeros(0, np.int64)
                Xc = np.concatenate([a for a, _ in vac]) if len(yc) else Xv
                Xc, yc = _cap(Xc, yc if len(yc) else yv, nc, np.random.default_rng(3), PREVIEW_PER_CLASS)
                curve["t"].append(t_off + time.perf_counter() - t0)
                curve["read"].append(read_share())
                curve["acc"].append(scores(head, Xc, yc, nc).get("accuracy", met["accuracy"]))
                curve["train"].append(tl[-1] if tl else None)
                curve["val"].append(val_loss_of(head, Xc, yc, y, nc))
                curve["checkpoint"] = _saved_point(curve)         # (the last fit is the model)
                self.curve.emit(copy.deepcopy(curve))
            self.snapshot.emit({k: np.array(v) for k, v in head.items()})
            cache = {"mpp": mpp, "nc": nc, "slides": [s_ for s_, _g in self.items],
                     "geoms": [list(g) for _s, g in self.items], "units": units, "check": sorted(check),
                     "n_check": n_check, "parts": parts, "done": done}
            self._said(t0, curve, n_start, f"{done:,} of {n:,} tiles read, {len(y):,} training and {len(yv):,} "
                                           "validation cells")
            self.finished.emit({"head": head, "metrics": met, "curve": curve, "cache": cache,
                                "secs": time.perf_counter() - t0, "device": dev})
        except Exception as e:
            sessionlog.failure(f"training {self.model.get('name')!r}", e)
            self.failed.emit(str(e) if str(e) == "Canceled" else f"{e}")


def _run_deep(self, t0, nc, mpp, dev):
    """The deep model: the trainer process starts at once; crops are read (encoder on the GPU through DirectML) and
    sent to it in small chunks while it already trains on those it has. Kept-back crops are fixed from the start (a
    crop by its own place on the slide, as split_areas does for blocks; or whole slides), so its accuracy on them is
    comparable from the first point. Changed labels: their crops read again and sent (they replace the old ones).
    Snapshots of the network go to `snapshot` while the Live Preview is open."""
    for s, _g in self.items:
        s.open()
    plan = self.plan or training_plan(self.model, self.items)
    todo = collections.deque(plan["units"])
    n_plan = max(1, min(len(todo), MAX_CROPS))
    share = float(self.model.get("val_share", 20)) / 100
    mode = self.model.get("val_mode", "areas")
    val_slides = self.model.get("_held_out", set()) if mode == "slides" else None
    if mode == "slides":
        nv = len(val_slides)
        how = f"{nv} held-out slide{'s' if nv != 1 else ''}" if nv else "No separate labeled slides"
    else:
        how = "Validation off" if mode == "off" else "held-out areas of every slide"
    steps = 10 ** 9                                                           # (it trains until Stop)
    curve, t_off = self._start_curve()                                       # it levels off: deep_train.py)
    st = {"device": "CPU", "sent": 0, "kept": 0, "reading": True, "state": "improving"}
    n_start, said_at, name = len(curve["t"]), [0.0], self.model.get("name")

    def line(d):
        if "device" in d:
            st["device"] = d["device"]
            sessionlog.log("job", f"training '{name}': trainer ready on the {d['device']} after "
                                  f"{time.perf_counter() - t0:.1f} s")
        if "step" in d and not d.get("done") and time.perf_counter() - said_at[0] >= LOG_EVERY:
            said_at[0] = time.perf_counter()            # now and then: how far it is, should it end badly
            num = lambda k: f"{d[k]:.4g}" if d.get(k) is not None else "none"
            sessionlog.log("job", f"training '{name}': round {d['step']:,}, {d.get('crops', 0):,} crops, training loss "
                                  f"{num('train')}, validation loss {num('val')}, learning rate {num('lr')}")
        if "state" in d:
            st["state"] = d["state"]
        if "step" in d:
            with self._stop_lock:
                if self._cancel.is_set():
                    return
                self._first_fit.set()
            curve["t"].append(t_off + time.perf_counter() - t0)
            curve["read"].append(min(1.0, st["kept"] / n_plan))
            for k in ("acc", "train", "val"):
                curve[k].append(d.get(k))
            if d.get("saved"):
                curve["checkpoint"] = _saved_point(curve)
            self.curve.emit(copy.deepcopy(curve))
        if "step" in d:
            so_far = f", {d['acc'] * 100:.1f}%" if d.get("acc") is not None else ""
            trend = st["state"]
            k, of = st.get("read", 0) - n_check, max(1, n_plan - n_check)
            if st["reading"] and k > 0:               # the bar, gray: the training crops read so far
                self.progress.emit(f"Reading training crops {k}/{of}, {trend}{so_far}", min(1.0, k / of))
            elif not st["reading"]:                   # all read: it trains until Stop (no bar)
                self.progress.emit(f"Training, {trend}{so_far}", -1.0)
        if "snapshot" in d:
            try:
                data = Path(d["snapshot"]).read_bytes()
                self.snapshot.emit({"decoder": np.frombuffer(data, np.uint8).copy()})
            except OSError:
                pass

    spans = {}

    def kept_back(si, x, y):
        if mode == "off":
            return False
        if val_slides is not None:
            return si in val_slides
        span = spans.setdefault(si, CROP * _cell_px(self.items[si][0], mpp)[0])
        key = np.array([int(round(y / span)) * 1_000_003 + int(round(x / span))], np.int64)
        with np.errstate(over="ignore"):
            return bool(_block_draw(si, key)[0] < share)

    # the check set first: kept-back crops that score every report (the same ones throughout)
    want = int(np.clip(round(CHECK_SHARE * n_plan), CHECK_MIN, 64))
    check = [u for u in todo if kept_back(*u)][:want]
    ck = set(check)
    todo = collections.deque(check + [u for u in todo if u not in ck])
    n_check = len(check)
    self.progress.emit("Starting trainer…", 0.0)
    state = (self.model.get("head") or {}).get("state") if self.resume else None
    if self._cancel.is_set():
        raise RuntimeError("Canceled")
    tr = DeepTrainer(nc, steps, line, n_check, init=state)
    try:
        sent_ids = set()
        buf, last_send = [], time.perf_counter()
        again = collections.deque()
        inputs_done = False

        def crop_id(si, x, y):
            span = spans.setdefault(si, CROP * _cell_px(self.items[si][0], mpp)[0])
            return si * 10 ** 12 + int(round(y / span)) * 10 ** 6 + int(round(x / span))

        def read(si, x, y):
            s, geoms = self.items[si]
            cid = crop_id(si, x, y)
            r = crop_at(s, geoms, mpp, x, y)
            if r is None:
                if cid in sent_ids:                     # its labels were removed: an empty crop drops it out
                    z = np.zeros
                    buf.append((z((24, CROP // 4, CROP // 4), np.float16), z((32, CROP // 8, CROP // 8), np.float16),
                                z((48, CROP // 16, CROP // 16), np.float16), z((3, CROP, CROP), np.uint8),
                                np.full((CROP, CROP), 255, np.uint8), False, cid))
                return
            f4, f8, f16, rgb, lab = r
            v = kept_back(si, x, y)
            if v:                                       # a kept-back crop's rim is used for neither side
                lab = lab.copy()
                R = CROP_RIM
                lab[:R], lab[-R:], lab[:, :R], lab[:, -R:] = 255, 255, 255, 255
            if cid not in sent_ids:
                st["kept"] += 1
            sent_ids.add(cid)
            buf.append((f4, f8, f16, rgb, lab, v, cid))

        span_of = lambda s: CROP * _cell_px(s, mpp)[0]
        while tr.running():
            if self._cancel.is_set():
                raise RuntimeError("Canceled")
            for si, where in self._take_updates(span_of):    # changed labels: those crops again, first
                again.extend((si,) + xy for xy in where)
            tr.flag("preview", self._live.is_set())       # the Live Preview open: snapshots of the network
            if self._enough.is_set():
                tr.send(buf)
                buf = []
                tr.flag("inputs_done")
                tr.flag("finish")
            if again:
                read(*again.popleft())
            elif todo and not self._enough.is_set() and st["kept"] < MAX_CROPS:
                read(*todo.popleft())
                st["read"] = st.get("read", 0) + 1
                if st["read"] == 1 and n_check:
                    self.stage.emit("validation")
                if st["read"] <= n_check:                # the bar, red: the validation crops
                    self.progress.emit(f"Reading validation crops {st['read']}/{n_check}", st["read"] / max(1, n_check))
                elif st["read"] == n_check + 1:          # then gray, from 0: the training crops
                    self.stage.emit("training")
            else:
                if not inputs_done:
                    tr.send(buf)
                    buf = []
                    tr.flag("inputs_done")
                    inputs_done, st["reading"] = True, False
                self._wake.wait(0.2)
                self._wake.clear()
            if buf and (len(buf) >= DEEP_CHUNK or time.perf_counter() - last_send >= DEEP_CHUNK_S):
                tr.send(buf)
                buf, last_send = [], time.perf_counter()
        if self._cancel.is_set():
            raise RuntimeError("Canceled")
        onnx, last, kept = tr.result()
    finally:
        tr.close()
    met = dict(last.get("metrics") or {})
    met["validated_on"] = how
    why = "finish" if self._enough.is_set() else last.get("why", "limit")
    curve["stop"] = [why]
    met["stopped"] = why
    c = last.get("crops") or {}
    met["crops"] = {"train": int(c.get("train", 0)), "val": int(c.get("val", 0))}
    if "accuracy" in met and len(curve["t"]) == n_start:       # stopped before its first point: the kept network's
        curve["t"].append(t_off + time.perf_counter() - t0)
        curve["read"].append(min(1.0, st["kept"] / n_plan))
        curve["acc"].append(met["accuracy"])
        curve["train"].append(None)
        curve["val"].append(last.get("val"))
    if last.get("kept") == "last":                       # nothing was picked as the best: the last weights are kept
        curve["checkpoint"] = _saved_point(curve)
    if curve["t"]:
        self.curve.emit(copy.deepcopy(curve))
    head = {"decoder": np.frombuffer(onnx, np.uint8)}
    if kept:                                             # its weights, to continue from
        head["state"] = np.frombuffer(kept, np.uint8)
    self.snapshot.emit({"decoder": head["decoder"].copy()})
    rate = last.get("lr")
    self._said(t0, curve, n_start, f"{last.get('steps', 0):,} rounds, learning rate "
                                   + (f"{rate:.3g} at the end" if rate is not None else "unknown")
                                   + f", {met['crops']['train']:,} training and {met['crops']['val']:,} validation crops")
    self.finished.emit({"head": head, "metrics": met, "curve": curve, "secs": time.perf_counter() - t0,
                        "device": st["device"]})


TrainJob._run_deep = _run_deep


def _saved_point(curve):
    """The curve's newest point as the saved model: {"time", "loss"} ("of": "train" when nothing was held back)."""
    loss, of = curve["val"][-1], "val"
    if loss is None:
        loss, of = curve["train"][-1], "train"
    return {"time": curve["t"][-1], "loss": float(loss), "of": of} if loss is not None else None


def _dur(s):
    return f"{s / 60:.0f} min" if s >= 90 else f"{s:.0f} s"


def _cap(X, y, nc, rng, most=MAX_PER_CLASS):
    keep = []
    for k in range(nc):
        idx = np.nonzero(y == k)[0]
        if len(idx) > most:
            idx = rng.choice(idx, most, replace=False)
        keep.append(idx)
    keep = np.concatenate(keep) if keep else np.zeros(0, int)
    return X[keep], y[keep]


class RunJob(QObject):
    """Run a trained model on one slide (a worker thread)."""
    progress = Signal(str, float)
    finished = Signal(object)           # {"slide", "cells", "px", "secs", "device"}
    failed = Signal(str)

    def __init__(self, model, slide, region=None):
        super().__init__()
        self.model, self.slide, self.region = model, slide, region
        self._cancel = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, name="tissue-run", daemon=True)
        self.thread.start()

    def cancel(self):
        self._cancel.set()

    def _isolated_map(self):
        """Run in the helper program (area_helper), so a native graphics crash can't take DIVA down; after such a
        crash once more, on the processor."""
        with tempfile.TemporaryDirectory(prefix="diva_area_run_") as folder:
            work = Path(folder)
            with resources.timed("handing over the model"):
                write_model(self.model, work / "model.npz")
            job = {"folder": folder, "slide": str(self.slide.path), "region": self.region, "id": self.model.get("id")}
            said = {}

            def on_message(m):
                said.update(m)
                if "progress" in m:
                    self.progress.emit(f"Classifying {self.slide.name} on the {said['device']}", float(m["progress"]))
            cpu, t0 = bool(os.environ.get("DIVA_AREA_CPU")), time.perf_counter()
            try:
                with resources.timed("the helper"):
                    started = area_helper.run(job, self._cancel, on_message, cpu)
            except area_helper.Crashed as e:
                if cpu:
                    raise
                sessionlog.log("job", f"{e}; once more on the processor")
                self.progress.emit("GPU worker stopped. Retrying on CPU", -1.0)
                with resources.timed("the helper"):
                    started = area_helper.run(job, self._cancel, on_message, True)
            # the helper's time by its own steps; what they don't account for is told apart from DIVA's own "other"
            self.steps = {**({"starting the helper": (1, started)} if started else {}), **said["steps"]}
            rest = time.perf_counter() - t0 - sum(secs for _n, secs in self.steps.values())
            self.steps["the helper, other"] = (1, max(0.0, rest))
            if rest >= resources.LEFT_S:
                sessionlog.log("job", f"the helper, other {rest:.1f} s: {said.get('left') or 'between DIVA and the helper'}")
            with resources.timed("handing over the result"):
                cells = np.load(work / "cells.npy", allow_pickle=False)
            return cells, float(said["px"]), said["device"]

    def _run(self):
        t0 = time.perf_counter()
        self.steps = {}
        resources.steps_begin()
        try:
            with resources.timed("opening the slide"):
                self.slide.open()
            if sys.platform == "win32" and getattr(self.slide, "is_real", False):
                raw, px, dev = self._isolated_map()
            else:
                with resources.timed("loading the model"):
                    _s, dev = encoder()
                run = classify_deep if self.model.get("kind") == "deep" else classify
                raw, px = run(self.slide, self.model, self._cancel,
                              lambda f: self.progress.emit(f"Classifying {self.slide.name} on the {dev}", f),
                              region=self.region)
            if self._cancel.is_set():
                raise RuntimeError("Canceled")
            # pieces at or under the model's minimum size take their surroundings' class, as the result is made
            # (on the whole map, so a piece across tiles counts whole)
            with resources.timed("measuring the areas"):
                cells = remove_small(raw, piece_cells(self.model.get("min_area"), px, self.slide.mpp))
                if isinstance(self.region, runs.LayerArea):          # outside the layer's shapes: no class
                    cells[~self.region.grid(cells.shape, px)] = 255
                self.progress.emit(f"Counting objects on {self.slide.name}", 1.0)
                summary, objs = runs.area_stats(cells, px, self.slide.mpp, self.model["classes"])
            origin = self.region[:2] if self.region is not None else (0, 0)
            if self.region is not None:
                objs["cx"] += origin[0]
                objs["cy"] += origin[1]
            secs, own = time.perf_counter() - t0, resources.steps_end()
            own.pop("the helper", None)                                  # (in self.steps, step by step)
            self.finished.emit({"slide": self.slide, "cells": cells, "px": px, "origin": origin,
                                "summary": summary, "objects": objs, "secs": secs, "device": dev,
                                "steps": resources.steps_text(resources.steps_sum(self.steps, own), secs)})
        except Exception as e:
            sessionlog.failure(f"running {self.model.get('name')!r} on {self.slide.name}", e)
            self.failed.emit(str(e))
