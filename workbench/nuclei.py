"""Ready-made nucleus detectors: they find every nucleus and DIVA keeps its center, a cell (cells.CellSet). They run
with ONNX Runtime (DirectML on any graphics card, the processor when there is none), through resources.gpu_run.

- InstanSeg brightfield_nuclei (bundled; Apache-2.0, trained on CC BY / Apache data): H&E and IHC at 0.5 µm/px. Its
  network gives a seed map; the nuclei's centers are its peaks above 0.7, at least 5 px apart (InstanSeg's own
  settings). The image is scaled by its 0.1 / 99.9 % brightness, as InstanSeg does, but once per run from the
  tissue rather than per tile, so a tile of nearly empty glass isn't stretched until its noise looks like nuclei.

InstanSeg is meant for 0.5 µm/px ("Standard"). It can also read at USER_MPP ("Fine"), where we have had better results
on small, crowded nuclei; a detector model the person makes (tissue_model.TRAIN_DETECTOR) always does.

A detector can be trained further on corrected dots (nucleus_training.py): the network stays as it is, and a small
`head` on its own features decides where the nuclei are. It joins the network as a few more ONNX layers, so a trained
detector runs exactly where the ready-made one does. Everywhere below, `head` None means the ready-made detector.

Tiles overlap by a margin and keep only the centers in their own middle part, so no nucleus is counted twice; only
tiles with tissue (features.tissue_mask) are read."""
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal

from . import features, resources, sessionlog

ASSETS = Path(__file__).parent / "assets" / "models"


DETECTORS = [
    {"key": "instanseg", "name": "InstanSeg", "long": "InstanSeg brightfield nuclei",
     "about": "Every nucleus, H&E and IHC",
     "mpp": 0.5, "tile": 1024, "margin": 32,
     "file": lambda: ASSETS / "instanseg_brightfield_nuclei.onnx",
     "licence": "Apache-2.0",
     "credits": "InstanSeg\nGoldsborough et al. 2024, arXiv 2408.15954\n"
                "Trained on TNBC 2018, LyNSeC, NuInsSeg, an IHC TMA set (CC BY 4.0)\nand CoNSeP (Apache 2.0)",
     "get": None},
]
BY_KEY = {d["key"]: d for d in DETECTORS}
DEFAULT = "instanseg"


def available(key):
    """The detector's model file, or None when it isn't on this computer."""
    d = BY_KEY.get(key)
    if d is None:
        return None
    f = d["file"]()
    return f if f.exists() else None


# ---- the trained part: features -> HIDDEN -> one chance per pixel
SCALES = ((32, 1), (64, 2), (128, 4), (256, 8))      # (channels, model px per feature px) of the features it reads
SEED_GAIN = 8.0                                      # the network's own seed map joins them, this much stronger
N_FEATURES = sum(c for c, _k in SCALES) + 1
HIDDEN = 48
BLUR = 5                                             # px: the pixels' answers are averaged this wide before the peaks
HEAD_SHAPES = {"w1": (HIDDEN, N_FEATURES), "b1": (HIDDEN,), "w2": (HIDDEN,), "b2": (), "cut": ()}


USER_MPP = 0.35                                      # µm/px: "Fine", and every detector model the person makes
DETAILS = [("Standard", 0.5), ("Fine", USER_MPP)]    # what Find nuclei and phenotyping can read at
DETAIL_TIP = "Detail\nFine (0.35 µm/px) finds more small, crowded nuclei than Standard (0.5), with more false finds"


def model_mpp(model=None):
    """The µm/px a detector model reads at: USER_MPP for one the person made, the chosen detail (InstanSeg's own at
    first) for the built-in one."""
    if model is None or model.get("builtin"):
        return float((model or {}).get("mpp") or BY_KEY[DEFAULT]["mpp"])
    return USER_MPP


def validate_head(head):
    """Raise ValueError unless `head` is a trained part this version can run. "plain" marks a training that found no
    more cells than the ready-made detector, which therefore runs as it is."""
    if "mpp" in head and not (np.shape(head["mpp"]) == () and 0.1 <= float(head["mpp"]) <= 2):
        raise ValueError("Invalid weights for a DIVA nucleus detector")
    if set(head) - {"mpp", "plain"} != set(HEAD_SHAPES) or any(np.shape(head[k]) != s or not np.isfinite(head[k]).all()
                                            for k, s in HEAD_SHAPES.items()):
        raise ValueError("Invalid weights for a DIVA nucleus detector")


def learned(head):
    """The head that changes what the network finds, or None: the ready-made detector's own answer is used."""
    return None if head is None or head.get("plain") else head


def head_version(head):
    """A short fingerprint of a trained part ("" for the ready-made detector)."""
    if not head:
        return ""
    from .tissue_model import model_version
    return model_version({"head": head})


def network(key, head=None, features_out=False):
    """The detector's ONNX file, as bytes, with more outputs: its features (f1, f2, f4, f8, named after SCALES), or
    `p`, the chance of a nucleus at each pixel according to a trained `head`."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    m = onnx.load(str(available(key)))
    g = m.graph
    widths = {t.name: t.dims[0] for t in g.initializer if len(t.dims) == 4}
    conv = {n.output[0]: widths.get(n.input[1]) for n in g.node if n.op_type == "Conv"}
    last = {}                                        # channels -> the last sum that wide: the richest features there
    for n in g.node:
        if n.op_type == "Add":
            c = next((conv[i] for i in n.input if conv.get(i)), None)
            conv[n.output[0]] = c
            last[c] = n.output[0]
        elif n.op_type == "Relu":
            conv[n.output[0]] = conv.get(n.input[0])
    out = lambda name, c: helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, c, None, None])
    if features_out:
        for c, k in SCALES:
            g.node.append(helper.make_node("Identity", [last[c]], [f"f{k}"]))
            g.output.append(out(f"f{k}", c))
        return m.SerializeToString()
    const = lambda name, a: g.initializer.append(numpy_helper.from_array(np.asarray(a), name))
    f32 = lambda a: np.asarray(a, np.float32)
    w1, at, parts = f32(head["w1"]), 0, []
    for c, k in SCALES:                              # each scale's share first, enlarged after: far less memory
        const(f"head.w{k}", w1[:, at:at + c, None, None].copy())
        g.node.append(helper.make_node("Conv", [last[c], f"head.w{k}"], [f"head.h{k}"], kernel_shape=[1, 1]))
        if k > 1:
            const(f"head.s{k}", f32([1, 1, k, k]))
            g.node.append(helper.make_node("Resize", [f"head.h{k}", "", f"head.s{k}"], [f"head.u{k}"], mode="linear",
                                           coordinate_transformation_mode="half_pixel"))
        parts.append(f"head.u{k}" if k > 1 else f"head.h{k}")
        at += c
    seed = np.zeros((HIDDEN, 5, 1, 1), np.float32)   # (the seed map is the network's last output / 15 + 0.5)
    seed[:, -1, 0, 0] = w1[:, -1] * SEED_GAIN / 15
    const("head.seed", seed)
    const("head.b1", f32(head["b1"] + w1[:, -1] * SEED_GAIN * 0.5))
    g.node.append(helper.make_node("Conv", ["y", "head.seed", "head.b1"], ["head.y"], kernel_shape=[1, 1]))
    total = "head.y"
    for i, p in enumerate(parts):
        g.node.append(helper.make_node("Add", [total, p], [f"head.t{i}"]))
        total = f"head.t{i}"
    const("head.out", f32(head["w2"])[None, :, None, None].copy())
    const("head.out_b", f32(head["b2"]).reshape(1))
    g.node.extend([helper.make_node("Relu", [total], ["head.r"]),
                   helper.make_node("Conv", ["head.r", "head.out", "head.out_b"], ["head.z"], kernel_shape=[1, 1]),
                   helper.make_node("AveragePool", ["head.z"], ["head.a"], kernel_shape=[BLUR, BLUR],
                                    pads=[BLUR // 2] * 4),
                   helper.make_node("Sigmoid", ["head.a"], ["p"])])
    del g.output[:]
    g.output.append(out("p", 1))
    return m.SerializeToString()


_sess = {}
_sess_lock = threading.Lock()
TRAINED_KEPT = 2                                     # trained detectors kept loaded (the newest)


def session(key, head=None, features_out=False):
    """(ONNX session, device name) for a detector, made once."""
    head = learned(head)
    name = (key, "features") if features_out else (key, head_version(head)) if head else key
    with _sess_lock:
        if name not in _sess:
            ort = resources.onnxruntime()
            f = available(key)
            if f is None:
                raise RuntimeError(f"{BY_KEY[key]['name']} isn't on this computer: {BY_KEY[key]['get']}")
            data = str(f) if name == key else network(key, head, features_out)
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.intra_op_num_threads = resources.cpu_threads()
            s, dev = None, "processor"
            if "DmlExecutionProvider" in ort.get_available_providers():
                try:
                    with resources.GPU_LOCK:
                        s = ort.InferenceSession(data, opts, providers=[("DmlExecutionProvider",
                                                                           resources.dml_options())])
                    g = resources.ai_gpu()
                    dev = f"GPU ({g[1]})" if g else "GPU (DirectML)"
                except Exception as e:
                    s = None
                    resources.gpu_failed("The nucleus detector", e)
            if s is None:
                s = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
            trained = [k for k in _sess if isinstance(k, tuple)]
            if name != key and len(trained) >= TRAINED_KEPT:
                del _sess[trained[0]]
            _sess[name] = (s, dev)
        return _sess[name]


def read_at(slide, x, y, w, h, mpp):
    """A slide region (level-0 px) as RGB uint8 at `mpp` µm/px, enlarged when that is finer than the slide."""
    smpp = slide.mpp or 0.5
    if mpp >= smpp * 0.999:
        return features.read_rgb(slide, x, y, w, h, mpp)
    rgb = features.read_rgb(slide, x, y, w, h, smpp)
    ow, oh = max(1, int(round(w * smpp / mpp))), max(1, int(round(h * smpp / mpp)))
    return cv2.resize(rgb, (ow, oh), interpolation=cv2.INTER_CUBIC)


def norm_range(slide, mask=None, mask_px=None):
    """InstanSeg's brightness scaling for this slide: the 0.1 / 99.9 % of each channel over its tissue (a 4 µm/px
    view). Returns (lo, hi) float32 (3,)."""
    rgb = features.read_rgb(slide, 0, 0, slide.width, slide.height, 4.0).astype(np.float32)
    if mask is not None and mask.any():
        m = cv2.resize(mask.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        px = rgb[m] if m.any() else rgb.reshape(-1, 3)
    else:
        px = rgb.reshape(-1, 3)
    return (np.percentile(px, 0.1, axis=0).astype(np.float32), np.percentile(px, 99.9, axis=0).astype(np.float32))


_info = {}
_info_lock = threading.Lock()


def slide_info(slide):
    """(tissue mask at 8 µm/px, level-0 px per mask px, InstanSeg's brightness scaling) of a slide, worked out once
    (the Live Preview asks often)."""
    k = (id(slide), getattr(slide, "path", ""))
    with _info_lock:
        if k not in _info:
            mask = features.tissue_mask(slide, mpp=8.0)
            mask_px = slide.width / mask.shape[1]
            _info.clear() if len(_info) > 8 else None
            _info[k] = (mask, mask_px, norm_range(slide, mask, mask_px))
        return _info[k]


def net_input(rgb, norm=None):
    """An RGB tile as the network takes it: scaled, padded to a multiple of 16 px, (1, 3, h, w) float32."""
    h, w = rgb.shape[:2]
    H, W = -(-h // 16) * 16, -(-w // 16) * 16
    lo, hi = norm if norm is not None else (np.percentile(rgb.reshape(-1, 3), 0.1, axis=0),
                                            np.percentile(rgb.reshape(-1, 3), 99.9, axis=0))
    lo, hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
    z = (rgb.astype(np.float32) - lo) / (hi - lo + np.float32(1e-6))
    z = np.pad(z, ((0, H - h), (0, W - w), (0, 0)), mode="edge")
    return np.ascontiguousarray(np.clip(z, -2, 3).transpose(2, 0, 1)[None], dtype=np.float32)


def peaks(m, above):
    """The peaks of a map, at least 5 px apart: (rows, cols, values)."""
    from scipy import ndimage
    mx = ndimage.maximum_filter(m, size=11, mode="constant", cval=-np.inf)
    rr, cc = np.nonzero((m == mx) & (m > above))
    return rr.astype(np.float32), cc.astype(np.float32), m[rr, cc]


SEED_CUT = 0.7                 # the ready-made detector's cut-off on its seed map (InstanSeg's own)


def detect_tile(key, rgb, norm=None, head=None, above=None):
    """Nuclei in one RGB tile: (rows, cols, scores) in its pixels. `above`: another cut-off than the detector's."""
    if key != "instanseg":
        raise ValueError(f"unknown detector {key}")
    head = learned(head)
    s, _dev = session(key, head)
    h, w = rgb.shape[:2]
    y = resources.gpu_run(s, {"x": net_input(rgb, norm)})[0][0]
    if head:
        return peaks(y[0, :h, :w], float(head["cut"]) if above is None else above)
    return peaks(y[-1, :h, :w] / 15 + 0.5, SEED_CUT if above is None else above)


def tiles(slide, key, region=None, mask=None, mask_px=None, mpp=None):
    """The tiles a detection reads: [(x, y, w, h) level-0 core, with the margin added when read]; only those with
    tissue when a mask (and its level-0 px per mask px) is given."""
    d = BY_KEY[key]
    smpp = slide.mpp or 0.5
    f = (mpp or d["mpp"]) / smpp                          # level-0 px per model px
    core = (d["tile"] - 2 * d["margin"]) * f
    x0, y0, w, h = region if region is not None else (0, 0, slide.width, slide.height)
    out = []
    for ty in np.arange(y0, y0 + h, core):
        for tx in np.arange(x0, x0 + w, core):
            cw, ch = min(core, x0 + w - tx), min(core, y0 + h - ty)
            if mask is not None:
                a, b = int(ty / mask_px), int(tx / mask_px)
                sub = mask[a:int(np.ceil((ty + ch) / mask_px)) + 1, b:int(np.ceil((tx + cw) / mask_px)) + 1]
                if not sub.any():
                    continue
            out.append((float(tx), float(ty), float(cw), float(ch)))
    return out


MIN_DIST_MAX = 20.0            # µm: the most the least distance between two detections can be set to


def spread(x, y, score, dist):
    """Which points to keep so that no two are closer than `dist` (the points' unit): the likeliest first, and each
    one kept drops the others around it. Returns a bool array."""
    n = len(x)
    alive = np.ones(n, bool)
    if not dist or n < 2:
        return alive
    from scipy.spatial import cKDTree
    pairs = cKDTree(np.column_stack((x, y)).astype(np.float64)).query_pairs(dist * (1 - 1e-9), output_type="ndarray")
    if not len(pairs):
        return alive
    rank = np.empty(n, np.int64)
    rank[np.lexsort((np.asarray(x), np.asarray(y), -np.asarray(score, np.float64)))] = np.arange(n)
    first = rank[pairs[:, 0]] < rank[pairs[:, 1]]
    win = np.where(first, pairs[:, 0], pairs[:, 1])
    lose = np.where(first, pairs[:, 1], pairs[:, 0])
    while len(win):                                    # each round settles every point that beats all its neighbors
        beaten = np.zeros(n, bool)
        beaten[lose] = True
        settled = ~beaten[win]
        alive[lose[settled]] = False
        left = alive[win] & alive[lose]
        win, lose = win[left], lose[left]
    return alive


def detect(slide, key, region=None, cancel=None, progress=None, use_mask=True, head=None, mpp=None):
    """Every nucleus in `region` (level-0 x, y, w, h; the whole slide by default), tissue only: (x, y, score) arrays
    in level-0 px."""
    d = BY_KEY[key]
    with resources.timed("opening the slide"):
        slide.open()
    smpp = slide.mpp or 0.5
    mpp = mpp or d["mpp"]
    f = mpp / smpp
    M = d["margin"]
    mask = mask_px = None
    if use_mask or key == "instanseg":
        with resources.timed("finding the tissue"):
            mask, mask_px, norm = slide_info(slide)
    norm = norm if key == "instanseg" else None
    todo = tiles(slide, key, region, mask if use_mask else None, mask_px, mpp)
    xs, ys, ss = [], [], []
    for n, (tx, ty, cw, ch) in enumerate(todo):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Canceled")
        rgb = read_at(slide, tx - M * f, ty - M * f, cw + 2 * M * f, ch + 2 * M * f, mpp)
        rr, cc, sc = detect_tile(key, rgb, norm, head)
        px, py = tx - M * f + cc * f, ty - M * f + rr * f              # model px -> level 0
        inside = (px >= tx) & (px < tx + cw) & (py >= ty) & (py < ty + ch)
        xs.append(px[inside]); ys.append(py[inside]); ss.append(sc[inside])
        if progress:
            progress((n + 1) / max(1, len(todo)), sum(len(a) for a in xs))
    if not xs:
        return np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ss)


class NucleiJob(QObject):
    """Find every nucleus in a slide's tissue with a detector, on a worker thread. Signals arrive queued."""
    progress = Signal(str, float)
    finished = Signal(object)          # {"slide", "x", "y", "score", "secs", "device", "detector"}
    failed = Signal(str)

    def __init__(self, key, slide, region=None, min_dist=0.0, head=None, name=None, mpp=None):
        super().__init__()
        self.mpp = mpp
        self.head, self.name = head, name or BY_KEY[key]["name"]
        self.key, self.slide, self.region = key, slide, region
        self.min_dist = float(min_dist or 0)         # µm: of two nuclei closer than this, the likelier stays
        self._cancel = threading.Event()
        self.thread = None
        self.model = {"id": None}      # (what the Train host compares with the open model)

    def start(self):
        self.thread = threading.Thread(target=self._run, name="nuclei", daemon=True)
        self.thread.start()

    def cancel(self):
        self._cancel.set()

    def _run(self):
        t0 = time.perf_counter()
        resources.steps_begin()
        try:
            name = self.name
            with resources.timed("loading the model"):
                _s, dev = session(self.key, self.head)
            self.progress.emit(f"Finding the tissue of {self.slide.name}…", 0.0)

            def step(f, n):
                self.progress.emit(f"Finding nuclei with {name} on the {dev}: {n:,} so far", f)
            x, y, s = detect(self.slide, self.key, region=self.region, cancel=self._cancel, progress=step,
                             use_mask=self.region is None, head=self.head, mpp=self.mpp)
            if self.min_dist:
                keep = spread(x, y, s, self.min_dist / (self.slide.mpp or 0.5))
                x, y, s = x[keep], y[keep], s[keep]
            secs = time.perf_counter() - t0
            self.finished.emit({"slide": self.slide, "x": x, "y": y, "score": s, "secs": secs,
                                "region": self.region, "steps": resources.steps_text(resources.steps_end(), secs),
                                "device": dev, "detector": self.key})
        except Exception as e:
            sessionlog.failure(f"finding nuclei on {self.slide.name}", e)
            self.failed.emit(str(e))
