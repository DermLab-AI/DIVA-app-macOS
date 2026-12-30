"""PCA feature colors: what the AI backbone sees in each slide's tissue, as colors.

The backbone (DistillPath-IS16-HOpt0, a ViT-S/16 pathology model, Apache-2.0) turns every 16 x 16 px
patch of a 224 px tile into 384 numbers. Over the tissue of one or more slides those numbers are reduced
to three with PCA and shown as red, green and blue: similar tissue gets similar colors.

  tissue      stained tissue by its color: saturation clearly above the glass's (the brightest 5 % of the
              scanned area), so glass, white holes and gray lines or edges are left out and pale tissue is
              kept; specks under MIN_AREA_MM2 are dropped, holes under HOLE_MM2 filled. Or a
              trained area model's class (model_mask), and either can be kept inside a layer's shapes.
  tokens      tiles at FEAT_MPP µm/px, STEP tokens apart, so they overlap by 4 of their 14 tokens; where
              they do, a token is the tiles' average, each tile counting less toward its edges (WEIGHT). A
              token near a tile's edge sees less of its surroundings: tiles side by side (DIVA 0.7 to 0.19)
              left a visible grid in the maps. About 2x the backbone's work of side by side. Read in blocks,
              a few blocks ahead on worker threads; a tile over two blocks runs once; every token touching
              tissue is stored with its tissue share, and the analyses use those at least half on it.
  backbone    ONNX Runtime: DirectML on the GPU (any DirectX 12 card), else the CPU. The ONNX file is
              exported once from the Hugging Face weights (needs torch and timm then, not afterwards).
  PCA         one exact PCA over the tissue tokens of all the slides, each slide weighted equally; by
              default each slide's own mean is removed first, so the colors show differences within the
              tissue rather than between slides (stain, scanner). Signs are fixed (largest loading
              positive) and each component is stretched between its 1st and 99th percentile.
  profile     the PCA (mean, axes, stretch) is saved, so other slides can be put on the same colors.
  map         per slide, one RGBA picture with a pixel per token, saved in the database as an analysis
              result (read-only) and drawn over the slide.

Training and analysis always read the stored pixels: ICC color correction is for display only."""
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from PySide6.QtCore import QObject, Signal
from scipy import ndimage

from . import annotations as anno, resources, sessionlog

MODEL_ID = "RamonK/DistillPath-IS16-HOpt0"
MODEL_NAME = "DistillPath-IS16-HOpt0"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)     # the model's own normalization (ImageNet)
STD = np.array([0.229, 0.224, 0.225], np.float32)
TILE, PATCH, GRID, DIM = 224, 16, 14, 384
STEP = 10                        # tokens from one tile to the next (GRID: side by side, which shows as a grid)
BLOCK = 80                       # tokens per block side, a multiple of STEP (read as one picture, plus STEP round it)
BATCH = 32
FEAT_MPP = 1.0                   # µm per pixel the backbone sees by default: "coarse" (a token is 16 µm across)
SCALES = {"coarse": 1.0, "fine": 0.25}   # µm per pixel; a slide is never read finer than it was scanned
MASK_MPP = 8.0                   # µm per pixel of the tissue mask
LEVEL_SLACK = 1.05               # a stored level up to 5 % coarser than asked for is read (and stretched)
MIN_AREA_MM2 = 0.05              # pieces of tissue smaller than this are dropped (specks, dust)
HOLE_MM2 = 0.005                 # holes smaller than this are filled (about 70 µm across); air spaces, lumens stay out
SAT_MARGIN = 8                   # tissue: this much more color (of 255) than the slide's glass
SAT_MIN = 8                      # and never less color than this
TISSUE_AUTO = "auto"             # the mask an embedding was made with (saved with it): the saturation mask,
OLD_MASK = "auto-v1"             # or "made the old way" (DIVA < 0.7's brightness mask, or tiles another STEP apart)
KEEP_FRAC = 0.5                  # a token is kept when at least this much of it is tissue
TEST_WINDOW_UM = None            # tests only: keep just the tissue in the densest square this many µm wide
                                 # (env DIVA_TEST_WINDOW_UM), so the backbone runs on a small area


# ---- reading ------------------------------------------------------------------------------------
@resources.timed("reading the slide")
def read_rgb(slide, x0, y0, w, h, mpp):
    """A slide region (level-0 px; may reach past the edges, which read as white) as RGB uint8 at `mpp` µm
    per pixel: read from the coarsest stored level at most LEVEL_SLACK coarser than that, then shrunk (box filter)
    or stretched the last bit. (40x scanners store 0.252 µm/px with a level at 1.008: read at 1 µm/px, it is used,
    not the full-resolution level with 16 times the pixels.)"""
    s_mpp = slide.mpp or 0.5
    ds_want = max(1.0, mpp / s_mpp)
    best = 0
    for i, (_src, f) in enumerate(slide.level_src):
        if f == 1 and slide.downsamples[i] <= ds_want * LEVEL_SLACK:
            best = i
    stored, ds = slide.level_src[best][0], slide.downsamples[best]
    lw, lh = slide.level_dims[best]
    out_w, out_h = max(1, round(w / ds_want)), max(1, round(h / ds_want))
    lx0, ly0 = int(np.floor(x0 / ds)), int(np.floor(y0 / ds))
    lx1, ly1 = int(np.ceil((x0 + w) / ds)), int(np.ceil((y0 + h) / ds))
    canvas = np.full((ly1 - ly0, lx1 - lx0, 3), 255, np.uint8)
    C = 4096
    for cy in range(max(0, ly0), min(lh, ly1), C):
        for cx in range(max(0, lx0), min(lw, lx1), C):
            rw, rh = min(C, min(lw, lx1) - cx), min(C, min(lh, ly1) - cy)
            if rw <= 0 or rh <= 0:
                continue
            ww, hh, data = slide._read_stored(stored, cx, cy, rw, rh, False)     # stored pixels, never ICC
            a = np.frombuffer(data, np.uint8).reshape(hh, ww, 4)[:, :, 2::-1]   # BGRx -> RGB
            canvas[cy - ly0:cy - ly0 + hh, cx - lx0:cx - lx0 + ww] = a
    if canvas.shape[:2] != (out_h, out_w):
        shrink = out_w < canvas.shape[1]
        canvas = np.asarray(Image.fromarray(canvas).resize((out_w, out_h), Image.BOX if shrink else Image.BILINEAR))
    return canvas


# ---- tissue -------------------------------------------------------------------------------------
def _scanned(slide, shape, mpp):
    """bool (shape) at `mpp` µm/px: the slide's scanned area (outside it is padding)."""
    inside = np.zeros(shape, bool)
    if slide.bounds:
        bx, by, bw, bh = (int(round(v * (slide.mpp or 0.5) / mpp)) for v in slide.bounds)
        inside[max(0, by):by + bh, max(0, bx):bx + bw] = True
    else:
        inside[:] = True
    return inside


def clean_mask(mask, mpp, min_area_mm2=MIN_AREA_MM2, hole_mm2=HOLE_MM2):
    """A tissue mask without specks under min_area_mm2 and with holes under hole_mm2 filled (glass touching the
    picture's edge is never a hole)."""
    lab, n = ndimage.label(mask)
    if n:
        keep = np.bincount(lab.ravel()) >= min_area_mm2 * 1e6 / (mpp * mpp)
        keep[0] = False
        mask = keep[lab]
    lab, n = ndimage.label(~mask)
    if n:
        fill = np.bincount(lab.ravel()) < hole_mm2 * 1e6 / (mpp * mpp)
        fill[0] = False
        fill[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = False
        mask = mask | fill[lab]
    return mask


def tissue_mask(slide, mpp=MASK_MPP, min_area_mm2=MIN_AREA_MM2):
    """bool mask at `mpp` µm/px of the stained tissue, by its color: the saturation (HSV, after a 5 px median
    filter) more than SAT_MARGIN above the glass's (the median of the brightest 5 % of the scanned area), and
    never below SAT_MIN. Glass, white holes and gray lines or coverslip edges have hardly any color, pale
    tissue has some (Otsu on the saturation, as CLAM does, dropped pale tissue). Near-black pixels (edges,
    scanner artifacts) are left out. Specks under min_area_mm2 go, holes under HOLE_MM2 are filled."""
    rgb = read_rgb(slide, 0, 0, slide.width, slide.height, mpp)
    img = Image.fromarray(rgb)
    sat = np.asarray(Image.fromarray(np.asarray(img.convert("HSV"))[..., 1]).filter(ImageFilter.MedianFilter(5)))
    grey = np.asarray(img.convert("L"))
    inside = _scanned(slide, sat.shape, mpp) & (grey >= 25)
    if not inside.any():
        return np.zeros(sat.shape, bool)
    glass = inside & (grey >= np.percentile(grey[inside], 95))     # the brightest 5 %: glass (or holes)
    thr = max(float(np.median(sat[glass])) + SAT_MARGIN, SAT_MIN)
    mask = clean_mask((sat > thr) & inside, mpp, min_area_mm2)
    return _test_window(mask, mpp)


def model_mask(slide, model, classes, cancel=None):
    """bool mask at MASK_MPP µm/px: where a trained area model (tissue_model; quick or deep) finds one of
    `classes` (class indices), on the scanned area; specks and small holes cleaned as tissue_mask does."""
    from . import tissue_model
    run = tissue_model.classify_deep if model.get("kind") == "deep" else tissue_model.classify
    cells, px = run(slide, model, cancel)
    s_mpp = slide.mpp or 0.5
    h, w = max(1, int(slide.height * s_mpp / MASK_MPP)), max(1, int(slide.width * s_mpp / MASK_MPP))
    ry = np.minimum(((np.arange(h) + 0.5) * MASK_MPP / s_mpp / px).astype(int), cells.shape[0] - 1)
    rx = np.minimum(((np.arange(w) + 0.5) * MASK_MPP / s_mpp / px).astype(int), cells.shape[1] - 1)
    mask = np.isin(cells[np.ix_(ry, rx)], list(classes)) & _scanned(slide, (h, w), MASK_MPP)
    return _test_window(clean_mask(mask, MASK_MPP), MASK_MPP)


def inside_shapes(mask, slide, geom, mpp=MASK_MPP):
    """The mask kept only inside `geom` (a layer's shapes, level-0 px)."""
    s_mpp = slide.mpp or 0.5
    ds = mpp / s_mpp
    r = anno.rasterize(geom, 0, 0, mask.shape[1] * ds, mask.shape[0] * ds, ds)
    out = np.zeros_like(mask)
    h, w = min(mask.shape[0], r.shape[0]), min(mask.shape[1], r.shape[1])
    out[:h, :w] = mask[:h, :w] & (r[:h, :w] > 0)
    return out


def _test_window(mask, mpp):
    win_um = TEST_WINDOW_UM or float(__import__("os").environ.get("DIVA_TEST_WINDOW_UM", 0) or 0)
    if win_um and mask.any():                            # tests: only a small window of tissue
        k = max(1, int(win_um / mpp))
        dens = ndimage.uniform_filter(mask.astype(np.float32), k, mode="constant")
        cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
        keep = np.zeros_like(mask)
        keep[max(0, cy - k // 2):cy + k - k // 2, max(0, cx - k // 2):cx + k - k // 2] = True
        mask &= keep
    return mask


# ---- the backbone -------------------------------------------------------------------------------
BUNDLED = Path(__file__).parent / "assets" / "models" / "distillpath-is16-hopt0.onnx"      # (the installer adds it)


def model_path():
    return BUNDLED if BUNDLED.exists() else anno.data_dir() / "models" / BUNDLED.name


def ensure_model(say=lambda text: None):
    """The backbone as an ONNX file (patch tokens out): it comes with the installed DIVA; run from its source, DIVA
    exports it once from the Hugging Face weights."""
    path = model_path()
    if path.exists():
        return path
    say("Downloading the backbone (about 90 MB, once)…")
    try:
        import timm
        import torch
    except ImportError:
        raise RuntimeError(f"The backbone isn't installed yet and making it needs PyTorch and timm. Put "
                           f"{path.name} in {path.parent}, or install torch and timm.") from None
    m = timm.create_model(f"hf-hub:{MODEL_ID}", pretrained=True, num_classes=0).eval()
    cfg = m.pretrained_cfg
    if not (np.allclose(cfg["mean"], MEAN) and np.allclose(cfg["std"], STD)):
        raise RuntimeError(f"unexpected normalization for {MODEL_NAME}: {cfg['mean']} / {cfg['std']}")

    class Tokens(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m.forward_features(x)
    say("Preparing the backbone…")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.onnx.export(Tokens(m), torch.randn(BATCH, 3, TILE, TILE), str(tmp), input_names=["x"],
                      output_names=["tokens"], dynamic_axes={"x": {0: "b"}, "tokens": {0: "b"}},
                      opset_version=17, dynamo=False)
    tmp.replace(path)
    return path


def session(path):
    """An ONNX Runtime session: DirectML on the GPU when it works (resources.ai_gpu(): the graphics card
    with the most memory of its own), else the CPU. Returns (session, "GPU (DirectML)" / "CPU")."""
    ort = resources.onnxruntime()
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = resources.cpu_threads()   # (processor only) one core left free
    if "DmlExecutionProvider" in ort.get_available_providers():
        try:
            s = ort.InferenceSession(str(path), opts, providers=[("DmlExecutionProvider", resources.dml_options())])
            resources.gpu_run(s, {"x": np.zeros((1, 3, TILE, TILE), np.float32)})
            return s, "GPU (DirectML)"
        except Exception as e:
            resources.gpu_failed("The embedding model", e)
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]), "CPU"


def run_mpp(slides, wanted):
    """The µm/px a run reads every slide at: the wanted scale, but no finer than the coarsest scan among
    them (all slides of a run must be read at the same scale for their colors to compare)."""
    return max([wanted] + [s.mpp or 0.5 for s in slides])


def _tile_weight():
    """(GRID, GRID): how much each token of a tile counts where tiles overlap, most in the middle."""
    w = np.minimum(np.arange(GRID) + 0.5, GRID - 0.5 - np.arange(GRID))
    return np.outer(w, w).astype(np.float32)


WEIGHT = _tile_weight()


def slide_tokens(sess, slide, mask, path, mpp=FEAT_MPP, progress=lambda f: None, cancelled=lambda: False):
    """A slide's embeddings: every token touching tissue, written to `path` ((n, 384) float16, raw: a fine-scale
    slide can have millions). Returns dict(rows, cols (token grid positions), frac (tissue share, float16),
    gw, gh (grid size), px (level-0 px per token), mpp, n, file, sum and xtx (float64 running totals over the
    tokens at least KEEP_FRAC on tissue, for the PCA), kept (how many))."""
    s_mpp = slide.mpp or 0.5
    mpp = max(mpp, s_mpp)                                   # never finer than the slide itself
    scale = mpp / s_mpp                                     # level-0 px per backbone px
    gw = int(slide.width / scale) // PATCH
    gh = int(slide.height / scale) // PATCH
    tok_um = PATCH * mpp
    sub = 4                                                 # tissue share per token from 4 x 4 mask samples
    yy = ((np.arange(gh * sub) + 0.5) * tok_um / sub / MASK_MPP).astype(int).clip(0, mask.shape[0] - 1)
    xx = ((np.arange(gw * sub) + 0.5) * tok_um / sub / MASK_MPP).astype(int).clip(0, mask.shape[1] - 1)
    frac = mask[np.ix_(yy, xx)].reshape(gh, sub, gw, sub).mean((1, 3)) if gh and gw else np.zeros((0, 0))
    touch = frac > 0                                        # stored (with its share); analyses use >= KEEP_FRAC
    blocks = [(by, bx) for by in range(0, gh, BLOCK) for bx in range(0, gw, BLOCK)
              if touch[by:by + BLOCK, bx:bx + BLOCK].any()]
    span = BLOCK + 2 * STEP                                 # tokens read per block side

    def read(b):
        by, bx = b
        x0, y0 = (bx - STEP) * PATCH * scale, (by - STEP) * PATCH * scale
        side = span * PATCH * scale
        return read_rgb(slide, x0, y0, side, side, mpp)

    rows, cols, fracs = [], [], []
    tot, xtx, n_tok, n_kept = np.zeros(DIM), np.zeros((DIM, DIM)), 0, 0
    fpath = str(path)
    Path(fpath).parent.mkdir(parents=True, exist_ok=True)
    fh = open(fpath, "wb")
    pool = ThreadPoolExecutor(3, thread_name_prefix="feature-read")
    ahead = 4
    futures = {i: pool.submit(read, blocks[i]) for i in range(min(ahead, len(blocks)))}
    shared = {}                                             # tiles that reach into later blocks: (row, col) -> tokens
    try:
        for i, (by, bx) in enumerate(blocks):
            if cancelled():
                raise Cancelled()
            with resources.timed("waiting for the slide to be read"):
                img = futures.pop(i).result()
            if i + ahead < len(blocks):
                futures[i + ahead] = pool.submit(read, blocks[i + ahead])
            if img.shape[0] < span * PATCH or img.shape[1] < span * PATCH:
                pad = np.full((span * PATCH, span * PATCH, 3), 255, np.uint8)
                pad[:img.shape[0], :img.shape[1]] = img[:span * PATCH, :span * PATCH]
                img = pad
            bh, bw = min(BLOCK, gh - by), min(BLOCK, gw - bx)
            here = touch[by:by + bh, bx:bx + bw]
            acc = np.zeros((bh, bw, DIM), np.float32)
            cnt = np.zeros((bh, bw), np.float32)
            shared = {t: o for t, o in shared.items()       # only the ones a block still to come can need
                      if t[0] + GRID > by + BLOCK or (t[0] + GRID > by and t[1] + GRID > bx)}
            tiles = []                                      # tile origins in slide tokens, on one grid for all blocks
            for ty in range(max(0, by - STEP), by + bh, STEP):
                for tx in range(max(0, bx - STEP), bx + bw, STEP):
                    if here[max(0, ty - by):ty - by + GRID, max(0, tx - bx):tx - bx + GRID].any():
                        tiles.append((ty, tx))

            def add(ty, tx, o):
                ys, xs = max(ty, by), max(tx, bx)
                ye, xe = min(ty + GRID, by + bh), min(tx + GRID, bx + bw)
                w = WEIGHT[ys - ty:ye - ty, xs - tx:xe - tx]
                acc[ys - by:ye - by, xs - bx:xe - bx] += o[ys - ty:ye - ty, xs - tx:xe - tx] * w[..., None]
                cnt[ys - by:ye - by, xs - bx:xe - bx] += w

            for t in tiles:
                if t in shared:
                    add(*t, shared[t])
            tiles = [t for t in tiles if t not in shared]
            for k in range(0, len(tiles), BATCH):
                part = tiles[k:k + BATCH]
                x = np.stack([img[y:y + TILE, x:x + TILE] for y, x in
                              (((ty - by + STEP) * PATCH, (tx - bx + STEP) * PATCH) for ty, tx in part)])
                x = ((x.astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2)
                out = resources.gpu_run(sess, {"x": np.ascontiguousarray(x)})[0][:, 1:, :].reshape(-1, GRID, GRID, DIM)
                for (ty, tx), o in zip(part, out):
                    add(ty, tx, o)
                    if ty + GRID > by + BLOCK or tx + GRID > bx + BLOCK:
                        shared[ty, tx] = o.astype(np.float16)
            ok = here & (cnt > 0)
            r, c = np.nonzero(ok)
            rows.append(r + by)
            cols.append(c + bx)
            fr = frac[by:by + bh, bx:bx + bw][ok]
            fracs.append(fr.astype(np.float16))
            f16 = (acc[ok] / cnt[ok][:, None]).astype(np.float16)
            fh.write(f16.tobytes())
            x64 = f16[fr >= KEEP_FRAC].astype(np.float64)
            tot += x64.sum(0)
            xtx += x64.T @ x64
            n_tok += len(f16)
            n_kept += len(x64)
            progress((i + 1) / len(blocks))
    except BaseException:
        fh.close()
        Path(fpath).unlink(missing_ok=True)
        raise
    finally:
        for f in futures.values():
            f.cancel()
        pool.shutdown(wait=True)
    fh.close()
    cat = (lambda a, dt: np.concatenate(a).astype(dt) if a else np.zeros(0, dt))
    return {"rows": cat(rows, np.int32), "cols": cat(cols, np.int32), "frac": cat(fracs, np.float16), "gw": gw,
            "gh": gh, "px": PATCH * scale, "mpp": mpp, "n": n_tok, "kept": n_kept, "file": fpath, "sum": tot,
            "xtx": xtx}


# ---- embeddings on disk -------------------------------------------------------------------------
# Documents/DIVA/embeddings/<backbone>/<µm per px>/<slide key>.f16 (the tokens, raw float16) and .npz (grid
# positions, tissue shares, sizes, running totals, how they were made). A cache: they can always be made
# again, and deleting them loses nothing but time.
MODEL_DIR = "distillpath-is16-hopt0"


def emb_dir(mpp):
    return anno.data_dir() / "embeddings" / MODEL_DIR / f"{mpp:g}um"


def emb_paths(key, mpp):
    safe = _safe(key)
    d = emb_dir(mpp)
    return d / f"{safe}.f16", d / f"{safe}.npz"


def save_embeddings(tok, key, slide):
    """Keep a slide's tokens (made by slide_tokens into the .part file) as its embeddings."""
    f16, meta = emb_paths(key, tok["mpp"])
    pieces = {k: tok[k] for k in ("piece_sum", "piece_n", "piece_box") if k in tok}
    np.savez(meta, rows=tok["rows"], cols=tok["cols"], frac=tok["frac"], sum=tok["sum"], xtx=tok["xtx"], **pieces,
             info=json.dumps({"gw": tok["gw"], "gh": tok["gh"], "px": tok["px"], "mpp": tok["mpp"], "n": tok["n"],
                              "kept": tok["kept"], "model": MODEL_NAME, "tile": TILE, "step": STEP,
                              "mask_mpp": MASK_MPP, "min_area_mm2": MIN_AREA_MM2, "slide": slide.name,
                              "mask": tok.get("mask", TISSUE_AUTO),
                              "created": time.time()}))
    for attempt in range(5):                           # (the file may be mapped by an earlier read: let go)
        release_maps()
        try:
            Path(tok["file"]).replace(f16)
            break
        except PermissionError:                        # a read still running holds it: a moment
            if attempt == 4:
                raise
            time.sleep(0.3)
    tok["file"] = str(f16)
    return tok


def load_embeddings(key, mpp):
    """A slide's saved embeddings at `mpp` (a token dict like slide_tokens'), or None."""
    f16, meta = emb_paths(key, mpp)
    if not (f16.exists() and meta.exists()):
        return None
    try:
        with np.load(meta) as z:                       # closed at once (Windows keeps open files locked)
            info = json.loads(str(z["info"]))
            tok = {k: z[k] for k in ("rows", "cols", "frac", "sum", "xtx")}
            tok.update({k: z[k] for k in ("piece_sum", "piece_n", "piece_box") if k in z.files})
        if f16.stat().st_size != info["n"] * DIM * 2:
            return None
        tok.update(info)
        tok["file"] = str(f16)
        return tok
    except Exception:
        return None


def embedding_mask(key, mpp):
    """Which tissue mask a slide's saved embeddings were made with (TISSUE_AUTO, a model's), OLD_MASK when made
    the old way (DIVA < 0.7's brightness mask, or tiles another STEP apart), or None when it has none."""
    _f16, meta = emb_paths(key, mpp)
    if not meta.exists():
        return None
    try:
        with np.load(meta) as z:
            info = json.loads(str(z["info"]))
        return info.get("mask", OLD_MASK) if info.get("step", GRID // 2) == STEP else OLD_MASK
    except Exception:
        return None


def _safe(key):
    import re
    return re.sub(r"[^A-Za-z0-9._#-]+", "_", key)


def embedded_index():
    """Which slides have embeddings: {safe slide key: [µm per px, ...]}, from the files on disk (one quick
    directory scan; the slide list asks this, not the disk, for every row it draws)."""
    root = anno.data_dir() / "embeddings" / MODEL_DIR
    out = {}
    if not root.is_dir():
        return out
    for d in root.iterdir():
        if not (d.is_dir() and d.name.endswith("um")):
            continue
        try:
            mpp = float(d.name[:-2])
        except ValueError:
            continue
        for f in d.glob("*.npz"):
            if f.with_suffix(".f16").exists():
                out.setdefault(f.stem, []).append(mpp)
    for v in out.values():
        v.sort()
    return out


def embedding_status(keys, mpps):
    """(how many of the slides have embeddings at their µm/px, bytes on disk)."""
    have, size = 0, 0
    for key, mpp in zip(keys, mpps):
        f16, meta = emb_paths(key, mpp)
        if f16.exists() and meta.exists():
            have += 1
            size += f16.stat().st_size + meta.stat().st_size
    return have, size


def token_feats(tok):
    """A slide's tokens as a read-only (n, 384) float16 array on its temporary file."""
    if not tok["n"]:
        return np.zeros((0, DIM), np.float16)
    return np.memmap(tok["file"], np.float16, "r", shape=(tok["n"], DIM))


def keep_mask(tok):
    return np.asarray(tok["frac"], np.float32) >= KEEP_FRAC


# ---- reading the tokens fast: one pass over the float16 file -------------------------------------
# NumPy's float16 -> float32 conversion is slow (about 3 ns a number) and a chunked x @ M makes several passes
# over the data; these read each token's 384 float16 numbers once, straight from the file, convert them through a
# 65,536-entry table and multiply at once, on all cores (Numba, as the wand's matting). About 15 ms for the
# 335,000 tokens of a typical slide where the NumPy way took 1.2 s. Without Numba: the NumPy way.
try:
    import numba
    from numba import njit, prange
except ImportError:                                    # pragma: no cover
    numba = None
with np.errstate(invalid="ignore"):  # the full bit table includes signaling NaNs
    _F16 = np.arange(65536, dtype=np.uint32).astype(np.uint16).view(np.float16).astype(np.float32)

if numba is not None:
    @njit(cache=True, nogil=True, parallel=True, fastmath=True)
    def _k_project(X, rows, lut, Mt, out):             # out[i] = x[rows[i]] @ Mt.T  (Mt: (m, 384), C order)
        m, d = Mt.shape
        for i in prange(rows.size):
            r = rows[i]
            x = np.empty(d, np.float32)                # the token, converted once
            for j in range(d):
                x[j] = lut[X[r, j]]
            for c in range(m):
                acc = np.float32(0.0)
                for j in range(d):
                    acc += x[j] * Mt[c, j]
                out[i, c] = acc

    @njit(cache=True, nogil=True, parallel=True, fastmath=True)
    def _k_dot(X, rows, lut, v, out):                   # out[i] = x[rows[i]] . v
        for i in prange(rows.size):
            r = rows[i]
            acc = np.float32(0.0)
            for j in range(X.shape[1]):
                acc += lut[X[r, j]] * v[j]
            out[i] = acc

    @njit(cache=True, nogil=True, parallel=True, fastmath=True)
    def _k_sum(X, rows, lut, out):                      # out[c] = the sum of chunk c's tokens (out: (chunks, 384))
        n, nch, d = rows.size, out.shape[0], X.shape[1]
        for c in prange(nch):
            for i in range(c * n // nch, (c + 1) * n // nch):
                r = rows[i]
                for j in range(d):
                    out[c, j] += lut[X[r, j]]

    @njit(cache=True, nogil=True, parallel=True, fastmath=True)
    def _k_length(X, rows, lut, mu, out):               # out[i] = |x[rows[i]] - mu|
        for i in prange(rows.size):
            r = rows[i]
            acc = np.float32(0.0)
            for j in range(X.shape[1]):
                d = lut[X[r, j]] - mu[j]
                acc += d * d
            out[i] = np.sqrt(acc)


_MAPS = {}                                             # (file, n) -> the file mapped: the last few slides read
_CACHE_LOCK = threading.Lock()                         # the mappings and lengths are shared by the job and a click


def _bits(tok):
    """The slide's tokens as their float16 bits (uint16 (n, 384)), on the file. The mapping is kept for the last
    few slides: mapping a file afresh costs a page fault per 4 KB on the first touch (60 ms for a typical slide,
    where reading it all takes 13 ms)."""
    key = (tok["file"], tok["n"])
    with _CACHE_LOCK:
        m = _MAPS.get(key)
    if m is not None:
        return m
    _warm(tok["file"])
    with _CACHE_LOCK:
        m = _MAPS.get(key)
        if m is None:
            if len(_MAPS) >= 4:
                _MAPS.pop(next(iter(_MAPS)))
            m = _MAPS[key] = np.memmap(tok["file"], np.uint16, "r", shape=(tok["n"], DIM))
    return m


def _warm(path):
    """Read a file once, front to back, so that the system holds it in memory before the passes over it: on a
    spinning disk, all cores reading their own parts of a file not yet in memory make it seek all the time (10 s a
    slide where reading it in order takes 3). Quick when the file is in memory already."""
    buf = bytearray(8 << 20)
    with open(path, "rb", buffering=0) as f:
        while f.readinto(buf):
            pass


def release_maps():
    """Let go of the kept mappings (Windows can't replace or delete a mapped file)."""
    with _CACHE_LOCK:
        _MAPS.clear()
        _LENGTHS.clear()


def _rows_of(tok, rows):
    return np.arange(tok["n"], dtype=np.int64) if rows is None else np.ascontiguousarray(rows, np.int64)


def token_project(tok, rows, M):
    """float32 (len(rows), m): the tokens `rows` (all when None) times M (384, m)."""
    rows = _rows_of(tok, rows)
    M = np.ascontiguousarray(M, np.float32)
    out = np.empty((rows.size, M.shape[1]), np.float32)
    if not rows.size:
        return out
    if numba is not None:
        _k_project(_bits(tok), rows, _F16, np.ascontiguousarray(M.T), out)
        return out
    X = token_feats(tok)
    for a in range(0, rows.size, 200_000):
        out[a:a + 200_000] = np.asarray(X[rows[a:a + 200_000]], np.float32) @ M
    return out


def token_dot(tok, rows, v):
    """float32 (len(rows),): the tokens `rows` (all when None) . v (384,)."""
    rows = _rows_of(tok, rows)
    v = np.ascontiguousarray(v, np.float32)
    if numba is None or not rows.size:
        return token_project(tok, rows, v[:, None])[:, 0]
    out = np.empty(rows.size, np.float32)
    _k_dot(_bits(tok), rows, _F16, v, out)
    return out


def token_sum(tok, rows):
    """float64 (384,): the sum of the tokens `rows`, in one pass."""
    rows = _rows_of(tok, rows)
    if not rows.size:
        return np.zeros(DIM)
    if numba is not None:
        out = np.zeros((min(64, rows.size), DIM), np.float32)
        _k_sum(_bits(tok), rows, _F16, out)
        return out.astype(np.float64).sum(0)
    X = token_feats(tok)
    return sum(np.asarray(X[rows[a:a + 200_000]], np.float64).sum(0) for a in range(0, rows.size, 200_000))


PIECE_MM2 = 0.5                  # a separate piece of tissue at least this big gets its own average embedding


def piece_rows(tok):
    """The slide's separate pieces of tissue (kept tokens touching, 8 ways; PIECE_MM2 or more), left to right:
    [(token rows (sorted), level-0 px box x0, y0, x1, y1)]."""
    keep = keep_mask(tok)
    grid = np.zeros((tok["gh"], tok["gw"]), bool)
    grid[tok["rows"][keep], tok["cols"][keep]] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3), bool))
    idx = np.flatnonzero(keep)
    tl = lab[tok["rows"][idx], tok["cols"][idx]]
    tok_mm2 = (PATCH * tok["mpp"] / 1000) ** 2
    out = []
    order = np.argsort(tl, kind="stable")
    bounds = np.searchsorted(tl[order], np.arange(1, n + 2))
    for p in range(n):
        rows = idx[order[bounds[p]:bounds[p + 1]]]
        if rows.size * tok_mm2 < PIECE_MM2:
            continue
        r, c = tok["rows"][rows], tok["cols"][rows]
        px = tok["px"]
        out.append((rows, (c.min() * px, r.min() * px, (c.max() + 1) * px, (r.max() + 1) * px)))
    return sorted(out, key=lambda o: (o[1][0], o[1][1]))


def find_pieces(tok):
    """The slide's separate pieces of tissue (piece_rows), left to right:
    {"sum": (pieces, 384) float64, "n": (pieces,), "box": (pieces, 4) level-0 px x0, y0, x1, y1}."""
    got = piece_rows(tok)
    return {"sum": np.array([token_sum(tok, rows) for rows, _b in got]).reshape(-1, DIM),
            "n": np.array([rows.size for rows, _b in got], np.int64),
            "box": np.array([b for _r, b in got], np.float64).reshape(-1, 4)}


_LENGTHS = {}                                          # (file, n, rows' fingerprint) -> lengths: the last few slides


def token_lengths(tok, rows, mu):
    """float32 (len(rows),): |token - mu| for the tokens `rows` (kept for the last few slides asked)."""
    rows = _rows_of(tok, rows)
    mu = np.ascontiguousarray(mu, np.float32)
    key = (tok["file"], tok["n"], rows.size, int(rows[:1].sum()), int(rows[-1:].sum()), mu.tobytes())
    with _CACHE_LOCK:
        hit = _LENGTHS.get(key)
    if hit is not None:
        return hit
    if numba is not None and rows.size:
        out = np.empty(rows.size, np.float32)
        _k_length(_bits(tok), rows, _F16, mu, out)
    else:
        X = token_feats(tok)
        out = np.concatenate([np.linalg.norm(np.asarray(X[rows[a:a + 200_000]], np.float32) - mu, axis=1)
                              for a in range(0, rows.size, 200_000)] or [np.zeros(0, np.float32)])
    with _CACHE_LOCK:
        if len(_LENGTHS) >= 6:
            _LENGTHS.pop(next(iter(_LENGTHS)))
        _LENGTHS[key] = out
    return out


class Cancelled(Exception):
    pass


# ---- PCA ----------------------------------------------------------------------------------------
def fit_profile(toks, center_each=True):
    """One exact PCA over several slides' tokens (slide_tokens results; each slide weighted equally), from
    their running totals. Returns the profile: mean, axes (3 x 384), lo / hi (1st and 99th percentile per
    component, from up to 200,000 tokens a slide), center_each, explained."""
    sums, covs = [], []
    for t in toks:
        mu = t["sum"] / t["kept"]
        m2 = t["xtx"] / t["kept"]                            # E[x xT]
        if center_each:                                      # the slide's own mean removed
            sums.append(np.zeros(DIM))
            covs.append(m2 - np.outer(mu, mu))
        else:
            sums.append(mu)
            covs.append(m2)
    mean = np.mean(sums, 0)
    cov = np.mean(covs, 0) - np.outer(mean, mean)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1][:3]
    axes = vecs[:, order].T.copy()
    for a in axes:                                       # fixed sign: the largest loading is positive
        if a[np.argmax(np.abs(a))] < 0:
            a *= -1
    prof = {"mean": mean, "axes": axes, "center_each": bool(center_each),
            "explained": (vals[order] / vals.sum()).tolist()}
    proj = []
    for t in toks:
        X = token_feats(t)
        idx = np.flatnonzero(keep_mask(t))
        idx = idx[::max(1, len(idx) // 200_000)]
        proj.append(_project(prof, X[idx], t))
    proj = np.concatenate(proj)
    prof["lo"], prof["hi"] = np.percentile(proj, 1, 0), np.percentile(proj, 99, 0)
    return prof


def _project(prof, X, tok):
    """Tokens on the profile's three axes (the slide's own mean removed first when the profile says so)."""
    X = np.asarray(X, np.float64)
    if prof["center_each"]:
        X = X - tok["sum"] / tok["kept"]
    return (X - prof["mean"]) @ prof["axes"].T


def colours(profile, tok):
    """RGB uint8 (n, 3) for one slide's tokens on a profile's colors (in chunks: millions at fine scale)."""
    span = np.maximum(profile["hi"] - profile["lo"], 1e-9)
    axes = np.asarray(profile["axes"], np.float64)
    sub = np.asarray(profile["mean"], np.float64) + (tok["sum"] / tok["kept"] if profile["center_each"] else 0.0)
    p = token_project(tok, None, axes.T) - (sub @ axes.T).astype(np.float32)      # = _project, in one pass
    return np.round(np.clip((p - profile["lo"]) / span, 0, 1) * 255).astype(np.uint8)


def map_image(tok, rgb):
    """The slide's map: (gh, gw, 4) uint8 premultiplied RGBA, clear where there is (mostly) no tissue."""
    img = np.zeros((tok["gh"], tok["gw"], 4), np.uint8)
    k = keep_mask(tok)
    r, c = tok["rows"][k], tok["cols"][k]
    img[r, c, :3] = rgb[k]
    img[r, c, 3] = 255
    return img


# ---- saving -------------------------------------------------------------------------------------
_SCHEMA = """
CREATE TABLE IF NOT EXISTS pca_profiles (
    id INTEGER PRIMARY KEY, name TEXT, created REAL, params TEXT, data BLOB, deleted_version INTEGER);
CREATE TABLE IF NOT EXISTS feature_maps (
    id INTEGER PRIMARY KEY, slide TEXT NOT NULL, profile_id INTEGER, created REAL, px REAL, w INTEGER,
    h INTEGER, image BLOB, deleted_version INTEGER);
CREATE INDEX IF NOT EXISTS feature_maps_slide ON feature_maps (slide, deleted_version);
"""


class FeatureStore:
    """PCA profiles and feature maps in DIVA's database (the AnnotationStore's file and writer thread).
    Results are read-only: a new run adds new rows; the newest map of a slide is the one shown."""

    def __init__(self, store):
        self.store = store
        store.db.executescript(_SCHEMA)
        cols = {r[1] for r in store.db.execute("PRAGMA table_info(feature_maps)")}
        if "params" not in cols:                   # a result's own name and details (tissue classifiers)
            store.db.execute("ALTER TABLE feature_maps ADD COLUMN params TEXT")
        if "labels" not in cols:                   # a class map's class numbers (PNG, one byte a pixel)
            store.db.execute("ALTER TABLE feature_maps ADD COLUMN labels BLOB")
        self._next_profile = (store.db.execute("SELECT max(id) FROM pca_profiles").fetchone()[0] or 0) + 1
        self._next_map = (store.db.execute("SELECT max(id) FROM feature_maps").fetchone()[0] or 0) + 1

    def profiles(self):
        """[(id, name, created, params dict)], newest first."""
        with self.store.snapshot():
            rows = self.store.db.execute("SELECT id, name, created, params FROM pca_profiles WHERE "
                                         "deleted_version IS NULL ORDER BY id DESC").fetchall()
        return [(i, n, c, json.loads(p or "{}")) for i, n, c, p in rows]

    def profile(self, pid):
        with self.store.snapshot():
            row = self.store.db.execute("SELECT name, params, data FROM pca_profiles WHERE id=?", (pid,)).fetchone()
        if row is None:
            return None
        name, params, data = row
        z = np.load(io.BytesIO(data))
        prof = {k: z[k] for k in ("mean", "axes", "lo", "hi")}
        prof.update(json.loads(params or "{}"))
        prof["name"], prof["id"] = name, pid
        return prof

    def add_profile(self, prof, name):
        pid, self._next_profile = self._next_profile, self._next_profile + 1
        buf = io.BytesIO()
        np.savez(buf, **{k: np.asarray(prof[k]) for k in ("mean", "axes", "lo", "hi")})
        params = {k: prof[k] for k in ("center_each", "explained", "model", "mpp", "slides") if k in prof}
        self.store.submit([("INSERT INTO pca_profiles (id, name, created, params, data) VALUES (?,?,?,?,?)",
                            (pid, name, time.time(), json.dumps(params), buf.getvalue()))], versioned=False)
        prof["id"], prof["name"] = pid, name
        return pid

    def add_map(self, slide_key, profile_id, img, px, params=None, labels=None):
        """`params`: the result's own details, e.g. {"name", "model_id", "classes"} for a tissue classifier's map.
        `labels`: a class map's class number per pixel (uint8, the picture's size), kept so the classes never have
        to be told apart by their colors."""
        mid, self._next_map = self._next_map, self._next_map + 1
        buf = io.BytesIO()
        Image.fromarray(img, "RGBA").save(buf, "PNG")      # alpha is 0 or 255: premultiplied = straight
        lab = None
        if labels is not None:
            lb = io.BytesIO()
            Image.fromarray(np.ascontiguousarray(labels, np.uint8), "L").save(lb, "PNG")
            lab = lb.getvalue()
        self.store.submit([("INSERT INTO feature_maps (id, slide, profile_id, created, px, w, h, image, params, labels) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?)", (mid, slide_key, profile_id, time.time(), px,
                                                             img.shape[1], img.shape[0], buf.getvalue(),
                                                             json.dumps(params) if params else None, lab))],
                          versioned=False)
        return mid

    def latest_map(self, slide_key):
        """The slide's newest map: dict(image (h, w, 4) uint8, px, profile_id, name) or None."""
        with self.store.snapshot():
            row = self.store.db.execute(
                "SELECT m.image, m.px, m.profile_id, p.name, m.params, m.labels FROM feature_maps m "
                "LEFT JOIN pca_profiles p "
                "ON p.id = m.profile_id WHERE m.slide=? AND m.deleted_version IS NULL ORDER BY m.id DESC LIMIT 1",
                (slide_key,)).fetchone()
        return self._map_of(row)

    def map_by_id(self, mid):
        """One map (an analysis run's overlay picture), as latest_map gives it, or None."""
        self.store.flush()
        with self.store.snapshot():
            row = self.store.db.execute(
                "SELECT m.image, m.px, m.profile_id, p.name, m.params, m.labels FROM feature_maps m "
                "LEFT JOIN pca_profiles p ON p.id = m.profile_id WHERE m.id=? AND m.deleted_version IS NULL",
                (mid,)).fetchone()
        return self._map_of(row)

    @staticmethod
    def _map_of(row):
        if row is None:
            return None
        blob, px, pid, name, params, lab = row
        img = np.asarray(Image.open(io.BytesIO(blob)).convert("RGBA")).copy()
        img[img[:, :, 3] == 0] = 0
        params = json.loads(params) if params else {}
        labels = np.asarray(Image.open(io.BytesIO(lab))).copy() if lab else None
        return {"image": img, "px": px, "profile_id": pid, "name": params.get("name") or name or "PCA",
                "params": params, "labels": labels, "origin": tuple(params.get("origin", (0, 0)))}


# ---- the run (a worker thread) ------------------------------------------------------------------
class PcaJob(QObject):
    """On a worker thread, for a list of slides: their embeddings (saved ones reused, missing ones made and
    saved), then, in "pca" mode, the PCA (or a saved profile) and the maps. Signals arrive on the interface
    thread (queued)."""
    progress = Signal(str, float)       # what it is doing, 0..1 overall
    finished = Signal(object)           # {"mode", "profile", "maps": [(slide, image, px)], "device", "secs", ...}
    failed = Signal(str)

    def __init__(self, slides, keys, profile=None, center_each=True, scale="coarse", mode="pca", analysis=None,
                 masker=None, mask_id=TISSUE_AUTO, keep=None):
        """`analysis`: another mode's work once the embeddings are there (embed_tools): f(job, toks) -> dict,
        merged into the result. `masker`: f(slide, cancel event) -> the tissue to embed (tissue_mask without);
        `mask_id` is saved with the embeddings it makes; `keep`: f(saved mask id) -> whether a slide's saved
        embeddings are used (otherwise made again); without it any saved ones are used."""
        super().__init__()
        self.slides, self.keys, self.profile, self.center_each = list(slides), list(keys), profile, center_each
        self.scale, self.mode, self.analysis = scale, mode, analysis
        self.masker, self.mask_id, self.keep = masker, mask_id, keep
        self._cancel = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, name="pca-job", daemon=True)
        self.thread.start()

    def cancel(self):
        self._cancel.set()

    def _run(self):
        t0 = time.perf_counter()
        resources.steps_begin()
        what = {"pca": "PCA colors", "embed": "embeddings"}.get(self.mode, self.mode)
        try:
            n = len(self.slides)
            wanted = float(self.profile["mpp"]) if self.profile is not None and "mpp" in self.profile \
                else SCALES.get(self.scale, FEAT_MPP)
            for s in self.slides:
                with resources.timed("opening the slides"):
                    s.open()
                if s.error:
                    raise RuntimeError(f"{s.name}: {s.error}")
            common = run_mpp(self.slides, wanted)
            mpps = [common if self.mode != "embed" else max(wanted, s.mpp or 0.5) for s in self.slides]
            # saved embeddings first; the rest need the tissue, then the backbone. Progress follows the work:
            # finding tissue is the first MASK_SHARE of the bar, then each slide counts by its amount of tissue
            # (backbone tiles), so a big slide moves the bar as much as it takes time
            MASK_SHARE, END = 0.05, (0.97 if self.mode != "embed" else 1.0)
            with resources.timed("loading saved embeddings"):
                toks = [load_embeddings(key, mpp) for key, mpp in zip(self.keys, mpps)]
            if self.keep is not None:
                toks = [t if t is not None and self.keep(t.get("mask", OLD_MASK) if t.get("step", GRID // 2) == STEP
                                                          else OLD_MASK) else None for t in toks]
            need = [i for i, t in enumerate(toks) if t is None]
            masks, work = {}, {}
            for j, i in enumerate(need):
                if self._cancel.is_set():
                    raise Cancelled()
                s = self.slides[i]
                self.progress.emit(f"Finding tissue: {s.name}, slide {j + 1} of {len(need)}", MASK_SHARE * j / len(need))
                with resources.timed("finding the tissue"):
                    masks[i] = m = self.masker(s, self._cancel) if self.masker is not None else tissue_mask(s)
                if not m.any():
                    raise RuntimeError(f"{s.name}: no tissue found")
                work[i] = float(m.sum()) * (MASK_MPP / (PATCH * mpps[i])) ** 2      # about the tokens on tissue
            total = sum(work.values()) or 1.0
            sess, device, made, done = None, "", 0, 0.0
            for j, i in enumerate(need):
                if self._cancel.is_set():
                    raise Cancelled()
                s, key, mpp = self.slides[i], self.keys[i], mpps[i]
                at = lambda f, d=done, w=work[i]: MASK_SHARE + (END - MASK_SHARE) * (d + f * w) / total
                if sess is None:
                    path = ensure_model(lambda text: self.progress.emit(text, at(0)))
                    self.progress.emit("Starting the backbone…", at(0))
                    with resources.timed("loading the model"):
                        sess, device = session(path)
                f16, _meta = emb_paths(key, mpp)
                part = f16.with_suffix(".part")
                text = f"{s.name}, slide {j + 1} of {len(need)}, {mpp:g} µm/px on the {device}"
                try:
                    tok = slide_tokens(sess, s, masks.pop(i), part, mpp=mpp, cancelled=self._cancel.is_set,
                                       progress=lambda f, t=text, a=at: self.progress.emit(t, a(f)))
                except BaseException:
                    part.unlink(missing_ok=True)
                    raise
                if not tok["kept"]:
                    part.unlink(missing_ok=True)
                    raise RuntimeError(f"{s.name}: no tissue tokens")
                tok["mask"] = self.mask_id
                with resources.timed("saving embeddings"):
                    got = find_pieces(tok)             # (reads the tokens just written: one pass)
                    tok["piece_sum"], tok["piece_n"], tok["piece_box"] = got["sum"], got["n"], got["box"]
                    toks[i] = save_embeddings(tok, key, s)
                made += 1
                done += work[i]
            n_made = made
            result = {"mode": self.mode, "made": n_made, "reused": n - n_made, "device": device or "saved embeddings",
                      "mpp": common if self.mode != "embed" else max(mpps), "mpps": mpps}
            if self.analysis is not None:
                if self._cancel.is_set():
                    raise Cancelled()
                self.progress.emit("Working it out", 0.97)
                with resources.timed("working out the result"):
                    result.update(self.analysis(self, toks))
                result["note"] = (f" A slide in this run was scanned at {common:g} µm/px, so all were read at that."
                                  if common > wanted + 1e-6 else "")
            if self.mode == "pca":
                if self._cancel.is_set():
                    raise Cancelled()
                self.progress.emit("Working out the colors", 0.97)
                prof = self.profile
                with resources.timed("working out the result"):
                    if prof is None:
                        prof = fit_profile(toks, self.center_each)
                        prof.update(model=MODEL_NAME, mpp=common, slides=[s.name for s in self.slides])
                    result["profile"] = prof
                    result["maps"] = [(s, map_image(t, colours(prof, t)), t["px"])
                                      for s, t in zip(self.slides, toks)]
                result["new"] = self.profile is None
                result["note"] = (f" A slide in this run was scanned at {common:g} µm/px, so all were read at that."
                                  if common > wanted + 1e-6 else "")
            result["secs"] = secs = time.perf_counter() - t0
            sessionlog.log("job", f"{what}: {n:,} slides ({made:,} embedded now, {n - made:,} from saved embeddings) "
                                  f"at {result['mpp']:g} µm/px in {secs:.1f} s, {result['device']}")
            sessionlog.log("job", f"{what} steps: {resources.steps_text(resources.steps_end(), secs)}")
            self.finished.emit(result)
        except Cancelled:
            self.failed.emit("Canceled")
        except Exception as e:
            sessionlog.failure(f"{what} on {len(self.slides):,} slides", e)
            self.failed.emit(f"{type(e).__name__}: {e}" if not isinstance(e, RuntimeError) else str(e))
