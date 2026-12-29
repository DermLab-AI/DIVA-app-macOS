"""Align serial sections with VALIS (registration): run as its own process (a crash or a memory spike can't take
DIVA down) with DIVA's own Python, which has the alignment packages (requirements-align.txt, tools/valis/README.md).
VALIS opens slides through DIVA's readers (workbench.slides, see tools/valis/patch_valis.py), so whatever DIVA opens
can be aligned; nothing else of DIVA is imported and no Qt window is made.

    python -m workbench.align_worker <job.json>      (from DIVA's folder)

job.json: {"slides": [paths], "reference": path, "work": folder (VALIS's files, temporary)}

Prints JSON lines on its standard output (VALIS's own messages go to the standard error):
- {"steps": [names]} first, then {"step": index} as each starts.
- {"done": true, "result": file}: file is an .npz with, for every slide after the reference (in the job's order,
  index i from 1):
    g{i}_to_ref (rows, cols, 2) float32: where each point of a grid over slide i lands on the reference, the grid's
    x and y in g{i}_xs, g{i}_ys; ref_to_g{i}, ref_xs{i}, ref_ys{i} the other way. Level-0 pixels as DIVA reads the
    slides (OpenSlide's), not VALIS's crop.
    err{i} (n, 3) float32: the accuracy check, one row per tissue patch (x, y on the reference, error in µm).
    overlay{i} (h, w, 3) uint8: the reference (magenta) and slide i (green) moved onto it, overlap white.
  and for every slide, the reference too (index i from 0), VALIS's warp of it onto the reference: w{i}_M, w{i}_dxdy,
  ... (see field), what Export aligned images (align_export.py) writes the aligned image from;
  and "report": JSON text {"seconds": {step: s}, "valis": version, "mpp": [per slide]}.
- {"error": text} when it fails (exit code 1).

Accuracy check: tissue points spread over the reference, a 256 µm patch around each at 1 µm per pixel, the same area
on the other slide (through the alignment, turned and scaled to match), and the shift still left between the two
measured by phase correlation. The alignment never saw these patches, unlike VALIS's own error (the distance between
the features it was fitted to)."""
import json
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

OUT = sys.stdout
sys.stdout = sys.stderr                     # VALIS prints a lot: only our lines on the real standard output

STEPS = ["Reading slides", "Finding tissue", "Matching features", "Fine alignment", "Checking accuracy"]  # (align.STEPS)
GRID = 256                                  # grid points along a slide's long side
PATCH = 256                                 # accuracy patch side, µm (1 µm per pixel)
N_POINTS = 60


def say(**kw):
    OUT.write(json.dumps(kw) + "\n")
    OUT.flush()


def origin(sl):
    """Where VALIS's (0, 0) is in DIVA's level-0 pixels (the scanned area's corner for .mrxs / .scn)."""
    return np.asarray(getattr(sl.reader, "origin_xy", (0, 0)), np.float64)


def level0_wh(sl):
    return np.asarray(sl.reader.metadata.slide_dimensions[0], np.float64)


def grid(a, b):
    """Grid points over slide a and where they land on slide b: (points (rows, cols, 2), xs, ys), all in DIVA's
    level-0 px."""
    w, h = level0_wh(a)
    step = max(1.0, np.ceil(max(w, h) / GRID))
    xs = np.append(np.arange(0, w - 1, step), w - 1)
    ys = np.append(np.arange(0, h - 1, step), h - 1)
    gx, gy = np.meshgrid(xs, ys)
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    to = a.warp_xy_from_to(xy, b) + origin(b)
    oa = origin(a)
    return to.reshape(len(ys), len(xs), 2).astype(np.float32), xs + oa[0], ys + oa[1]


def field(sl, ref):
    """VALIS's own warp of slide `sl` onto the reference at level 0 (what Slide.warp_slide does, as numbers), so
    DIVA can write the aligned image without VALIS: dict of
    M (3, 3): VALIS's output px (after the crop's offset) -> sl's level-0 px, after the displacement;
    dxdy (2, h, w) float32: that displacement (output px), sampled at (q + 0.5) / s - 0.5 for output px q;
    (int16 in 1/16 px, dxdy_q 16, when it fits); s (2,): output px per dxdy px (x, y); crop (x, y, w, h): the output area kept (the reference's frame);
    wh: sl's level-0 size in VALIS's frame (outside it is background); origin: that frame's (0, 0) in DIVA's
    px; bg: the background color (RGB). Identity M and no dxdy where VALIS copies the slide unchanged."""
    from valis import warp_tools, registration as R
    from skimage import transform
    src_rc = np.asarray(sl.reader.metadata.slide_dimensions[0][::-1], np.float64)
    out_rc = np.asarray(sl.aligned_slide_shape_rc, np.float64)
    ref_rc = np.asarray(ref.reader.metadata.slide_dimensions[0][::-1], np.float64)
    crop = sl.get_crop_method(True)
    if crop == R.CROP_REF:
        bbox = np.ceil(np.asarray(sl.get_crop_xywh(crop=crop, out_shape_rc=ref_rc)[0], np.float64))
    elif crop == R.CROP_OVERLAP:
        bbox = np.ceil(np.asarray(sl.get_crop_xywh(crop=crop, out_shape_rc=out_rc)[0], np.float64))
    else:
        bbox = np.array([0, 0, out_rc[1], out_rc[0]], np.float64)
    bg = np.asarray(sl.bg_color if sl.bg_color is not None else (0, 0, 0), np.float64)[:3]
    o = origin(sl)
    same = dict(M=np.eye(3), dxdy=np.zeros((2, 0, 0), np.float32), s=np.ones(2), crop=bbox,
                wh=src_rc[::-1].copy(), origin=o, bg=bg)
    if sl is ref and crop == R.CROP_REF:                                  # VALIS's shortcut (Slide.warp_slide)
        still = sl.M is None or np.all(sl.M[:2, :2].reshape(-1) == [1, 0, 0, 1])
        if still and sl.M is not None:
            sxy = (ref_rc / np.asarray(sl.processed_img_shape_rc))[::-1]
            still = np.all(np.abs(bbox[:2] + sxy * sl.M[:2, 2]) < 1)
        if still and (sl.bk_dxdy is None or (np.min(sl.bk_dxdy) == 0 and np.max(sl.bk_dxdy) == 0)):
            same["crop"] = np.array([0, 0, src_rc[1], src_rc[0]], np.float64)
            return same
    dxdy = sl.bk_dxdy
    if dxdy is not None and not isinstance(dxdy, np.ndarray) and hasattr(dxdy, "write_to_memory"):
        dxdy = warp_tools.vips2numpy(dxdy)                                # (a pyvips image: (h, w, 2))
    dxdy = None if dxdy is None else np.asarray(dxdy, np.float32)
    if dxdy is not None and dxdy.ndim == 3 and dxdy.shape[-1] == 2:
        dxdy = np.moveaxis(dxdy, -1, 0)
    t_src, t_dst = np.asarray(sl.processed_img_shape_rc), np.asarray(sl.reg_img_shape_rc)
    src_sxy, dst_sxy, _, _ = warp_tools.get_warp_scaling_factors(
        transformation_src_shape_rc=t_src, transformation_dst_shape_rc=t_dst, src_shape_rc=src_rc,
        dst_shape_rc=out_rc, bk_dxdy=None if dxdy is None else list(dxdy))
    M = np.eye(3)
    if sl.M is not None:
        if src_sxy is not None and not np.all(np.asarray(src_sxy) == 1):  # (as warp_tools.warp_img)
            corners = warp_tools.get_corners_of_image(src_rc)[:, ::-1]
            warped = warp_tools.warp_xy(corners, M=sl.M, transformation_src_shape_rc=t_src,
                                        transformation_dst_shape_rc=t_dst, src_shape_rc=src_rc, dst_shape_rc=out_rc)
            tf = transform.ProjectiveTransform()
            with warnings.catch_warnings():                           # (skimage: estimate deprecated)
                warnings.simplefilter("ignore")
                tf.estimate(warped, corners)
            M = np.asarray(tf.params, np.float64)
        else:
            M = np.asarray(sl.M, np.float64)
    s = np.ones(2) if dst_sxy is None else np.asarray(dst_sxy, np.float64)
    if dxdy is None:
        dxdy = np.zeros((2, 0, 0), np.float32)
    else:
        dxdy = dxdy * s.astype(np.float32)[:, None, None]
    return dict(M=M, dxdy=dxdy, s=s, crop=bbox, wh=src_rc[::-1].copy(), origin=o, bg=bg)


def packed(f):
    """A field's dxdy in 1/16 px steps (int16, an eighth of the space) when it fits; dxdy_q says the step."""
    d = f["dxdy"]
    if d.size and np.abs(d).max() * 16 < 32000:
        f = dict(f, dxdy=np.round(d * 16).astype(np.int16), dxdy_q=np.float64(16))
    return f


def read(sl, level, x, y, w, h):
    """RGB of a region of `level` (that level's px, VALIS's frame), white where it falls outside the slide."""
    lw, lh = (int(v) for v in sl.reader.metadata.slide_dimensions[level])
    out = np.full((h, w, 3), 255, np.uint8)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(lw, x + w), min(lh, y + h)
    if x1 <= x0 or y1 <= y0:
        return out
    img = np.asarray(sl.reader.slide2image(level, xywh=(x0, y0, x1 - x0, y1 - y0)))[..., :3]
    out[y0 - y:y0 - y + img.shape[0], x0 - x:x0 - x + img.shape[1]] = img
    return out


def level_for(sl, um):
    """The pyramid level with pixels no bigger than `um`, and its downsample."""
    dims = np.asarray(sl.reader.metadata.slide_dimensions, np.float64)
    mpp = float(sl.resolution)
    best = 0
    for k in range(len(dims)):
        if dims[0][0] / dims[k][0] * mpp <= um:
            best = k
    return best, float(dims[0][0] / dims[best][0])


def patch(sl, centre, J):
    """A PATCH µm square at 1 µm/px from slide `sl`: pixel (u, v) of the patch (µm from its middle, in the
    reference's directions) is at center + J @ (u, v) level-0 px of `sl` (VALIS's frame)."""
    import cv2
    lvl, ds = level_for(sl, 1.0)
    r = 0.75 * PATCH * np.abs(J).sum(axis=1).max() / ds + 4          # half the region needed, level px
    cx, cy = centre / ds
    x, y = int(np.floor(cx - r)), int(np.floor(cy - r))
    n = int(np.ceil(2 * r))
    img = read(sl, lvl, x, y, n, n)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    A = np.zeros((2, 3), np.float64)                                  # patch px -> region px
    A[:, :2] = J / ds
    A[:, 2] = np.array([cx - x, cy - y]) - (J / ds) @ np.array([PATCH / 2, PATCH / 2])
    out = cv2.warpAffine(g, A, (PATCH, PATCH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255)
    return 255 - out                                                  # tissue bright, glass dark


def tissue_points(ref):
    """N_POINTS points on the reference's tissue (VALIS's frame, level 0), spread out, the same every run."""
    import cv2
    lvl = len(ref.reader.metadata.slide_dimensions) - 1
    dims = ref.reader.metadata.slide_dimensions
    while lvl > 0 and max(dims[lvl]) < 1024:
        lvl -= 1
    img = np.asarray(ref.reader.slide2image(lvl))[..., :3]
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    f = float(dims[0][0]) / g.shape[1]
    margin = int(np.ceil(PATCH / float(ref.resolution) / f))
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (g < min(t, 220)).astype(np.uint8)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    mask[:margin], mask[-margin:], mask[:, :margin], mask[:, -margin:] = 0, 0, 0, 0
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((0, 2))
    rng = np.random.default_rng(0)
    pick = rng.choice(len(xs), min(len(xs), 40 * N_POINTS), replace=False)
    pts = np.column_stack([xs[pick], ys[pick]]).astype(np.float64)
    chosen = [pts[0]]                                                 # farthest-point spread
    d = np.linalg.norm(pts - pts[0], axis=1)
    while len(chosen) < min(N_POINTS, len(pts)):
        k = int(d.argmax())
        chosen.append(pts[k])
        d = np.minimum(d, np.linalg.norm(pts - pts[k], axis=1))
    return (np.array(chosen) + 0.5) * f


def accuracy(ref, other):
    """(n, 3): x, y (reference, DIVA level-0 px) and the error in µm at each tissue patch that could be measured."""
    import cv2
    win = cv2.createHanningWindow((PATCH, PATCH), cv2.CV_32F)
    rows = []
    s_ref = 1.0 / float(ref.resolution)                               # level-0 px per µm
    pts = tissue_points(ref)
    if not len(pts):
        return np.zeros((0, 3), np.float32)
    d = np.array([[0, 0], [16, 0], [0, 16]], np.float64) * s_ref     # each point and 16 µm right and down of it
    q = ref.warp_xy_from_to((pts[:, None, :] + d[None]).reshape(-1, 2), other).reshape(-1, 3, 2)  # (one call: each
    for p, (q0, qx, qy) in zip(pts, q):                               # costs over a second, however many points)
        J = np.column_stack([(qx - q0) / 16, (qy - q0) / 16])         # other's px per reference µm
        pa = patch(ref, p, np.eye(2) * s_ref)
        pb = patch(other, q0, J)
        if pa.std() < 8 or pb.std() < 8:
            continue
        (dx, dy), resp = cv2.phaseCorrelate(pa, pb, win)
        if resp > 0.1:
            x, y = p + origin(ref)
            rows.append((x, y, float(np.hypot(dx, dy))))
    return np.array(rows, np.float32).reshape(-1, 3)


def overlay(ref, other, pts, xs, ys):
    """The reference (magenta) with the other slide moved onto it (green), about 800 px on the long side."""
    import cv2
    from scipy.interpolate import RegularGridInterpolator
    dims = ref.reader.metadata.slide_dimensions
    lvl = len(dims) - 1
    while lvl > 0 and max(dims[lvl]) < 800:
        lvl -= 1
    a = np.asarray(ref.reader.slide2image(lvl))[..., :3]
    f = 800.0 / max(a.shape[:2])
    a = cv2.resize(a, (max(1, round(a.shape[1] * f)), max(1, round(a.shape[0] * f))), interpolation=cv2.INTER_AREA)
    od = other.reader.metadata.slide_dimensions
    lo = len(od) - 1
    while lo > 0 and max(od[lo]) < 1600:
        lo -= 1
    b = np.asarray(other.reader.slide2image(lo))[..., :3]
    ds_b = float(od[0][0]) / b.shape[1]
    h, w = a.shape[:2]
    W, H = level0_wh(ref)
    o_ref = origin(ref)
    gy, gx = np.meshgrid((np.arange(h) + 0.5) * H / h + o_ref[1], (np.arange(w) + 0.5) * W / w + o_ref[0],
                         indexing="ij")
    q = np.column_stack([np.clip(gy.ravel(), ys[0], ys[-1]), np.clip(gx.ravel(), xs[0], xs[-1])])
    mx = RegularGridInterpolator((ys, xs), pts[..., 0])(q).reshape(h, w)
    my = RegularGridInterpolator((ys, xs), pts[..., 1])(q).reshape(h, w)
    o = origin(other)
    bw = cv2.remap(b, ((mx - o[0]) / ds_b - 0.5).astype(np.float32), ((my - o[1]) / ds_b - 0.5).astype(np.float32),
                   cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    da = np.clip(np.percentile(ga, 90) - ga.astype(np.float32), 0, None)  # darker than its own glass
    db = np.clip(np.percentile(gb, 90) - cv2.cvtColor(bw, cv2.COLOR_RGB2GRAY).astype(np.float32), 0, None)
    da, db = (np.clip(d * (255.0 / max(1.0, np.percentile(d, 99.5))), 0, 255).astype(np.uint8) for d in (da, db))
    return np.dstack([da, db, da])


from valis import registration  # noqa: E402

_step = None                                    # main's step(k)


class StepsValis(registration.Valis):
    """VALIS saying which step it is on (a class at module level: VALIS pickles itself)."""

    def convert_imgs(self, *a, **kw):
        _step(0)
        return super().convert_imgs(*a, **kw)

    def process_imgs(self, *a, **kw):
        _step(1)
        return super().process_imgs(*a, **kw)

    def rigid_register(self, *a, **kw):
        _step(2)
        return super().rigid_register(*a, **kw)

    def non_rigid_register(self, *a, **kw):
        _step(3)
        return super().non_rigid_register(*a, **kw)


def main():
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    slides = [str(Path(s).resolve()) for s in job["slides"]]
    ref_f = str(Path(job["reference"]).resolve())
    order = [ref_f] + [s for s in slides if s != ref_f]
    steps = STEPS + ["Saving"]
    say(steps=steps)
    seconds, t, now = {}, [time.time()], [-1]

    def step(k, **kw):
        if k != now[0]:                                 # (a step's parts: one time for the whole step)
            if k > 0:
                seconds[steps[k - 1]] = round(time.time() - t[0], 1)
            t[0], now[0] = time.time(), k
        say(step=k, **kw)

    from valis import valtils
    global _step
    _step = step
    errors = []
    warn = valtils.print_warning

    def print_warning(msg, *a, **kw):                  # VALIS catches its own failures and only prints them
        errors.append(str(msg))
        return warn(msg, *a, **kw)
    valtils.print_warning = print_warning
    registration.valtils.print_warning = print_warning

    work = Path(job["work"])
    import tempfile                                    # (whole levels go through files there: removed with it)
    (work / "tmp").mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(work / "tmp")
    reg = StepsValis(str(Path(ref_f).parent), str(work), img_list=order, reference_img_f=ref_f, align_to_reference=True)
    rigid, non_rigid, summary = reg.register()
    if rigid is None:
        raise RuntimeError(errors[-1] if errors else "VALIS could not align these slides")

    step(4)
    ref = reg.get_slide(ref_f)
    others = [reg.get_slide(s) for s in order[1:]]
    out = {}
    for i, o in enumerate(others, 1):
        out[f"g{i}_to_ref"], out[f"g{i}_xs"], out[f"g{i}_ys"] = grid(o, ref)
        out[f"ref_to_g{i}"], out[f"ref_xs{i}"], out[f"ref_ys{i}"] = grid(ref, o)
        out[f"err{i}"] = accuracy(ref, o)
        out[f"overlay{i}"] = overlay(ref, o, out[f"ref_to_g{i}"], out[f"ref_xs{i}"], out[f"ref_ys{i}"])
    for i, sl in enumerate([ref] + others):
        for k, v in packed(field(sl, ref)).items():
            out[f"w{i}_{k}"] = v

    step(5)
    import valis
    out["report"] = np.array(json.dumps({"seconds": seconds, "valis": getattr(valis, "__version__", "?"),
                                         "mpp": [float(reg.get_slide(s).resolution) for s in order]}))
    res = work / "result.npz"
    np.savez_compressed(res, **out)
    say(done=True, result=str(res))


if __name__ == "__main__":
    try:
        main()
        code = 0
    except Exception as e:
        traceback.print_exc()
        say(error=str(e) or type(e).__name__)
        code = 1
    sys.stderr.flush()
    os._exit(code)                                     # (skip the slow interpreter teardown)
