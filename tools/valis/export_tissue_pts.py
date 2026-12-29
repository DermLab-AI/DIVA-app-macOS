"""In a VALIS env: map tissue points of CMU-1.svs to CMU-1.ndpi (rigid and non-rigid) with a saved registrar.
argv: <repo> <registrar.pickle> <out.npz>"""
import os
import sys

import numpy as np
import openslide

repo, pkl, out = sys.argv[1:4]
from valis import registration  # noqa: E402

r = registration.load_registrar(pkl)
s = {os.path.basename(v.src_f): v for v in r.slide_dict.values()}
a, b = s["CMU-1.svs"], s["CMU-1.ndpi"]

# tissue points: the same on every run (thumbnail of the svs, darker than glass, away from edges), every k-th
sl = openslide.OpenSlide(a.src_f)
W, H = sl.dimensions
th = np.asarray(sl.get_thumbnail((1024, 1024)).convert("L"), dtype=np.float32)
f = W / th.shape[1]
ys, xs = np.nonzero(th < 200)
keep = (xs > 20) & (xs < th.shape[1] - 20) & (ys > 20) & (ys < th.shape[0] - 20)
xs, ys = xs[keep], ys[keep]
idx = np.linspace(0, len(xs) - 1, 80).astype(int)
xy = np.column_stack([xs[idx] * f, ys[idx] * f]).astype(float)
np.savez(out, xy=xy, rigid=a.warp_xy_from_to(xy, b, non_rigid=False),
         nonrigid=a.warp_xy_from_to(xy, b, non_rigid=True))
print("exported", len(xy))
os._exit(0)
