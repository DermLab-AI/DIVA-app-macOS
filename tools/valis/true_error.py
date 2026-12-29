"""In DIVA's env: the true leftover error of each mapping, by phase correlation of 256 µm patches at 1 µm/px.
argv: <svs> <ndpi> <npz> [<npz> ...]"""
import sys

import cv2
import numpy as np
import openslide

svs, ndpi = openslide.OpenSlide(sys.argv[1]), openslide.OpenSlide(sys.argv[2])
mpp = lambda s: float(s.properties[openslide.PROPERTY_NAME_MPP_X])  # noqa: E731
SIDE = 256                                                           # µm, read at 1 µm/px
win = cv2.createHanningWindow((SIDE, SIDE), cv2.CV_32F)


def patch(sl, x, y):
    n = int(round(SIDE / mpp(sl)))
    img = sl.read_region((int(round(x - n / 2)), int(round(y - n / 2))), 0, (n, n)).convert("L")
    g = cv2.resize(np.asarray(img, np.float32), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    return 255 - g                                                    # tissue bright, glass dark


for f in sys.argv[3:]:
    d = np.load(f)
    print(f)
    for k in ("rigid", "nonrigid"):
        errs = []
        for (x, y), (u, v) in zip(d["xy"], d[k]):
            pa, pb = patch(svs, x, y), patch(ndpi, u, v)
            if pa.std() < 8 or pb.std() < 8:
                continue                                              # (no texture to lock onto)
            (dx, dy), resp = cv2.phaseCorrelate(pa, pb, win)
            if resp > 0.1:
                errs.append(np.hypot(dx, dy))                         # 1 px = 1 µm
        e = np.array(errs)
        print(f"  {k:9s} true error over {len(e)} tissue patches: median {np.median(e):.2f} µm, "
              f"90% {np.percentile(e, 90):.2f} µm, max {e.max():.2f} µm")
