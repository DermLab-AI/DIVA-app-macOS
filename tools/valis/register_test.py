"""Stage 1 check: register two or more slides with VALIS (in DIVA's environment, from DIVA's folder: VALIS reads
slides through DIVA's readers), print the error and timing, and map a few points from the first slide to the
second and back.

    PYTHONPATH=. .venv\\Scripts\\python tools\\valis\\register_test.py <out folder> <slide> <slide> [...]
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

from valis import registration


def main():
    out = Path(sys.argv[1])
    slides = [str(Path(s).resolve()) for s in sys.argv[2:]]
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    reg = registration.Valis(str(Path(slides[0]).parent), str(out), img_list=slides,
                             reference_img_f=slides[0], align_to_reference=True)
    rigid, non_rigid, summary = reg.register()
    t1 = time.time()
    print(f"\nregistered {len(slides)} slides in {t1 - t0:.0f} s")
    cols = [c for c in ("filename", "from", "to", "original_D", "original_rtre", "rigid_D", "rigid_rtre",
                        "non_rigid_D", "non_rigid_rtre", "rigid_time_minutes", "non_rigid_time_minutes")
            if c in summary.columns]
    print(summary[cols].to_string())

    # points: a grid over the first slide's middle, to the second slide and back
    a, b = reg.get_slide(slides[0]), reg.get_slide(slides[1])
    w, h = a.slide_dimensions_wh[0]
    gx, gy = np.meshgrid(np.linspace(0.3, 0.7, 5) * w, np.linspace(0.3, 0.7, 5) * h)
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    t2 = time.time()
    xy_b = a.warp_xy_from_to(xy, b)
    xy_back = b.warp_xy_from_to(xy_b, a)
    t3 = time.time()
    mpp_a = a.resolution
    rt = np.linalg.norm(xy_back - xy, axis=1) * mpp_a
    print(f"\n25 points {Path(slides[0]).name} -> {Path(slides[1]).name} -> back in {(t3 - t2) * 1000:.0f} ms; "
          f"round trip off by median {np.median(rt):.2f} µm, max {rt.max():.2f} µm")
    print("first 3:", np.round(xy[:3]).tolist(), "->", np.round(xy_b[:3]).tolist())
    print("pixel sizes (µm):", a.resolution, b.resolution)


if __name__ == "__main__":
    main()
    os._exit(0)                                # (no JVM was started; skip slow interpreter teardown)
