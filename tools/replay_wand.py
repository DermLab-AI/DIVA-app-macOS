"""Replay a wand stroke kept by DIVA (Documents/DIVA/logs/wand-replays/*.npz, kept for strokes slow to finish) and
time each step, without the app:

    .venv\\Scripts\\python tools\\replay_wand.py "%USERPROFILE%\\Documents\\DIVA\\logs\\wand-replays\\wand 2026-12-09 090712.npz"

It prepares the view, brushes the circles in their order (a preview after every PREVIEW_EVERY circles, as while
dragging), then works out the selection, the quick outline and the exact one, printing each step's time. A stroke
that grew a shape still being worked out was given that shape only after letting go; the replay starts from the
shape the stroke started on."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workbench import wand  # noqa: E402

PREVIEW_EVERY = 8


def main(path):
    z = np.load(path)
    rgb, valid = z["rgb"], z["valid"]
    valid = valid if valid.size else None
    r = float(z["radius"])
    print(f"view {rgb.shape[1]} x {rgb.shape[0]} px, brush {r:.0f} px, {int((z['kind'] == 0).sum())} circles"
          + (", subtract" if bool(z["subtract"]) else ""))
    t = time.perf_counter()
    prep = wand.Prepared(rgb, r, valid)
    print(f"prepare      {time.perf_counter() - t:7.3f} s")
    st = wand.WandStroke(prep, base=z["base"] if "base" in z.files else None)
    brush = prev = 0.0
    n_prev = since = 0
    for k, a, b in zip(z["kind"], z["a"], z["b"]):
        if k == 1:
            st.set_level(int(a))
            continue
        t = time.perf_counter()
        st.brush(float(a), float(b), r)
        brush += time.perf_counter() - t
        since += 1
        if since >= PREVIEW_EVERY:
            t = time.perf_counter()
            st.preview()
            prev += time.perf_counter() - t
            n_prev += 1
            since = 0
    print(f"brushing     {brush:7.3f} s   ({len(st.looks)} looks)")
    print(f"previews     {prev:7.3f} s   ({n_prev}, {1000 * prev / max(1, n_prev):.0f} ms each)")
    t = time.perf_counter()
    m = st.preview()
    print(f"selection    {time.perf_counter() - t:7.3f} s   ({int(m.sum()):,} px)")
    t = time.perf_counter()
    st.polygon(exact=False)
    print(f"quick edge   {time.perf_counter() - t:7.3f} s")
    t = time.perf_counter()
    st.polygon()
    print(f"exact edge   {time.perf_counter() - t:7.3f} s")


if __name__ == "__main__":
    main(sys.argv[1])
