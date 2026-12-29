"""Builds DIVA's brand images from the animated logo (workbench/assets/brand/logo-source.png, an animated PNG with a
transparent background: the wordmark draws in, then the star appears in the A).

    .venv\\Scripts\\python tools\\make_brand.py

Writes, next to the source:
  intro.webp      the loading screen's animation, cropped to the wordmark (plays once, holds the last frame)
  wordmark.png    the still wordmark (logo-static-source.png), same crop as the animation
  emblem.png      the wordmark on a square black tile (the window icon at 128 px and up)
  mark-small.png  the A with its star, large on a black tile, so it reads at 16-64 px (window and taskbar icons)
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

BRAND = Path(__file__).resolve().parent.parent / "workbench" / "assets" / "brand"
SRC = BRAND / "logo-source.png"
STATIC = BRAND / "logo-static-source.png"       # the same logo, still, transparent (for the app's dark surfaces)
TILE = (0, 0, 0)                  # the tiles are black, like the logo's own background
INTRO_WIDTH = 600                 # px; shown at 300 px wide, so sharp at 200 % scaling


def frames():
    im = Image.open(SRC)
    out, durations = [], []
    for k in range(im.n_frames):
        im.seek(k)
        out.append(im.convert("RGBA"))
        durations.append(int(im.info.get("duration", 40)))
    return out, durations


def union_box(fr, pad=6):
    box = None
    for f in fr:
        b = f.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
        if b:
            box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
    w, h = fr[0].size
    return (max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, w), min(box[3] + pad, h))


def intro(fr, durations, box):
    scale = INTRO_WIDTH / (box[2] - box[0])
    size = (INTRO_WIDTH, round((box[3] - box[1]) * scale))
    small = [f.crop(box).resize(size, Image.LANCZOS) for f in fr]
    d = list(durations)
    d[-1] = 100                                     # the splash holds the last frame itself
    small[0].save(BRAND / "intro.webp", save_all=True, append_images=small[1:], duration=d, loop=1, quality=92,
                  alpha_quality=100, method=6, minimize_size=False)
    still = Image.open(STATIC).convert("RGBA").crop(box)
    still.resize(size, Image.LANCZOS).save(BRAND / "wordmark.png", optimize=True)


def letter_a(last):
    """The A with its star (RGBA, tightly cropped), found as the right-most piece of the last frame."""
    a = np.asarray(last)[..., 3] > 8
    n, lab, stats, _ = cv2.connectedComponentsWithStats(a.astype(np.uint8), connectivity=8)
    comps = [(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH], i) for i in range(1, n)
             if stats[i, cv2.CC_STAT_AREA] > 200]
    _, ia = max(comps)
    x0, y0 = stats[ia, cv2.CC_STAT_LEFT], stats[ia, cv2.CC_STAT_TOP]
    x1, y1 = x0 + stats[ia, cv2.CC_STAT_WIDTH], y0 + stats[ia, cv2.CC_STAT_HEIGHT]
    keep = np.zeros_like(a)
    for i in range(1, n):                           # the A and whatever lies inside its box (the star)
        l, t = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        r, b = l + stats[i, cv2.CC_STAT_WIDTH], t + stats[i, cv2.CC_STAT_HEIGHT]
        if i == ia or (l >= x0 and r <= x1 and t >= y0 and b <= y1):
            keep |= lab == i
    arr = np.asarray(last).copy()
    arr[~keep] = 0
    ys, xs = np.where(keep)
    return Image.fromarray(arr).crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def rounded_mask(size, radius):
    m = Image.new("L", (size * 4, size * 4), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, size * 4 - 1, size * 4 - 1), radius * 4, fill=255)
    return m.resize((size, size), Image.LANCZOS)


def tile(img, size, fill):
    """`img` (RGBA, cropped) centered on a rounded black tile, `fill` of the tile's width at most (or height)."""
    big = size * 2
    bg = Image.new("RGBA", (big, big), TILE + (255,))
    k = min(big * fill / img.width, big * fill / img.height)
    art = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    bg.alpha_composite(art, ((big - art.width) // 2, (big - art.height) // 2))
    out = bg.resize((size, size), Image.LANCZOS)
    out.putalpha(rounded_mask(size, round(size * .22)))
    return out


def main():
    fr, durations = frames()
    box = union_box(fr)
    intro(fr, durations, box)
    still = Image.open(STATIC).convert("RGBA")
    a_img = letter_a(still)
    word = still.crop(box)
    tile(word, 512, .86).save(BRAND / "emblem.png", optimize=True)
    tile(a_img, 256, .80).save(BRAND / "mark-small.png", optimize=True)
    print("wrote intro.webp, wordmark.png, emblem.png, mark-small.png")


if __name__ == "__main__":
    main()
