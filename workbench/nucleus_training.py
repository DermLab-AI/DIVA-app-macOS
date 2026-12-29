"""Training the nucleus detector on corrected dots (Train tab > Cell/nucleus detection).

What it learns from: on each slide, one annotation layer marks the area where every nucleus has a dot. Inside it every
dot is a nucleus, whatever its class, and everywhere else is not; nothing outside it is used.

It reads at nuclei.USER_MPP (finer than InstanSeg is meant for, with better results for us); the "px" below are
of that size.

What is trained: InstanSeg's network stays as it is. A small head on its own features (nuclei.HEAD_SHAPES, about
25,000 numbers) learns, pixel by pixel, whether a nucleus' center is there. It starts as a copy of InstanSeg's own
answer, so it learns corrections only. It needs no particular graphics card, and a few hundred dots are enough.

How an epoch is chosen: the areas are cut into BLOCK px squares, and some training squares are set aside to choose
with. After every epoch the head finds the nuclei in up to JUDGE_BLOCKS of them; the epoch (and its cut-off) finding
the dots best is kept, counted in cells, not in pixel loss. InstanSeg as it is stands as epoch 0: unless an epoch
beats it there, it is what gets saved. It trains until the person presses Stop.

How it is scored: squares holding about the chosen share of the dots (or whole slides) are kept back from both, and
the saved detector and InstanSeg are scored on those same dots."""
import threading
import time

import numpy as np
import shapely
from PySide6.QtCore import QObject, Signal

from . import nuclei, resources, sessionlog, tissue_model as tm

MPP = nuclei.USER_MPP
CORE, MARGIN = 512, 32        # model px (MPP): a tile's own part, and what is read around it
BLOCK = 128                   # px: the squares that are kept back whole
GAP = 16                      # px: around a kept-back square nothing is learned from
CUT_SHARE = 0.25              # of the training dots, those that choose the epoch and cut-off
MAX_TILES = 200               # read at most (a random choice of them, about 13 mm²)
JUDGE_BLOCKS = 10             # squares searched after every epoch (their features are held: 40 MB each)
PAD = 8                       # px around such a square, for the averaging and the peaks
CUTS = np.arange(0.1, 0.91, 0.05)
GAIN = 0.005                  # an epoch must score this much above InstanSeg to replace it, or more with few dots
UNDOTTED = 1 / 3              # a shape where more than this share of InstanSeg's finds have no dot looks half done
AT_DOT, NEAR_DOT = 2, 5       # px from a dot: up to the first it is a nucleus; beyond the second it is not
MAX_POS, MAX_BACK, MAX_HARD = 40_000, 40_000, 20_000     # pixels kept to learn from
HARD_SEED = 0.35              # InstanSeg's own weaker finds without a dot: what it is likeliest to get wrong
TOLERANCE = 3.0 / MPP         # px (3 µm): a find this near a dot is that dot
MIN_DOTS = 20
BATCH, RATE, DECAY, DROP = (700, 1000, 300), 1e-3, 1e-2, 0.2
EPOCH_STEPS = (10, 60)        # an epoch is one pass over the dots' pixels, within these many steps
STALL = 20                    # epochs without a better validation loss before the steps get smaller (once per stall)
TRAIN, CUT, HELD = 0, 1, 2


class Source:
    """One slide's checked area and dots, in model px. `group`: slides showing the same image share it."""

    def __init__(self, slide, region, xy, group=0):
        self.slide, self.group = slide, group
        self.f = MPP / (getattr(slide, "mpp", None) or 0.5)     # level-0 px per px
        self.region = shapely.transform(region, lambda a: a / self.f)
        shapely.prepare(self.region)
        self.xy = np.asarray(xy, np.float64).reshape(-1, 2) / self.f
        self.inside = shapely.contains_xy(self.region, self.xy) if len(self.xy) else np.zeros(0, bool)


class Split:
    """Which side a place is on: TRAIN, CUT (chooses the cut-off) or HELD (kept back). Every BLOCK px square has its
    own fixed draw, so a side follows from the place alone."""

    def __init__(self, sources, share, mode):
        self.groups, self.held_cut, self.cut_cut = set(), -1.0, -1.0
        self.how = "Validation off"
        draws = [self._draw(s.group, s.xy[s.inside]) for s in sources]
        if mode == "slides":
            n = np.zeros(max((s.group for s in sources), default=-1) + 1)
            for s, d in zip(sources, draws):
                n[s.group] += len(d)
            self.groups = tm.whole_slide_holdout(n[:, None], share)
            draws = [d for s, d in zip(sources, draws) if s.group not in self.groups]
            self.how = "whole slides" if self.groups else "Needs dots on two different slides"
        rest = np.concatenate(draws) if draws else np.zeros(0)
        if mode == "areas":
            self.held_cut = self._cut(rest, share)
            self.how = "held-out areas" if self.held_cut >= 0 else "The dots are too close together to keep some back"
            rest = rest[rest > self.held_cut]
        self.cut_cut = max(self.held_cut, self._cut(rest, CUT_SHARE))

    @property
    def checked(self):
        return bool(self.groups) or self.held_cut >= 0

    @staticmethod
    def _draw(group, xy):
        b = np.floor(np.asarray(xy) / BLOCK).astype(np.int64)
        with np.errstate(over="ignore"):
            return tm._block_draw(group, b[:, 1] * 1_000_003 + b[:, 0])

    @staticmethod
    def _cut(draws, share):
        """The draw up to which squares hold about `share` of the dots, leaving at least one square; -1: can't."""
        u, n = np.unique(draws, return_counts=True)
        if len(u) < 2:
            return -1.0
        k = int(np.argmin(np.abs(np.cumsum(n) - share * n.sum())))
        return float(u[min(k, len(u) - 2)])

    def side(self, s, xy):
        if s.group in self.groups:
            return np.full(len(xy), HELD)
        d = self._draw(s.group, xy)
        return np.where(d <= self.held_cut, HELD, np.where(d <= self.cut_cut, CUT, TRAIN))

    def rim(self, s, xy):
        """Which places are within GAP of a kept-back square (they may see a little of it)."""
        if self.held_cut < 0:
            return np.zeros(len(xy), bool)
        return np.any([self.side(s, xy + np.array([dx, dy])) == HELD
                       for dx in (-GAP, 0, GAP) for dy in (-GAP, 0, GAP) if dx or dy], axis=0)


def regroup(sources):
    """Number the sources by the image they show (library copies share one): a place then has one side."""
    seen = {}
    for s in sources:
        s.group = seen.setdefault(tm.source_image(s.slide), len(seen))
    return sources


def counts(sources, split):
    """(training dots, kept-back dots)."""
    held = sum(int((split.side(s, s.xy[s.inside]) == HELD).sum()) for s in sources)
    return sum(int(s.inside.sum()) for s in sources) - held, held


def plan_tiles(sources, limit=MAX_TILES, seed=0):
    """[(source index, x, y)] of the tiles touching the checked areas, a random `limit` of them at most."""
    out = []
    for i, s in enumerate(sources):
        if s.region.is_empty:
            continue
        x0, y0, x1, y1 = s.region.bounds
        gx, gy = np.meshgrid(np.arange(np.floor(x0 / CORE), np.ceil(x1 / CORE)) * CORE,
                             np.arange(np.floor(y0 / CORE), np.ceil(y1 / CORE)) * CORE)
        gx, gy = gx.ravel(), gy.ravel()
        hit = shapely.intersects(s.region, shapely.box(gx, gy, gx + CORE, gy + CORE))
        out += [(i, float(x), float(y)) for x, y in zip(gx[hit], gy[hit])]
    if len(out) > limit:
        keep = np.sort(np.random.default_rng(seed).choice(len(out), limit, replace=False))
        out = [out[k] for k in keep]
    return out


def sample(maps, rr, cc):
    """The features at pixels (rows, cols): (n, nuclei.N_FEATURES) float16. Each map is read between its pixels the way
    nuclei.network enlarges it."""
    out = []
    for (_c, k), f in zip(nuclei.SCALES, maps[1:]):
        f = f[0]
        r, c = (np.clip((a + 0.5) / k - 0.5, 0, n - 1) for a, n in ((rr, f.shape[1]), (cc, f.shape[2])))
        r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
        r1, c1 = np.minimum(r0 + 1, f.shape[1] - 1), np.minimum(c0 + 1, f.shape[2] - 1)
        a, b = (r - r0).astype(np.float32), (c - c0).astype(np.float32)
        out.append((f[:, r0, c0] * (1 - a) * (1 - b) + f[:, r1, c0] * a * (1 - b)
                    + f[:, r0, c1] * (1 - a) * b + f[:, r1, c1] * a * b).T)
    seed = maps[0][0, -1][rr, cc] / 15 + 0.5
    out.append(seed[:, None] * nuclei.SEED_GAIN)
    return np.concatenate(out, 1).astype(np.float16)


def epoch_steps(n):
    """How many steps an epoch takes with `n` pixels at dots."""
    return int(np.clip(-(-n // BATCH[0]), *EPOCH_STEPS))


def _logistic(x, y):
    """(a, b) of the best sigmoid(a x + b) for y."""
    a, b = 1.0, 0.0
    for _ in range(40):
        p = 1 / (1 + np.exp(-np.clip(a * x + b, -30, 30)))
        g = np.array([((p - y) * x).mean(), (p - y).mean()])
        w = p * (1 - p)
        H = np.array([[(w * x * x).mean(), (w * x).mean()], [(w * x).mean(), w.mean()]]) + 1e-4 * np.eye(2)
        da, db = np.clip(np.linalg.solve(H, g), -1, 1)
        a, b = a - da, b - db
    return float(a), float(b)


def fit(X, kind, check=None, cancel=lambda: False, on_epoch=None, steps=200, seed=0, judge=None, bar=0.0):
    """Train a head on sampled pixels. `kind`: 1 a nucleus, 0 background, 2 background InstanSeg may take for one.
    It starts as InstanSeg's own seed map (the last feature) and learns from there.
    With `on_epoch` it trains until that returns True: on_epoch(epoch, loss, validation loss or None, best epoch) after
    each; the epoch with the lowest loss on `check` (X, kind: kept back) is returned, or the last one without a check.
    With `judge` (head -> (score, cut-off)) the epoch with the best score above `bar` is returned instead, with its
    cut-off, and on_epoch gets the score as a fifth argument; if none is above `bar`, the head is marked "plain".
    Without `on_epoch`: `steps` steps."""
    rng = np.random.default_rng(seed)
    pools = [np.flatnonzero(kind == k) for k in (1, 0, 2)]
    if not len(pools[0]) or not len(pools[1]) + len(pools[2]):
        raise ValueError("The areas need both dots and space between them")
    take = [(p, n) for p, n in zip(pools, BATCH) if len(p)]
    some = X[rng.choice(len(X), min(len(X), 20_000), replace=False)].astype(np.float32)
    mu, sd = some.mean(0), some.std(0) + 1e-3
    y = np.concatenate([np.full(n, float(p is pools[0]), np.float32) for p, n in take])
    if check is not None and len(check[0]):
        pick = rng.choice(len(check[0]), min(len(check[0]), 4000), replace=False)
        cx, cy = (check[0][pick].astype(np.float32) - mu) / sd, (check[1][pick] == 1).astype(np.float32)
        weigh = np.where(cy == 1, 0.5 / max(1, cy.sum()), 0.5 / max(1, (1 - cy).sum()))
    else:
        cx = None
    D, H = X.shape[1], nuclei.HIDDEN
    P = {"w1": rng.uniform(-1, 1, (H, D)).astype(np.float32) / np.sqrt(D), "b1": np.zeros(H, np.float32),
         "w2": rng.uniform(-1, 1, H).astype(np.float32) / np.sqrt(H), "b2": np.zeros((), np.float32)}
    m1, m2 = ({k: np.zeros_like(v) for k, v in P.items()} for _ in range(2))
    at_seed = np.concatenate([(some_x[:, -1] - mu[-1]) / sd[-1] for some_x in
                              (X[p[rng.integers(0, len(p), 4 * n)]].astype(np.float32) for p, n in take)])
    a, b = _logistic(at_seed, np.repeat([float(p is pools[0]) for p, _n in take], [4 * n for _p, n in take]))
    P["w1"][0], P["w1"][0, -1], P["b1"][0] = 0, 1, 6            # one unit passes the seed map through (+6: above 0)
    P["w2"][:], P["w2"][0], P["b2"] = 0, a, np.asarray(b - 6 * a, np.float32)
    drop = (rng.random(len(y) * D + 65_536, dtype=np.float32) >= DROP).astype(np.float32) / (1 - DROP)
    bce = lambda z, t: np.logaddexp(0, z) - t * z
    seen, step, epoch = [], 0, 0
    per_epoch = epoch_steps(len(pools[0]))
    low, low_epoch, kept, best_epoch, rate, lowered = np.inf, 0, None, 0, RATE, 0

    def assemble(P):
        w1 = P["w1"] / sd                                  # (the scaling joins the weights)
        return {"w1": w1.astype(np.float32), "b1": (P["b1"] - w1 @ mu).astype(np.float32), "w2": P["w2"].copy(),
                "b2": np.array(P["b2"], np.float32), "cut": np.asarray(0.5, np.float32)}
    if judge:
        kept = dict(assemble(P), plain=np.asarray(1, np.float32))
    while on_epoch or step < steps:
        step += 1
        if cancel():
            raise InterruptedError
        x = (X[np.concatenate([p[rng.integers(0, len(p), n)] for p, n in take])].astype(np.float32) - mu) / sd
        at = rng.integers(0, 65_536)
        seed_map = x[:, -1].copy()
        x *= drop[at:at + x.size].reshape(x.shape)
        x[:, -1] = seed_map                                    # (InstanSeg's answer is never dropped)
        h = x @ P["w1"].T + P["b1"]
        on = h > 0
        h *= on
        z = h @ P["w2"] + P["b2"]
        seen.append(float(bce(z, y).mean()))
        e = (1 / (1 + np.exp(-np.clip(z, -30, 30))) - y) / len(y)
        back = (e[:, None] * P["w2"]) * on
        for k, g in (("w1", back.T @ x), ("b1", back.sum(0)), ("w2", h.T @ e), ("b2", e.sum())):
            m1[k] = 0.9 * m1[k] + 0.1 * g
            m2[k] = 0.999 * m2[k] + 0.001 * g * g
            P[k] = (P[k] * (1 - rate * DECAY) - rate * (m1[k] / (1 - 0.9 ** step))
                    / (np.sqrt(m2[k] / (1 - 0.999 ** step)) + 1e-8)).astype(np.float32)
        if on_epoch and step % per_epoch == 0:
            epoch, loss = epoch + 1, None
            if cx is not None:
                z = np.maximum(cx @ P["w1"].T + P["b1"], 0) @ P["w2"] + P["b2"]
                loss = float((bce(z, cy) * weigh).sum())
                if loss < low:
                    low, low_epoch = loss, epoch
                    if not judge:
                        best_epoch, kept = epoch, assemble(P)
                elif epoch - max(low_epoch, lowered) >= STALL:
                    rate, lowered = max(rate * 0.3, RATE * 0.01), epoch
            if judge:
                head = assemble(P)
                score_, cut = judge(head)
                if score_ > bar:
                    bar, best_epoch, kept = score_, epoch, dict(head, cut=np.asarray(cut, np.float32))
                done = on_epoch(epoch, float(np.mean(seen)), loss, best_epoch, score_)
            else:
                done = on_epoch(epoch, float(np.mean(seen)), loss, best_epoch or epoch)
            seen = []
            if done:
                break
    return kept or assemble(P)


def gain(f1, n):
    """How much better than `f1` an epoch must score on `n` dots to count as better: the score's standard error, or the
    luckiest of many equal epochs would win."""
    return max(GAIN, float(np.sqrt(max(0.0, f1 * (1 - f1)) / max(1, n))))


def half_dotted(source, finds):
    """(shapes that look only partly dotted, shapes with finds): `finds` InstanSeg's own in the source."""
    odd = seen = 0
    lone = match(finds, source.xy)[0] < 0
    for shape in shapely.get_parts(source.region):
        here = shapely.contains_xy(shape, finds) if len(finds) else np.zeros(0, bool)
        if here.sum() >= 5:
            seen += 1
            odd += int(lone[here].mean() > UNDOTTED)
    return odd, seen


def match(found, dots):
    """Pair finds with dots within TOLERANCE, the nearest pairs first: (dot of each find or -1, find of each dot or -1)."""
    a, b = np.full(len(found), -1), np.full(len(dots), -1)
    if len(found) and len(dots):
        from scipy.spatial import cKDTree
        near = cKDTree(found).sparse_distance_matrix(cKDTree(dots), TOLERANCE, output_type="ndarray")
        near = near[np.argsort(near["v"], kind="stable")]
        fa, da = [-1] * len(found), [-1] * len(dots)               # (plain lists: far quicker to walk)
        for i, j in zip(near["i"].tolist(), near["j"].tolist()):
            if fa[i] < 0 and da[j] < 0:
                fa[i], da[j] = j, i
        a, b = np.array(fa), np.array(da)
    return a, b


def score(parts):
    """`parts`: [(finds, which count, dots, which count)] per slide. Finds are paired with every dot, but only those
    that count are scored, so a nucleus on an edge isn't held against anyone. {"f1", "precision", "recall", "dots"}."""
    hit = finds = got = dots = 0
    for found, fc, xy, dc in parts:
        a, b = match(found, xy)
        ours = fc & ((a < 0) | (dc[a] if len(dc) else False))
        finds += int(ours.sum())
        hit += int((ours & (a >= 0)).sum())
        got += int((dc & (b >= 0)).sum())
        dots += int(dc.sum())
    p, r = hit / max(1, finds), got / max(1, dots)
    return {"f1": 2 * p * r / max(1e-9, p + r), "precision": p, "recall": r, "dots": dots}


class DetectorTrainJob(QObject):
    """Reads the areas, trains and checks, on its own thread. Signals arrive queued."""
    progress = Signal(str, float)
    stage = Signal(str)
    curve = Signal(object)
    finished = Signal(object, object, object)            # head, curve, metrics
    failed = Signal(str)

    def __init__(self, model, sources):
        super().__init__()
        self.model, self.sources = model, sources
        self.key = model.get("detector") or nuclei.DEFAULT
        self._cancel, self._finish = threading.Event(), threading.Event()
        self._lock, self._training = threading.Lock(), False
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, name="nucleus-train", daemon=True)
        self.thread.start()

    def cancel(self):
        self._cancel.set()

    def finish_now(self):
        """Stop. While it trains: after this epoch, keeping the best one (False). Before that there is nothing to
        keep: canceled (True)."""
        with self._lock:
            if self._training:
                self._finish.set()
                return False
            self.cancel()
            return True

    def _run(self):
        try:
            out = self.train()
        except InterruptedError:
            self.failed.emit("Canceled")
        except Exception as e:
            sessionlog.error(f"Detector training: {type(e).__name__}: {e}", (type(e), e, e.__traceback__))
            self.failed.emit("Canceled" if self._cancel.is_set() else str(e))
        else:
            self.finished.emit(*out)

    def _stop(self):
        if self._cancel.is_set():
            raise InterruptedError

    def _finds(self, held, side, head, limit, text):
        """[(finds, which count, dots, which count)] of a detector (None: InstanSeg) on the tiles with places on
        `side`."""
        todo = [t for t in held if side in t["sides"]][:limit]
        found = [[np.zeros((0, 3))] for _ in self.sources]
        read = [[] for _ in self.sources]
        for n, t in enumerate(todo):
            self._stop()
            self.progress.emit(text, n / len(todo))
            if head is None:
                xyp = t["plain"]
            else:
                rr, cc, p = nuclei.detect_tile(self.key, t["rgb"], t["norm"], head, above=0.1)
                xyp = self._core(t, rr, cc, p)
            found[t["source"]].append(xyp)
            read[t["source"]].append((t["x"], t["y"]))
        parts = []
        for s, f, tiles in zip(self.sources, found, read):
            f = np.concatenate(f)
            corner = np.floor(s.xy / CORE) * CORE
            here = np.array([tuple(c) in set(tiles) for c in corner], bool).reshape(-1)
            count = lambda xy: (shapely.contains_xy(s.region, xy) & (self.split.side(s, xy) == side)
                                if len(xy) else np.zeros(0, bool))
            parts.append((f, count(f[:, :2]), s.xy[here], count(s.xy[here])))
        return parts

    @staticmethod
    def _core(t, rr, cc, p):
        keep = (rr >= MARGIN) & (rr < MARGIN + CORE) & (cc >= MARGIN) & (cc < MARGIN + CORE)
        return np.column_stack((cc + t["x"] - MARGIN, rr + t["y"] - MARGIN, p))[keep].astype(np.float64)

    @staticmethod
    def _above(parts, cut):
        return [(f[f[:, 2] > cut, :2], fc[f[:, 2] > cut], xy, dc) for f, fc, xy, dc in parts]

    def _read_tiles(self, split):
        """Every tile once through the network: the pixels to learn from, and the tiles that check it."""
        rng = np.random.default_rng(0)
        sess, self.device = nuclei.session(self.key, features_out=True)
        tiles = plan_tiles(self.sources)
        area = sum(s.region.area for s in self.sources)
        n_dots = max(1, sum(int(s.inside.sum()) for s in self.sources))
        per_dot = min(1.0, MAX_POS / (13 * n_dots))
        rate = min(0.1, MAX_BACK / max(1.0, min(area, len(tiles) * CORE * CORE)))
        disc = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3) if dx * dx + dy * dy <= AT_DOT ** 2]
        X, kinds, sides, held = [], [], [], []
        chosen, self.blocks, self.near_plain = self._judge_blocks(tiles), [], []
        from scipy.spatial import cKDTree
        trees = [cKDTree(s.xy) if len(s.xy) else None for s in self.sources]
        norms, plain = {}, [[np.zeros((0, 3))] for _ in self.sources]
        for n, (i, x, y) in enumerate(tiles):
            self._stop()
            self.progress.emit(f"Reading the areas: {n + 1} of {len(tiles)}", n / len(tiles))
            s = self.sources[i]
            if i not in norms:
                s.slide.open()
                if getattr(s.slide, "error", None):
                    raise ValueError(f"{s.slide.name}: {s.slide.error}")
                norms[i] = nuclei.slide_info(s.slide)[2]
            side_px = CORE + 2 * MARGIN
            rgb = nuclei.read_at(s.slide, (x - MARGIN) * s.f, (y - MARGIN) * s.f, side_px * s.f, side_px * s.f, MPP)
            rgb = _exact(rgb[..., :3], side_px)
            maps = resources.gpu_run(sess, {"x": nuclei.net_input(rgb, norms[i])})
            t = {"source": i, "x": x, "y": y, "rgb": rgb, "norm": norms[i]}
            rr, cc, p = nuclei.peaks(maps[0][0, -1] / 15 + 0.5, HARD_SEED)
            weak = self._core(t, rr, cc, p)
            t["plain"] = weak[weak[:, 2] > nuclei.SEED_CUT]
            plain[i].append(t["plain"])
            here = s.xy[np.all((s.xy >= (x, y)) & (s.xy < (x + CORE, y + CORE)), axis=1)]
            at = (np.rint(here)[:, None] + np.array(disc)).reshape(-1, 2)
            at = at[rng.random(len(at)) < per_dot]
            back = np.column_stack((rng.integers(0, CORE, int(CORE * CORE * rate)) + x,
                                    rng.integers(0, CORE, int(CORE * CORE * rate)) + y)).astype(np.float64)
            pts = np.concatenate((at, back, weak[:, :2]))
            kind = np.repeat([1, 0, 2], [len(at), len(back), len(weak)])
            near = trees[i].query(pts)[0] if trees[i] is not None else np.full(len(pts), np.inf)
            row, col = (pts[:, 1] - y + MARGIN).astype(int), (pts[:, 0] - x + MARGIN).astype(int)
            ok = ((kind == 1) | (near > NEAR_DOT)) & shapely.contains_xy(s.region, pts)
            sd = split.side(s, pts)
            t["sides"] = set(sd[ok].tolist())
            ok &= (sd == HELD) | ~split.rim(s, pts)
            X.append(sample(maps, row[ok], col[ok]))
            kinds.append(kind[ok])
            sides.append(sd[ok])
            r = np.arange(-PAD, BLOCK + PAD)
            for bx, by in chosen.get((i, x, y), []):
                brr, bcc = np.meshgrid(r + int(by - y) + MARGIN, r + int(bx - x) + MARGIN, indexing="ij")
                self.blocks.append((i, bx, by, sample(maps, brr.ravel(), bcc.ravel()).astype(np.float32)))   # (quick to reuse)
                p_ = t["plain"]
                self.near_plain.append((i, p_[np.all((p_[:, :2] >= (bx, by)) & (p_[:, :2] < (bx + BLOCK, by + BLOCK)),
                                                     axis=1)]))
            if HELD in t["sides"]:
                held.append(t)
        self.odd, self.shapes = np.sum([half_dotted(s, np.concatenate(f)[:, :2])
                                        for s, f in zip(self.sources, plain)], axis=0).tolist()
        X, kinds, sides = np.concatenate(X), np.concatenate(kinds), np.concatenate(sides)
        extra = np.flatnonzero(kinds == 2)
        if len(extra) > MAX_HARD:
            keep = np.ones(len(kinds), bool)
            keep[rng.choice(extra, len(extra) - MAX_HARD, replace=False)] = False
            X, kinds, sides = X[keep], kinds[keep], sides[keep]
        return X, kinds, sides, held, len(tiles)

    def _judge_blocks(self, tiles):
        """{(source, tile x, y): [(x, y) of a square]}: up to JUDGE_BLOCKS of the squares set aside for choosing."""
        found = []
        for i, x, y in tiles:
            s = self.sources[i]
            for bx in np.arange(x, x + CORE, BLOCK):
                for by in np.arange(y, y + CORE, BLOCK):
                    if (self.split.side(s, np.array([[bx + BLOCK / 2, by + BLOCK / 2]]))[0] == CUT
                            and s.region.intersection(shapely.box(bx, by, bx + BLOCK, by + BLOCK)).area
                            > BLOCK * BLOCK / 4):
                        found.append(((i, x, y), (float(bx), float(by))))
        out = {}
        for k in np.random.default_rng(0).permutation(len(found))[:JUDGE_BLOCKS]:
            out.setdefault(found[k][0], []).append(found[k][1])
        return out

    def _judge_parts(self, finds):
        """score()'s parts over the chosen squares, from [(source, finds (n, 3))] per square."""
        parts = []
        for i, s in enumerate(self.sources):
            f = np.concatenate([np.zeros((0, 3))] + [f for j, f in finds if j == i])
            mine, near = np.zeros(len(s.xy), bool), np.zeros(len(s.xy), bool)
            for j, bx, by, _x in self.blocks:
                if j == i:
                    mine |= np.all((s.xy >= (bx, by)) & (s.xy < (bx + BLOCK, by + BLOCK)), axis=1)
                    near |= np.all((s.xy >= (bx - TOLERANCE, by - TOLERANCE))
                                   & (s.xy < (bx + BLOCK + TOLERANCE, by + BLOCK + TOLERANCE)), axis=1)
            fc = shapely.contains_xy(s.region, f[:, :2]) if len(f) else np.zeros(0, bool)
            parts.append((f, fc, s.xy[near], (mine & s.inside)[near]))     # (a find can't pair with a dot further off)
        return parts

    def _judge(self, head):
        """(score, cut-off) of a head on the chosen squares, as the network would run it."""
        from scipy.ndimage import uniform_filter
        side, finds = BLOCK + 2 * PAD, []
        for i, bx, by, X in self.blocks:
            self._stop()
            h = X @ head["w1"].T + head["b1"]
            z = (np.maximum(h, 0) @ head["w2"] + head["b2"]).reshape(side, side)
            p = 1 / (1 + np.exp(-np.clip(uniform_filter(z, nuclei.BLUR), -30, 30)))
            rr, cc, v = nuclei.peaks(p, CUTS[0])
            keep = (rr >= PAD) & (rr < PAD + BLOCK) & (cc >= PAD) & (cc < PAD + BLOCK)
            finds.append((i, np.column_stack((cc + bx - PAD, rr + by - PAD, v))[keep].astype(np.float64)))
        parts = self._judge_parts(finds)
        f1 = np.array([score(self._above(parts, c))["f1"] for c in CUTS])
        return float(f1.max()), float(np.mean(CUTS[f1 >= f1.max() - 0.005]))     # (the middle of the best ones)

    def train(self):
        t0 = time.monotonic()
        m = self.model
        self.split = split = Split(self.sources, m.get("val_share", 20) / 100, m.get("val_mode", "areas"))
        n_train, n_held = counts(self.sources, split)
        self.progress.emit("Reading the areas…", 0.0)
        X, kinds, sides, held, n_tiles = self._read_tiles(split)
        read = time.monotonic() - t0
        self.stage.emit("training")
        curve = {"train": [], "val": [], "t": []}
        judge, plain_score, bar = None, 0.0, 0.0
        if self.blocks:
            parts = self._judge_parts(self.near_plain)
            n_judge = sum(int(p[3].sum()) for p in parts)
            if n_judge:
                judge, plain_score = self._judge, score([(f[:, :2], fc, xy, dc) for f, fc, xy, dc in parts])["f1"]
                bar = plain_score + gain(plain_score, n_judge)
                curve.update(score=[], plain=plain_score)
        began = time.monotonic()                       # (the graph's time: this fit alone)

        saved, shown = {}, [0.0]

        def on_epoch(n, loss, check, best, found=None):
            curve["train"].append(loss)
            curve["val"].append(check)
            curve["t"].append(time.monotonic() - began)
            if judge:
                curve["score"].append(found)
                saved["epoch"] = best
                if best == n:
                    curve["checkpoint"] = {"epoch": n, "loss": check, "time": curve["t"][-1], "score": found}
            elif check is not None and best == n:
                saved["epoch"] = n
                curve["checkpoint"] = {"epoch": n, "loss": check, "time": curve["t"][-1]}
            elif check is None:
                saved["epoch"] = n
            if len(curve["t"]) > 512:
                for key in ("train", "val", "t", "score"):
                    if key in curve:
                        curve[key] = curve[key][:-1:2] + curve[key][-1:]
            if time.monotonic() - shown[0] < 0.25:         # (small areas: many epochs a second)
                return self._finish.is_set()
            shown[0] = time.monotonic()
            self.curve.emit({k: v.copy() if isinstance(v, (list, dict)) else v for k, v in curve.items()})
            self.progress.emit(f"Epoch {n:,}" + ("" if check is None and not judge else
                                                  f", best so far {best:,}" if best else
                                                  ", InstanSeg still best"), -1)
            return self._finish.is_set()
        with self._lock:
            self._stop()
            self._training = True
        k = sides == TRAIN if judge else sides != HELD        # (what chooses the epoch isn't learned from)
        check = sides == CUT
        head = fit(X[k], kinds[k], (X[check], kinds[check]) if check.any() else None, self._cancel.is_set, on_epoch,
                   judge=judge, bar=bar)
        cut = float(head["cut"])
        head["mpp"] = np.asarray(MPP, np.float32)
        metrics = {"device": self.device, "mpp": MPP, "dots": n_train, "validated_on": split.how, "tiles": n_tiles,
                   "saved_epoch": saved["epoch"], "half_dotted": self.odd, "shapes": self.shapes}
        if split.checked and n_held:
            self.stage.emit("validation")
            ours = self._finds(held, HELD, nuclei.learned(head), len(held), "Checking it on the areas kept back…")
            plain = self._finds(held, HELD, None, len(held), "Checking it on the areas kept back…")
            metrics.update(score(self._above(ours, cut if nuclei.learned(head) else 0.0)), dots=n_train, held_dots=n_held,
                           plain=score([(f[:, :2], fc, xy, dc) for f, fc, xy, dc in plain]))
        curve["stop"] = ["finish"]
        self._stop()
        metrics["secs"] = time.monotonic() - t0
        sessionlog.log("job", f"nucleus detector: {n_tiles} tiles read in {read:.1f} s, {len(X):,} pixels, "
                              f"{n_train:,} training dots, {n_held:,} kept back, cut-off {cut:.2f}, saved epoch {saved['epoch']:,}, "
                              f"{metrics['secs']:.1f} s in all, {self.odd} of {self.shapes} shapes look partly dotted")
        return head, curve, metrics


def _exact(rgb, side):
    """`rgb` at exactly side x side px (rounding at some resolutions gives one more or less)."""
    if rgb.shape[:2] == (side, side):
        return rgb
    import cv2
    return cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA)
