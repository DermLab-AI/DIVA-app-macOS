"""What DIVA does with saved embeddings besides PCA colors, all with NumPy / SciPy on the processor:

  clusters     k-means on the embeddings (each slide's mean removed, PCA to 32 numbers, unit length):
               every patch of tissue gets a cluster; fitted together over several slides, so a cluster means
               the same tissue on each. Names, colors and merges belong to the clustering (saved like PCA
               profiles) and so can be applied to new slides.
  similar      cosine similarity between an example (the mean of some patches) and every patch: a heat map,
               and a slide's score (the mean of its best 20 patches) to rank slides.
  MIL          multiple-instance learning: every patch (token) takes its slide's label and DIVA's class-balanced
               logistic regression (tissue_model.fit), on the patches cut to 32 numbers (PCA), learns to tell the
               labels apart patch by patch. A patch is
               specific to a label when it scores higher than all but 1 % of the other labels' patches do (the
               cut-off set in 5-fold cross-validation, a patient's slides kept together, so each slide is scored
               by a model that didn't see it); the rest of the tissue is not specific. A slide is called by its
               share of specific tissue, or Inconclusive when neither label has enough. No attention, no network:
               the map shows only the tissue that marks a label, not a faint wash over the whole slide.

Methods chosen for being simple, and quick on any computer (docs/how-it-works.md describes them)."""
import io
import json
import time

import numpy as np

from . import features as F

CLUSTER_COLORS = ["#66bb6a", "#5aa0e6", "#f0a030", "#4fc3c8", "#e0524f", "#b07ce8", "#e86fa8", "#c9b458",
                  "#8d6e63", "#90a4ae", "#2e7d32", "#1565c0", "#ef6c00", "#00838f", "#ad1457", "#6a1b9a",
                  "#9e9d24", "#d4e157", "#ff8a65", "#80deea", "#ce93d8", "#a1887f", "#4db6ac", "#fff176",
                  "#7986cb", "#f48fb1", "#aed581", "#ffb74d", "#4dd0e1", "#e57373"]
CHUNK = 200_000                      # tokens read at a time (fine slides have millions)


# ---------------------------------------------------------------- shared
def slide_mean(tok):
    """The mean embedding of the slide's tissue (kept with the embeddings: nothing read)."""
    return (np.asarray(tok["sum"], np.float64) / max(1, int(tok["kept"]))).astype(np.float32)


def kept(tok):
    return np.flatnonzero(F.keep_mask(tok))


def _unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


def _rows(tok, idx, center):
    X = np.asarray(F.token_feats(tok)[idx], np.float32)
    if center:
        X -= slide_mean(tok)
    return X


def sample(toks, total, center=True, seed=0):
    """Up to `total` tissue tokens spread evenly over the slides (each slide its share), float32."""
    rng = np.random.default_rng(seed)
    per = max(1, total // max(1, len(toks)))
    out = []
    for t in toks:
        idx = kept(t)
        if len(idx) > per:
            idx = np.sort(rng.choice(idx, per, replace=False))
        if len(idx):
            out.append(_rows(t, idx, center))
    return np.concatenate(out) if out else np.zeros((0, F.DIM), np.float32)


def grid_image(tok, rgba_of_kept):
    """A (gh, gw, 4) uint8 picture with a pixel per token: `rgba_of_kept` (kept tokens, 4) on the kept tokens."""
    img = np.zeros((tok["gh"], tok["gw"], 4), np.uint8)
    k = F.keep_mask(tok)
    img[tok["rows"][k], tok["cols"][k]] = rgba_of_kept
    return img


def _hex(c):
    h = c.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# ---------------------------------------------------------------- clusters
def kmeans(Z, k, seed=0, iters=60):
    """Plain k-means (k-means++ start) on the rows of Z: (centers (k, d), labels)."""
    rng = np.random.default_rng(seed)
    n = len(Z)
    k = max(1, min(k, n))
    pool = Z if n <= 20_000 else Z[rng.choice(n, 20_000, replace=False)]
    C = [pool[rng.integers(len(pool))]]
    d2 = ((pool - C[0]) ** 2).sum(1)
    for _ in range(1, k):                               # k-means++: far points more likely
        p = d2 / d2.sum() if d2.sum() > 0 else None
        C.append(pool[rng.choice(len(pool), p=p)])
        d2 = np.minimum(d2, ((pool - C[-1]) ** 2).sum(1))
    C = np.array(C, np.float32)
    zz = (Z ** 2).sum(1)
    lab = None
    for _ in range(iters):
        D = zz[:, None] - 2 * Z @ C.T + (C ** 2).sum(1)[None]
        new = D.argmin(1)
        if lab is not None and np.array_equal(new, lab):
            break
        lab = new
        for j in range(k):
            m = lab == j
            if m.any():
                C[j] = Z[m].mean(0)
            else:                                       # an empty cluster: the point worst served
                C[j] = Z[D[np.arange(n), lab].argmax()]
    return C, lab


def fit_clusters(toks, k, center=True, dims=32, n=100_000, seed=0):
    """A clustering of these slides' tissue: its PCA, centers, and each cluster's name and color (biggest
    first). Groups: the cluster each raw cluster is shown as (merges)."""
    X = sample(toks, n, center, seed)
    if len(X) < 2:
        raise RuntimeError("Not enough tissue to cluster")
    mean = X.mean(0)
    Xc = (X - mean).astype(np.float64)
    vals, vecs = np.linalg.eigh(Xc.T @ Xc / len(Xc))
    axes = vecs[:, ::-1][:, :dims].T.astype(np.float32)
    Z = _unit((X - mean) @ axes.T)
    C, lab = kmeans(Z, k, seed)
    order = np.argsort(-np.bincount(lab, minlength=len(C)))        # biggest first: Cluster 1 is the commonest
    C = C[order]
    k = len(C)
    return {"mean": mean.astype(np.float32), "axes": axes, "centres": C.astype(np.float32), "center_each": bool(center),
            "k": k, "groups": list(range(k)), "names": [f"Cluster {i + 1}" for i in range(k)],
            "colors": [CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in range(k)]}


def _project_rows(prof, tok, rows):
    """The tokens `rows` on the clustering's axes, unit length (the slide's mean removed first when it says so):
    one pass over the file (features.token_project)."""
    axes = np.asarray(prof["axes"], np.float32)
    sub = np.asarray(prof["mean"], np.float32) + (slide_mean(tok) if prof["center_each"] else 0)
    return _unit(F.token_project(tok, rows, axes.T) - sub @ axes.T)


def assign(prof, tok):
    """Each token's raw cluster (uint8; 255 where it isn't tissue)."""
    out = np.full(tok["n"], 255, np.uint8)
    idx = kept(tok)
    C = np.asarray(prof["centres"], np.float32)
    cc = (C ** 2).sum(1)
    Z = _project_rows(prof, tok, idx)
    for a in range(0, len(idx), CHUNK):
        out[idx[a:a + CHUNK]] = (cc[None] - 2 * Z[a:a + CHUNK] @ C.T).argmin(1)
    return out


def raw_cells(tok, raw):
    """The raw clusters as a (gh, gw) uint8 map (255: no tissue)."""
    cells = np.full((tok["gh"], tok["gw"]), 255, np.uint8)
    k = F.keep_mask(tok)
    cells[tok["rows"][k], tok["cols"][k]] = raw[k]
    return cells


def group_lut(prof):
    lut = np.full(256, 255, np.uint8)
    lut[:len(prof["groups"])] = prof["groups"]
    return lut


def shown_cells(prof, raw):
    """Raw clusters (map or tokens) as the clusters shown (merges applied)."""
    return group_lut(prof)[raw]


def classes(prof):
    return [{"name": n, "color": c} for n, c in zip(prof["names"], prof["colors"])]


def cluster_image(prof, cells, hidden=()):
    """The shown clusters' map as a picture (opaque; hidden clusters left clear)."""
    img = np.zeros(cells.shape + (4,), np.uint8)
    for k, c in enumerate(prof["colors"]):
        if k not in hidden:
            img[cells == k] = _hex(c) + (255,)
    return img


def merge(prof, keep, gone):
    """Cluster `gone` (shown index) merged into `keep`: its patches take keep's name and color."""
    if keep == gone:
        return prof
    g = [keep if x == gone else x for x in prof["groups"]]
    alive = sorted(set(g))                              # shown clusters renumbered 0, 1, ... in their old order
    ren = {old: i for i, old in enumerate(alive)}
    prof = dict(prof)
    prof["groups"] = [ren[x] for x in g]
    prof["names"] = [prof["names"][o] for o in alive]
    prof["colors"] = [prof["colors"][o] for o in alive]
    return prof


def examples(prof, tok, raw, cluster, n=12):
    """The tokens of shown cluster `cluster` nearest their center: [(x, y) level-0 px of the token's center]."""
    groups = np.asarray(prof["groups"])
    members = np.flatnonzero((raw != 255) & np.isin(raw, np.flatnonzero(groups == cluster)))
    if not len(members):
        return []
    if len(members) > 50_000:
        members = members[np.linspace(0, len(members) - 1, 50_000).astype(int)]
    Z = _project_rows(prof, tok, members)
    C = np.asarray(prof["centres"], np.float32)[raw[members]]
    best = members[np.argsort(((Z - C) ** 2).sum(1))[:n]]
    px = tok["px"]
    return [((float(tok["cols"][i]) + 0.5) * px, (float(tok["rows"][i]) + 0.5) * px) for i in best]


def shares(cells, n):
    """Each shown cluster's share of the map's tissue."""
    c = np.bincount(cells[cells != 255].ravel(), minlength=n)[:n].astype(np.float64)
    return c / max(1.0, c.sum())


# ---------------------------------------------------------------- similar tissue
def example_vector(tok, idx, center=True):
    """The example: the mean of the given tokens (unit length each, the slide's mean removed)."""
    if not len(idx):
        return None
    return _unit(_rows(tok, np.sort(np.asarray(idx)), center)).mean(0)


def tokens_near(tok, x, y, radius_px=0.0):
    """Tissue tokens at level-0 (x, y) (the one under it, or those within `radius_px`)."""
    px = tok["px"]
    k = F.keep_mask(tok)
    cx, cy = (tok["cols"] + 0.5) * px, (tok["rows"] + 0.5) * px
    d2 = (cx - x) ** 2 + (cy - y) ** 2
    r = max(radius_px, px * 0.75)
    return np.flatnonzero(k & (d2 <= r * r))


def tokens_in(tok, geoms):
    """Tissue tokens whose centers fall inside the shapes (level-0 px)."""
    import shapely
    px = tok["px"]
    idx = kept(tok)
    cx, cy = (tok["cols"][idx] + 0.5) * px, (tok["rows"][idx] + 0.5) * px
    hit = np.zeros(len(idx), bool)
    for g in geoms:
        if g is None or g.is_empty:
            continue
        x0, y0, x1, y1 = g.bounds
        box = np.flatnonzero((cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1))
        if len(box):
            hit[box] |= shapely.contains_xy(g, cx[box], cy[box])
    return idx[hit]


def similarity(tok, q, center=True):
    """Each token's cosine similarity to the example (float32; -1 where it isn't tissue): (x . q - mean . q) /
    |x - mean|, in one pass over the file; each token's length |x - mean| is worked out once per slide."""
    out = np.full(tok["n"], -1.0, np.float32)
    idx = kept(tok)
    qu = (q / max(np.linalg.norm(q), 1e-9)).astype(np.float32)
    mu = slide_mean(tok) if center else np.zeros(F.DIM, np.float32)
    out[idx] = (F.token_dot(tok, idx, qu) - float(mu @ qu)) / np.maximum(F.token_lengths(tok, idx, mu), 1e-9)
    return out


def slide_score(sim, top=20):
    """A slide's similarity: the mean of its best `top` patches."""
    s = sim[sim > -1]
    if not len(s):
        return -1.0
    return float(np.sort(s)[-top:].mean())


def best_place(tok, sim):
    """The level-0 (x, y) of the slide's most similar patch."""
    i = int(np.argmax(sim))
    return ((float(tok["cols"][i]) + 0.5) * tok["px"], (float(tok["rows"][i]) + 0.5) * tok["px"])


# a dark-to-bright heat scale (dark purple, red, orange, pale yellow), as in most heat maps
_HEAT = np.array([(20, 12, 60), (110, 30, 120), (200, 55, 80), (245, 130, 40), (252, 230, 140)], np.float32)


def heat_rgb(v):
    """Colors for values 0..1."""
    v = np.clip(np.asarray(v, np.float32), 0, 1) * (len(_HEAT) - 1)
    i = np.minimum(v.astype(int), len(_HEAT) - 2)
    f = (v - i)[..., None]
    return (_HEAT[i] * (1 - f) + _HEAT[i + 1] * f).astype(np.uint8)


def sim_range(sim):
    """The heat map's span: from the slide's median similarity to its best."""
    s = sim[sim > -1]
    if not len(s):
        return 0.0, 1.0
    lo, hi = float(np.median(s)), float(s.max())
    return lo, max(hi, lo + 1e-3)


def sim_image(tok, sim, lo, hi, threshold=None):
    """The heat map: patches colored by similarity (lo..hi); with a threshold, patches under it are faded."""
    k = F.keep_mask(tok)
    s = sim[k]
    rgb = heat_rgb((s - lo) / (hi - lo))
    a = np.full(len(s), 255, np.uint8)
    if threshold is not None:
        a[s < threshold] = 70
    rgba = np.concatenate([rgb, a[:, None]], 1)
    rgba[:, :3] = (rgba[:, :3].astype(np.uint16) * rgba[:, 3:4] // 255).astype(np.uint8)   # premultiplied
    return grid_image(tok, rgba)


def sim_layers(tok, sim, lo, hi):
    """What Show above needs, made once per example: the heat map at full strength and faded (premultiplied
    (gh, gw, 4) uint8 each) and each grid cell's similarity ((gh, gw) float32, -inf where there is no tissue)."""
    full = sim_image(tok, sim, lo, hi)
    faded = sim_image(tok, sim, lo, hi, threshold=np.inf)
    grid = np.full((tok["gh"], tok["gw"]), -np.inf, np.float32)
    k = F.keep_mask(tok)
    grid[tok["rows"][k], tok["cols"][k]] = sim[k]
    return full, faded, grid


def sim_shown(layers, threshold):
    """The heat map with the patches under `threshold` faded, from sim_layers (one pick per cell)."""
    full, faded, grid = layers
    return np.where((grid >= threshold)[..., None], full, faded)


def sim_mask(tok, sim, threshold):
    """(gh, gw) uint8 map: 1 where a patch is at or above the threshold."""
    m = np.zeros((tok["gh"], tok["gw"]), np.uint8)
    k = F.keep_mask(tok) & (sim >= threshold)
    m[tok["rows"][k], tok["cols"][k]] = 1
    return m


# ---------------------------------------------------------------- MIL classification
L2 = 1.0                     # the weights' penalty (strong: the tokens of a few slides)
MIL_DIMS = 32                # the numbers a token is cut to (PCA) before the regression: with all 384 it learned its
                             # training slides by heart. On 20 TCGA slides (LUAD / LUSC, 5 rounds of 5 folds) 32 and
                             # this penalty called 11.0 right and 2.0 wrong; 384 and 0.1 (to 0.19.4) 9.4 and 2.8
MIL_RUNS, MIL_RUN = 200, 10  # tokens trained on per slide: 200 places, 10 neighbors at each (a hard disk reads a
                             # run of neighboring tokens as quickly as one; 2,000 scattered ones took 90 s for 20
                             # slides on the development laptop, these about a tenth of that)
FALSE_RATE = 0.01            # a token is specific to a value when under 1 % of the other values' tissue scores as high
MIN_SHARE = 0.02             # a slide's call: its top value's specific tissue at least 2 % of the slide's tissue ...
MIN_RATIO = 2.0              # ... and at least twice the next value's; otherwise Inconclusive
INCONCLUSIVE = "Inconclusive"


def mil_sample(tok, seed=0):
    """The tokens one slide gives training: (up to MIL_RUNS * MIL_RUN, 384) float32, runs of neighbors."""
    idx = kept(tok)
    if len(idx) > MIL_RUNS * MIL_RUN:
        rng = np.random.default_rng(seed)
        starts = np.sort(rng.choice(len(idx) - MIL_RUN + 1, MIL_RUNS, replace=False))
        idx = idx[np.unique((starts[:, None] + np.arange(MIL_RUN)).ravel())]
    return np.asarray(F.token_feats(tok)[idx], np.float32)


def class_colors(n):
    """Two values: red and blue; more: the clusters' colors."""
    return ["#e0524f", "#5aa0e6"] if n == 2 else [CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in range(n)]


def _auc(p, y):
    """ROC AUC of scores p for y in {0, 1} (ties counted half)."""
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auc(P, y, n_classes):
    """AUC: binary, or the mean of each class against the rest."""
    if n_classes == 2:
        return _auc(P[:, 1], y)
    vals = [_auc(P[:, c], (y == c).astype(int)) for c in range(n_classes)]
    vals = [v for v in vals if v == v]
    return float(np.mean(vals)) if vals else float("nan")


def folds_by_group(groups, y, k=5, seed=0):
    """Fold number per slide: whole groups (patients) per fold, classes spread over the folds."""
    rng = np.random.default_rng(seed)
    uniq = list(dict.fromkeys(groups))
    first = {g: int(y[list(groups).index(g)]) for g in uniq}
    k = max(2, min(k, len(uniq)))
    fold_of, counter = {}, {}
    for c in sorted(set(first.values())):
        gs = [g for g in uniq if first[g] == c]
        rng.shuffle(gs)
        for g in gs:
            fold_of[g] = counter.get(c, 0) % k
            counter[c] = counter.get(c, 0) + 1
    off = rng.integers(k)                               # the classes don't all start at fold 0
    return np.array([(fold_of[g] + off) % k for g in groups]), k


def _fit(S, y, slides, n_classes):
    """DIVA's class-balanced logistic regression on the tokens of `slides`, each taking its slide's value: the
    tokens standardized and cut to their MIL_DIMS main directions (PCA), the regression on those. The head
    returned takes whole tokens: the PCA is folded into its weights, so it is still one weighted sum per token."""
    from .tissue_model import fit
    X = np.concatenate([S[i] for i in slides])          # (a copy: standardized in place)
    yy = np.concatenate([np.full(len(S[i]), y[i]) for i in slides])
    mean, std = X.mean(0), X.std(0) + 1e-6
    X -= mean
    X /= std
    V = np.linalg.eigh(X.T @ X)[1][:, ::-1][:, :MIL_DIMS].astype(np.float32)
    X = X @ V
    h, _t, _v = fit(X, yy, X[:0], yy[:0], n_classes, l2=L2, maxiter=300)
    W = np.asarray(h["W"]) / np.asarray(h["std"])[:, None]
    return {**h, "W": (V @ W).astype(np.float32), "b": (np.asarray(h["b"]) - np.asarray(h["mean"]) @ W).astype(np.float32),
            "mean": mean, "std": std}


def _score_matrix(head):
    """(M (384, classes), c (classes,)): tokens @ M + c is each token's score towards each value against the
    values' average (its logits less their mean)."""
    W = np.asarray(head["W"], np.float64)
    M = W / np.asarray(head["std"], np.float64)[:, None]
    c = np.asarray(head["b"], np.float64) - np.asarray(head["mean"], np.float64) @ M
    return (M - M.mean(1, keepdims=True)).astype(np.float32), (c - c.mean()).astype(np.float32)


def class_scores(head, X):
    M, c = _score_matrix(head)
    return np.asarray(X, np.float32) @ M + c


def token_class_scores(head, tok, rows):
    """class_scores for a slide's tokens `rows`, read in one pass."""
    M, c = _score_matrix(head)
    return F.token_project(tok, rows, M) + c


def specific(S, cut):
    """Each token's value where its score passes that value's cut-off (the furthest past, if several), else -1."""
    m = S - np.asarray(cut, np.float32)
    return np.where(m.max(1) > 0, m.argmax(1), -1).astype(np.int8)


def specific_shares(cls, n_classes):
    """Each value's share of the tokens specific to it."""
    return np.bincount(cls[cls >= 0], minlength=n_classes)[:n_classes] / max(1, len(cls))


def call(shares):
    """The value a slide (or piece) is called, or -1: Inconclusive."""
    o = np.argsort(shares)[::-1]
    top, second = shares[o[0]], (shares[o[1]] if len(shares) > 1 else 0.0)
    return int(o[0]) if top >= MIN_SHARE and top >= MIN_RATIO * second else -1


def cutoffs(scores, y, n_classes):
    """Each value's cut-off: the score only FALSE_RATE of the other values' tokens reach (scores: each slide's
    tokens' scores from a model that didn't see the slide)."""
    out = []
    for c in range(n_classes):
        other = [s[:, c] for s, v in zip(scores, y) if s is not None and v != c]
        out.append(float(np.quantile(np.concatenate(other), 1 - FALSE_RATE)) if other else float("inf"))
    return np.array(out, np.float32)


def cross_validate(S, y, n_classes, groups, seed=0):
    """Each slide's tokens' scores from the model of the fold that left it out (None where none could be fitted)."""
    folds, k = folds_by_group(groups, y, 5, seed)
    out = [None] * len(S)
    for f in range(k):
        tr = [i for i in range(len(S)) if folds[i] != f]
        te = [i for i in range(len(S)) if folds[i] == f]
        if not te or len(set(y[tr].tolist())) < 2:
            continue
        head = _fit(S, y, tr, n_classes)
        for i in te:
            out[i] = class_scores(head, S[i])
    return out


def evaluate(scores, y, n_classes):
    """How cross-validated scores do: (cut-offs, how many slides were called, how many of those right, AUC on the
    specific shares, each slide's shares)."""
    cut = cutoffs(scores, y, n_classes)
    ok = [i for i, s in enumerate(scores) if s is not None]
    if not ok:
        return cut, 0, 0, float("nan"), []
    sh = np.array([specific_shares(specific(scores[i], cut), n_classes) for i in ok])
    calls = np.array([call(s) for s in sh])
    yy = y[ok]
    P = (sh + 1e-6) / (sh + 1e-6).sum(1, keepdims=True)
    return cut, int((calls >= 0).sum()), int((calls == yy).sum()), auc(P, yy, n_classes), sh.tolist()


def train(S, y, names, groups=None, shuffles=5, seed=0, progress=lambda f: None):
    """A MIL model from each slide's training tokens S (mil_sample) and class numbers y: a token model fitted on
    every slide, the cut-offs from cross-validation (each slide scored by a model that didn't see it), how well
    the calls did there, and the same with the labels shuffled (chance)."""
    y = np.asarray(y, int)
    n_classes = len(names)
    groups = list(groups) if groups is not None else list(range(len(y)))
    progress(0.0)
    cut, called, right, a, sh = evaluate(cross_validate(S, y, n_classes, groups, seed), y, n_classes)
    rng = np.random.default_rng(seed + 1)
    chance = []
    uniq = list(dict.fromkeys(groups))
    lab = {g: int(y[groups.index(g)]) for g in uniq}
    for r in range(shuffles):                           # the same with the labels shuffled (by patient)
        progress((r + 1) / (shuffles + 2))
        perm = rng.permutation(len(uniq))
        ys = np.array([lab[uniq[perm[uniq.index(g)]]] for g in groups])
        got = evaluate(cross_validate(S, ys, n_classes, groups, seed), ys, n_classes)[3]
        if got == got:
            chance.append(got)
    progress((shuffles + 1) / (shuffles + 2))
    head = _fit(S, y, list(range(len(y))), n_classes)
    return {"head": head, "cut": cut.tolist(), "method": "mil", "false_rate": FALSE_RATE, "classes": list(names),
            "n": int(len(y)), "counts": np.bincount(y, minlength=n_classes).tolist(), "called": called,
            "right": right, "accuracy": right / called if called else float("nan"), "auc": a, "chance_auc": float(np.mean(chance)) if chance else float("nan"),
            "shares": sh, "l2": L2, "dims": MIL_DIMS}


def classify(m, tok):
    """A slide by a MIL model m: (each value's specific share, the call (-1: Inconclusive), each kept token's value
    (-1: not specific), [(piece name, its call, its shares)] when it has several pieces of tissue)."""
    n_classes = len(m["classes"])
    idx = kept(tok)
    cls = specific(token_class_scores(m["head"], tok, idx), m["cut"])
    sh = specific_shares(cls, n_classes)
    pieces = F.piece_rows(tok)
    per = []
    if len(pieces) > 1:
        for i, (rows, _box) in enumerate(pieces):
            ps = specific_shares(cls[np.searchsorted(idx, rows)], n_classes)
            per.append((f"Piece {i + 1}", call(ps), ps))
    return sh, call(sh), cls, per


def specific_image(tok, cls, colors):
    """Tokens specific to a value in its color; the rest of the tissue a see-through gray."""
    pal = np.array([[int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16), 255] for c in colors] + [[60, 62, 70, 110]],
                   np.uint8)
    return grid_image(tok, pal[np.where(cls < 0, len(colors), cls)])


# ---------------------------------------------------------------- saved clusterings and prediction models
_SCHEMA = """
CREATE TABLE IF NOT EXISTS embed_models (
    id INTEGER PRIMARY KEY, kind TEXT, name TEXT, created REAL, params TEXT, data BLOB, deleted_version INTEGER);
"""
_ARRAYS = {"clusters": ("mean", "axes", "centres"), "prediction": ()}


class EmbedStore:
    """Saved clusterings (kind "clusters") and slide-prediction models (kind "prediction") in DIVA's database:
    arrays in `data` (an .npz), the rest (names, colors, merges, how well a model did) in `params`."""

    def __init__(self, store):
        self.store = store
        store.db.executescript(_SCHEMA)
        self._next = (store.db.execute("SELECT max(id) FROM embed_models").fetchone()[0] or 0) + 1

    def items(self, kind):
        """[(id, name, created, params)], newest first."""
        self.store.flush()
        with self.store.snapshot():
            rows = self.store.db.execute("SELECT id, name, created, params FROM embed_models WHERE kind=? AND "
                                         "deleted_version IS NULL ORDER BY id DESC", (kind,)).fetchall()
        return [(i, n, c, json.loads(p or "{}")) for i, n, c, p in rows]

    def get(self, mid):
        self.store.flush()
        with self.store.snapshot():
            row = self.store.db.execute("SELECT kind, name, params, data FROM embed_models WHERE id=? AND "
                                        "deleted_version IS NULL", (mid,)).fetchone()
        if row is None:
            return None
        kind, name, params, data = row
        out = json.loads(params or "{}")
        z = np.load(io.BytesIO(data))
        for k in z.files:
            out[k] = z[k]
        if kind == "prediction":
            out["head"] = {k[5:]: out.pop(k) for k in list(out) if k.startswith("head_")}
        out.update(id=mid, name=name, kind=kind)
        return out

    @staticmethod
    def _split(kind, item):
        arrays, params = {}, {}
        for k, v in item.items():
            if k in ("id", "name", "kind"):
                continue
            if k == "head":
                arrays.update({f"head_{a}": np.asarray(b) for a, b in v.items()})
            elif k in _ARRAYS.get(kind, ()) or isinstance(v, np.ndarray):
                arrays[k] = np.asarray(v)
            else:
                params[k] = v
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        return json.dumps(params), buf.getvalue()

    def add(self, kind, item, name):
        mid, self._next = self._next, self._next + 1
        params, data = self._split(kind, item)
        self.store.submit([("INSERT INTO embed_models (id, kind, name, created, params, data) VALUES (?,?,?,?,?,?)",
                            (mid, kind, name, time.time(), params, data))], versioned=False)
        item.update(id=mid, name=name, kind=kind)
        return mid

    def update(self, item):
        """Save an item's changed names, colors, merges (or name)."""
        params, data = self._split(item["kind"], item)
        self.store.submit([("UPDATE embed_models SET name=?, params=?, data=? WHERE id=?",
                            (item["name"], params, data, item["id"]))], versioned=False)

    def delete(self, mid):
        self.store.submit([("UPDATE embed_models SET deleted_version=1 WHERE id=?", (mid,))], versioned=False)
