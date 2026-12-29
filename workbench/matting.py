"""Closed-form matting (Levin, Lischinski and Weiss, "A Closed Form Solution to Natural Image Matting",
CVPR 2006 / PAMI 2008), solved only where it is needed.

Every pixel is taken to be a mix of a foreground and a background color, alpha of one and 1 - alpha of
the other, and within every 3 x 3 window alpha is (nearly) a linear function of the color. That gives a
sparse "matting Laplacian" L; with pixels already known to be foreground (alpha 1) or background (alpha 0),
the unknown alphas solve one sparse linear system. A thin white cleft between two dark rims gets alpha
near 0 however narrow it is, because its color is the background's; there is no preference for short or
smooth outlines (no shrinking bias).

Only the unknown pixels are variables, and only the windows touching them are built, so the cost follows
the length of the outline, not the size of the view. The window maths and the equations are compiled with
Numba (in parallel) when it is installed, else worked out with NumPy (the same numbers, slower); SciPy's
SuperLU solves the system."""
import ctypes
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import cg

try:                                     # compiled window maths (optional: NumPy otherwise)
    import numba
    from numba import njit, prange
except Exception:                        # not installed, or doesn't load on this Python
    numba = None

EPS = 1e-6            # regularization of each window's color covariance (colors in 0..1)
USE_NUMBA = numba is not None and os.environ.get("DIVA_NUMBA", "1") != "0"
_NB_LOCK = threading.Lock()   # one compiled call at a time (some of Numba's threading layers allow no more)


def solve(img, known, value, unknown, eps=EPS, tol=1e-4, maxiter=200, direct=True, guess=None):
    """Alpha for the `unknown` pixels.

    img: (H, W, 3) float32 colors in 0..1. known: (H, W) bool, pixels whose alpha is fixed; value: (H, W)
    float32, their alpha (0 or 1). unknown: (H, W) bool, the pixels to solve (not known). Returns a float32
    (H, W) alpha: `value` where known, the solution where unknown, 0 elsewhere."""
    h, w = known.shape
    alpha = np.where(known, value, 0).astype(np.float32)
    uy, ux = np.nonzero(unknown)
    if not len(uy):
        return alpha
    # Only the unknown pixels' rows (their equations) are needed: the rows of known pixels are never used.
    # Unknown pixels are numbered in reading order. A pixel's equation only involves pixels within 2 px of it
    # (two 3 x 3 windows overlapping): a 5 x 5 stencil, its entries summed directly (no sorting and merging of
    # millions of duplicate entries). Unknown columns make the system's matrix (rows in order, columns
    # ascending); known columns move to the right-hand side.
    nU = len(uy)
    if USE_NUMBA:
        upos2 = np.full((h, w), -1, np.int64)
        upos2[uy, ux] = np.arange(nU)
        pix = np.ascontiguousarray(img, dtype=np.float32)
        with _NB_LOCK:
            numba.set_num_threads(min(THREADS, numba.config.NUMBA_NUM_THREADS))   # (per calling thread)
            indptr, indices, data, rhs = _nb_system(pix, upos2, uy.astype(np.int64), ux.astype(np.int64),
                                                    np.ascontiguousarray(alpha), float(eps))
        Luu = csr_matrix((data, indices, indptr), shape=(nU, nU))
    else:
        # windows: 3 x 3, centered on every pixel next to (or on) an unknown pixel, fully inside the image
        cm = np.zeros((h, w), bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ys, xs = np.clip(uy + dy, 1, h - 2), np.clip(ux + dx, 1, w - 2)
                cm[ys, xs] = True
        cy, cx = np.nonzero(cm)
        upos = np.full(h * w, -1, np.int64)
        upos[uy * w + ux] = np.arange(nU)
        sten, hit = _stencil_numpy(img, cy, cx, upos, nU, eps)
        d25 = np.array([dy * w + dx for dy in range(-2, 3) for dx in range(-2, 3)], np.int64)
        colpx = np.clip((uy * w + ux)[:, None] + d25[None], 0, h * w - 1)        # (nU, 25) pixel of each entry
        cu = upos[colpx]
        on_u = hit & (cu >= 0)
        Luu = csr_matrix((sten[on_u], cu[on_u], np.concatenate([[0], np.cumsum(on_u.sum(1))])), shape=(nU, nU))
        a_known = np.where(hit & ~on_u, alpha.ravel()[colpx], 0.0)
        rhs = -(sten * a_known).sum(1)
    if direct:
        sol = _solve_pieces(Luu, rhs)
    else:
        from scipy.sparse.linalg import LinearOperator
        diag = Luu.diagonal()
        M = LinearOperator(Luu.shape, matvec=lambda x: x / np.maximum(diag, 1e-12))
        x0 = np.full(nU, 0.5) if guess is None else guess[uy, ux].astype(np.float64)
        sol, _info = cg(Luu.tocsr(), rhs, x0=x0, rtol=tol, maxiter=maxiter, M=M)
    a = alpha.ravel()
    a[uy * w + ux] = np.clip(sol, 0.0, 1.0).astype(np.float32)
    return a.reshape(h, w)


def _stencil_numpy(img, cy, cx, upos, nU, eps):
    """sten (nU, 25) and hit (nU, 25) with NumPy: every window's 9 x 9 block, then each unknown row's
    entries summed by (row, offset)."""
    h, w = img.shape[:2]
    offs = np.array([(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    flat = ((cy[:, None] + offs[None, :, 0]) * w + (cx[:, None] + offs[None, :, 1])).astype(np.int64)   # (n, 9)
    vals = _window_values(img, flat, eps)               # (n, 9, 9): each window's part of the Laplacian
    fr = upos[flat]                                     # (n, 9): a window pixel's unknown number, or -1
    wi, ii = np.nonzero(fr >= 0)                        # (window, place in it) of every unknown pixel's row
    O = (offs[None, :, 0] - offs[:, None, 0] + 2) * 5 + (offs[None, :, 1] - offs[:, None, 1] + 2)   # (9, 9)
    key = (fr[wi, ii] * 25)[:, None] + O[ii]           # (k, 9): row * 25 + offset of every entry
    hit = np.bincount(key.ravel(), minlength=nU * 25).reshape(nU, 25) > 0
    sten = np.bincount(key.ravel(), weights=vals[wi, ii].ravel(), minlength=nU * 25).reshape(nU, 25)
    return sten, hit


if numba is not None:
    @njit(cache=True, nogil=True, inline="always")
    def _nb_window(img, y, x, eps):
        """One 3 x 3 window centered at (y, x): its mean color and the inverse of its covariance + eps/9 I
        (symmetric: the 6 distinct entries)."""
        m0 = m1 = m2 = 0.0
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                m0 += img[y + dy, x + dx, 0]
                m1 += img[y + dy, x + dx, 1]
                m2 += img[y + dy, x + dx, 2]
        m0 /= 9.0
        m1 /= 9.0
        m2 /= 9.0
        c00 = c01 = c02 = c11 = c12 = c22 = 0.0
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                d0 = img[y + dy, x + dx, 0] - m0
                d1 = img[y + dy, x + dx, 1] - m1
                d2 = img[y + dy, x + dx, 2] - m2
                c00 += d0 * d0
                c01 += d0 * d1
                c02 += d0 * d2
                c11 += d1 * d1
                c12 += d1 * d2
                c22 += d2 * d2
        e = eps / 9.0
        a00, a01, a02 = c00 / 9.0 + e, c01 / 9.0, c02 / 9.0
        a11, a12, a22 = c11 / 9.0 + e, c12 / 9.0, c22 / 9.0 + e
        b00 = a11 * a22 - a12 * a12
        b01 = a02 * a12 - a01 * a22
        b02 = a01 * a12 - a02 * a11
        b11 = a00 * a22 - a02 * a02
        b12 = a01 * a02 - a00 * a12
        b22 = a00 * a11 - a01 * a01
        det = a00 * b00 + a01 * b01 + a02 * b02
        return m0, m1, m2, b00 / det, b01 / det, b02 / det, b11 / det, b12 / det, b22 / det

    @njit(cache=True, nogil=True, parallel=True)   # nogil: the window keeps running meanwhile
    def _nb_system(img, upos, uy, ux, alpha, eps):
        """The system for the unknown pixels, as CSR arrays (indptr, indices, data) and the right-hand side.
        Each unknown pixel's row: over the windows holding it (centers in reading order), its row of the
        window's 9 x 9 block, added into the 5 x 5 stencil around the pixel; then the stencil's unknown
        columns into the matrix, its known ones (times their alpha) into the right-hand side."""
        h, w = upos.shape
        nU = len(uy)
        sten = np.zeros((nU, 25))
        hit = np.zeros((nU, 25), np.bool_)
        count = np.zeros(nU + 1, np.int64)
        for r in prange(nU):
            y, x = uy[r], ux[r]
            for wy in range(y - 1, y + 2):
                for wx in range(x - 1, x + 2):
                    if wy < 1 or wy > h - 2 or wx < 1 or wx > w - 2:
                        continue                         # windows lie fully inside the image
                    m0, m1, m2, i00, i01, i02, i11, i12, i22 = _nb_window(img, wy, wx, eps)
                    di0 = img[y, x, 0] - m0
                    di1 = img[y, x, 1] - m1
                    di2 = img[y, x, 2] - m2
                    v0 = di0 * i00 + di1 * i01 + di2 * i02
                    v1 = di0 * i01 + di1 * i11 + di2 * i12
                    v2 = di0 * i02 + di1 * i12 + di2 * i22
                    for py in range(wy - 1, wy + 2):
                        for px in range(wx - 1, wx + 2):
                            q = v0 * (img[py, px, 0] - m0) + v1 * (img[py, px, 1] - m1) + v2 * (img[py, px, 2] - m2)
                            val = -(1.0 + q) / 9.0
                            if py == y and px == x:
                                val += 1.0
                            o = (py - y + 2) * 5 + (px - x + 2)
                            sten[r, o] += val
                            hit[r, o] = True
            c = 0
            for o in range(25):
                if hit[r, o] and upos[y + o // 5 - 2, x + o % 5 - 2] >= 0:
                    c += 1
            count[r + 1] = c
        indptr = np.cumsum(count)
        indices = np.empty(indptr[nU], np.int32)
        data = np.empty(indptr[nU])
        rhs = np.zeros(nU)
        for r in prange(nU):
            y, x = uy[r], ux[r]
            k = indptr[r]
            acc = 0.0
            for o in range(25):
                if not hit[r, o]:
                    continue
                py, px = y + o // 5 - 2, x + o % 5 - 2
                u = upos[py, px]
                if u >= 0:
                    indices[k] = u
                    data[k] = sten[r, o]
                    k += 1
                else:
                    acc += sten[r, o] * alpha[py, px]
            rhs[r] = -acc
        return indptr, indices, data, rhs


def warm_up():
    """Load (or compile, the first time on this computer) the compiled parts, on a tiny problem: call ahead
    on a worker thread so the first wand stroke doesn't wait for it."""
    img = np.random.default_rng(0).random((12, 12, 3)).astype(np.float32)
    known = np.ones((12, 12), bool)
    known[4:8, 4:8] = False
    solve(img, known, (np.arange(144).reshape(12, 12) % 2).astype(np.float32), ~known)


# windows and independent pieces are worked on this many at a time: about one per core (half the computer's
# threads), less one, so the window keeps running smoothly meanwhile (3 on a 4-core laptop: its hiccups while a
# shape's exact edge is worked out halve, and the edge takes about as long as with 6)
THREADS = max(1, min(8, (os.cpu_count() or 2) // 2 - 1))
CHUNK = 32768                            # windows per batch of the window maths
_POOL = None


def low_priority():
    """Run the calling thread below normal priority (on Windows): when every core is busy, the window's thread
    gets the processor first, so it keeps responding while the wand works in the background."""
    if sys.platform == "win32":
        try:
            k32 = ctypes.windll.kernel32
            k32.SetThreadPriority(k32.GetCurrentThread(), -1)       # THREAD_PRIORITY_BELOW_NORMAL
        except Exception:
            pass


def _pool():
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(THREADS, thread_name_prefix="matting", initializer=low_priority)
    return _POOL


def _window_values(img, flat, eps):
    """(n, 9, 9) float64: for every 3 x 3 window (rows of `flat`, pixel indices), I - (1 + (c - mu)^T
    (cov + eps/9 I)^-1 (c - mu)) / 9, its share of the matting Laplacian. Worked out in batches of windows on
    several threads (NumPy lets go of Python's lock); every window's numbers are computed exactly as in one
    batch."""
    n = len(flat)
    out = np.empty((n, 9, 9), np.float64)
    pix = img.reshape(-1, 3)
    eye3, eye9 = np.eye(3)[None], np.eye(9)[None]

    def part(a, b):
        I = pix[flat[a:b]].astype(np.float64)           # (k, 9, 3)
        mu = I.mean(1, keepdims=True)
        d = I - mu
        dt = d.transpose(0, 2, 1)                       # (k, 3, 9)
        cov = (dt @ d) / 9.0 + (eps / 9.0) * eye3
        inv = np.linalg.inv(cov)
        out[a:b] = eye9 - (1.0 + (d @ inv) @ dt) / 9.0

    spans = [(a, min(n, a + CHUNK)) for a in range(0, n, CHUNK)]
    if len(spans) == 1:
        part(*spans[0])
    else:
        list(_pool().map(lambda ab: part(*ab), spans))
    return out


def _lu_solve(A, b):
    """Solve one piece with SuperLU in its symmetric mode: the matrix is symmetric positive definite (a
    matting Laplacian with known pixels around), so the diagonal is pivoted on in order (no row swaps) after a
    minimum-degree ordering of A + A^T; about 1.7 times faster than the general mode here, the same answer to
    rounding."""
    from scipy.sparse.linalg import splu
    return splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).solve(b)


def _solve_pieces(A, b):
    """Solve A x = b exactly (SuperLU), one independent piece at a time: unknown pixels that share no
    equation (more than a window apart along the outline) can't affect each other, so each piece is its own
    smaller system. The pieces are solved on several threads at once (SciPy's SuperLU lets go of Python's
    lock); the answer is the one-system answer to rounding (about 1e-14)."""
    from scipy.sparse.csgraph import connected_components
    ncomp, lab = connected_components(A, directed=False)
    if ncomp == 1 or THREADS == 1:
        return _lu_solve(A.tocsc(), b)
    order = np.argsort(lab, kind="stable")
    bounds = np.searchsorted(lab[order], np.arange(ncomp + 1))
    pieces = sorted((order[bounds[k]:bounds[k + 1]] for k in range(ncomp)), key=len, reverse=True)
    Ar = A.tocsr()
    x = np.empty(len(b), np.float64)

    def one(idx):
        x[idx] = _lu_solve(Ar[idx][:, idx].tocsc(), b[idx]) if len(idx) > 1 else b[idx] / Ar[idx[0], idx[0]]
    list(_pool().map(one, pieces))                      # biggest first, so the slowest starts at once
    return x
