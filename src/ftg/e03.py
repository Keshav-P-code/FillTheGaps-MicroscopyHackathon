"""E03 phase 0 (CPU, classical): causal spatiotemporal reconstruction under static,
shifted (golden-rank) and random row grids, at equal rows per frame and no keyframe.
Protocol: reports/E03_PROTOCOL.md v2 (§2-§6). Inherits E02 v2.2 conventions: clean
inputs (row 0 and column 0 of every input treated as unmeasured, output padded back),
valid-region evaluation, [0,1] scale, R = 1.

Interface (leakage and causality by construction):
  run_segment(obs, H, W, method, cfg) -> list of H x W reconstructions, one per frame.
  obs[t] = (rows, values) with values = the frame's *measured rows only* (n_t x W).
  The output at frame t is computed from obs[0..t] only (methods call _at(t, obs[:t+1])).

Methods (§4):
  C0  biharmonic       per frame.
  R1  lastrow_bih      prior P_t = most recent measurement of each row from frames < t;
                       rows never measured before t are filled with frame t-1's biharmonic
                       reconstruction. Robust a*P + b alignment on the current measured
                       rows + E02 gate (fallback biharmonic) + biharmonic residual.
                       Frame 0 of a segment has no history -> biharmonic.
  R1s  lastrow_bih_shift  R1 + a global integer rigid shift of P (|dy|,|dx| <= 3 px) chosen
                       by the smallest robust-alignment residual on the current measured rows.
  R2  lowrank_cmp      causal sliding-window ALS low-rank completion on the last W frames'
                       measured pixels; init = SVD of the window frames' per-frame biharmonic
                       reconstructions; ridge 1e-3 x mean Gram diagonal. Rows never measured
                       in the window keep their initial basis values (no data to update them).
                       The current frame's coefficients are refit last.
  R2rw lowrank_cmp_rw  R2 with a random-walk prior on the current coefficients,
                       lam * ||A_t - A_{t-1}||^2, A_{t-1} from the same window fit.
  R3  lowrank_cmp_bih  R2 or R2rw (whichever won on tune) + biharmonic residual.
"""
from __future__ import annotations

import time
from fractions import Fraction

import numpy as np
from scipy import ndimage as ndi

from . import border
from .masks import make_rows, n_rows
from .methods.classical import biharmonic
from .methods import temporal as T

H_EXPECTED = 200
BUDGETS = (0.05, 0.10, 0.25)
SCHEMES = ("static", "shifted", "random")
RANDOM_SEEDS = (0, 1)
RANKS = (2, 3, 5)
W_MULTS = (1, 2)                 # W in {s, 2s}
RW_LAMBDAS = (0.1, 1.0, 10.0)    # x mean diagonal of B^T B on the measured rows
RIDGE0 = 1e-3
ALS_ITERS = 20                   # fixed implementation constant (not tuned)
SHIFT_MAX = 3                    # R1s search range in px (fixed, not tuned)
METHODS = ("biharmonic", "lastrow_bih", "lastrow_bih_shift", "lowrank_cmp", "lowrank_cmp_rw",
           "lowrank_cmp_bih")
SHORT = {"biharmonic": "C0", "lastrow_bih": "R1", "lastrow_bih_shift": "R1s", "lowrank_cmp": "R2",
         "lowrank_cmp_rw": "R2rw", "lowrank_cmp_bih": "R3"}

# Segments (§2): (segment id, session, role, first order, last order), inclusive.
TUNE_SEGMENTS = [("A1_t0", "A1", "tune", 0, 10), ("A3_t0", "A3", "tune", 0, 19),
                 ("A3_t1", "A3", "tune", 40, 59), ("C_t0", "C", "tune", 0, 11)]


def _evenly(lo, hi, L, k):
    """k non-overlapping L-frame segments evenly spaced within orders lo..hi."""
    starts = np.round(np.linspace(lo, hi - L + 1, k)).astype(int)
    assert np.all(np.diff(starts) >= L)
    return [(int(s), int(s) + L - 1) for s in starts]


EVAL_SEGMENTS = ([("A1_e0", "A1", "eval", 14, 42)]
                 + [(f"A3_e{i}", "A3", "eval", a, b)
                    for i, (a, b) in enumerate(_evenly(92, 162, 20, 2) + _evenly(163, 234, 20, 2))]
                 + [("C_e0", "C", "eval", 20, 34)])
SEGMENTS = TUNE_SEGMENTS + EVAL_SEGMENTS


# ------------------------------------------------------------------ sampling (§3)
def spacing(H, f):
    n = n_rows(H, f)
    assert H % n == 0, (H, n)
    return n, H // n


def golden_rank_perm(s: int) -> list[int]:
    """pi_s[k] = rank of frac(k * (sqrt(5)-1)/2) among k = 0..s-1, with exact rational
    comparisons (a continued-fraction convergent far finer than 1/s^2), integers only."""
    g = Fraction(165580141, 267914296)          # F40/F41, |g - 0.618...| < 1e-16
    fr = [(k * g) - int(k * g) for k in range(s)]
    order = sorted(range(s), key=lambda k: fr[k])
    rank = [0] * s
    for r_, k in enumerate(order):
        rank[k] = r_
    return rank


def scheme_rows(scheme, H, f, k, fname=None, seed=0):
    """Rows measured at segment position k (k = 0 for the segment's first frame)."""
    n, s = spacing(H, f)
    if scheme == "static":
        o = s // 2
    elif scheme == "shifted":
        o = golden_rank_perm(s)[k % s]
    elif scheme == "random":
        return make_rows(fname, H, "random", f, seed)          # E01 crc32 rule
    else:
        raise ValueError(scheme)
    rows = o + s * np.arange(n)
    assert rows.max() < H
    return rows.astype(int)


# ------------------------------------------------------------------ helpers (clean coordinates)
def _clean(obs_t):
    r, v = obs_t
    return border.clean_obs(r, v)


def _bih_clean(rc, vc, H):
    return biharmonic(rc, vc, H)


def _paste(pred, rc, vc):
    out = np.array(pred, dtype=np.float64, copy=True)
    out[rc] = vc
    return out


class _Cache:
    """Per-segment cache of per-frame biharmonic reconstructions (clean coords). Frame t's
    biharmonic uses frame t's measured rows only, so caching is causal."""

    def __init__(self, H):
        self.H, self.bih = H, {}

    def bih_at(self, t, obs):
        if t not in self.bih:
            rc, vc = _clean(obs[t])
            self.bih[t] = _bih_clean(rc, vc, self.H)
        return self.bih[t]


# ------------------------------------------------------------------ R1 / R1s
def _shift(P, dy, dx):
    return P if (dy == 0 and dx == 0) else ndi.shift(P, (dy, dx), order=0, mode="nearest")


def lastrow_prior(t, obs, H, Wc, cache):
    """P_t from frames < t: last measurement of each row; never-measured rows from frame
    t-1's biharmonic reconstruction. Returns (P, ever_measured_rows) or (None, None) at t=0."""
    if t == 0:
        return None, None
    L = np.array(cache.bih_at(t - 1, obs), copy=True)
    ever = np.zeros(H, bool)
    for u in range(t):                      # later frames overwrite earlier ones
        rc, vc = _clean(obs[u])
        L[rc] = vc
        ever[rc] = True
    return L, ever


def lastrow_at(t, obs, H, Wc, cache, shift=False):
    rc, vc = _clean(obs[t])
    bih_t = cache.bih_at(t, obs)
    P, _ = lastrow_prior(t, obs, H, Wc, cache)
    info = dict(gate=None, a=np.nan, r2_obs=np.nan, dy=0, dx=0, fallback="no_history")
    if P is None:
        return bih_t, info
    if shift:
        best = None
        cands = sorted(((dy, dx) for dy in range(-SHIFT_MAX, SHIFT_MAX + 1)
                        for dx in range(-SHIFT_MAX, SHIFT_MAX + 1)), key=lambda d: (abs(d[0]) + abs(d[1]), d))
        for dy, dx in cands:
            al = T.align(_shift(P, dy, dx), rc, vc)
            if best is None or al["res_rms_obs"] < best[0] - 1e-12:
                best = (al["res_rms_obs"], dy, dx)
        info["dy"], info["dx"] = best[1], best[2]
        P = _shift(P, best[1], best[2])
    al = T.align(P, rc, vc)
    info.update(gate=al["gate"], a=al["a"], r2_obs=al["r2_obs"], fallback="gate" if al["gate"] else "")
    if al["gate"]:
        return bih_t, info
    return T.persist_bih(rc, vc, H, P, al), info


# ------------------------------------------------------------------ R2 / R2rw / R3
def _solve_batched(G, R, ridge_frac):
    """Solve (G_i + lam_i I) x_i = R_i, lam_i = ridge_frac * mean diag(G_i). G (m,r,r), R (m,r,k)."""
    r = G.shape[-1]
    lam = ridge_frac * np.trace(G, axis1=1, axis2=2) / r
    lam = np.where(lam > 0, lam, ridge_frac)
    return np.linalg.solve(G + lam[:, None, None] * np.eye(r)[None], R)


def als_window(Y, M, X0, r, iters=ALS_ITERS):
    """Y (T,H,Wc) measured values (0 elsewhere), M (T,H) measured-row mask, X0 (T,H,Wc)
    per-frame biharmonic inits. Returns B (H,Wc,r_eff), A (T,r_eff)."""
    Tn, H, Wc = Y.shape
    r_eff = min(r, Tn)
    U, S, Vt = np.linalg.svd(X0.reshape(Tn, -1), full_matrices=False)
    B = (Vt[:r_eff].T * S[:r_eff]).reshape(H, Wc, r_eff)
    A = U[:, :r_eff].copy()
    has = M.any(0)
    Mf = M.astype(np.float64)
    for _ in range(iters):
        A = _a_update(B, Y, Mf)
        G = np.einsum("ty,ti,tj->yij", Mf[:, has], A, A)
        R = np.einsum("tyx,ti->yix", Y[:, has], A)
        B[has] = np.transpose(_solve_batched(G, R, RIDGE0), (0, 2, 1))
    A = _a_update(B, Y, Mf)
    return B, A


def _a_update(B, Y, Mf):
    Q = np.einsum("yxi,yxj->yij", B, B)
    G = np.einsum("ty,yij->tij", Mf, Q)
    R = np.einsum("yxi,tyx->ti", B, Y)[..., None]
    return _solve_batched(G, R, RIDGE0)[..., 0]


def _current_refit(B, yrows, yvals, A_prev, lam_mult):
    """Refit the current frame's coefficients (ridge RIDGE0; optional random-walk prior)."""
    Bm = B[yrows]                                     # (n, Wc, r)
    G = np.einsum("yxi,yxj->ij", Bm, Bm)
    R = np.einsum("yxi,yx->i", Bm, yvals)
    r = G.shape[0]
    md = np.trace(G) / r if np.trace(G) > 0 else 1.0
    lhs = G + RIDGE0 * md * np.eye(r)
    if lam_mult and A_prev is not None:
        lhs = lhs + lam_mult * md * np.eye(r)
        R = R + lam_mult * md * A_prev
    return np.linalg.solve(lhs, R)


def lowrank_window(t, obs, H, Wc, cache, r, W):
    t0 = max(0, t - W + 1)
    idx = list(range(t0, t + 1))
    Y = np.zeros((len(idx), H, Wc))
    M = np.zeros((len(idx), H), bool)
    X0 = np.stack([cache.bih_at(u, obs) for u in idx])
    for i, u in enumerate(idx):
        rc, vc = _clean(obs[u])
        Y[i, rc] = vc
        M[i, rc] = True
    B, A = als_window(Y, M, X0, r)
    never = ~M[:-1].any(0) if len(idx) > 1 else np.ones(H, bool)
    return B, A, idx, never


def lowrank_outputs(t, obs, H, Wc, cache, r, W, lam_mults=(0.0,), residual=False):
    """Returns {lam_mult: (recon_clean, pred_raw)} sharing one ALS window fit."""
    rc, vc = _clean(obs[t])
    B, A, idx, never = lowrank_window(t, obs, H, Wc, cache, r, W)
    A_prev = A[-2] if len(idx) > 1 else None
    out = {}
    for lm in lam_mults:
        a = _current_refit(B, rc, vc, A_prev, lm)
        pred = np.einsum("yxi,i->yx", B, a)
        if residual:
            pred = pred + biharmonic(rc, vc - pred[rc], H)
        out[lm] = _paste(pred, rc, vc)
    return out, never


# ------------------------------------------------------------------ segment runner
def run_segment(obs, H, W, method, cfg=None, timings=None, infos=None, nevers=None):
    """Causal reconstruction of every frame of a segment. Output at t uses obs[:t+1] only.
    cfg: R2 {'r','W'}; R2rw {'r','W','lam'}; R3 {'r','W','lam'} (lam 0 = R2 variant)."""
    cfg = cfg or {}
    Wc = W - 1
    outs = []
    for t in range(len(obs)):
        hist = obs[:t + 1]                         # causality: frames > t are never passed on
        cache = _Cache(H)
        t0 = time.perf_counter()
        info, never = {}, None
        if method == "biharmonic":
            rc, vc = _clean(hist[t])
            rec = _bih_clean(rc, vc, H)
        elif method in ("lastrow_bih", "lastrow_bih_shift"):
            rec, info = lastrow_at(t, hist, H, Wc, cache, shift=method == "lastrow_bih_shift")
            _, ever = lastrow_prior(t, hist, H, Wc, cache) if t else (None, np.zeros(H, bool))
            never = ~ever
        elif method in ("lowrank_cmp", "lowrank_cmp_rw", "lowrank_cmp_bih"):
            lam = cfg.get("lam", 0.0) if method != "lowrank_cmp" else 0.0
            o, never = lowrank_outputs(t, hist, H, Wc, cache, cfg["r"], cfg["W"], (lam,),
                                       residual=method == "lowrank_cmp_bih")
            rec = o[lam]
        else:
            raise ValueError(method)
        if timings is not None:
            timings.append(time.perf_counter() - t0)
        if infos is not None:
            infos.append(info)
        if nevers is not None:
            nevers.append(never)
        outs.append(border.pad(rec))
    return outs


class SegmentRunner:
    """Efficient tune/eval driver for one (segment, scheme/seed, budget): caches per-frame
    biharmonic reconstructions across methods (each is causal per frame) and shares one ALS
    fit across the random-walk lambdas. Produces the same outputs as run_segment
    (checked in tests)."""

    def __init__(self, obs, H, W):
        self.obs, self.H, self.W, self.Wc = obs, H, W, W - 1
        self.cache = _Cache(H)

    def biharmonic(self, t):
        t0 = time.perf_counter()
        rec = self.cache.bih_at(t, self.obs[:t + 1])
        return border.pad(rec), time.perf_counter() - t0

    def lastrow(self, t, shift):
        t0 = time.perf_counter()
        rec, info = lastrow_at(t, self.obs[:t + 1], self.H, self.Wc, self.cache, shift=shift)
        P, ever = lastrow_prior(t, self.obs[:t + 1], self.H, self.Wc, self.cache)
        never = ~ever if ever is not None else np.ones(self.H, bool)
        return border.pad(rec), time.perf_counter() - t0, info, never

    def lowrank(self, t, r, W, lam_mults, residual=False):
        t0 = time.perf_counter()
        o, never = lowrank_outputs(t, self.obs[:t + 1], self.H, self.Wc, self.cache, r, W, lam_mults,
                                   residual=residual)
        return {k: border.pad(v) for k, v in o.items()}, time.perf_counter() - t0, never


# ------------------------------------------------------------------ spectra (§6)
def spectrum(frames_clean, ranks=(1, 2, 3, 5, 8)):
    """Rank-r PSNR (mean over frames) of the truncated SVD of a window of fully known
    frames (clean coordinates = the valid region)."""
    X = np.stack([f.reshape(-1) for f in frames_clean])
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    out = {}
    for r in ranks:
        if r > len(frames_clean):
            continue
        Xr = (U[:, :r] * S[:r]) @ Vt[:r]
        mse = np.mean((Xr - X) ** 2, axis=1)
        out[r] = float(np.mean(10 * np.log10(1.0 / np.maximum(mse, 1e-20))))
    return out
