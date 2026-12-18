"""E04: probabilistic inpainting and uncertainty (reports/E04_E06_PLAN.md §3 + amendment §8).

Everything is computed in clean coordinates (rows 0..H-1, columns 1..W-1 of the image, i.e. an
H x Wc grid with Wc = W - 1; row 0 never observed). The valid evaluation region is then rows >= 1,
all clean columns. Each frame uses only its own measured rows (and, for U6, the reconstruction of
the previous frame).

Means:   M0 skimage biharmonic (engine); M1a GMRF kappa = 0; M1b GMRF kappa in KAPPAS (+ GLS beta);
         M2 column-wise Matern-5/2 GP (per-column scale, ell frozen from dev tune).
Predictors (all scored against |M0 - ref| on missing valid pixels):
  U1   M1a posterior SD  sigma_hat * sqrt(MC variance, K samples)       (mask + per-frame scale)
  U2d  distance to the nearest measured row;  U2g  gap length           (geometry only)
  U3   M2 posterior SD (per-column scale)
  U4   gap discrepancy |I(r_above) - I(r_below)| * 4 (d_a/g)(1 - d_a/g); border gaps:
       min(1, d/g_med) * U5g(bounding row) * g_med  (see DEVIATIONS)
  U5b  sqrt(G_3 * (Laplacian M0)^2)  (RMS bending, smoothed);  U5g  G_3 * |grad M0|
  U6b, U6g  the same features of the previous frame's M0 reconstruction (absent on frame 0 of a
       sequence and after a fired E02 gate)
  U7   |M0 - M2|
  UC   exp(linear model of log(|e| + delta) on log(floored predictors)), fitted on dev tune; a
       second fit without U6 (UC is then UC0) is used where U6 is absent.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import rankdata

from . import border, gmrf, gp1d, metrics
from .methods import temporal as T
from .methods.classical import biharmonic

BUDGETS = (0.05, 0.10, 0.25)
SCHEMES = ("static", "shifted", "random")
KAPPAS = (1 / 40, 1 / 10)
K_SAMPLES = 64
SMOOTH = 3.0
DELTA = 1e-4
BASE_PREDICTORS = ("U1", "U2d", "U2g", "U3", "U4", "U5b", "U5g", "U6b", "U6g", "U7")
NO_U6 = tuple(p for p in BASE_PREDICTORS if not p.startswith("U6"))
ALL_PREDICTORS = BASE_PREDICTORS + ("UC",)
RC_FRACS = np.round(np.arange(0.05, 1.0001, 0.05), 2)
REGION_CODE = {"background": 0, "edge": 1, "interior": 2}

DEVIATIONS = [
    "U4 border gaps: the plan multiplies min(1, d/g_med) by 'that row's local U5 value'. U5 is not in "
    "intensity units, so the gradient-magnitude version U5g at the bounding row, times g_med, is used "
    "(intensity units, like the interior-gap U4).",
    "U5b/U6b use the square root of the smoothed squared Laplacian (RMS bending) so that normalised "
    "conformal scores |e|/u have intensity-like units; rankings (Spearman, AUROC) are unchanged.",
    "U1 variance: mean of squared unit samples (the prior mean of x is exactly 0), K = 64.",
]


# ------------------------------------------------------------------ geometry
def gap_geometry(rows, H):
    """Per row y: distance to nearest measured row d, gap length g, distance from upper bounding
    row d_a (nan in border gaps), index j of the upper bounding row (-1 above first row), and a
    border flag."""
    rows = np.asarray(rows, dtype=int)
    y = np.arange(H)
    j = np.searchsorted(rows, y, side="right") - 1            # index of last row <= y
    d = np.abs(y[:, None] - rows[None, :]).min(1).astype(float)
    g = np.empty(H); da = np.full(H, np.nan); border_ = np.zeros(H, bool)
    gaps = np.diff(rows)
    g_med = float(np.median(gaps - 1)) if len(gaps) else float(H)
    for yy in range(H):
        if yy < rows[0] or yy > rows[-1]:
            border_[yy] = True
            g[yy] = (rows[0] - 0) if yy < rows[0] else (H - 1 - rows[-1])
        elif yy in rows:
            g[yy] = 0
        else:
            g[yy] = rows[j[yy] + 1] - rows[j[yy]]
            da[yy] = yy - rows[j[yy]]
    return dict(d=d, g=g, da=da, j=j, border=border_, g_med=max(g_med, 1.0))


def morph_features(R):
    """(U5b, U5g) style maps of a reconstruction R (H x Wc)."""
    lap = ndi.laplace(R, mode="reflect")
    gy, gx = np.gradient(R)
    bend = np.sqrt(ndi.gaussian_filter(lap * lap, SMOOTH))
    grad = ndi.gaussian_filter(np.hypot(gy, gx), SMOOTH)
    return bend, grad


def u4_map(rows, V, H, U5g):
    geo = gap_geometry(rows, H)
    Wc = V.shape[1]
    out = np.zeros((H, Wc))
    rows = np.asarray(rows)
    for y in range(H):
        if y in set(rows.tolist()):
            continue
        if geo["border"][y]:
            rb = rows[0] if y < rows[0] else rows[-1]
            prof = min(1.0, geo["d"][y] / geo["g_med"])
            out[y] = prof * U5g[rb] * geo["g_med"]
        else:
            j = geo["j"][y]
            disc = np.abs(V[j + 1] - V[j])
            t = geo["da"][y] / geo["g"][y]
            out[y] = disc * 4 * t * (1 - t)
    return out


# ------------------------------------------------------------------ per-frame computation
class MaskCache:
    """Caches GMRF posteriors (factorisation + MC unit variance) per mask within one task."""

    def __init__(self, H, Wc, K=K_SAMPLES):
        self.H, self.Wc, self.K, self.c = H, Wc, K, {}

    def get(self, rows, kappa=0.0):
        key = (tuple(int(r) for r in rows), float(kappa))
        if key not in self.c:
            if len(self.c) >= 4:
                self.c.pop(next(iter(self.c)))
            self.c[key] = gmrf.GMRFPosterior(self.H, self.Wc, rows, kappa)
        return self.c[key]


def frame_maps(img, rows, ell, cache: MaskCache, prev_M0c=None, kappas=KAPPAS, want_samples=0):
    """All means and predictors for one frame and mask (clean coordinates).
    img is used ONLY through img[rows] (measured rows): the reference is not touched here."""
    H, W = img.shape
    rc, vc = border.clean_obs(rows, np.asarray(img)[rows])
    out, sec = {}, {}
    t = time.perf_counter(); M0 = biharmonic(rc, vc, H); sec["M0"] = time.perf_counter() - t
    out["M0"] = M0
    t = time.perf_counter()
    post = cache.get(rc, 0.0)
    fit = post.fit(vc)
    sec["M1a_mean"] = time.perf_counter() - t
    t = time.perf_counter(); uv = post.unit_variance(cache.K); sec["M1a_var"] = time.perf_counter() - t
    out["M1a"] = fit["mean"]
    out["U1"] = np.sqrt(fit["sigma2"] * uv)
    out["_sigma2_M1a"] = fit["sigma2"]
    if want_samples:
        out["_samples_M1a"] = post.posterior_samples(fit, want_samples, seed=1)
    for kp in kappas:
        t = time.perf_counter()
        pb = cache.get(rc, kp)
        fb = pb.fit(vc)
        out[f"M1b_{kp:.4f}"] = fb["mean"]
        sec[f"M1b_{kp:.4f}"] = time.perf_counter() - t
    t = time.perf_counter()
    gp = gp1d.ColumnGP(H, rc, ell)
    m2, sd2, _ = gp.predict(vc)
    sec["M2"] = time.perf_counter() - t
    out["M2"], out["U3"] = m2, sd2
    geo = gap_geometry(rc, H)
    Wc = W - 1
    out["U2d"] = np.repeat(geo["d"][:, None], Wc, 1)
    out["U2g"] = np.repeat(geo["g"][:, None], Wc, 1)
    out["U5b"], out["U5g"] = morph_features(M0)
    out["U4"] = u4_map(rc, vc, H, out["U5g"])
    if prev_M0c is not None:
        out["U6b"], out["U6g"] = morph_features(prev_M0c)
    out["U7"] = np.abs(M0 - m2)
    out["_rc"] = rc
    return out, sec


def missing_valid(H, Wc, rc):
    m = np.ones((H, Wc), bool)
    m[0] = False
    m[rc] = False
    return m


# ------------------------------------------------------------------ UC, floors
def design(us: dict, floors: dict, names):
    return np.column_stack([np.ones(len(us[names[0]]))] + [np.log(np.maximum(us[n], floors[n])) for n in names])


def fit_uc(us, e, floors, names):
    X = design(us, floors, names)
    yv = np.log(np.abs(e) + DELTA)
    coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
    return coef


def apply_uc(maps, floors, coef, names):
    X = np.column_stack([np.ones(maps[names[0]].size)] +
                        [np.log(np.maximum(maps[n].ravel(), floors[n])) for n in names])
    return np.exp(X @ coef).reshape(maps[names[0]].shape)


# ------------------------------------------------------------------ scoring
def score_predictor(u, e):
    """u, e: 1-D arrays over the missing valid pixels of one frame. Returns spearman, auroc of
    the top-10 % errors, risk-coverage MSE at RC_FRACS (keep lowest-u first)."""
    from scipy.stats import spearmanr
    ae = np.abs(e)
    rho = float(spearmanr(u, ae).correlation) if np.ptp(u) > 0 else np.nan
    pos = ae >= np.quantile(ae, 0.9)
    auc = metrics.auroc(u, pos) if np.ptp(u) > 0 else 0.5
    # ties in u keep pixel (raster) order, which is unrelated to the error
    order = np.argsort(u, kind="stable")
    cs = np.cumsum((ae[order]) ** 2)
    n = len(u)
    rc = [float(cs[max(int(round(fr * n)) - 1, 0)] / max(int(round(fr * n)), 1)) for fr in RC_FRACS]
    return rho, auc, rc


def gate_prev(prev_M0c, rc, vc):
    """E02 gate between the previous reconstruction and the current measured rows (clean coords)."""
    if prev_M0c is None:
        return True, None
    al = T.align(prev_M0c, rc, vc)
    return bool(al["gate"]), al


# ------------------------------------------------------------------ deployed predictor (E05 use)
NEEDS = {"U1": ("U1",), "U2d": ("U2d",), "U2g": ("U2g",), "U3": ("U3",), "U4": ("U4",), "U5b": ("U5b",),
         "U5g": ("U5g",), "U6b": ("U6b",), "U6g": ("U6g",), "U7": ("U7",), "UC": BASE_PREDICTORS}


def predictor_from_obs(name, rc, vc, H, M0c, frozen, cache=None, prev_M0c=None):
    """Floored predictor map `name` (H x Wc) for one frame from its measured rows (clean coords)
    and its M0 reconstruction; 0 on measured rows. Same definitions as frame_maps."""
    Wc = vc.shape[1]
    need = set(NEEDS[name])
    maps = {}
    if "U1" in need:
        cache = cache or MaskCache(H, Wc, K=frozen.get("K", K_SAMPLES))
        post = cache.get(rc, 0.0)
        fit = post.fit(vc)
        maps["U1"] = np.sqrt(fit["sigma2"] * post.unit_variance(cache.K))
    if need & {"U3", "U7"}:
        m2, sd2, _ = gp1d.ColumnGP(H, rc, frozen["ell"]).predict(vc)
        maps["U3"], maps["U7"] = sd2, np.abs(M0c - m2)
    if need & {"U2d", "U2g"}:
        geo = gap_geometry(rc, H)
        maps["U2d"] = np.repeat(geo["d"][:, None], Wc, 1)
        maps["U2g"] = np.repeat(geo["g"][:, None], Wc, 1)
    if need & {"U4", "U5b", "U5g"}:
        maps["U5b"], maps["U5g"] = morph_features(M0c)
        maps["U4"] = u4_map(rc, vc, H, maps["U5g"])
    has_u6 = prev_M0c is not None
    if has_u6 and need & {"U6b", "U6g"}:
        maps["U6b"], maps["U6g"] = morph_features(prev_M0c)
    fl = frozen["floors"]
    if name == "UC":
        names = list(BASE_PREDICTORS) if has_u6 else list(NO_U6)
        coef = np.array(frozen["uc_coef"] if has_u6 else frozen["uc0_coef"])
        u = apply_uc(maps, fl, coef, names)
    else:
        u = maps[name] if name in maps else np.full((H, Wc), np.nan)
    u = np.maximum(u, fl[name])
    u[rc] = 0.0
    u[0] = np.maximum(u[0], fl[name])
    return u
