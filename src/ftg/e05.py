"""E05: adaptive next-frame row selection (reports/E04_E06_PLAN.md §4 + amendment §8).

One reconstruction engine (M0 biharmonic of each frame's own rows, clean inputs). Policies only
choose rows. The mask for frame t+1 is fixed from measured rows of frames <= t and their
reconstructions (causal), except PO (oracle: uses the true frame t+1; never deployable).

Budget n = round(f (H-1)) rows from candidates 1..H-1 every frame; no keyframes.
History policies (P4-P7, PO) use P0 rows on frame 0 of a sequence and on the frame after a fired
trust gate (E02 gate between the previous reconstruction and the newly measured rows).
"""
from __future__ import annotations

import time

import numpy as np
from scipy import ndimage as ndi

from . import border, gp1d, rowplan
from .methods import temporal as T
from .methods.classical import biharmonic

SMOOTH = 3.0
FEATURES = ("grad2", "bend")
HISTORY_POLICIES = ("P4", "P5", "P6", "P7", "PO", "P7stale", "P7flip")
# Controls (reports/E04_E05_REVIEW.md, "Proposed controls"; P7 itself unchanged):
#   P7stale: P7's density from the anchor reconstruction (frame 0, or the P0 frame after a fired
#            trust gate), held fixed until the next reset.
#   P7flip:  P7's density from the previous frame, mirrored W(y) -> W(H-y) over rows 1..H-1.
CONTROLS = ("P7stale", "P7flip")


def feature_map(Mc, feature):
    """Per-pixel morphology feature of a reconstruction (H x Wc), Gaussian-smoothed (sigma 3)."""
    if feature == "grad2":
        gy, gx = np.gradient(Mc)
        f = gy * gy + gx * gx
    elif feature == "bend":
        lap = ndi.laplace(Mc, mode="reflect")
        f = lap * lap
    else:
        raise ValueError(feature)
    return ndi.gaussian_filter(f, SMOOTH)


def _mean1(x):
    m = float(x.mean())
    return x / m if m > 0 else np.ones_like(x)


def row_weight(Mc, feature, eps, m, prev_Mc=None, lam_c=0.0):
    """W(y) = sum_x w(x, y). w = feature (mean 1) [+ lam_c * smoothed |M_t - M_{t-1}|^2 (mean 1)],
    max-filtered over +-m rows (motion allowance), then w <- (1-eps) w / mean(w) + eps."""
    w = _mean1(feature_map(Mc, feature))
    if lam_c > 0 and prev_Mc is not None:
        w = w + lam_c * _mean1(ndi.gaussian_filter((Mc - prev_Mc) ** 2, SMOOTH))
    if m > 0:
        w = ndi.maximum_filter(w, size=(2 * m + 1, 1), mode="nearest")
    w = (1 - eps) * w / w.mean() + eps
    return w.sum(1)


def row_density(Wy, gamma, eps):
    """Normalised P7 row density over candidate rows 1..H-1 (sums to 1):
    rho(y) = (1-eps) W^gamma / sum W^gamma + eps / H'."""
    cand = np.arange(1, len(Wy))
    wg = np.asarray(Wy, float)[cand] ** gamma
    return (1 - eps) * wg / wg.sum() + eps / len(cand)


def flip_weight(Wy):
    """Vertical mirror over the candidate rows: W'(y) = W(H - y) for y = 1..H-1 (row 0 unused)."""
    Wy = np.asarray(Wy, float)
    out = Wy.copy()
    out[1:] = Wy[1:][::-1]
    return out


def equidistribution_rows(Wy, n, gamma, eps):
    """P7: rows at the quantiles (i + 1/2)/n of rho(y) ~ (1-eps) W^gamma / sum W^gamma + eps / H',
    over candidate rows 1..H-1; collisions moved to the nearest free candidate."""
    H = len(Wy)
    cand = np.arange(1, H)
    rho = row_density(Wy, gamma, eps)
    cdf = np.cumsum(rho)
    cdf /= cdf[-1]
    targets = (np.arange(n) + 0.5) / n
    idx = np.searchsorted(cdf, targets)
    chosen, used = [], np.zeros(len(cand), bool)
    for i in idx:
        i = int(min(i, len(cand) - 1))
        if used[i]:
            free = np.flatnonzero(~used)
            i = int(free[np.argmin(np.abs(free - i))])
        used[i] = True
        chosen.append(cand[i])
    return np.sort(np.array(chosen, dtype=int))


class Policy:
    """Row chooser. `choose(k, ctx)` returns rows for sequence position k.
    ctx: dict with H, f, fname (of the frame being acquired), hist (list of dicts with 'Mc' and
    'u' of earlier frames, most recent last; empty after a reset), oracle_ref_c (PO only)."""

    def __init__(self, name, ell, m=5, feature="grad2", eps=0.2, lam_c=0.0, gamma=1.0, seed=0, u_fn=None):
        self.name, self.ell, self.m = name, ell, m
        self.feature, self.eps, self.lam_c, self.gamma, self.seed = feature, eps, lam_c, gamma, seed
        self.u_fn = u_fn
        self._p3 = {}

    @property
    def uses_history(self):
        return self.name in HISTORY_POLICIES

    def label(self):
        if self.name in ("P5", "PO"):
            return f"{self.name}[{self.feature},eps{self.eps}]"
        if self.name == "P6":
            return f"P6[{self.feature},eps{self.eps},lc{self.lam_c}]"
        if self.name in ("P7",) + CONTROLS:
            return f"{self.name}[{self.feature},eps{self.eps},g{self.gamma}]"
        if self.name == "P1":
            return f"P1[s{self.seed}]"
        return self.name

    def choose(self, k, ctx):
        H, f = ctx["H"], ctx["f"]
        n = rowplan.budget_n(H, f)
        self.last_diag = None
        if self.name == "P0":
            return rowplan.static_rows(H, f)
        if self.name == "P1":
            return rowplan.random_rows(H, f, ctx["fname"], self.seed)
        if self.name == "P2":
            return rowplan.shifted_rows(H, f, k)
        if self.name == "P3":
            key = (H, n)
            if key not in self._p3:
                self._p3[key] = gp1d.greedy_ivr(H, n, self.ell)
            return self._p3[key]
        if self.name == "PO":
            Wy = row_weight(ctx["oracle_ref_c"], self.feature, self.eps, self.m)
            return gp1d.greedy_ivr(H, n, self.ell, weight=Wy)
        hist = ctx["hist"]
        if not hist:
            return rowplan.static_rows(H, f)
        Mc = hist[-1]["Mc"]
        if self.name == "P4":
            u = hist[-1]["u"]
            score = u.sum(1)
            score[0] = -np.inf
            return np.sort(np.argsort(-score, kind="stable")[:n])
        if self.name == "P5":
            Wy = row_weight(Mc, self.feature, self.eps, self.m)
            return gp1d.greedy_ivr(H, n, self.ell, weight=Wy)
        if self.name == "P6":
            prev = hist[-2]["Mc"] if len(hist) >= 2 else None
            Wy = row_weight(Mc, self.feature, self.eps, self.m, prev_Mc=prev, lam_c=self.lam_c)
            return gp1d.greedy_ivr(H, n, self.ell, weight=Wy)
        if self.name == "P7":
            Wy = row_weight(Mc, self.feature, self.eps, self.m)
            return equidistribution_rows(Wy, n, self.gamma, self.eps)
        if self.name in CONTROLS:
            W7 = row_weight(Mc, self.feature, self.eps, self.m)           # what P7 would use now
            if self.name == "P7stale":
                Wy = row_weight(hist[-1]["anchor"], self.feature, self.eps, self.m)
            else:
                Wy = flip_weight(W7)
            rows = equidistribution_rows(Wy, n, self.gamma, self.eps)
            rows7 = equidistribution_rows(W7, n, self.gamma, self.eps)
            rho, rho7 = row_density(Wy, self.gamma, self.eps), row_density(W7, self.gamma, self.eps)
            # diagnostics vs the P7 choice from the same history (counterfactual P7, same input)
            self.last_diag = dict(tv_vs_p7=float(0.5 * np.abs(rho - rho7).sum()),
                                  overlap_vs_p7=float(np.isin(rows, rows7).mean()))
            return rows
        raise ValueError(self.name)


def run_sequence(frames, fnames, policy: Policy, f, keep=False):
    """Causal acquisition + per-frame M0 reconstruction over one sequence.
    frames: list of full H x W images (the reference). Only rows chosen by the policy are read
    as measurements; the reference is passed to the policy only for PO (oracle).
    Returns per-frame records (rows, Mc, gate info, timings)."""
    H, W = frames[0].shape
    hist, force_p0, out = [], False, []
    for k, (img, fn) in enumerate(zip(frames, fnames)):
        ctx = dict(H=H, f=f, fname=fn, hist=hist)
        if policy.name == "PO":
            ctx["oracle_ref_c"] = img[:, 1:]
        t0 = time.perf_counter()
        if policy.uses_history and (k == 0 or force_p0):
            rows = rowplan.static_rows(H, f)
            src = "P0(reset)" if k > 0 else "P0(frame0)"
        else:
            rows = policy.choose(k, ctx)
            src = policy.name
        t_pol = time.perf_counter() - t0
        rowplan.check(rows, H, f)
        diag = getattr(policy, "last_diag", None) if src == policy.name else None
        rc, vc = border.clean_obs(rows, img[rows])          # measurement: chosen rows only
        t0 = time.perf_counter()
        Mc = biharmonic(rc, vc, H)
        t_rec = time.perf_counter() - t0
        gate, al = False, None
        if hist:
            al = T.align(hist[-1]["Mc"], rc, vc)
            gate = bool(al["gate"])
        force_p0 = False
        if gate:
            hist = []
            force_p0 = True
        rec = dict(k=k, rows=rows, rc=rc, Mc=Mc, src=src, gate=gate, a=(al or {}).get("a"),
                   r2=(al or {}).get("r2_obs"), t_policy=t_pol, t_recon=t_rec)
        if diag:
            rec.update(diag)
        # anchor = reconstruction of the latest P0-acquired frame (frame 0 or after a reset); P7stale
        # holds its density fixed until the next reset. Causal: set from frames <= k only.
        entry = dict(Mc=Mc, anchor=Mc if (not hist or src.startswith("P0(")) else hist[-1]["anchor"])
        if policy.u_fn is not None:
            t0 = time.perf_counter()
            entry["u"] = policy.u_fn(Mc, rc, vc, H)
            rec["t_u"] = time.perf_counter() - t0
        hist = (hist + [entry])[-2:]
        out.append(rec)
    return out
