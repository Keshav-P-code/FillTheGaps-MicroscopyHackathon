"""Evaluation regions and masked metrics (E01 protocol §6-7).

Regions are derived from the reference image and are used for evaluation only.
Every metric is computed on missing pixels intersected with a region.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.metrics import structural_similarity
from skimage.morphology import disk

SIGMA = 1.5
MIN_OBJ = 50
BAND = 3
HIGHGRAD_Q = 0.90
REGIONS = ("all", "background", "interior", "edge", "highgrad")


def _remove_small(m, min_size):
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[lab]


def cell_mask(img, thr):
    sm = ndi.gaussian_filter(img, SIGMA)
    return ndi.binary_fill_holes(_remove_small(sm > thr, MIN_OBJ))


def regions_from_reference(ref):
    sm = ndi.gaussian_filter(ref, SIGMA)
    thr = float(threshold_otsu(sm))
    cell = cell_mask(ref, thr)
    se = disk(BAND)
    # Out-of-image pixels count as 'cell' for erosion, so the frame border is not an edge.
    dil, ero = ndi.binary_dilation(cell, se), ndi.binary_erosion(cell, se, border_value=1)
    gy, gx = np.gradient(sm)
    g = np.hypot(gx, gy)
    regs = {
        "all": np.ones_like(cell, dtype=bool),
        "background": ~dil,
        "interior": ero,
        "edge": dil & ~ero,
        "highgrad": g >= np.quantile(g, HIGHGRAD_Q),
    }
    return regs, dict(otsu_threshold=thr, cell_fraction=float(cell.mean()), cell=cell)


def _pearson(a, b):
    if a.size < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def evaluate(ref, recon, missing, regs, reg_info):
    """Returns a flat dict of metrics for one reconstruction."""
    out = {}
    _, ssim_map = structural_similarity(ref, recon, data_range=1.0, win_size=7, full=True)
    out["ssim_fullimage"] = float(ssim_map.mean())
    for name, r in regs.items():
        sel = missing & r
        n = int(sel.sum())
        out[f"n_px_{name}"] = n
        if n == 0:
            for k in ("mse", "mae", "psnr", "r", "ssim"):
                out[f"{k}_{name}"] = np.nan
            continue
        d = recon[sel] - ref[sel]
        mse = float(np.mean(d ** 2))
        out[f"mse_{name}"] = mse
        out[f"mae_{name}"] = float(np.mean(np.abs(d)))
        out[f"psnr_{name}"] = float(10 * np.log10(1.0 / mse)) if mse > 0 else np.inf
        out[f"r_{name}"] = _pearson(ref[sel], recon[sel])
        out[f"ssim_{name}"] = float(ssim_map[sel].mean())
    rc = cell_mask(recon, reg_info["otsu_threshold"])
    inter, union = (rc & reg_info["cell"]).sum(), (rc | reg_info["cell"]).sum()
    out["cell_iou"] = float(inter / union) if union else np.nan
    return out


def dist_to_measured(obs_rows, H, W):
    y = np.arange(H)
    d = np.abs(y[:, None] - np.asarray(obs_rows)[None, :]).min(1).astype(float)
    return np.repeat(d[:, None], W, 1)


def auroc(score, positive):
    """Mann-Whitney AUROC with average ranks for ties."""
    from scipy.stats import rankdata
    pos = positive.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    rk = rankdata(score)
    return float((rk[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
