"""Border handling for E02 v2.2 (protocol §11.1, §11.3, §11.4).

Row 0 and column 0 of every frame carry a scan-start artifact, and pixel (0, 0) is the
min-max stretch maximum in group A. Two rules, both fixed in advance and identical for
every frame and method:

* valid evaluation region: every pixel except row 0 and column 0 (evaluation only);
* clean inputs (arm 3 of diagnostic C): row 0 and column 0 of the *inputs* are treated
  as unmeasured. The problem is solved on columns 1..W-1 with row 0 dropped from the
  measured rows; the output is padded back to H x W by copying column 1 into column 0
  and row 1 into row 0. Those padded pixels lie outside the valid region, and the
  padding makes the whole output independent of input row 0 and column 0.
"""
from __future__ import annotations

import numpy as np

from . import metrics


def valid_mask(shape) -> np.ndarray:
    v = np.ones(shape, dtype=bool)
    v[0, :] = False
    v[:, 0] = False
    return v


def clean_obs(obs_rows, obs_values):
    """Drop row 0 from the measured rows and column 0 from every measured row."""
    obs_rows = np.asarray(obs_rows, dtype=int)
    keep = obs_rows != 0
    return obs_rows[keep], np.asarray(obs_values)[keep][:, 1:]


def clean_prior(P):
    """Previous frame / reconstruction restricted to columns 1..W-1. Row 0 of P is
    only ever used for output row 0, which `pad` overwrites; the warm-start base fit
    is told to skip it explicitly (rows=1..H-1)."""
    return None if P is None else np.asarray(P)[:, 1:]


def pad(out_c: np.ndarray) -> np.ndarray:
    """(H, W-1) reconstruction on columns 1.. -> (H, W); col 0 := col 1, row 0 := row 1."""
    H, Wc = out_c.shape
    out = np.empty((H, Wc + 1), dtype=np.float64)
    out[:, 1:] = out_c
    out[:, 0] = out_c[:, 0]
    out[0, :] = out[1, :]
    return out


def range_p1_p99(ref) -> float:
    """1st-99th percentile range of the reference on the valid region (evaluation only)."""
    v = np.asarray(ref)[valid_mask(np.shape(ref))]
    lo, hi = np.percentile(v, [1, 99])
    return float(hi - lo)


def evaluate(ref, recon, missing, regs, reg_info):
    """Primary metrics on the valid region (names as in metrics.evaluate, e.g. psnr_all,
    psnr_edge); secondary all-pixel PSNR as psnr_allpx_<region>; secondary valid-range
    PSNR (R = reference p1-p99 range) as psnr_rng_all."""
    vm = valid_mask(ref.shape)
    out = metrics.evaluate(ref, recon, missing & vm, regs, reg_info)
    for name, r in regs.items():
        sel = missing & r
        if sel.any():
            mse = float(np.mean((recon[sel] - ref[sel]) ** 2))
            out[f"psnr_allpx_{name}"] = float(10 * np.log10(1.0 / mse)) if mse > 0 else np.inf
        else:
            out[f"psnr_allpx_{name}"] = np.nan
    sel = missing & vm
    rng = range_p1_p99(ref)
    mse = float(np.mean((recon[sel] - ref[sel]) ** 2)) if sel.any() else np.nan
    out["ref_range_p1p99"] = rng
    out["psnr_rng_all"] = float(10 * np.log10(rng ** 2 / mse)) if mse and mse > 0 else np.nan
    out["n_px_border_missing"] = int((missing & ~vm).sum())
    return out


def fast_psnr_valid(pred, ref, missing):
    sel = missing & valid_mask(ref.shape)
    mse = float(np.mean((pred[sel] - ref[sel]) ** 2))
    return 10 * np.log10(1 / mse) if mse > 0 else np.inf
