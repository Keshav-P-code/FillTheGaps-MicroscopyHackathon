"""Classical row-gap fillers (E01 protocol §5, methods 1-4).

Signature: f(obs_rows (n,), obs_values (n, W), H) -> (H, W) float64.
Measured rows are returned exactly; extrapolation beyond the first/last
measured row is constant.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from skimage.restoration import inpaint_biharmonic


def _check(obs_rows, obs_values, H):
    obs_rows = np.asarray(obs_rows, dtype=int)
    assert obs_rows.ndim == 1 and len(obs_rows) >= 2
    assert np.all(np.diff(obs_rows) > 0), "rows must be sorted and unique"
    assert obs_values.shape[0] == len(obs_rows)
    assert 0 <= obs_rows[0] and obs_rows[-1] < H
    return obs_rows, np.asarray(obs_values, dtype=np.float64)


def nearest(obs_rows, obs_values, H):
    r, v = _check(obs_rows, obs_values, H)
    y = np.arange(H)
    j = np.clip(np.searchsorted(r, y), 1, len(r) - 1)
    lo, hi = r[j - 1], r[j]
    pick = np.where(y - lo <= hi - y, j - 1, j)  # ties -> upper (earlier) row
    pick = np.where(y < r[0], 0, np.where(y > r[-1], len(r) - 1, pick))
    return v[pick]


def linear(obs_rows, obs_values, H):
    r, v = _check(obs_rows, obs_values, H)
    y = np.clip(np.arange(H), r[0], r[-1]).astype(np.float64)
    j = np.clip(np.searchsorted(r, y, side="right"), 1, len(r) - 1)
    lo, hi = r[j - 1], r[j]
    w = ((y - lo) / (hi - lo))[:, None]
    out = (1 - w) * v[j - 1] + w * v[j]
    out[r] = v
    return out


def pchip(obs_rows, obs_values, H):
    r, v = _check(obs_rows, obs_values, H)
    y = np.clip(np.arange(H), r[0], r[-1]).astype(np.float64)
    out = PchipInterpolator(r.astype(np.float64), v, axis=0, extrapolate=False)(y)
    out[r] = v
    return out


def biharmonic(obs_rows, obs_values, H):
    r, v = _check(obs_rows, obs_values, H)
    img = np.zeros((H, v.shape[1]), dtype=np.float64)
    img[r] = v
    missing = np.ones(img.shape, dtype=bool)
    missing[r] = False
    out = inpaint_biharmonic(img, missing)
    out[r] = v
    return out


CLASSICAL = {"nearest": nearest, "linear": linear, "pchip": pchip, "biharmonic": biharmonic}
