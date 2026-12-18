"""Reconstruction methods. Every method receives only (obs_rows, obs_values, H).

`observe` is the single place where a full image is reduced to its measured
rows; callers never pass the full image to a method.
"""
from __future__ import annotations

import numpy as np

from .classical import CLASSICAL


def observe(img: np.ndarray, rows: np.ndarray):
    rows = np.sort(np.asarray(rows, dtype=int))
    return rows, img[rows].copy(), img.shape[0]


def data_consistent(pred: np.ndarray, obs_rows, obs_values) -> np.ndarray:
    out = pred.copy()
    out[obs_rows] = obs_values
    return out
