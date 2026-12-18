"""Row masks for E04/E05 (reports/E04_E06_PLAN.md §4.1 with amendment §8 A2).

Sizes come from each image: candidate rows are 1..H-1 (row 0 is never measured and not in
the budget), n = round(f * (H - 1)) rows per frame, stride step = (H - 1) / n (not
necessarily an integer, e.g. 256 x 256 group-E frames).

  static   rows = 1 + floor((i + 1/2) * step),            i = 0..n-1
  shifted  rows = 1 + floor((i + phi_k) * step),          phi_k = (pi_s[k mod s] + 1/2) / s,
           s = max(1, round(step)), pi_s the E03 golden-rank permutation (exact rationals)
  random   n rows drawn without replacement from 1..H-1, crc32 seed of (file, f, seed)

For H = 200 these give n = 10 / 20 / 50 at 5 / 10 / 25 % and s = 20 / 10 / 4, as in E03, but
row 0 is never chosen (E03's shifted frame-0 mask included row 0, which clean inputs drop).
"""
from __future__ import annotations

import zlib

import numpy as np

from .e03 import golden_rank_perm

SCHEMES = ("static", "shifted", "random")


def budget_n(H: int, f: float) -> int:
    return max(2, int(round(f * (H - 1))))


def step_of(H: int, f: float) -> float:
    return (H - 1) / budget_n(H, f)


def stride(H: int, f: float) -> int:
    return max(1, int(round(step_of(H, f))))


def static_rows(H: int, f: float) -> np.ndarray:
    n, st = budget_n(H, f), step_of(H, f)
    return (1 + np.floor((np.arange(n) + 0.5) * st)).astype(int)


def shifted_rows(H: int, f: float, k: int) -> np.ndarray:
    n, st, s = budget_n(H, f), step_of(H, f), stride(H, f)
    phi = (golden_rank_perm(s)[k % s] + 0.5) / s
    return (1 + np.floor((np.arange(n) + phi) * st)).astype(int)


def random_rows(H: int, f: float, fname: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(f"{fname}|random_c1|{f}|{seed}".encode()))
    return np.sort(rng.choice(np.arange(1, H), size=budget_n(H, f), replace=False)).astype(int)


def scheme_rows(scheme: str, H: int, f: float, k: int = 0, fname: str = "", seed: int = 0) -> np.ndarray:
    if scheme == "static":
        r = static_rows(H, f)
    elif scheme == "shifted":
        r = shifted_rows(H, f, k)
    elif scheme == "random":
        r = random_rows(H, f, fname, seed)
    else:
        raise ValueError(scheme)
    check(r, H, f)
    return r


def check(rows, H, f):
    rows = np.asarray(rows)
    assert len(rows) == budget_n(H, f), (len(rows), budget_n(H, f))
    assert np.all(np.diff(rows) > 0) and rows.min() >= 1 and rows.max() <= H - 1, rows
