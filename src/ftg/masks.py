"""Row masks (E01 protocol §4). Generated once, saved, and re-read by every method."""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

from .data import safe_stem

BUDGETS = (0.05, 0.10, 0.25, 0.50)
PATTERNS = ("regular", "random")


def n_rows(H: int, f: float) -> int:
    return max(2, int(round(f * H)))


def mask_seed(fname: str, pattern: str, f: float, seed: int) -> int:
    return zlib.crc32(f"{fname}|{pattern}|{f}|{seed}".encode())


def make_rows(fname: str, H: int, pattern: str, f: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(mask_seed(fname, pattern, f, seed))
    n = n_rows(H, f)
    if pattern == "regular":
        phi = rng.random()
        rows = np.floor((np.arange(n) + phi) * H / n).astype(int)
    elif pattern == "random":
        rows = rng.choice(H, size=n, replace=False)
    else:
        raise ValueError(pattern)
    rows = np.sort(rows)
    assert len(np.unique(rows)) == n and rows.min() >= 0 and rows.max() < H
    return rows


def mask_path(mask_dir: Path, fname: str, pattern: str, f: float, seed: int) -> Path:
    return Path(mask_dir) / f"{safe_stem(fname)}__{pattern}__f{f:.2f}__s{seed}.npz"


def get_mask(mask_dir: Path, fname: str, H: int, pattern: str, f: float, seed: int) -> np.ndarray:
    """Load the saved mask; create it if absent. Never overwrites an existing file."""
    p = mask_path(mask_dir, fname, pattern, f, seed)
    if p.exists():
        z = np.load(p)
        assert str(z["frame_file"]) == fname and int(z["H"]) == H and str(z["pattern"]) == pattern
        assert float(z["f"]) == f and int(z["seed"]) == seed
        return z["rows"].astype(int)
    rows = make_rows(fname, H, pattern, f, seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, rows=rows, H=H, frame_file=fname, pattern=pattern, f=f, seed=seed,
             actual_fraction=len(rows) / H)
    return rows
