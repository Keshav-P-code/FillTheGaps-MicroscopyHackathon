"""Loading, split manifest and split guard (E01 protocol §2).

Group and session assignment uses filenames only. Pixels are read only through
`load_frame`, which refuses any file whose split is not explicitly allowed, and
records every file it loads so a run can assert afterwards that it touched dev
frames only.
"""
from __future__ import annotations

import csv
import datetime as dt
import os
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
IMAGE_DIR = REPO / "data" / "Images"
MANIFEST = REPO / "results" / "split_manifest.csv"

SESSION_GAP_MIN = 60.0
EXPECTED_A_SESSIONS = {"A1": 43, "A2": 21, "A3": 270, "A4": 57}
SPLIT_OF_SESSION = {"A1": "dev", "A3": "dev", "C": "dev",
                    "A2": "calibration", "D": "calibration",
                    "A4": "test", "E": "test",
                    "B": "excluded"}
IGNORED = {"Thumbs.db", "Untitled.ipynb"}

# Quality flag thresholds (protocol §2)
MIN_UNIQUE = 2000
MAX_SINGLE_VALUE_FRAC = 0.5

_LOADED: set[str] = set()


class SplitViolation(RuntimeError):
    pass


def group_of(fname: str) -> str:
    if fname.startswith("2020") and fname.endswith(".gwy16bit.png"):
        return "A"
    if fname.startswith("2022"):
        return "B"
    if re.fullmatch(r"\d{3}\.gwy \(2\)\.tiff", fname):
        return "C"
    if re.fullmatch(r"\d{3}\.gwy\.tiff", fname):
        return "D"
    if re.fullmatch(r"\d{2}\.gwy\.tiff", fname):
        return "E"
    raise ValueError(f"unrecognised file name: {fname}")


def timestamp_of(fname: str) -> dt.datetime | None:
    if fname.startswith(("2020", "2022")):
        return dt.datetime.strptime(fname[:19], "%Y-%m-%d_%H-%M-%S")
    return None


def list_image_files(image_dir: Path = IMAGE_DIR) -> list[str]:
    return sorted(f for f in os.listdir(image_dir) if f not in IGNORED)


def build_manifest_rows(files: list[str]) -> list[dict]:
    """Filename-only assignment of group, session, split and frame order."""
    rows = []
    a_files = sorted((f for f in files if group_of(f) == "A"), key=timestamp_of)
    sessions, cur = [], [a_files[0]]
    for prev, f in zip(a_files[:-1], a_files[1:]):
        gap = (timestamp_of(f) - timestamp_of(prev)).total_seconds() / 60
        if gap > SESSION_GAP_MIN:
            sessions.append(cur)
            cur = []
        cur.append(f)
    sessions.append(cur)
    counts = {f"A{i+1}": len(s) for i, s in enumerate(sessions)}
    if counts != EXPECTED_A_SESSIONS:
        raise AssertionError(f"group A sessions {counts} != expected {EXPECTED_A_SESSIONS}")
    for i, s in enumerate(sessions):
        for k, f in enumerate(s):
            rows.append(dict(file=f, group="A", session=f"A{i+1}", frame_order=k,
                             timestamp=timestamp_of(f).isoformat()))
    for g in "CDE":
        gf = sorted((f for f in files if group_of(f) == g), key=lambda f: int(f.split(".")[0]))
        for k, f in enumerate(gf):
            rows.append(dict(file=f, group=g, session=g, frame_order=k, timestamp=""))
    bf = sorted((f for f in files if group_of(f) == "B"), key=lambda f: (timestamp_of(f), f))
    for k, f in enumerate(bf):
        rows.append(dict(file=f, group="B", session="B", frame_order=k,
                         timestamp=timestamp_of(f).isoformat()))
    for r in rows:
        r["split"] = SPLIT_OF_SESSION[r["session"]]
    return rows


def read_raw(path: Path) -> np.ndarray:
    """Read file -> float64 on the fixed [0,1] scale (raw/65535 or raw/255)."""
    if str(path).endswith(".png"):
        from PIL import Image
        a = np.array(Image.open(path))
    else:
        import tifffile
        a = tifffile.imread(path)
    if a.ndim == 3:
        a = a[..., 0]
    if a.dtype == np.uint16:
        scale = 65535.0
    elif a.dtype == np.uint8:
        scale = 255.0
    else:
        raise TypeError(f"{path}: unexpected dtype {a.dtype}")
    return a.astype(np.float64) / scale


def quality_check(img: np.ndarray) -> dict:
    vals, counts = np.unique(img, return_counts=True)
    n_unique = int(vals.size)
    max_frac = float(counts.max() / img.size)
    reasons = []
    if n_unique < MIN_UNIQUE:
        reasons.append(f"n_unique<{MIN_UNIQUE}")
    if max_frac > MAX_SINGLE_VALUE_FRAC:
        reasons.append(f"single_value_frac>{MAX_SINGLE_VALUE_FRAC}")
    return dict(n_unique=n_unique, max_value_frac=round(max_frac, 6),
                quality_flag="ok" if not reasons else "excluded:" + ";".join(reasons))


def read_manifest(path: Path = MANIFEST) -> list[dict]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["frame_order"] = int(r["frame_order"])
    return rows


def load_frame(fname: str, manifest: list[dict], allowed=("dev",)) -> np.ndarray:
    """The only sanctioned pixel loader. Raises SplitViolation outside `allowed`."""
    split = {r["file"]: r["split"] for r in manifest}.get(fname)
    if split is None:
        raise SplitViolation(f"{fname} not in manifest")
    if split not in allowed:
        raise SplitViolation(f"{fname} is in split '{split}', allowed {allowed}")
    _LOADED.add(fname)
    return read_raw(IMAGE_DIR / fname)


def loaded_files() -> set[str]:
    return set(_LOADED)


def assert_only_dev_loaded(manifest: list[dict]) -> None:
    split = {r["file"]: r["split"] for r in manifest}
    bad = sorted(f for f in _LOADED if split.get(f) != "dev")
    if bad:
        raise SplitViolation(f"non-dev files were loaded: {bad}")


def usable_dev_frames(manifest: list[dict], session: str) -> list[str]:
    rows = [r for r in manifest if r["session"] == session and r["split"] == "dev"
            and r["quality_flag"] == "ok"]
    return [r["file"] for r in sorted(rows, key=lambda r: r["frame_order"])]


def evenly_spaced(items: list, k: int) -> list:
    idx = np.unique(np.round(np.linspace(0, len(items) - 1, k)).astype(int))
    return [items[i] for i in idx]


def safe_stem(fname: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", fname).strip("_")
