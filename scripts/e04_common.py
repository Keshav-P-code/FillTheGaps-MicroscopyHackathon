"""Shared bookkeeping for the D1 / E04 / E05 scripts (never overwrite; git commit in config)."""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ftg import data  # noqa: E402


def git_info(save_diff_to: Path | None = None):
    def run(*a):
        return subprocess.run(a, capture_output=True, text=True, cwd=data.REPO).stdout
    dirty = bool(run("git", "status", "--porcelain", "src", "scripts", "tests").strip())
    if dirty and save_diff_to is not None and not save_diff_to.exists():
        save_diff_to.write_text(run("git", "diff", "HEAD", "--", "src", "scripts", "tests"))
    return dict(commit=run("git", "rev-parse", "HEAD").strip(), dirty=dirty)


def write_new(path: Path, text: str):
    if Path(path).exists():
        raise SystemExit(f"refusing to overwrite {path}")
    Path(path).write_text(text)


def write_csv(path: Path, rows: list[dict]):
    if Path(path).exists():
        raise SystemExit(f"refusing to overwrite {path}")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))
