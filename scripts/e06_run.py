"""E06 final evaluation (reports/E04_E06_PLAN.md §5; frozen pipeline in reports/FREEZE.md).

NOT TO BE RUN until Keshav explicitly says go. The script refuses to start without
--go-from-keshav, and loads test files (A4, E) only through the split-guarded loader with
allowed=("test",).

One run on A4 and E (whole sessions, frame order, online trust gate; every frame evaluated as
is, including A4 0086): frozen policy P7 vs P0 and P2 at 5 / 10 / 25 %, engine M0, deployed
uncertainty UC with the frozen A2 + D conformal quantiles (coverage and widths per frame).
Secondary comparators (reports/E04_E05_REVIEW.md controls, same P7 settings): P7stale and P7flip.
Nothing is changed after the results are seen.

    sbatch --cpus-per-task=16 hpc/run_py_cpu.slurm scripts/e06_run.py --go-from-keshav \
        --run-id E06_<timestamp>
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e05_run as R                                   # noqa: E402
from e04_common import write_csv                      # noqa: E402

FROZEN = dict(e04_run="E04_20261216-160258", e05_run="E05_20261216-161447", d1_run="D1_20261216-161208")
TEST_SESSIONS = ("A4", "E")
BUDGETS = (0.05, 0.10, 0.25)


def test_sequences():
    out = []
    for sess in TEST_SESSIONS:
        rows = sorted([r for r in R.manifest() if r["session"] == sess and r["split"] == "test"],
                      key=lambda r: r["frame_order"])
        out.append(dict(seq=sess, session=sess, files=[r["file"] for r in rows], prev_file=None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--go-from-keshav", action="store_true")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    args = ap.parse_args()
    if not args.go_from_keshav:
        raise SystemExit("E06 needs Keshav's explicit go (--go-from-keshav). Nothing was loaded.")
    ns = argparse.Namespace(run_id=args.run_id, phase="test", e04_run=FROZEN["e04_run"], d1_run=FROZEN["d1_run"],
                            workers=args.workers)
    ctx = R.context(ns)
    rd = R.data.REPO / "results" / "E06" / args.run_id
    rd.mkdir(parents=True, exist_ok=False)
    for d in ("masks", "recon"):
        (rd / d).mkdir()
    sched = json.loads((R.data.REPO / "results" / "E05" / FROZEN["e05_run"] / "schedule.json").read_text())
    # P7 frozen; P0, P2 primary comparators; P7stale, P7flip secondary comparators (E04_E05_REVIEW controls)
    specs = [dict(name="P0"), dict(name="P2"), dict(name="P7", **sched["P7"]),
             dict(name="P7stale", **sched["P7"]), dict(name="P7flip", **sched["P7"])]
    t0 = time.time()
    seqs = test_sequences()
    rows, comps, covs, wall = R.run_tasks(rd, "test", seqs, specs, BUDGETS, ctx, args.workers,
                                          coverage=dict(deployed=ctx["deployed"], q=ctx["quantiles"]),
                                          save_recon_seq="A4")
    write_csv(rd / "test_per_frame.csv", rows)
    write_csv(rd / "test_components.csv", comps)
    write_csv(rd / "test_coverage.csv", covs)
    write_csv(rd / "test_wall.csv", wall)
    R.cfg_write(rd, ns, ctx, dict(frozen=FROZEN, policies=specs, budgets=BUDGETS, sequences=[s["seq"] for s in seqs],
                                  n_frames=sum(len(s["files"]) for s in seqs), seconds=time.time() - t0))
    print(f"E06 done in {time.time() - t0:.0f} s -> {rd}")


if __name__ == "__main__":
    main()
