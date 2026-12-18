"""E05 controls (reports/E04_E05_REVIEW.md, "Proposed controls"; Keshav's instructions 2026-12-16).

Does P7's gain come from tracking the cell over time or from a fixed denser-rows-over-the-cell
pattern? P7 and every frozen setting are unchanged (schedule.json of the frozen E05 run; m from
D1). Policies: P0, P7, P7stale, P7flip (ftg.e05) at 5 / 10 / 25 %, on
  eval   dev eval segments (A1_e0, A3_e0..e3, C_e0), same segments as E05;
  calib  A2 and D whole sessions (online trust gate), same quality rule as E05.
No coverage (not part of this question). Results: results/E05/<run_id>/.

    sbatch --cpus-per-task=16 hpc/run_py_cpu.slurm scripts/e05_controls.py --run-id E05ctl_<ts>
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
from e04_common import write_csv, write_new           # noqa: E402

FROZEN = dict(e04_run="E04_20261216-160258", e05_run="E05_20261216-161447", d1_run="D1_20261216-161208")
BUDGETS = (0.05, 0.10, 0.25)

# Reading rules, fixed before any result (review §"Proposed controls" + Keshav's addendum). Where the
# wording left a detail open, the clarification is written here, before the run, and logged.
READING_RULES = dict(
    stale_H1="P7 - P7stale <= 0.2 dB pooled A (dev eval) at >= 2 of 3 budgets -> 'morphology-informed static "
             "density'; tracking claimed only for scene changes, with examples",
    stale_H2="P7 - P7stale > 0.2 dB with segment-bootstrap CI lower bound > 0 -> tracking claim stands "
             "(clarification: required at >= 2 of 3 budgets, mirroring the H1 rule; if neither H1 nor H2 holds "
             "the result is reported as 'mixed', with no tracking claim)",
    flip="If P7 - P7flip < 0.5 dB pooled A, the gain is attributed to density shape and frame borders and the "
         "morphology claim is withdrawn (clarification: judged at >= 2 of 3 budgets, mirroring the H1 rule)",
    flip_inconclusive="If the median per-frame TV distance 0.5*sum|rho_P7 - rho_flip| is < 0.15 in a session, the "
                      "flip control is inconclusive for that session: no claim either way rests on it there, and no "
                      "other control is swapped in (clarification: the pooled-A flip rule then uses only the "
                      "conclusive A sessions; if none is conclusive it is inconclusive)",
    diagnostics="tv_vs_p7 and overlap_vs_p7 are computed per frame against the P7 choice from the SAME previous "
                "reconstruction (counterfactual P7 on the control's own history), so they measure the "
                "control's difference from P7 and not trajectory divergence",
    primary_data="dev eval for the reading rules; A2/D confirmation is reported alongside, not used to choose",
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    args = ap.parse_args()
    rd = R.run_dir(args.run_id)
    rd.mkdir(parents=True, exist_ok=False)
    for d in ("masks", "recon"):
        (rd / d).mkdir()
    write_new(rd / "reading_rules.json", json.dumps(READING_RULES, indent=2))     # written before any result
    sched = json.loads((R.data.REPO / "results" / "E05" / FROZEN["e05_run"] / "schedule.json").read_text())
    p7 = sched["P7"]
    specs = [dict(name="P0"), dict(name="P7", **p7), dict(name="P7stale", **p7), dict(name="P7flip", **p7)]
    t_all = time.time()
    seconds = {}
    for role in ("eval", "calib"):
        ns = argparse.Namespace(run_id=args.run_id, phase=role, e04_run=FROZEN["e04_run"], d1_run=FROZEN["d1_run"],
                                workers=args.workers)
        ctx = R.context(ns)
        assert ctx["m"] == sched["m"] == 3 and ctx["ell"] == sched["ell"], (ctx["m"], sched["m"])
        t0 = time.time()
        if role == "eval":
            seqs, excl = R.dev_sequences("eval"), []
        else:
            seqs, excl = R.calib_sequences()
        rows, comps, _, wall = R.run_tasks(rd, role, seqs, specs, BUDGETS, ctx, args.workers,
                                           save_recon_seq="A3_e0" if role == "eval" else "A2")
        write_csv(rd / f"{role}_per_frame.csv", rows)
        write_csv(rd / f"{role}_components.csv", comps)
        write_csv(rd / f"{role}_wall.csv", wall)
        if excl:
            write_csv(rd / "calib_quality_excluded.csv", excl)
        seconds[role] = time.time() - t0
        R.cfg_write(rd, ns, ctx, dict(question="P7 gain: tracking vs static density vs shape/borders",
                                      frozen=FROZEN, schedule_P7=p7, policies=specs, budgets=BUDGETS,
                                      sequences=[s["seq"] for s in seqs], n_frames=sum(len(s["files"]) for s in seqs),
                                      reading_rules=READING_RULES, seconds=seconds[role]))
        print(f"{role}: {len(rows)} frame rows in {seconds[role]:.0f} s", flush=True)
    print(f"done in {time.time() - t_all:.0f} s -> {rd}")


if __name__ == "__main__":
    main()
