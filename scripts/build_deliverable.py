"""Assemble deliverable/<tag>/ (pre-E06): reports, method card, key figures, summary tables, the
E05 demo GIF, and a zip of it. Copies only (sources stay in results/ and reports/). No data loaded.

    sbatch --cpus-per-task=1 hpc/run_py_cpu.slurm scripts/build_deliverable.py --tag preE06_<ts> \
        --controls-run E05ctl_<ts> --walkthrough-run WT_<ts>
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
E04, E05, D1 = "E04_20261216-160258", "E05_20261216-161447", "D1_20261216-161208"
REPORTS = ["reports/METHOD_CARD.md", "reports/E06_REPORT.md", "reports/FREEZE.md", "reports/E05_REPORT.md", "reports/E04_REPORT.md",
           "results/E03_REPORT.md", "reports/E02_REPORT.md", "reports/E01_REPORT.md", "reports/DATA_AUDIT.md",
           "reports/REVISED_ROADMAP.md", "reports/E04_E06_PLAN.md", "reports/E04_E05_REVIEW.md",
           "reports/EXPERIMENT_REGISTRY.csv", "reports/PROGRESS.md"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--controls-run", required=True)
    ap.add_argument("--walkthrough-run", required=True)
    ap.add_argument("--e06-run", default="", help="add E06 (test) figures, tables and failure cases")
    a = ap.parse_args()
    out = REPO / "deliverable" / a.tag
    out.mkdir(parents=True, exist_ok=False)
    (out / "reports").mkdir()
    for r in REPORTS:
        shutil.copy2(REPO / r, out / "reports" / Path(r).name)
    figs = {
        "01_E04_uncertainty_A3_static_10pct.png": f"results/E04/{E04}/summary/figures/rep_A3_e0_k10_static_f0.10.png",
        "02_E04_uncertainty_A1_static_10pct.png": f"results/E04/{E04}/summary/figures/rep_A1_e0_k10_static_f0.10.png",
        "03_E04_reliability.png": f"results/E04/{E04}/summary/figures/fig3_reliability_deployed.png",
        "04_E04_risk_coverage.png": f"results/E04/{E04}/summary/figures/fig2_risk_coverage.png",
        "05_E04_auroc_by_predictor.png": f"results/E04/{E04}/summary/figures/fig1_auroc_by_predictor.png",
        "06_E05_psnr_vs_budget.png": f"results/E05/{E05}/summary/figures/fig1_psnr_vs_budget.png",
        "07_E05_delta_vs_P0.png": f"results/E05/{E05}/summary/figures/fig2_delta_vs_P0.png",
        "08_E05_acquisition_timelines.png": f"results/E05/{E05}/summary/figures/fig3_acquisition_timelines.png",
        "09_E05_demo_P0_vs_P7.png": f"results/E05/{E05}/summary/figures/fig5_demo_P7.png",
        "10_controls_timeline_P7_stale_flip.png": f"results/E05/{a.controls_run}/summary/figures/fig7_timeline_P7_stale_flip.png",
        "11_controls_density_P7_vs_flip.png": f"results/E05/{a.controls_run}/summary/figures/fig8_density_P7_vs_flip.png",
        "12_controls_delta_by_frame.png": f"results/E05/{a.controls_run}/summary/figures/fig9_delta_by_frame.png",
        "13_D1_coherence.png": f"results/D1/{D1}/figures/d1a_coherence.png",
        "14_D1_flow_example.png": f"results/D1/{D1}/figures/d1b_flow_example.png",
    }
    wt = REPO / "results" / "WALKTHROUGH" / a.walkthrough_run
    for i, p in enumerate(sorted(wt.glob("*_failure_*.png"))):
        figs[f"{15 + i:02d}_FAILURE_{p.name}"] = str(p.relative_to(REPO))
    if a.e06_run:
        e6 = REPO / "results" / "E06" / a.e06_run
        for i, p in enumerate(sorted((e6 / "summary" / "figures").glob("*.png"))):
            figs[f"{30 + i:02d}_E06_TEST_{p.name}"] = str(p.relative_to(REPO))
        for i, p in enumerate(sorted((e6 / "failure_cases").glob("*.png"))):
            figs[f"{40 + i:02d}_E06_TEST_FAILURE_{p.name}"] = str(p.relative_to(REPO))
    (out / "figures").mkdir()
    for name, src in figs.items():
        shutil.copy2(REPO / src, out / "figures" / name)
    (out / "tables").mkdir()
    for name, src in {"E04_tables.md": f"results/E04/{E04}/summary/tables.md",
                      "E05_tables.md": f"results/E05/{E05}/summary/tables.md",
                      "E05_controls_tables.md": f"results/E05/{a.controls_run}/summary/tables.md",
                      "walkthrough_failure_cases.csv": f"results/WALKTHROUGH/{a.walkthrough_run}/failure_cases.csv",
                      **({"E06_tables.md": f"results/E06/{a.e06_run}/summary/tables.md",
                          "E06_primary_paired.csv": f"results/E06/{a.e06_run}/summary/primary_paired.csv",
                          "E06_secondary_paired.csv": f"results/E06/{a.e06_run}/summary/secondary_paired.csv",
                          "E06_coverage.csv": f"results/E06/{a.e06_run}/summary/coverage.csv",
                          "E06_failure_cases.csv": f"results/E06/{a.e06_run}/failure_cases/failure_cases.csv"}
                         if a.e06_run else {})}.items():
        shutil.copy2(REPO / src, out / "tables" / name)
    # demo GIF from the per-frame panels
    from PIL import Image
    frames = sorted((REPO / "results" / "E05" / E05 / "summary" / "figures" / "fig6_demo_P7_frames").glob("*.png"))
    ims = [Image.open(p).convert("RGB") for p in frames]
    ims[0].save(out / "figures" / "09b_E05_demo_P7.gif", save_all=True, append_images=ims[1:], duration=700, loop=0)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout
    # code/: tracked files of src, tests, hpc, scripts at HEAD (no data, no arrays), plus HOW_TO_RUN and run configs
    code = out / "code"
    code.mkdir()
    tar = subprocess.run(["git", "archive", "--format=tar", "HEAD", "src", "tests", "hpc", "scripts", "HOW_TO_RUN.md"],
                         cwd=REPO, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(code)], input=tar, check=True)
    n_cfg = 0
    for pat in ("config*.json", "tune.json", "schedule.json", "reading_rules.json"):
        for p in (REPO / "results").rglob(pat):
            dst = code / "configs" / p.relative_to(REPO / "results")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            n_cfg += 1
    bad = [p for p in code.rglob("*") if p.suffix in (".npz", ".npy", ".png", ".tif", ".tiff", ".csv")]
    assert not bad, f"unexpected data/result files in code/: {bad[:5]}"
    (out / "README.md").write_text(
        f"# Fill the Gaps: deliverable {a.tag}\n\nBuilt from commit `{commit.strip()}`. Start with "
        "`reports/METHOD_CARD.md`, then `reports/E06_REPORT.md` (test, run once), `reports/FREEZE.md` and "
        "`reports/E05_REPORT.md`.\n\n"
        "- `figures/`: numbered in reading order; `*_FAILURE_*` are the failure cases; `09b` is the demo GIF.\n"
        "- `reports/`: method card, E01-E06 reports, FREEZE, plan, review, data audit, progress log and registry.\n"
        "- `tables/`: summary tables of E04, E05, the E05 controls" + (" and E06" if a.e06_run else "") + ".\n"
        "- `code/`: the code at this commit (`src/`, `tests/`, `hpc/`, `scripts/`), every run's configs in "
        "`code/configs/` (mirroring `results/`), and `code/HOW_TO_RUN.md` (environment, tests, sbatch order, "
        "commit per run). No data, no arrays.\n"
        + ("- `*_E06_TEST_*` figures and `tables/E06_*` are the single test evaluation (A4, E). Everything else is "
           "dev or calibration data.\n" if a.e06_run else "- All results are on dev or calibration data.\n") +
        "- Intensities are "
        "min-max stretched per frame: no physical units.\n")
    shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
    print(f"{out}.zip: {len(figs) + 1} figures, {n_cfg} configs")


if __name__ == "__main__":
    main()
