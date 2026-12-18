# Provenance: frozen method code and later additions

This repository is a curated export of the project's working repository; it starts from a fresh commit. Commit hashes below and in `configs/**/config*.json` refer to that working history, which is not published.

## Frozen method
- **Frozen commit:** `a3b4236fedc80c6e4eff9dc42e66cdd217f6b585` (2026-12-16). The pipeline M0 + UC + split-conformal calibration + P7 + trust gate is described in [`reports/FREEZE.md`](reports/FREEZE.md) and [`reports/METHOD_CARD.md`](reports/METHOD_CARD.md).
- **Unchanged since the freeze:** every file in `src/`, `tests/` and `hpc/` (apart from the Slurm account placeholder below), and every script in `scripts/` except the three listed under "Added or changed after the freeze".
- **Test evaluation:** E06 ran once, at commit `a3edba3`, on 2026-12-16 (`configs/E06/E06_20261216-205900/config_test.json`). That commit differs from `a3b4236` only by the added E06 summariser. No method code changed between the freeze and E06.

## Added or changed after the freeze (reporting only)

| File | Commit | Purpose |
|---|---|---|
| `scripts/e06_summarize.py` | `a3edba3`, then `8443461` | E06 statistics as specified in FREEZE §6. It was committed before the E06 results were read; `8443461` changed only table formatting. |
| `scripts/e06_failure_figs.py` | `90c7ff1` | E06 failure-case figures from saved masks (analysis only) |
| `scripts/build_deliverable.py` | `cbf7b4a` | Packages reports, figures, tables and code |
| `scripts/reporting/*` | after the final deliverable | Methodology figure and presentation assets drawn from saved outputs; they need the saved run archives, which are not distributed |

## Changes made for this public export
- `hpc/*.slurm` and `HOW_TO_RUN.md`: the Slurm account name is replaced by `<YOUR_SLURM_ACCOUNT>`.
- Reports, tables, configs and figures are copied unchanged from the final deliverable (`final_v2_20261216`, built from commit `cbf7b4a`).
- Working notes, internal reviews and planning drafts are not included. All runs, including failed and negative ones, remain listed in [`reports/EXPERIMENT_REGISTRY.csv`](reports/EXPERIMENT_REGISTRY.csv), and the experiment reports keep their negative results.

## Recorded protocol deviation
While a border artifact (row 0 and column 0) was being characterised, border statistics only were computed on all 590 frames, including the test files (A4, E): row 0 and column 0 steps, the corner pixel and constant rows. No reconstructions, metrics or tuning were run on test files, and no method choice was based on them.

One test fact was seen: an A4 frame has 191 constant bottom rows (a truncated scan). No exclusion rule was added for it. In E06 every test frame was evaluated as is. See [`reports/E02_REPORT.md`](reports/E02_REPORT.md), §12, item 8.

- Some reports mention internal planning and review documents (for example `E04_E06_PLAN.md`, `E04_E05_REVIEW.md`, `E03_PHASE0_REVIEW.md`, `PROGRESS.md`) that are not part of this export. The decisions they record are restated in `FREEZE.md` and the experiment reports.
