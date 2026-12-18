# Fill the Gaps: calibrated biharmonic inpainting and morphology-guided scan-line acquisition

**Microscopy Hackathon 3 · Challenge 1.2 "Fill the Gaps"** · Keshav Palanchu, Arjun Anbazhagan, Materials Science & Engineering, University of Arizona

![Reference, 10 % adaptively placed scan lines, and reconstruction over 20 frames of a living cell](figures/hero_reconstruction.gif)

*Development sequence A3, 20 frames 8.3 min apart. Left: full scan (reference). Middle: the 10 % of scan lines measured, placed adaptively. Right: the reconstruction from those lines. Intensities are min–max stretched per frame, so there are no physical height units.*

## Challenge and objective

A scanning-probe microscope (here, SICM-like topography of living cells) builds each frame one scan line at a time, so the number of lines is the measurement budget of a time-lapse. Using only 5–25 % of the lines, we aim to:

1. **Probabilistic inpainting:** reconstruct the full frame and attach a calibrated uncertainty.
2. **Intelligent acquisition:** choose which lines to measure in the next frame.

## Method

![Methodology: reconstruction, uncertainty and acquisition branches](figures/method/fig_method_pipeline_simple.png)

*Pipeline on development frame t = 9 of sequence A3 at 10 % rows, recomputed with the frozen code. The three branches are separate; acquisition does not use the uncertainty map. A detailed version is in [`figures/method/`](figures/method/).*

| Step | What it does | Code |
|---|---|---|
| **Reconstruct (M0)** | Per-frame biharmonic inpainting (Δ²u = 0 in the gaps) of the frame's own measured rows: the least-curved surface through the data. There is no training. It is a physics-inspired smoothness prior, not a membrane model. | `src/ftg/methods/classical.py` (called from `src/ftg/e04.py`) |
| **Uncertainty (UC)** | A Gaussian Markov random field conditioned on the measured rows reproduces the biharmonic mean and gives posterior samples and an SD. The SD and nine cheap indicators (gap geometry, curvature, previous-frame structure) are combined log-linearly into one map, fitted on development data. | `src/ftg/gmrf.py`, `src/ftg/e04.py` (`frame_maps`, `fit_uc`, `apply_uc`) |
| **Calibrate** | Split-conformal quantiles from the calibration sequences (A2, D), one per budget, scale UC into 90 % intervals. | `src/ftg/e04.py`; quantiles computed in `scripts/e04_summarize.py` |
| **Acquire (P7)** | The smoothed squared gradient of the previous reconstruction gives a row importance. The next frame's rows sit at the quantiles of a density ∝ importance^0.5 with a 20 % uniform share. The row budget is the same as regular sampling (P0); only the positions differ. | `src/ftg/e05.py` (`row_weight`, `row_density`, `equidistribution_rows`, `Policy`) |
| **Trust gate** | After the new rows are measured, a robust fit checks them against the prediction. If the slope is ≤ 0 or R² < 0.25, the following frame falls back to regular rows. | `src/ftg/e05.py` (`run_sequence`), `src/ftg/e04.py` (`gate_prev`) |

**Why biharmonic.** At 5–10 % rows, biharmonic inpainting beat linear interpolation by 0.5–1.0 dB, while single-frame SIRENs stayed within ±0.4 dB of linear at far higher cost (E01). Temporal priors, low-rank completion and motion warping all lost to it at equal total row budgets (E02, E03, D1), so history is used only to decide *where* to measure. A factorized INR was not tested. These negative results are reported in full in [`reports/`](reports/).

## Results

Whole-frame PSNR gain of P7 over regular rows (dB) at **equal row budgets**:

| Data | 5 % rows | 10 % rows | 25 % rows |
|---|---|---|---|
| Development A (A1, A3) | +1.12 | +0.97 | +1.07 |
| Calibration A2 / D | +1.08 / +1.81 | +1.23 / +1.82 | +0.69 / +1.42 |
| **Test, pooled (95 % CI)** | **+0.38** [0.06, 0.68] | **+0.34** [−0.11, 0.70] | **+0.58** [0.20, 0.90] |
| Test A4 / E | −0.01 / +1.20 | +0.03 / +0.99 | +0.51 / +0.72 |

- **Test evaluation, run once.** The pipeline was frozen at commit `a3b4236`, and the held-out test split (A4, E) was evaluated once afterwards ([`reports/E06_REPORT.md`](reports/E06_REPORT.md)). The test gain is a third to a half of the development gain. Its CI excludes zero at 5 % and 25 % rows and is inconclusive at 10 %. No session or budget showed a statistically significant deterioration. No formal non-inferiority test was pre-registered or run.
- **Where the gain lands (test, 10 % rows, A4 / E).**
  - cell interior: +0.90 / +2.21 dB;
  - cell edge: +1.86 / +1.69 dB;
  - flat background: −0.58 / +0.05 dB.
- **Controls.** A density frozen at frame 0 gave no gain on A4. A mirrored density was 1.6–2.2 dB worse on E.
- **Uncertainty.**
  - At 10 % rows, UC flags the worst 10 % of errors with AUROC 0.91; the GMRF SD alone reaches 0.63.
  - Nominal 90 % intervals covered 0.89–0.92 of missing pixels on development data, 0.92–0.94 on A4 and 0.94–0.97 on E.
  - These are empirical averages, not an exact guarantee. Coverage fell to 0.79–0.84 at cell edges on development data, and E lies outside the calibration data.
- **Simulated resource benefit.** On development sequence A, interpolating P7's PSNR-versus-budget curve suggests it matches regular-row quality at 10 % and 25 % with about 12 % and 20 % fewer rows. This is a development-only, interpolated simulation, not re-estimated on test and not a measured instrument-time saving.

![Regular versus adaptive rows on the same frame with the same 20-row budget](figures/matched_budget_example.png)

*Same development frame, same budget of 20 rows (10 %), different row positions: regular rows give 35.9 dB and P7 gives 37.2 dB. This is a typical frame, not the best one. Error maps use the full scan and serve evaluation only.*

All result figures, including failure cases, are in [`figures/results/`](figures/results/). The summary tables are in [`reports/tables/`](reports/tables/). A one-page method card is at [`reports/METHOD_CARD.md`](reports/METHOD_CARD.md).

## Repository layout

```
src/ftg/          library: data loading and split guard, masks, metrics, M0, GMRF, UC + conformal (e04), policies + trust gate (e05)
scripts/          numbered experiment entry points E01–E06, summarisers, D1 diagnostics, E00 audit (scripts/audit/)
scripts/reporting/  post-freeze scripts that draw the methodology figure and presentation assets from saved outputs
configs/          the config of every reported run (seed, budgets, git commit), mirroring results/
tests/            unit tests: leakage, mask fractions, exact row budgets, causality, metric sanity, controls
hpc/              Slurm job scripts and environment setup (University of Arizona HPC)
reports/          experiment reports E01–E06, FREEZE, method card, data audit, run registry, protocols, tables
figures/          methodology figure, representative results, failure cases
docs/             two-page submission summary (docs/FillTheGaps_Summary_2page.pdf)
```

[`PROVENANCE.md`](PROVENANCE.md) separates the frozen method code from the scripts added afterwards for reporting.

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

- The original runs used Python 3.11.4, scikit-image 0.26.0 and torch 2.14.1 on University of Arizona HPC; [`hpc/setup_env.sh`](hpc/setup_env.sh) recreates that environment.
- A clean clone was also verified with Python 3.9.6, scikit-image 0.24.0 and CPU torch 2.8.0: all 143 tests pass.
- torch is imported by the pipeline modules, but a CPU build is enough for the final method. A GPU was used only for the E01/E02 SIREN baselines.

## Data

The challenge images are **not** included, because we found no redistribution permission for them. Authorized participants can obtain the Challenge 1.2 image set from the Microscopy Hackathon organizers. Place the 590 files flat in `data/Images/`; see [`data/README.md`](data/README.md). The split manifest is then built from file names only:

```bash
PYTHONPATH=src python scripts/e01_make_manifest.py      # writes results/split_manifest.csv
```

| Split | Sessions | Use |
|---|---|---|
| Development | A1, A3, C | every method choice |
| Calibration | A2, D | conformal quantiles, untuned confirmation |
| Test | A4, E | E06 only, run once |
| Excluded | B | never evaluated |

`ftg.data.load_frame` raises `SplitViolation` for any file outside the splits a script is allowed to load.

## Reproducing the experiments

- **Tests.** The tests need no data: `PYTHONPATH=src pytest -q tests` runs 143 tests in about 3 minutes on a laptop CPU.
- **Full runs.** [`HOW_TO_RUN.md`](HOW_TO_RUN.md) gives the exact order of the Slurm jobs (A6, D1, E04, E05, controls) and the run IDs of the original runs. Replace `<YOUR_SLURM_ACCOUNT>` in `hpc/*.slurm` with your own allocation.
- **Held-out test.** **Do not re-run E06** to reproduce or improve the test numbers. It was run once, on the frozen pipeline; `scripts/e06_run.py` refuses to run without an explicit confirmation flag.

## Limitations and scientific qualifications

- **Simulated acquisition.** Rows were removed from complete scans. Line selection, probe-motion overhead and timing on a real instrument are unconfirmed, so no instrument time saving is claimed.
- **No physical units.** Frames are min–max stretched, and heights, volumes and roughness are not reported. Rows are assumed to be scan lines; this is unconfirmed.
- **Smaller test gains.** Test gains are smaller than development gains: inconclusive at 10 % rows, and near zero on A4's whole frame at 5–10 %.
- **Failure cases.**
  - P7 loses on texture-filled frames (worst development frame −0.99 dB).
  - The worst test frame (−8.8 dB, E) has a row crossing a burned-in scale bar.
- **Uncertainty.** Coverage is empirical, under-covers at cell edges, and on E is a transfer result.
- **Scope.** The biharmonic prior is not a membrane PDE model, and no physical constants are identified. The test set is small: 2 sessions, 84 frames.

## AI assistance

Parts of the code, analysis and documentation were drafted with AI assistance (Claude, Anthropic) under the author's direction and review.

## License

No open-source license has been chosen yet, so the code is shared for review and reproduction of this submission, with all rights reserved by the author. The challenge data is not included and is not covered by this repository.

## Citation

Palanchu, K. Arjun, A. *Fill the Gaps: calibrated biharmonic inpainting and morphology-guided scan-line acquisition.* Microscopy Hackathon 3, Challenge 1.2, December 2026.
