# E04 report: probabilistic inpainting and uncertainty

**Run:** `results/E04/E04_20261216-160258` (summary in `summary/`). **Plan:** `reports/E04_E06_PLAN.md` v1 plus amendment v1.1 (§8). CPU only.

**Data:**
- dev only for every choice (E03 tune and eval segments of A1, A3 and C);
- A2 + D (calibration split) only for the conformal quantiles: 101 frames, all passing the E01 quality rule;
- no A4 or E file loaded.

**Commits:** all clean. The commits differ only in D1 files and one output-writing fix, never in method code.

| phase | commit | job |
|---|---|---|
| tune | `d970b39` | 25071719 |
| calib | `9b417af` | 25071810 |
| eval (rerun) | `6804ab5` | 25072042 |

**Masks:**
- schemes: rowplan static, golden-rank shifted, random seed 0;
- per-image sizes (§8 A2): n = round(f·(H−1)) rows from rows 1…H−1;
- budgets 5 / 10 / 25 %;
- saved under `masks/`.

**Tests:** `tests/test_e04.py` (16) passes. It covers 200×300 and 256×256 masks, the GMRF constrained minimiser and constants, mask-only variance, leakage and clean inputs for every map, the U4 profile, and the column-GP ML fit.

## 1. Means (gate E04-G1 and the engine)
- **G1 passes:** median |ΔPSNR(M1a − M0)| = **0.044 dB** (limit 0.1).
  - Per frame, the median maximum |M1a − M0| is 0.02–0.04 and the median RMS difference 0.0002–0.003.
  - The differences sit in thin bands next to measured rows (`summary/figures/rep_*`, last panel).
  - **Two separate claims:**
    - M1a is *exactly* the minimiser of ‖Lx‖² (discrete Δ²x = 0 at unknown pixels) under our Neumann 5-point operator, by construction (test);
    - its agreement with skimage's `inpaint_biharmonic` is only *empirical*: M1a is 0.04–0.08 dB below M0 in A.
  - So U1 can be read as the posterior SD of a model whose mean is empirically indistinguishable from the engine.
- **Mean choice: the engine stays M0.**
  - Pooled-A Δ vs M0 (missing valid pixels; segment-bootstrap CI):

| model | 5 % | 10 % | 25 % |
|---|---|---|---|
| M1a | −0.18 [−0.26, −0.09] | −0.19 [−0.33, −0.09] | −0.09 |
| M1b κ = 1/40 | −0.11 | −0.17 | −0.09 |
| M1b κ = 1/10 | −0.72 [−1.43, −0.02] | −0.32 | −0.07 |
| M2 (column GP) | −1.60 | −2.61 | −2.73 |

  - **M2 loses 1.6–2.7 dB, as expected.** Columns are independent, so edges oblique to the rows are interpolated column by column.
- **Frozen M2 lengthscale:** ℓ = **20 px**, the pooled median of per-frame ML fits on dev tune.
  - The fits for A at 25 % sit near 126 px (unstable), which is why the pooled value is used (§7, §8 A5).

## 2. Uncertainty predictors (dev eval; scored against |M0 − ref| on missing valid pixels)

| predictor | AUROC top-10 % (5 / 10 / 25 %) | Spearman (10 %) |
|---|---|---|
| U1 GMRF posterior SD | 0.67 / 0.63 / 0.56 | 0.18 |
| U2d distance to nearest row | 0.69 / 0.64 / 0.56 | 0.20 |
| U2g gap length | 0.56 / 0.55 / 0.54 | 0.10 |
| U3 column-GP SD | 0.72 / 0.70 / 0.66 | 0.30 |
| U4 gap discrepancy | 0.83 / 0.86 / 0.86 | 0.52 |
| U5b bending of M0 | 0.64 / 0.78 / 0.88 | 0.49 |
| **U5g gradient of M0** | 0.80 / 0.86 / **0.91** | 0.60 |
| U6b / U6g previous-frame morphology | 0.71–0.78 / 0.79–0.82 / 0.84–0.85 | 0.49–0.54 |
| U7 \|M0 − M2\| | 0.76 / 0.79 / 0.83 | 0.51 |
| **UC combined (log-linear, fitted on dev tune)** | **0.88 / 0.91 / 0.92** | **0.69** |

- **The GP variance (U1) ranks errors barely better than distance to the nearest row (U2d)**, as the plan predicted.
  - With σ² and the mask fixed, the M1 posterior variance does not depend on the data values. U1's only data dependence is the per-frame scale σ̂².
- **Data-dependent predictors do much better.** U4, U5g and UC all beat E01's ensemble-spread reference (AUROC ≈ 0.8).
- **Deployed predictor: UC.** UC 0.908 vs the best single predictor U5g 0.864 at 10 % is a margin of 0.044, above the 0.01 rule.
  - UC = exp(−1.16 + Σ βᵢ log uᵢ) over U1–U7 (floored).
  - Largest weights: U5g (0.56), U2d (0.40), U2g (0.19), U1 (0.11), U7 (0.10). R² = 0.69 in log |e| on tune.
  - A second fit without U6 is used on the first frame of a sequence and after a fired E02 gate.
- **By session at 10 %:** UC 0.96 (A1), 0.90 (A3), 0.87 (C).
- **Risk–coverage** (`fig2_risk_coverage.png`): AURC at 10 % is 0.0079 for UC, 0.0105 for U5g, 0.0174 for U1, 0.0224 for a constant predictor and 0.0036 for the oracle.

## 3. Calibration (split conformal; calib = A2 + D; Mondrian by budget)
- **Wording:** the intervals are empirically calibrated by split-conformal quantiles under spatial and temporal dependence, with frames treated as approximately exchangeable.
  - Coverage is marginal, over frames like those in the calibration set.
  - **There is no pixel-level or conditional guarantee.**
  - The M1a posterior samples and SDs are a separate, model-based and *uncalibrated* description of plausible fills (`rep_*` panels).
- **Quantiles** q_α of |e| / max(UC, floor):

| budget | q 0.5 | q 0.9 | q 0.95 |
|---|---|---|---|
| 5 % | 1.24 | 3.71 | 5.19 |
| 10 % | 1.00 | 2.96 | 3.96 |
| 25 % | 0.96 | 2.96 | 3.94 |

  - Floors are the 1st percentile on dev tune. 0.6 % of dev-eval pixels sit at the UC floor.
- **Dev-eval coverage, nominal 0.9:**

| budget | pooled | A1 | A3 | C | edge | interior | background |
|---|---|---|---|---|---|---|---|
| 5 % | 0.888 | 0.909 | 0.894 | **0.818** | **0.794** | 0.909 | 0.890 |
| 10 % | 0.906 | 0.915 | 0.914 | 0.842 | 0.815 | 0.927 | 0.908 |
| 25 % | 0.919 | 0.917 | 0.924 | 0.901 | 0.838 | 0.924 | 0.926 |

  - Per-frame coverage at 10 %: median 0.92 [5–95 %: 0.84–0.94].
  - **Undercoverage is concentrated at cell edges (0.79–0.84) and in C, the confluent control (0.82–0.84 at 5–10 %).**
  - The lowest single frames are random masks at 5 % (0.62–0.68).
- **Widths:** UC gives the narrowest intervals at matched coverage.
  - At 10 % and 0.9, the mean full width is 0.034 for UC, 0.050 for U1 and 0.25 for U4.
  - U1 and U4 reach nominal pooled coverage too, but U1 is wide in the wrong places and U4 is very wide.
- **In-sample check on calib:** A2 is 0.92–0.93 and D is 0.89 at every budget.

## 4. Runtime (median s per frame and mask, one core)
| budget | M0 | M1a mean | M1a 64-sample variance | M1b (each κ) | M2 | all maps |
|---|---|---|---|---|---|---|
| 5 % | 1.43 | 1.06 | 0.92 | 1.09 | < 0.01 | 5.4 |
| 10 % | 0.87 | 0.64 | 0.70 | 0.66 | < 0.01 | 3.3 |
| 25 % | 0.57 | 0.24 | 0.37 | 0.25 | < 0.01 | 1.4 |

- **A6:** worst case 3.3 s per frame for factorisation + 64 samples, so the full K = 64 is used everywhere.
- **Compute:** about 2.6 core-hours for E04, including the failed eval (16 cores × (1.6 + 4.6 + 2.6 + 4.6) min, plus a 19-minute summary on 4 cores).

## 5. Deviations and choices (logged)
1. **U4 on border gaps:** the profile min(1, d/g_med) × U5g(bounding row) × g_med. The plan's "times that row's U5 value" is not in intensity units.
2. **U5b and U6b:** the square root of the smoothed squared Laplacian (RMS bending). Rankings are unchanged; it makes |e|/u intensity-like for conformal scores.
3. **U1 variance:** the mean of squared unit samples (the prior mean is exactly 0), K = 64. ε = 1e-8 × mean diag pulls a constant field by about 1e-5 far from rows; the test tolerance was loosened accordingly, with no model change.
4. **Random masks:** seed 0 only in E04, to save compute. E05 uses seeds 0 and 1.
5. **History for U6 / UC:**
   - U6 is reset (UC0 used) on the first frame of each sequence and when the E02 gate fires between the previous M0 and the current rows. This also applies inside the A2 and D calib sessions, which were run as whole sequences.
   - Sequences are processed in chunks of 20 frames. The first frame of a chunk recomputes the previous frame's M0 from that frame's own rows.
6. **Conformal quantile:** the ⌈(N+1)α⌉-th smallest score, with N the number of pooled pixel scores: 2,000 per frame × 101 frames × 3 schemes per budget. Frames carry equal weight.
7. **Calibration-split quality rule:** the E01 rule was applied; no frame was excluded.
8. **Eval job 25071809 failed:** a `np.savez_compressed(file=…)` keyword clash in the representative-output code. Its partial outputs were moved to `failed_eval_25071809/`, the bug was fixed (`6804ab5`), and eval was rerun as 25072042. No method code changed.
9. **GMRF ordering:** COLAMD rather than MMD, chosen after A6 for speed. The solution is identical.

## 6. Outputs for the walkthrough
`summary/`:
- `tables.md` and `summary.json`;
- `g1_equivalence.csv`, `means_vs_M0.csv`, `predictor_scores.csv`;
- `conformal_quantiles.csv`, `coverage.csv` (pooled / session / scheme / region, per-frame spread, widths);
- `failure_cases_lowest_coverage.csv`.

`summary/figures/`:
- fig1 AUROC by predictor; fig2 risk–coverage; fig3 reliability diagrams per budget and session; fig4 coverage spread;
- 18 representative panels. Each shows the reference, measured rows, M0 mean, 3 M1a posterior samples, |error|, the calibrated half-width, the interval-miss map, and the G1 difference map.

Raw data:
- `rep/*.npz`: posterior samples and all predictor maps;
- `predictors_per_frame_{eval,calib}.csv`, `means_per_frame.csv`, `runtime_*.csv`;
- pixel subsamples (`sub_*`) and masks.

## 7. What this means for E05
- **The engine stays M0.** Per-frame biharmonic is also the most likely posterior mean among the GMRF variants tested.
- **Where M0 errs is predictable from the reconstruction itself:** its gradient (U5g) and the disagreement between bounding rows (U4).
  - The previous frame's morphology (U6) predicts the current error almost as well (AUROC 0.82 vs 0.86).
  - This is the signal E05's history policies rely on.
- **The GP variance is close to geometry only**, which is why P3 (stationary GP-IVR) should come out near regular rows.
- **Coverage under adaptive masks is a distribution shift.** It is checked in E05 under every policy's masks.
