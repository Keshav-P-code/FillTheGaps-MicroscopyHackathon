# FREEZE: pipeline frozen for E06 (2026-12-16)

**Frozen code commit: `a3b4236`** (re-frozen after the E04/E05 review controls). The first freeze was `5307b6b`. The only code changes since then are:
- two secondary control policies (P7stale, P7flip) in `ftg.e05`;
- a diagnostics column in `scripts/e05_run.py`;
- the control, walkthrough and deliverable scripts;
- P7stale and P7flip added to `scripts/e06_run.py`.

**P7, the engine, UC, the quantiles, the gate, the budgets and the test split are unchanged.** P0 and P7 reproduce the frozen E05 run frame by frame (max |Δ| = 0.000 dB). This file was finalised in a later commit that changes only reports.

E06 runs this pipeline **once** on the test split (A4, E), and **only after Keshav explicitly says go**. Nothing below changes after the test results are seen.

**Choices were made on dev only.** A2 + D were used only for the conformal quantiles and an untuned confirmation run. **No A4 or E file has been loaded in this work** (split guard in every job).

## 1. Inputs and conventions
- **Scale:** [0,1] (raw/65535 or raw/255); PSNR with R = 1.
- **Clean inputs:** row 0 and column 0 of every frame are never used. The output is padded back (col 0 := col 1, row 0 := row 1).
- **Valid region** for every metric: everything except row 0 and column 0.
- **Sizes come from each image** (§8 A2): candidate rows 1…H−1, n = round(f·(H−1)). This gives 10 / 20 / 50 rows for H = 200 and 13 / 26 / 64 for 256 × 256 group-E frames.
- **Budgets:** 5 / 10 / 25 % (15 % was used only for dev rows-to-target).

## 2. Reconstruction engine
- **M0: `skimage.restoration.inpaint_biharmonic`** of each frame's own measured rows (`ftg.methods.classical.biharmonic` on clean inputs).
- E04 gate G1 passes (M1a GMRF mean within 0.044 dB median), and no alternative mean wins (`reports/E04_REPORT.md`).

## 3. Uncertainty (deployed) and conformal quantiles
- **Deployed predictor: UC** = exp(β₀ + Σ βᵢ log max(uᵢ, floorᵢ)) over U1–U7, as defined in `src/ftg/e04.py`:
  - U1: GMRF posterior SD, K = 64;
  - U2d, U2g: distance to the nearest measured row, gap length;
  - U3: column-GP SD, ℓ = 20 px;
  - U4: gap discrepancy;
  - U5b, U5g: bending and gradient of M0;
  - U6b, U6g: the same features of the previous frame's M0;
  - U7: |M0 − M2|.
- **UC0**, without U6, is used on the first frame and after a fired E02 gate.
- **Frozen values** in `results/E04/E04_20261216-160258/tune.json`: coefficients, floors (1st percentile of dev tune; UC floor 1.8e-4) and ℓ.
- **Conformal half-width** = q_α · max(UC, floor). The quantiles come from A2 + D, Mondrian by budget, and are listed in `results/E04/E04_20261216-160258/summary/summary.json` (`conformal`):

| budget | q 0.5 | q 0.9 | q 0.95 |
|---|---|---|---|
| 5 % | 1.239 | 3.710 | 5.186 |
| 10 % | 1.001 | 2.961 | 3.960 |
| 25 % | 0.963 | 2.959 | 3.935 |

- **Wording:** empirically calibrated by split-conformal quantiles, under spatial and temporal dependence (frames treated as approximately exchangeable). No pixel-level or conditional guarantee.
- **M1a posterior samples** are a model-based, uncalibrated description of plausible fills.
- **Coverage on E is a transfer test, not a guarantee.** Group E is 256 × 256, from a different setup, and not in the calibration split (A2 + D are 200 × 300). The A2 + D quantiles may under- or over-cover on E; E coverage is reported as measured, with no recalibration. Coverage on A4 is the in-distribution check.

## 4. Acquisition policy
- **P7, equidistribution.** For frame t+1:
  - compute W(y) = Σ_x w(x, y), where w is the Gaussian-smoothed (σ = 3) |∇M0_t|² of frame t's reconstruction, normalised to mean 1;
  - max-filter it over ±m rows (**m = 3**, from the D1 rule);
  - apply the floor w ← (1 − ε)·w/mean(w) + ε, with **ε = 0.2**;
  - set the row density ρ(y) ∝ (1 − ε)·W^γ/ΣW^γ + ε/(H−1), with **γ = 0.5**, over rows 1…H−1;
  - place rows at the (i + ½)/n quantiles; collisions move to the nearest free row.
- **Code:** `ftg.e05.Policy("P7", feature="grad2", eps=0.2, gamma=0.5, m=3)`; settings in `results/E05/E05_20261216-161447/schedule.json`.
- **Frame 0 of a sequence** uses P0 (regular static rows).
- **Comparators in E06:**
  - **P0:** regular static rows 1 + ⌊(i + ½)(H−1)/n⌋, the strongest regular-sampling biharmonic baseline;
  - **P2:** golden-rank shifted rows.
- **Secondary comparators in E06** (controls from `reports/E04_E05_REVIEW.md`, same settings as P7; they do not replace P7):
  - **P7stale:** P7's density computed once from frame 0's P0-measured reconstruction and held fixed; recomputed only after a fired trust gate (from the P0 reset frame);
  - **P7flip:** P7's density from the previous frame mirrored vertically, W(y) → W(H − y) over rows 1…H−1, then the same quantile placement.
  - Code: `ftg.e05.Policy("P7stale" | "P7flip", feature="grad2", eps=0.2, gamma=0.5, m=3)`.
- **What the dev controls showed** (`reports/E05_REPORT.md` §9; run `results/E05/E05ctl_20261216-193718`):
  - P7 − P7stale = +0.36 / +0.19 / +0.33 dB in pooled dev A, so the tracking claim stands under the pre-registered rule. Tracking is 20–32 % of P7's gain; the rest is the morphology-informed static density.
  - P7 − P7flip = +1.40 / +1.09 dB in A3 at 10 / 25 %, the only conclusive dev session, so the morphology claim stands. A1 and C are inconclusive for the flip control.
- **E06 reading** of the secondary comparators uses the same rules and the same TV < 0.15 inconclusive rule, per session.

## 5. Scene-cut / trust gate
- After acquiring frame t+1's rows, the E02 robust alignment a·M0_t + b is fitted on the newly measured rows (clean coordinates).
- **If a ≤ 0 or R²_obs < 0.25**, history is reset and frame t+2 uses P0 rows.
- The gate rate is logged.

## 6. Metrics and statistics for E06
- **Primary:** whole-frame valid-region PSNR, with measured pixels counted at error 0.
  - Paired per-frame ΔPSNR (P7 − P0, P7 − P2, P2 − P0) per session (A4, E) and pooled, at 5 / 10 / 25 %.
  - Secondary: P7 − P7stale and P7 − P7flip, with the per-frame TV distance and row overlap of each control vs P7 (the flip control is inconclusive in a session whose median TV < 0.15).
  - Frame-block bootstrap CIs (blocks of 5 frames).
- **Secondary:**
  - region PSNR (interior / edge / background / highgrad; all valid pixels of the region, measured pixels at 0; evaluation-only masks from the reference);
  - changed-pixel PSNR;
  - missed-change rate (own definition, τ = 0.0253 frozen from dev tune);
  - UC interval coverage at 0.5 / 0.9 / 0.95, per frame and pooled, plus widths;
  - per-frame runtime;
  - gate rate.
- **A4 frame `2020-06-17_02-01-52__0086`** (191 constant rows) is evaluated as is. A footnote reports results with and without it, as a sensitivity check only.

- **"Fewer rows" figures.** The ≈ 12 % / ≈ 20 % fewer-rows numbers from E05 are a simulated interpolation on a 4-point budget grid on dev A only. They are not instrument time and are not re-estimated or claimed for E06 without that label.
- **PO is not an upper bound** (it is a greedy heuristic fed the true frame); it is not run in E06.

## 7. How E06 is run (after the go only)
1. From the repo root on the login node, submit:
   ```
   sbatch --cpus-per-task=16 hpc/run_py_cpu.slurm scripts/e06_run.py --go-from-keshav --run-id E06_<timestamp>
   ```
   Without `--go-from-keshav` the script exits before loading anything (checked by job 25072492, which exited before loading anything and created no results directory).
2. Outputs land in `results/E06/<run_id>/`:
   - `test_per_frame.csv`, `test_coverage.csv`, `test_components.csv`;
   - masks;
   - A4 reconstructions.
3. A summary script, written after the go, computes the §6 statistics without changing any setting.

## 8. Provenance
- **Runs:**
  - D1 `results/D1/D1_20261216-161208`;
  - E05 controls `results/E05/E05ctl_20261216-193718` (job 25073185);
  - walkthrough failure cases `results/WALKTHROUGH/WT_20261216-193502` (dev only);
  - E04 `results/E04/E04_20261216-160258`;
  - E05 `results/E05/E05_20261216-161447`.
- **Reports:** `results/E03_REPORT.md`, `reports/E04_REPORT.md`, `reports/E05_REPORT.md` (§9 controls), `reports/E04_E05_REVIEW.md`, `reports/METHOD_CARD.md`.
- **Tests:** `tests/` (E01–E05), 143/143 passing at the frozen commit `a3b4236` (job 25073268). First freeze: 131/131 (job 25072491).
- **E06 guard:** re-checked at `a3b4236` (job 25073269). Without `--go-from-keshav`, the runner exits before loading anything.
- **Compute used for D1 + E04 + E05 + controls:** about 11 core-hours of the roughly 40 allowed. No GPU.
