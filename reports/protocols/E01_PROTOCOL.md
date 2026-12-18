# E01 — Single-frame row reconstruction: classical baselines vs spatial SIREN

Pre-registered 2026-12-15, before any E01 code was run. Deviations must be logged in `reports/PROGRESS.md` with a reason, never silently applied.

## 1. Question and hypotheses
**Q:** With only a subset of rows (scan lines) measured in a single frame, how well do classical interpolators and a per-image spatial SIREN reconstruct the missing rows? How does this depend on budget, sampling pattern and image region?

- H1: At 25–50 % rows, linear/PCHIP interpolation matches or beats SIREN on missing pixels (pilot: linear 37.1 dB at 25 %).
- H2: At 5–10 % rows, all methods degrade most at cell edges; SIREN may help at edges, or may ring between rows (spectral bias / aliasing across unmeasured bands).
- H3 (small diagnostic): SIREN ensemble spread predicts |error| better than the trivial proxy "distance to the nearest measured row".

All three are falsifiable. A negative result for SIREN is a valid outcome. It does **not** decide the temporal or spatiotemporal INR questions (E02/E03).

## 2. Data and split (frozen)
- Source: `data/Images/` from `Images.zip`, unchanged.
- Load as float64. 16-bit files: `I = raw / 65535`. Group B (8-bit RGB, R=G=B): channel 0 / 255. The scale is fixed by file format and never estimated from pixels, so every method and metric shares the same `[0,1]` scale.
- Groups and sessions (from the filename; group A sessions split at gaps > 60 min):

| Split | Members |
|---|---|
| dev | A1 = 2020-06-04 (43), A3 = 2020-06-09 → 06-11 (270), C = `NNN.gwy (2).tiff` (46) |
| calibration | A2 = 2020-06-05 (21), D = `NNN.gwy.tiff` without "(2)" (80) |
| test | A4 = 2020-06-16 → 06-17 (57), E = `NN.gwy.tiff` (27) |
| excluded | B = `2022-*` (training data only for any future learned model), `Thumbs.db`, `Untitled.ipynb` |

- Write `results/split_manifest.csv` (file, group, session, split, frame order, timestamp if any, quality flag) with a script. **E01 reads only dev frames.** The script asserts that no calibration or test file is loaded.
- Quality flag (reference-based curation, applied identically to all methods and documented): exclude frames with < 2000 unique values or with > 50 % of pixels at one value (blank or partial frames). Record every excluded file.

## 3. Assumptions (documented, unconfirmed)
- **Modality:** SICM-like topography of living cells, inferred from appearance and `.gwy` (Gwyddion) export names. Not confirmed by the organizer.
- **Scan lines = image rows** (fast axis = x). Evidence: median |dI/dy| ≈ 2 × |dI/dx|, horizontal streaks, horizontally sheared cell edges. A "measured line" is one full row.
- **No physical units.** Every frame is min–max stretched, so no height, volume or roughness values are reported in physical units.

## 4. Masks
- Frame height H (200 or 256). Budget f ∈ {0.05, 0.10, 0.25, 0.50}; rows measured `n = max(2, round(f·H))`.
- **regular:** rows `floor((k + φ)·H/n)` for k = 0..n−1, with phase φ ~ U[0,1) from the mask seed.
- **random:** n rows drawn uniformly without replacement.
- Mask seeds {0, 1, 2}, from `zlib.crc32(f"{file}|{pattern}|{f}|{seed}")` (stable across runs; never Python `hash`) via `numpy.random.default_rng`. Masks are generated once, saved to `results/E01/masks/*.npz`, and **the same mask files are read by every method**.
- Each record stores the actual fraction `n/H`, pattern, seed and file.

## 5. Methods (all receive only `obs_rows` (sorted indices), `obs_values` (n×W) and H)
The interface makes hidden rows structurally invisible. A unit test replaces hidden rows with random noise in the full array and asserts that each method's output is unchanged.

1. **nearest** — copy the nearest measured row.
2. **linear** — per-column linear interpolation in y; constant extrapolation beyond the first and last measured rows.
3. **pchip** — per-column monotone cubic (`scipy.interpolate.PchipInterpolator`); same edge handling. Chosen over a cubic spline to avoid overshoot at cell steps.
4. **biharmonic** — `skimage.restoration.inpaint_biharmonic` on the 2D image with unmeasured rows masked (a 2D smooth prior that can use diagonal structure).
5. **SIREN** (per image, fitted from scratch on measured rows only):
   - Input: (x, y) scaled to [−1, 1] per axis. Output: scalar.
   - Target standardised as `(I − m)/s`, where m and s are the mean and std of **measured pixels only**.
   - 3 hidden layers × 256, sine activations, standard SIREN init (Sitzmann et al. 2020); first-layer ω₀ ∈ {10, 30}, hidden ω = 30; linear output.
   - Full-batch MSE on measured pixels; Adam, lr 1e-4; max 3000 steps.
   - **Stopping and ω₀ selection without hidden data:** hold out ⌈20 %⌉ (at least 1) of the *measured* rows as internal validation. Evaluate every 100 steps; keep the best step per ω₀; choose ω₀ by internal-validation MSE, then refit on all measured rows for the selected number of steps. Caveat for the report: held-out measured rows widen the gaps, so this proxy is biased.
   - Data consistency: the output image takes measured rows exactly from the data; SIREN predictions fill only the missing rows. Raw SIREN values at measured rows are saved separately for a residual diagnostic.
   - Allowed justified variant (one only, if the pilot shows ringing between rows): anisotropic first layer, with frequencies along y scaled by the row spacing. Log it as a separate method, never a replacement.

## 6. Evaluation regions (reference-derived; evaluation only, never passed to any method)
- Smooth the reference with Gaussian σ = 1.5. **cell** = Otsu threshold → remove objects < 50 px → fill holes.
- **edge** = |dilate(cell, 3) − erode(cell, 3)| (a ±3 px boundary band).
- **interior** = erode(cell, 3). **background** = not dilate(cell, 3).
- Secondary: **high-gradient** = top 10 % of |∇(smoothed reference)|.
- Save a mask montage for a visual check. Otsu may fail on confluent C frames; report that rather than hand-tuning.
- Every metric is computed on **missing pixels ∩ region**.

## 7. Metrics
- MSE, MAE, PSNR = 10·log10(1/MSE) (R = 1 on the fixed [0,1] scale), Pearson r (NaN flagged if a region is constant).
- Masked SSIM: `skimage.metrics.structural_similarity(ref, recon, data_range=1, win_size=7, full=True)`, map averaged over missing pixels (and per region). Full-image SSIM reported separately and labelled.
- Cell-footprint IoU: threshold the reconstruction with the reference's Otsu threshold and compare with the reference cell mask (evaluation only).
- Runtime: wall-clock per frame per method, with device recorded (`torch.cuda.synchronize()` before timing), plus SIREN steps used and parameter count.
- Aggregation: per frame first, then median and IQR per (group, budget, pattern, method). Paired comparison against linear: per-frame ΔPSNR, win rate, and a 95 % bootstrap CI that resamples **contiguous blocks of 10 frames within a sequence** (consecutive frames are correlated). Report groups separately as well as pooled.

## 8. Pilot (run first, then stop and check)
- 6 dev frames (2 × A1, 2 × A3, 2 × C, spread in time), f ∈ {0.10, 0.25}, regular and random, seed 0, all methods, SIREN with both ω₀.
- Pilot checks: leakage unit test passes; masks have the right fractions; metrics are reproducible; SIREN loss curves; seconds per fit on GPU; ringing visible in the error maps or not.
- **Scale-up rule:** full run budget ≤ ~2 GPU-hours. Estimated SIREN fits = frames × 4 budgets × 2 patterns × seeds × (2 ω₀ candidates + 1 refit). If needed, reduce random-mask seeds to 2 and regular seeds to 1, then reduce frames, and log the reduction.

## 9. Full run
- Default: 45 dev frames (15 each from A1, A3 and C, evenly spaced in time, flagged frames removed), f ∈ {0.05, 0.10, 0.25, 0.50}, regular and random, seeds {0, 1, 2}, adjusted by the scale-up rule.
- **Ensemble diagnostic (small):** 10 frames (from the 45), f ∈ {0.10, 0.25}, regular, seed 0, K = 5 SIREN seeds at the chosen ω₀ and step count. Report Spearman ρ(spread, |error|) and AUROC for "top-10 % error pixels" against distance-to-nearest-measured-row, overall and on edge pixels; also the ensemble-mean PSNR.

## 10. Outputs
- `results/E01/<run_id>/`: `config.json` (all settings plus git commit), `metrics_per_frame.csv`, `summary.csv`, `runtime.csv`, `masks/`, selected reconstructions (`.npz`, float32), `figures/`, `report.json`.
- Figures:
  1. PSNR vs budget per region (four panels; lines = methods; regular solid, random dashed).
  2. Representative grid: reference | measured rows | linear | biharmonic | SIREN | |error| maps for each, all on shared colour scales.
  3. Best and worst SIREN − linear cases.
  4. Runtime bar chart (log scale).
  5. Region-mask montage.
  6. Ensemble spread vs |error| (if run).
- `reports/E01_REPORT.md`: what was implemented, formulation, configuration, tables, figures, interpretation, limitations, failures, and the recommendation for E02.
