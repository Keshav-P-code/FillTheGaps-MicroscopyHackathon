# E01 report — Single-frame row reconstruction: classical baselines vs spatial SIREN

Date: 2026-12-15. Protocol: `reports/E01_PROTOCOL.md` (pre-registered). Full run: `results/E01/E01_full_20261215-211702/` (Slurm job 25064899, git commit `1957051`, Tesla V100S, torch 2.14.1+cu126). Pilots: `E01_pilot_20261215-192628` (§8) and `E01_pilot_20261215-205144` (anisotropic-variant pilot). One failed attempt is also recorded: `E01_pilot_20261215-191127`.

All numbers are on the fixed [0,1] intensity scale (raw/65535) with PSNR = 10·log10(1/MSE). The frames are min–max stretched, so **nothing here is in physical units**. All metrics are computed on *missing* pixels unless stated otherwise. "siren" means the isotropic SIREN of protocol §5. "siren_aniso" means the single allowed variant (§2.3 below). Every SIREN statement names which of the two it refers to.

**Summary.**

| | Finding |
|---|---|
| Best single-frame method at 5–10 % rows | **Biharmonic inpainting.** Pooled paired ΔPSNR vs linear on all missing pixels: +0.47 to +1.04 dB, CIs exclude 0. Both SIRENs are within about ±0.4 dB of linear. |
| At 25–50 % rows | Both SIRENs beat linear by +0.37 to +0.62 dB on all missing pixels. Biharmonic: +0.09 to +0.49 dB. Practically small. |
| Cell edges | Hardest region for every method. Isotropic siren improves edges by +0.64 to +1.11 dB vs linear at every budget and both patterns; all CIs exclude 0. |
| Interiors | Isotropic siren loses −0.54 to −2.01 dB vs linear, mean, pooled. Cause: smooth blobs and oscillation in gaps. |
| Sessions | Gains are almost entirely in A1/A3. In C (confluent cells) the SIRENs are about equal to linear on all pixels. |
| Ensemble spread (H3) | Ensemble spread of the isotropic siren flags the worst-error pixels far better than distance to the nearest measured row. Supported, on 10 frames. |
| Cost | A SIREN fit costs 10⁴–10⁵ × linear: 7–80 s vs < 1 ms. |
| Underfitting | SIREN fits are underfit: at 25–50 % rows, raw PSNR on the *measured* rows is only about 2–5 dB higher than PSNR on missing rows. The internal-holdout stopping rule probably stops too early. |

---

## 1. What was implemented

| Component | File | Notes |
|---|---|---|
| Manifest and split guard | `src/ftg/data.py`, `scripts/e01_make_manifest.py` → `results/split_manifest.csv` | Groups and sessions from file names. A sessions split at gaps > 60 min; asserted counts A1 43, A2 21, A3 270, A4 57. `load_frame` raises `SplitViolation` for any non-dev file and records every file it loads. Quality flags: none of the 359 dev frames is flagged. |
| Masks | `src/ftg/masks.py` | §4 exactly: `n = max(2, round(f·H))`; regular `floor((k+φ)H/n)`; random rows without replacement; seed from `zlib.crc32`. Saved once to `results/E01/masks/`; existing files are never overwritten; every method reads the same file. |
| Classical methods | `src/ftg/methods/classical.py` | nearest, linear, PCHIP (per column; constant extrapolation beyond the end rows), `skimage` `inpaint_biharmonic`. |
| SIREN | `src/ftg/methods/siren.py` | §5. Batched over ω₀ candidates and variants with `torch.baddbmm`; each member has its own init generator, so batched = separate (unit test). |
| Metrics and regions | `src/ftg/metrics.py` | §6–7. Regions come from the reference and are used only in evaluation. |
| Runner | `scripts/e01_run.py` | Phases `prepare` / `shard` / `finalize`. Finalize merges shards, re-runs the first configuration (reproducibility check), runs the ensemble diagnostic and asserts the split guard. |
| Summary and figures | `scripts/e01_summarize.py` | Medians/IQR, paired block bootstrap, figures 1–6, S1, S2. |
| Post-hoc tables | `scripts/e01_extra.py` | Added after the run at Keshav's request; reads only the saved outputs. Per-session tables, raw SIREN error on measured rows, ω₀/steps counts. |
| Tests | `tests/test_e01.py` | 35 tests, all passing in the full-run job. Leakage tests replace hidden rows with noise and check the output is unchanged for all 6 methods × both patterns. Also covered: mask fractions; mask save/re-read; identical images give MSE 0; PSNR known value; linear/PCHIP exact on a ramp; batched ensemble = single fit; split guard; batching variants = separate fits. |
| Slurm | `hpc/e01_pilot.slurm`, `hpc/e01_sharded.slurm`, `hpc/run_py_cpu.slurm` | No compute ran on the login node. |

**Checks in the full run** (log `hpc/logs/ftg-e01-25064899.out`, `report.json`):
- 35/35 tests passed.
- Reproducibility: re-running the first configuration gave `abs_diff = 0.0` in PSNR for all six methods, SIREN on GPU included.
- Split guard: `passed: only dev files loaded`; exactly the 24 selected dev frames were read. No calibration or test file was opened.
- 1728 metric rows = 24 frames × 4 budgets × 3 masks × 6 methods.

## 2. Formulation and architecture

### 2.1 Problem
Each method receives only `obs_rows` (sorted indices), `obs_values` (n × W) and H. It must return an H × W image. Every method's output then takes the measured rows exactly from the data (data consistency), so all methods differ only on missing rows. Rows are assumed to be scan lines (§3; unconfirmed).

### 2.2 SIREN (isotropic, `siren`)

Architecture:
- Input (x, y) in [−1, 1] per axis.
- 3 sine layers × 256, then a linear output: 132,609 parameters.
- First-layer ω₀ ∈ {10, 30}; hidden ω = 30; Sitzmann initialisation.

Training:
- Target standardised with the mean and std of measured pixels only.
- Full-batch MSE, Adam, lr 1e-4, at most 3000 steps.

Selection without hidden data:
- 20 % of measured rows are held out as internal validation.
  - Implementation choice: they are drawn from interior measured rows, so validation never becomes extrapolation.
- Validation every 100 steps; the best (ω₀, step) is chosen on validation MSE.
- The model is then refit on all measured rows for that many steps, from the same initialisation seed.

### 2.3 Anisotropic variant (`siren_aniso`) — the single allowed variant
- **When it was chosen.** The variant was triggered **after pilot 1, on dev data**. The isotropic SIREN showed oscillation in large gaps and smooth blobs between rows (see §5 and `E01_pilot_20261215-192628/figures/fig3_*`). These pilot frames are dev frames, so this choice used dev data. That is allowed by the protocol, but it is not an independent validation of the variant.
- **The scaling.** The y input is multiplied by **n/H** (n measured rows, H image height). In input coordinates, measured rows then sit about one pixel-row apart, which lowers the effective y frequency by H/n.
- **Not tuned.** This scale was **fixed a priori** from the protocol wording ("frequencies along y scaled by the row spacing"). No other value was tried.
- Everything else is identical to `siren`, including ω₀ selection and stopping.
- It is logged as a separate method. The isotropic `siren` is still run and was unchanged; its pilot-1 numbers were reproduced exactly in pilot 2.

### 2.4 Ensemble (H3 diagnostic, §9)
- K = 5 isotropic `siren` fits with different init seeds, each at that frame's selected ω₀ and step count.
- Spread = per-pixel std across the 5 fits. It is compared with "distance to the nearest measured row" as a predictor of |error of the ensemble mean|.

## 3. Dataset and masking configuration

Dev split only:
- A1 (2020-06-04, 43 frames)
- A3 (2020-06-09 → 06-11, 270 frames, contains scene cuts)
- C (`NNN.gwy (2).tiff`, 46 confluent-cell frames)

All frames are 200 × 300 uint16.

| Item | Protocol default | Used | Reason |
|---|---|---|---|
| Frames | 45 (15 per session, evenly spaced) | **24 (8 per session, evenly spaced)** | Scale-up rule, step 2 (details below) |
| Budgets | 5, 10, 25, 50 % (n = 10, 20, 50, 100 rows) | same | |
| Patterns | regular, random | same | |
| Mask seeds | {0, 1, 2} | **regular {0}, random {0, 1}** | Scale-up rule, step 1 |
| Methods | nearest, linear, pchip, biharmonic, siren | **+ siren_aniso** | Allowed variant (§2.3) |
| Ensemble | 10 of the 45 frames; f 10 %, 25 %; regular; seed 0; K = 5 | 10 of the 24 frames (3 A1, 4 A3, 3 C), same otherwise | Follows the frame reduction |

**Scale-up rule.** The pilot gave about 94 s of SIREN time per (frame, pattern, seed) over the 4 budgets, for both variants together. On that basis:
- The default plan needs about 7.0 GPU-h.
- Rule step 1 (fewer seeds) still needs about 3.5 h.
- Rule step 2 (8 frames per session) gives about 1.9 h, within the about-2 h budget.
- The actual job took 2 h 03 min, about 2.05 GPU-h.

**Region masks** (Otsu on the Gaussian-smoothed reference; evaluation only; `figures/fig5_region_montage.png`):
- Cell fraction (median, [min, max]): A1 0.056 [0.041, 0.077]; A3 0.214 [0.097, 0.621]; C 0.409 [0.183, 0.561].
- Otsu misses thin neurites in A1. In confluent C frames, and in some A3 frames, it labels large areas as "cell". As the protocol requires, this is reported and was not hand-tuned.
- Consequence: per-region numbers for C and A1 interiors depend on a segmentation that is visibly imperfect.

## 4. Quantitative comparisons

**How the numbers were aggregated:**
- Per frame first: the mean over that frame's mask seeds.
- Then median and IQR across frames.
- Paired ΔPSNR = method − linear, per frame. CIs come from a block bootstrap: blocks are 10 consecutive frames of the *original* sequence (`frame_order // 10`), resampled within session, 5000 resamples. Pooled analyses have 18 blocks.

**What the CI does and does not capture.** The bootstrap captures **frame-to-frame variability only, not session-to-session variability**. There are only n = 3 sessions (A1, A3, C), and C is a different group from A, so no session-level interval is possible. The pooled CIs should not be read as generalising to new sessions. The per-session results below show that the SIREN effect differs between sessions.

The complete per-session tables with IQRs for every region are in `results/E01/E01_full_20261215-211702/extra_tables.md`, with CSVs alongside.

### 4.1 T1. Pooled median PSNR (dB) on missing pixels, by region (24 frames; seed-averaged per frame). Bold = best method in that row.

Medians (T1) and paired means (T2) can rank close methods differently. For example, at regular 10 % siren_aniso has the higher median (33.40 vs 33.38), but biharmonic has the larger paired mean gain over linear (+0.47 vs +0.37 dB). Comparative claims in this report use T2.

**all**

| pattern | budget | nearest | linear | pchip | biharmonic | siren | siren_aniso |
|---|---|---|---|---|---|---|---|
| regular | 5 % | 26.95 | 29.10 | 29.25 | **29.75** | 28.60 | 27.52 |
| regular | 10 % | 30.15 | 32.66 | 32.88 | 33.38 | 32.80 | **33.40** |
| regular | 25 % | 34.00 | 35.23 | 35.12 | 35.46 | 35.49 | **36.01** |
| regular | 50 % | 34.59 | 38.08 | 38.35 | 37.91 | **38.52** | 38.48 |
| random | 5 % | 23.23 | 25.09 | 25.41 | **25.94** | 24.22 | 25.24 |
| random | 10 % | 27.55 | 29.79 | 30.04 | **30.97** | 29.57 | 29.35 |
| random | 25 % | 31.20 | 33.76 | 33.90 | 34.20 | 34.32 | **34.52** |
| random | 50 % | 32.99 | 35.30 | 35.45 | 35.67 | 35.93 | **36.09** |

**edge**

| pattern | budget | nearest | linear | pchip | biharmonic | siren | siren_aniso |
|---|---|---|---|---|---|---|---|
| regular | 5 % | 17.67 | 20.00 | 19.67 | 20.32 | **21.00** | 20.41 |
| regular | 10 % | 19.53 | 21.87 | 21.75 | 22.48 | **23.35** | 22.98 |
| regular | 25 % | 22.62 | 25.79 | 25.81 | 26.30 | **26.90** | 26.83 |
| regular | 50 % | 24.63 | 27.01 | 27.33 | 27.13 | **28.07** | 28.01 |
| random | 5 % | 16.73 | 18.70 | 18.58 | 19.57 | **19.63** | 18.81 |
| random | 10 % | 18.67 | 20.87 | 20.70 | 21.43 | **21.80** | 21.40 |
| random | 25 % | 21.49 | 24.08 | 24.11 | 24.65 | **25.56** | 25.11 |
| random | 50 % | 23.24 | 25.17 | 25.32 | 25.24 | **26.59** | 26.41 |

**interior**

| pattern | budget | nearest | linear | pchip | biharmonic | siren | siren_aniso |
|---|---|---|---|---|---|---|---|
| regular | 5 % | 23.40 | 26.19 | 27.00 | **28.35** | 25.25 | 25.17 |
| regular | 10 % | 28.24 | 30.66 | 31.96 | **32.46** | 29.93 | 31.62 |
| regular | 25 % | 33.44 | 35.89 | 36.00 | **36.18** | 34.17 | 35.51 |
| regular | 50 % | 34.53 | 37.42 | **38.46** | 37.43 | 36.98 | 36.58 |
| random | 5 % | 20.17 | 21.73 | 22.18 | **24.19** | 19.77 | 20.69 |
| random | 10 % | 24.56 | 26.86 | 27.68 | **29.12** | 25.06 | 26.54 |
| random | 25 % | 30.21 | 32.69 | **33.75** | 33.18 | 31.83 | 32.33 |
| random | 50 % | 33.35 | 36.47 | 36.09 | 36.30 | 35.76 | **36.64** |

**background**

| pattern | budget | nearest | linear | pchip | biharmonic | siren | siren_aniso |
|---|---|---|---|---|---|---|---|
| regular | 5 % | 30.30 | 31.63 | 32.08 | 32.07 | **33.20** | 31.51 |
| regular | 10 % | 33.78 | 35.87 | 36.80 | 36.78 | **37.57** | 36.79 |
| regular | 25 % | 37.67 | 39.48 | 39.22 | **39.50** | 37.22 | 38.33 |
| regular | 50 % | 38.40 | 41.75 | 41.84 | **41.93** | 41.70 | 41.38 |
| random | 5 % | 26.16 | 27.32 | 27.48 | 28.28 | **28.43** | 27.73 |
| random | 10 % | 30.68 | 31.88 | 32.17 | 32.53 | **33.58** | 32.75 |
| random | 25 % | 34.28 | 36.19 | 36.52 | 36.95 | 37.33 | **37.61** |
| random | 50 % | 36.72 | 38.35 | 38.89 | 38.92 | 39.27 | **39.39** |

### 4.2 T2. Pooled paired ΔPSNR vs linear (dB): mean [95 % block-bootstrap CI] (win rate), 24 frames, 18 blocks

**siren**

| pattern | budget | all | edge | interior | background |
|---|---|---|---|---|---|
| regular | 5 % | -0.07 [-0.38, +0.22] (0.50) | +0.64 [+0.40, +0.87] (0.79) | -1.49 [-2.28, -0.64] (0.33) | +0.85 [+0.49, +1.20] (0.79) |
| regular | 10 % | -0.04 [-0.85, +0.69] (0.62) | +0.91 [+0.52, +1.32] (0.83) | -2.01 [-3.76, -0.49] (0.38) | +0.84 [+0.45, +1.28] (0.71) |
| regular | 25 % | +0.37 [-0.09, +0.79] (0.71) | +1.00 [+0.68, +1.30] (0.92) | -1.63 [-2.83, -0.64] (0.42) | +0.24 [-0.32, +0.76] (0.71) |
| regular | 50 % | +0.60 [+0.40, +0.80] (0.88) | +0.83 [+0.62, +1.05] (0.96) | -0.54 [-1.18, +0.01] (0.29) | +0.64 [+0.35, +0.97] (0.79) |
| random | 5 % | -0.15 [-0.87, +0.46] (0.54) | +1.08 [+0.84, +1.33] (0.92) | -1.54 [-2.52, -0.61] (0.21) | +0.73 [+0.15, +1.33] (0.75) |
| random | 10 % | +0.04 [-0.34, +0.49] (0.54) | +0.74 [+0.52, +0.97] (0.88) | -1.69 [-2.68, -0.71] (0.29) | +0.97 [+0.36, +1.64] (0.75) |
| random | 25 % | +0.38 [+0.11, +0.71] (0.67) | +0.97 [+0.62, +1.33] (0.96) | -1.10 [-2.04, +0.02] (0.58) | +0.88 [+0.55, +1.24] (0.75) |
| random | 50 % | +0.62 [+0.31, +0.91] (0.88) | +1.11 [+0.83, +1.40] (0.96) | -0.58 [-1.26, -0.04] (0.54) | +0.65 [+0.30, +1.04] (0.75) |

**siren_aniso**

| pattern | budget | all | edge | interior | background |
|---|---|---|---|---|---|
| regular | 5 % | -0.35 [-0.67, -0.02] (0.50) | +0.24 [-0.00, +0.51] (0.54) | -1.23 [-1.98, -0.53] (0.50) | -0.00 [-0.31, +0.30] (0.54) |
| regular | 10 % | +0.37 [+0.14, +0.58] (0.79) | +0.60 [+0.39, +0.81] (0.92) | +0.35 [-0.31, +0.85] (0.75) | +0.22 [-0.03, +0.44] (0.67) |
| regular | 25 % | +0.43 [+0.16, +0.74] (0.71) | +0.78 [+0.54, +1.04] (0.92) | -0.90 [-1.44, -0.34] (0.46) | +0.17 [-0.25, +0.62] (0.62) |
| regular | 50 % | +0.53 [+0.35, +0.72] (0.88) | +0.68 [+0.48, +0.89] (0.92) | -0.25 [-0.53, +0.05] (0.46) | +0.52 [+0.22, +0.84] (0.79) |
| random | 5 % | -0.00 [-0.32, +0.30] (0.50) | +0.35 [+0.17, +0.55] (0.67) | -0.87 [-1.51, -0.25] (0.21) | +0.67 [+0.22, +1.15] (0.62) |
| random | 10 % | +0.35 [+0.09, +0.65] (0.62) | +0.47 [+0.28, +0.69] (0.71) | -0.09 [-0.83, +0.67] (0.62) | +0.63 [+0.35, +0.92] (0.71) |
| random | 25 % | +0.55 [+0.30, +0.81] (0.75) | +0.92 [+0.67, +1.16] (0.92) | -0.41 [-1.05, +0.44] (0.54) | +0.83 [+0.64, +1.05] (0.83) |
| random | 50 % | +0.62 [+0.42, +0.83] (0.83) | +0.98 [+0.75, +1.22] (0.96) | -0.01 [-0.46, +0.43] (0.67) | +0.55 [+0.25, +0.87] (0.75) |

**biharmonic**

| pattern | budget | all | edge | interior | background |
|---|---|---|---|---|---|
| regular | 5 % | +0.66 [+0.53, +0.81] (1.00) | +0.43 [+0.31, +0.55] (0.88) | +1.55 [+1.19, +1.89] (0.96) | +0.56 [+0.41, +0.73] (0.92) |
| regular | 10 % | +0.47 [+0.32, +0.60] (0.88) | +0.41 [+0.29, +0.53] (0.92) | +1.04 [+0.70, +1.42] (0.92) | +0.42 [+0.27, +0.55] (0.88) |
| regular | 25 % | +0.25 [+0.16, +0.32] (0.88) | +0.34 [+0.24, +0.44] (0.88) | -0.06 [-0.26, +0.11] (0.54) | +0.26 [+0.21, +0.32] (0.92) |
| regular | 50 % | +0.09 [+0.02, +0.14] (0.83) | +0.09 [+0.04, +0.13] (0.79) | +0.07 [-0.00, +0.16] (0.67) | +0.16 [+0.06, +0.23] (0.96) |
| random | 5 % | +0.95 [+0.64, +1.28] (0.92) | +0.53 [+0.30, +0.77] (0.79) | +1.97 [+1.41, +2.55] (0.96) | +0.48 [+0.20, +0.74] (0.71) |
| random | 10 % | +1.04 [+0.80, +1.26] (0.96) | +0.64 [+0.51, +0.80] (1.00) | +1.79 [+1.39, +2.16] (0.96) | +0.91 [+0.60, +1.21] (0.92) |
| random | 25 % | +0.49 [+0.33, +0.66] (0.96) | +0.39 [+0.25, +0.53] (0.92) | +0.51 [+0.15, +0.91] (0.79) | +0.53 [+0.31, +0.78] (0.79) |
| random | 50 % | +0.19 [-0.00, +0.33] (0.83) | +0.22 [-0.02, +0.40] (0.83) | -0.12 [-0.38, +0.10] (0.42) | +0.23 [+0.06, +0.38] (0.79) |

### 4.3 T3. Per-session median PSNR (dB), all missing pixels (8 frames per session)

| pattern | budget | A1 lin | A1 bih | A1 siren | A1 aniso | A3 lin | A3 bih | A3 siren | A3 aniso | C lin | C bih | C siren | C aniso |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| regular | 5 % | 29.97 | 30.24 | 28.82 | 28.24 | 31.01 | 31.90 | 31.96 | 30.95 | 24.54 | 25.30 | 24.63 | 24.88 |
| regular | 10 % | 33.37 | 33.64 | 34.35 | 33.84 | 34.08 | 34.29 | 34.60 | 34.42 | 28.25 | 28.50 | 27.58 | 27.16 |
| regular | 25 % | 37.84 | 38.22 | 39.13 | 38.96 | 35.23 | 35.46 | 35.49 | 36.01 | 30.28 | 30.24 | 29.93 | 30.04 |
| regular | 50 % | 39.36 | 39.57 | 40.36 | 40.40 | 38.08 | 37.91 | 38.52 | 38.48 | 33.37 | 33.56 | 33.67 | 33.26 |
| random | 5 % | 26.78 | 27.81 | 27.29 | 26.35 | 26.17 | 27.98 | 25.44 | 26.41 | 22.31 | 22.52 | 20.72 | 21.93 |
| random | 10 % | 30.14 | 31.59 | 29.76 | 29.97 | 31.51 | 32.98 | 32.51 | 32.97 | 26.02 | 26.85 | 24.98 | 25.67 |
| random | 25 % | 35.38 | 36.14 | 35.57 | 35.64 | 34.35 | 34.87 | 34.87 | 35.33 | 28.13 | 28.38 | 28.53 | 28.63 |
| random | 50 % | 37.44 | 37.89 | 38.84 | 38.97 | 35.30 | 35.69 | 36.10 | 36.21 | 31.18 | 31.42 | 31.55 | 31.45 |

### 4.4 T4. Per-session paired ΔPSNR vs linear (dB), mean [95 % CI] (win rate); 8 frames per session

**siren**

| session | pattern | budget | all | edge | interior | background |
|---|---|---|---|---|---|---|
| A1 | regular | 5 % | -1.05 [-1.70, -0.57] (0.25) | +0.61 [+0.32, +0.90] (0.88) | -4.79 [-6.69, -2.77] (0.00) | +1.45 [+0.58, +2.17] (0.88) |
| A1 | regular | 10 % | -0.26 [-2.36, +1.52] (0.62) | +1.14 [+0.43, +2.06] (0.75) | -3.09 [-7.56, +0.33] (0.25) | +1.53 [+0.78, +2.42] (1.00) |
| A1 | regular | 25 % | +0.94 [-0.05, +1.46] (0.88) | +1.86 [+1.26, +2.32] (1.00) | -3.28 [-7.27, -0.88] (0.25) | +1.34 [+0.99, +1.62] (1.00) |
| A1 | regular | 50 % | +0.87 [+0.54, +1.11] (1.00) | +1.18 [+1.01, +1.34] (1.00) | -1.32 [-3.25, -0.35] (0.25) | +1.26 [+0.70, +1.94] (1.00) |
| A1 | random | 5 % | +0.26 [-0.27, +0.90] (0.62) | +0.83 [+0.55, +1.19] (0.88) | -1.47 [-2.51, -0.42] (0.12) | +1.38 [+0.82, +1.89] (1.00) |
| A1 | random | 10 % | -0.53 [-0.93, -0.02] (0.25) | +0.60 [+0.12, +1.13] (0.88) | -3.39 [-5.07, -2.06] (0.00) | +1.27 [+0.06, +2.40] (0.88) |
| A1 | random | 25 % | +0.23 [-0.12, +0.83] (0.50) | +1.74 [+0.87, +2.44] (1.00) | -4.22 [-6.30, -1.29] (0.12) | +1.87 [+1.31, +2.32] (1.00) |
| A1 | random | 50 % | +1.27 [+0.84, +1.59] (1.00) | +1.81 [+1.36, +2.29] (1.00) | -1.24 [-2.74, -0.11] (0.38) | +1.33 [+0.53, +2.18] (1.00) |
| A3 | regular | 5 % | +1.16 [+0.69, +1.67] (1.00) | +1.27 [+0.70, +1.88] (0.88) | +1.40 [+0.65, +2.16] (0.88) | +1.10 [+0.55, +1.75] (1.00) |
| A3 | regular | 10 % | +0.23 [-1.05, +1.20] (0.75) | +1.07 [+0.23, +1.93] (0.75) | -2.48 [-5.93, +0.06] (0.50) | +1.15 [+0.39, +2.01] (0.88) |
| A3 | regular | 25 % | +0.14 [-0.64, +0.94] (0.75) | +0.72 [+0.50, +0.93] (1.00) | -1.49 [-3.26, +0.08] (0.50) | -0.06 [-1.33, +1.03] (0.75) |
| A3 | regular | 50 % | +0.73 [+0.35, +1.15] (1.00) | +0.72 [+0.30, +1.23] (1.00) | +0.01 [-1.03, +1.06] (0.50) | +0.79 [+0.39, +1.21] (1.00) |
| A3 | random | 5 % | -0.22 [-2.12, +1.21] (0.62) | +1.30 [+0.79, +1.79] (1.00) | -1.94 [-4.46, +0.44] (0.25) | +1.00 [-0.45, +2.42] (0.75) |
| A3 | random | 10 % | +0.88 [-0.04, +1.90] (0.75) | +1.34 [+0.96, +1.67] (1.00) | -0.73 [-3.00, +1.34] (0.38) | +1.53 [+0.35, +2.90] (0.75) |
| A3 | random | 25 % | +0.97 [+0.54, +1.43] (1.00) | +0.77 [+0.37, +1.22] (1.00) | +0.85 [+0.34, +1.42] (0.88) | +1.01 [+0.51, +1.61] (1.00) |
| A3 | random | 50 % | +0.62 [+0.01, +1.34] (0.88) | +1.02 [+0.57, +1.64] (1.00) | +0.06 [-0.50, +0.59] (0.50) | +0.65 [+0.02, +1.33] (0.75) |
| C | regular | 5 % | -0.33 [-0.69, -0.09] (0.25) | +0.02 [-0.28, +0.26] (0.62) | -1.07 [-1.98, -0.38] (0.12) | +0.01 [-0.46, +0.44] (0.50) |
| C | regular | 10 % | -0.09 [-0.54, +0.30] (0.50) | +0.51 [+0.27, +0.77] (1.00) | -0.48 [-1.27, +0.15] (0.38) | -0.17 [-0.48, +0.22] (0.25) |
| C | regular | 25 % | +0.03 [-0.46, +0.54] (0.50) | +0.41 [-0.04, +1.00] (0.75) | -0.13 [-1.16, +0.75] (0.50) | -0.57 [-1.17, +0.29] (0.38) |
| C | regular | 50 % | +0.21 [-0.15, +0.48] (0.62) | +0.58 [+0.21, +0.93] (0.88) | -0.29 [-1.12, +0.34] (0.12) | -0.12 [-0.47, +0.20] (0.38) |
| C | random | 5 % | -0.50 [-1.40, +0.17] (0.38) | +1.10 [+0.73, +1.52] (0.88) | -1.19 [-2.41, -0.36] (0.25) | -0.18 [-0.88, +0.66] (0.50) |
| C | random | 10 % | -0.22 [-0.68, +0.46] (0.62) | +0.27 [+0.14, +0.48] (0.75) | -0.93 [-1.75, -0.10] (0.50) | +0.10 [-0.50, +0.83] (0.62) |
| C | random | 25 % | -0.06 [-0.53, +0.53] (0.50) | +0.39 [+0.18, +0.71] (0.88) | +0.07 [-0.76, +0.99] (0.75) | -0.24 [-0.54, +0.28] (0.25) |
| C | random | 50 % | -0.03 [-0.77, +0.25] (0.75) | +0.50 [+0.15, +0.75] (0.88) | -0.56 [-2.29, +0.41] (0.75) | -0.02 [-0.18, +0.15] (0.50) |

**siren_aniso**

| session | pattern | budget | all | edge | interior | background |
|---|---|---|---|---|---|---|
| A1 | regular | 5 % | -1.14 [-1.77, -0.44] (0.12) | +0.23 [-0.20, +0.87] (0.50) | -3.59 [-5.41, -2.24] (0.25) | -0.15 [-0.76, +0.54] (0.38) |
| A1 | regular | 10 % | +0.76 [+0.50, +0.97] (1.00) | +0.79 [+0.43, +1.11] (1.00) | +1.67 [+0.37, +2.32] (0.88) | +0.55 [+0.26, +0.96] (0.88) |
| A1 | regular | 25 % | +1.04 [+0.63, +1.45] (1.00) | +1.48 [+1.04, +1.94] (1.00) | -1.78 [-3.45, -0.32] (0.50) | +1.08 [+0.96, +1.21] (1.00) |
| A1 | regular | 50 % | +0.89 [+0.69, +1.07] (1.00) | +1.01 [+0.80, +1.16] (1.00) | -0.35 [-0.92, +0.13] (0.50) | +1.21 [+0.55, +1.93] (1.00) |
| A1 | random | 5 % | -0.02 [-0.59, +0.49] (0.50) | +0.03 [-0.24, +0.33] (0.38) | -1.32 [-2.75, -0.20] (0.12) | +0.95 [-0.02, +1.79] (0.62) |
| A1 | random | 10 % | +0.05 [-0.25, +0.55] (0.62) | +0.22 [+0.00, +0.54] (0.62) | -0.90 [-2.45, +1.31] (0.38) | +0.89 [+0.55, +1.16] (0.88) |
| A1 | random | 25 % | +0.49 [-0.01, +1.11] (0.62) | +1.45 [+0.89, +1.78] (1.00) | -2.59 [-3.65, -0.38] (0.12) | +1.54 [+1.20, +2.03] (1.00) |
| A1 | random | 50 % | +1.30 [+1.02, +1.57] (1.00) | +1.64 [+1.07, +2.12] (1.00) | -0.06 [-1.01, +0.73] (0.50) | +1.20 [+0.60, +1.87] (1.00) |
| A3 | regular | 5 % | -0.08 [-0.69, +0.37] (0.75) | +0.35 [-0.03, +0.71] (0.50) | -0.37 [-1.90, +0.93] (0.75) | -0.03 [-0.64, +0.42] (0.62) |
| A3 | regular | 10 % | +0.73 [+0.24, +1.14] (0.88) | +0.88 [+0.51, +1.32] (1.00) | +0.30 [-0.77, +1.00] (0.88) | +0.75 [+0.31, +1.10] (0.88) |
| A3 | regular | 25 % | +0.70 [+0.32, +1.20] (1.00) | +0.77 [+0.49, +1.09] (1.00) | -0.13 [-0.69, +0.35] (0.50) | +0.70 [+0.23, +1.29] (0.88) |
| A3 | regular | 50 % | +0.58 [+0.29, +0.93] (1.00) | +0.64 [+0.36, +1.03] (1.00) | +0.01 [-0.46, +0.42] (0.62) | +0.53 [+0.21, +0.95] (1.00) |
| A3 | random | 5 % | +0.37 [-0.15, +0.85] (0.75) | +0.48 [+0.14, +0.86] (0.75) | -0.41 [-1.52, +0.85] (0.38) | +1.14 [+0.42, +1.96] (0.88) |
| A3 | random | 10 % | +1.03 [+0.43, +1.67] (0.88) | +1.07 [+0.62, +1.57] (1.00) | +0.79 [-0.13, +1.61] (0.88) | +1.10 [+0.45, +1.79] (0.88) |
| A3 | random | 25 % | +0.95 [+0.53, +1.39] (1.00) | +0.95 [+0.55, +1.35] (1.00) | +0.82 [+0.32, +1.31] (0.75) | +0.96 [+0.50, +1.44] (1.00) |
| A3 | random | 50 % | +0.67 [+0.35, +1.03] (0.88) | +0.97 [+0.71, +1.24] (1.00) | +0.46 [+0.06, +0.87] (0.88) | +0.64 [+0.26, +1.06] (0.88) |
| C | regular | 5 % | +0.17 [-0.06, +0.40] (0.62) | +0.15 [-0.23, +0.44] (0.62) | +0.25 [-0.04, +0.51] (0.50) | +0.17 [-0.04, +0.36] (0.62) |
| C | regular | 10 % | -0.38 [-0.91, +0.04] (0.50) | +0.13 [-0.20, +0.46] (0.75) | -0.91 [-1.65, -0.22] (0.50) | -0.65 [-1.47, -0.17] (0.25) |
| C | regular | 25 % | -0.44 [-0.78, +0.02] (0.12) | +0.10 [-0.18, +0.44] (0.75) | -0.79 [-1.48, -0.24] (0.38) | -1.27 [-1.98, -0.26] (0.00) |
| C | regular | 50 % | +0.12 [-0.23, +0.44] (0.62) | +0.40 [+0.03, +0.81] (0.75) | -0.41 [-0.85, +0.21] (0.25) | -0.19 [-0.56, +0.29] (0.38) |
| C | random | 5 % | -0.36 [-0.97, +0.14] (0.25) | +0.56 [+0.19, +0.95] (0.88) | -0.88 [-1.63, -0.18] (0.12) | -0.10 [-0.68, +0.45] (0.38) |
| C | random | 10 % | -0.05 [-0.36, +0.34] (0.38) | +0.12 [-0.10, +0.36] (0.50) | -0.16 [-0.63, +0.41] (0.62) | -0.11 [-0.56, +0.31] (0.38) |
| C | random | 25 % | +0.21 [+0.01, +0.45] (0.62) | +0.35 [+0.17, +0.58] (0.75) | +0.54 [-0.04, +1.03] (0.75) | -0.01 [-0.11, +0.17] (0.50) |
| C | random | 50 % | -0.11 [-0.47, +0.20] (0.62) | +0.34 [+0.25, +0.44] (0.88) | -0.42 [-1.40, +0.51] (0.62) | -0.19 [-0.59, +0.10] (0.38) |

### 4.5 Raw SIREN error on the measured rows (before measured rows are pasted back)

The table below compares the raw SIREN prediction to the reference **on the rows it was trained on** (seed-0 masks, 24 frames). For context, missing-pixel PSNR on all pixels is 24–38.5 dB (T1).

**Pooled (24 frames)**

| method | pattern | budget | n | all | edge | interior | background | highgrad |
|---|---|---|---|---|---|---|---|---|
| siren | random | 5 % | 24 | 46.35 [41.11, 51.96] | 41.21 [36.58, 46.40] | 42.74 [34.38, 48.41] | 50.87 [42.43, 55.12] | 38.78 [32.53, 45.27] |
| siren | random | 10 % | 24 | 36.63 [33.68, 42.95] | 31.43 [29.81, 35.52] | 34.76 [25.60, 39.04] | 43.64 [36.90, 47.80] | 29.66 [26.82, 35.42] |
| siren | random | 25 % | 24 | 39.45 [36.67, 42.74] | 32.77 [30.98, 35.90] | 37.12 [34.01, 40.20] | 42.10 [38.22, 45.50] | 31.78 [28.96, 33.58] |
| siren | random | 50 % | 24 | 40.88 [37.78, 43.09] | 33.69 [30.82, 35.22] | 39.93 [37.24, 41.11] | 44.42 [37.71, 45.62] | 31.99 [28.95, 34.32] |
| siren | regular | 5 % | 24 | 40.46 [34.06, 49.83] | 34.49 [30.63, 42.02] | 39.88 [28.19, 44.38] | 45.43 [41.89, 50.52] | 32.73 [28.22, 43.00] |
| siren | regular | 10 % | 24 | 37.72 [31.91, 42.00] | 33.16 [30.38, 39.04] | 32.74 [29.29, 41.08] | 42.79 [36.75, 45.84] | 30.20 [26.83, 34.63] |
| siren | regular | 25 % | 24 | 39.56 [36.79, 42.15] | 34.03 [30.91, 35.46] | 36.49 [33.31, 42.56] | 42.33 [36.30, 46.19] | 32.10 [29.51, 34.18] |
| siren | regular | 50 % | 24 | 40.61 [38.42, 43.06] | 33.24 [30.13, 35.59] | 39.66 [36.09, 40.85] | 42.58 [39.76, 44.67] | 32.44 [29.50, 33.99] |
| siren_aniso | random | 5 % | 24 | 39.54 [35.68, 44.19] | 33.81 [25.83, 38.14] | 38.01 [32.03, 44.29] | 41.68 [37.73, 47.43] | 32.01 [27.69, 35.81] |
| siren_aniso | random | 10 % | 24 | 41.27 [37.94, 43.36] | 33.53 [28.87, 36.92] | 39.93 [32.99, 43.78] | 44.69 [38.44, 48.01] | 33.42 [29.07, 35.91] |
| siren_aniso | random | 25 % | 24 | 40.22 [37.13, 41.81] | 32.65 [29.46, 36.46] | 38.78 [35.99, 42.53] | 42.55 [38.03, 44.98] | 31.67 [28.99, 32.71] |
| siren_aniso | random | 50 % | 24 | 41.41 [38.73, 43.06] | 32.56 [30.23, 35.40] | 40.08 [37.79, 41.48] | 43.65 [38.56, 45.78] | 32.39 [30.77, 33.74] |
| siren_aniso | regular | 5 % | 24 | 38.75 [31.26, 44.89] | 31.91 [25.51, 39.08] | 37.57 [22.34, 45.25] | 41.45 [35.92, 47.55] | 29.92 [24.49, 37.47] |
| siren_aniso | regular | 10 % | 24 | 39.13 [36.01, 42.75] | 32.67 [27.58, 36.87] | 36.65 [33.53, 41.01] | 40.91 [36.24, 46.37] | 30.81 [28.42, 34.97] |
| siren_aniso | regular | 25 % | 24 | 40.62 [34.99, 42.75] | 32.33 [29.25, 36.51] | 38.02 [34.32, 41.87] | 42.74 [36.09, 47.03] | 31.87 [27.20, 35.01] |
| siren_aniso | regular | 50 % | 24 | 41.32 [37.41, 43.16] | 32.97 [30.04, 35.91] | 39.41 [37.85, 40.51] | 43.11 [38.67, 45.12] | 32.12 [29.85, 33.95] |

Per-session versions are in `extra_tables.md`. Two examples of the spread: C, regular 10 %, isotropic siren: 31.84 dB on measured rows. A1, regular 10 %, siren_aniso: 45.68 dB.

**What this shows:**
- A 132k-parameter SIREN reproduces the very rows it was trained on with a median of only **about 37–46 dB on all pixels** and **about 31–41 dB on edge pixels**.
- At 50 % regular, the isotropic siren's measured-row PSNR (40.61 dB) is only about 2 dB above its missing-row PSNR (38.52 dB). The fits are **underfit**: the networks stop long before they fit the training data.

**Probable cause (an interpretation, not tested here).** The internal-holdout stopping rule probably chooses too few steps:
- Holding out 20 % of the measured rows **widens the gaps** in the selection fit. For example, at 10 % regular, 16 training rows are spaced about 12.5 rows apart instead of 10.
- Validation error is therefore measured at larger gaps than the final model faces, where overfitting between rows starts earlier. The selected step count is then reused for the refit on all rows.
- The selected steps show this:
  - Median 200–800 steps of a 3000-step cap.
  - 42 of 288 isotropic fits and 18 of 288 anisotropic fits stopped at the 100-step evaluation floor (table below).

This is a **known limitation of the pre-registered protocol** (§5 flags the proxy as biased). **It was not re-tuned.** All SIREN numbers in this report should be read as "SIREN under a leakage-free but conservative stopping rule".

### 4.6 Selected ω₀ and steps (all 288 fits per variant)

| method | pattern | budget | n | omega0=10 | omega0=30 | steps median | steps min | steps max | at the 100-step floor |
|---|---|---|---|---|---|---|---|---|---|
| siren | random | 5 % | 48 | 45 | 3 | 500 | 100 | 3000 | 11 |
| siren | random | 10 % | 48 | 43 | 5 | 300 | 100 | 3000 | 11 |
| siren | random | 25 % | 48 | 46 | 2 | 400 | 100 | 1400 | 2 |
| siren | random | 50 % | 48 | 46 | 2 | 650 | 100 | 2000 | 1 |
| siren | regular | 5 % | 24 | 24 | 0 | 200 | 100 | 3000 | 8 |
| siren | regular | 10 % | 24 | 22 | 2 | 200 | 100 | 3000 | 9 |
| siren | regular | 25 % | 24 | 22 | 2 | 350 | 200 | 3000 | 0 |
| siren | regular | 50 % | 24 | 18 | 6 | 500 | 200 | 1100 | 0 |
| siren_aniso | random | 5 % | 48 | 32 | 16 | 500 | 100 | 3000 | 4 |
| siren_aniso | random | 10 % | 48 | 33 | 15 | 600 | 100 | 3000 | 4 |
| siren_aniso | random | 25 % | 48 | 34 | 14 | 550 | 100 | 3000 | 1 |
| siren_aniso | random | 50 % | 48 | 41 | 7 | 800 | 100 | 2800 | 1 |
| siren_aniso | regular | 5 % | 24 | 16 | 8 | 250 | 100 | 3000 | 6 |
| siren_aniso | regular | 10 % | 24 | 21 | 3 | 300 | 100 | 3000 | 2 |
| siren_aniso | regular | 25 % | 24 | 22 | 2 | 500 | 200 | 2300 | 0 |
| siren_aniso | regular | 50 % | 24 | 19 | 5 | 700 | 300 | 1400 | 0 |

**Observation only, not a conclusion:**
- In pilot 1, the isotropic siren chose ω₀ = 10 in **22 of 24** fits.
- In the full run: isotropic siren 266 of 288 fits; siren_aniso 218 of 288.
- ω₀ = 30 was chosen more often by siren_aniso, especially on random masks (14–16 of 48 at 5–25 %).
- No candidates below 10 were tried, so this does not show that 10 is optimal.

### 4.7 Ensemble diagnostic (H3; isotropic siren, regular, 10 frames, K = 5)

Pooled over missing pixels of 10 frames (`ensemble_summary.csv`; per-frame values in `ensemble.csv`):

| budget | ensemble-mean PSNR | single-fit PSNR | Spearman ρ(spread, \|err\|) | ρ(distance, \|err\|) | AUROC top-10 % err: spread | AUROC: distance | edge AUROC: spread | edge AUROC: distance |
|---|---|---|---|---|---|---|---|---|
| 10 % | 34.56 | 34.33 | 0.41 | 0.13 | 0.81 | 0.57 | 0.74 | 0.59 |
| 25 % | 36.45 | 35.41 | 0.43 | 0.02 | 0.83 | 0.52 | 0.74 | 0.52 |

PSNR values are medians across frames.

Per frame:
- Spread beat distance on AUROC in **10/10 frames at both budgets**, both overall and on edges.
- Spread AUROC ranged 0.73–0.85 (10 %) and 0.77–0.91 (25 %).
- Averaging the 5 fits improved PSNR by +0.31 dB (10 %) and +0.44 dB (25 %), mean over frames.

Caveats:
- With regular masks, distance to the nearest row is a periodic function of y alone, so it is a weak baseline.
- 10 frames; one SIREN variant; regular masks only.
- Spread is a ranking signal here, not a calibrated uncertainty. Calibration is E04/E05 work.

## 5. Representative and failure figures

All in `results/E01/E01_full_20261215-211702/figures/`.

| Figure | Content | What to look at |
|---|---|---|
| `fig1_psnr_vs_budget_{pooled,A,C}.png` | Median PSNR vs budget, four regions | Edge panel: both SIRENs on top at every budget. Interior panel: biharmonic/PCHIP on top; isotropic siren among the lowest. *Cosmetic bug:* log-axis minor tick labels overlap the x-axis labels (ticks are at 5, 10, 25, 50 %); fixed in code for future runs, figure not regenerated. |
| `fig2_representative.png` | Reference, rows, linear, biharmonic, SIREN, \|error\| on shared scales | Representative frames at each budget. Linear leaves horizontal "staircase" edges along rows (clearest in fig3). |
| `fig3_best_worst_siren_vs_linear.png` | 3 best and 3 worst isotropic siren − linear cases (seed 0) | **Best** (+5.4, +3.1, +2.8 dB): random masks with long gaps across the cell body, where linear produces staircase edges and SIREN follows the oblique edge. **Worst −8.4 dB** (A3, random 5 %): isotropic siren hallucinates blobs in a large unmeasured gap; siren_aniso does not, and is close to biharmonic. **Worst −5.7 dB** (A1, regular 10 %): a smooth bright blob inside the cell body with stripes where exact rows are pasted back. **Worst −4.4 dB** (C 002, random 5 %): large isotropic-siren error along the bottom border, beyond the last measured row. |
| `fig4_runtime.png` | Seconds per frame, log scale | |
| `fig5_region_montage.png` | Reference-derived regions | Otsu failures described in §3. |
| `fig6_ensemble_spread_vs_error.png` | \|error\|, spread, distance, scatter | Spread highlights the cell-edge and gap failures; distance is uniform stripes. |
| `figS1_siren_loss_curves.png`, `figS1b_siren_aniso_loss_curves.png` | Train and internal-validation MSE | In selection, training MSE keeps falling to 10⁻⁴–10⁻⁵ by step 3000. Internal-validation MSE stays high (about 0.2–1.5 in standardised units) and is nearly flat, with its minimum in the first few hundred steps. The chosen step (often 100–200) is where training MSE is still about 10⁻². This is the §4.5 mechanism; it also means step choice is close to arbitrary on a flat, noisy curve. |
| `figS2_column_profiles.png` | Column profiles across an edge | References contain abrupt row-to-row jumps (e.g. rows 110–125 at x = 173) that no method can recover from neighbouring rows. Raw SIREN curves are smooth and do not pass exactly through the measured values, which is the visible form of underfitting. |

## 6. Runtime

Hardware: one Tesla V100S (CC 7.0). Classical methods ran on CPU on the same node.

| method | 5 % | 10 % | 25 % | 50 % | device |
|---|---|---|---|---|---|
| nearest | 0.2 ms | 0.2 ms | 0.2 ms | 0.2 ms | CPU |
| linear | 0.3 ms | 0.3 ms | 0.4 ms | 0.5 ms | CPU |
| pchip | 1.0 ms | 1.0 ms | 1.3 ms | 1.9 ms | CPU |
| biharmonic | 1.37 s | 0.81 s | 0.28 s | 0.12 s | CPU |
| siren (full run, GPU shared 3 ways) | 9.0 s | 15.8 s | 38.8 s | 76.7 s | GPU |
| siren_aniso (full run, GPU shared 3 ways) | 9.0 s | 16.5 s | 39.6 s | 78.5 s | GPU |
| siren, uncontended (pilot 1, single process) | — | 7 s | 16 s | — | GPU |

Values are medians per (frame, mask). The SIREN times include selection over 2 ω₀ × 20 % holdout plus the refit; selection time is shared between the variants. The wall time for both variants together was 19 / 33 / 79 / 155 s per configuration. The full run ran 3 shards concurrently on one GPU, so per-fit times are inflated by about 2× relative to the uncontended pilot.

Totals:
- Full run: 2 h 03 min wall on one GPU (shards 7023–7064 s; finalize, including the ensemble, 120 s).
- The ensemble took 106 s for 20 configurations × K = 5.
- At equal quality, SIREN costs about 10⁴–10⁵ × linear and about 10–600 × biharmonic.

## 7. Interpretation

### Findings (from the data above)

1. **Low budgets (5–10 %): biharmonic is the strongest single-frame method.**
   - All missing pixels: biharmonic +0.47 to +1.04 dB over linear, every CI > 0, win rate 0.88–1.00.
   - Both SIRENs are statistically indistinguishable from linear on all missing pixels, except siren_aniso: +0.35 to +0.37 dB at 10 %, −0.35 dB at regular 5 %.
   - Interior: biharmonic is best by a wide margin. Pooled median at regular 10 %: biharmonic 32.46, linear 30.66, siren 29.93, siren_aniso 31.62 dB.
2. **High budgets (25–50 %): the two SIRENs are slightly ahead of linear on all missing pixels, so H1 is not supported as stated.**
   - siren: +0.37 [−0.09, +0.79] (regular 25 %), +0.60 (regular 50 %), +0.38 (random 25 %), +0.62 (random 50 %) dB.
   - siren_aniso: +0.43 / +0.53 / +0.55 / +0.62 dB, all CIs > 0.
   - PCHIP is +0.08 to +0.30 over linear, so the margin over PCHIP is only about 0.1–0.5 dB.
   - These are small effects, smaller than the session-to-session differences in T4.
3. **Cell edges are the hardest region for every method** (pooled median edge PSNR 17–28 dB vs 20–42 dB in other regions).
   - The **isotropic siren** improves edges vs linear at **every budget and both patterns**: +0.64 to +1.11 dB, every CI > 0, win rate 0.79–0.96.
   - Background vs linear: +0.24 to +0.97 dB; positive except regular 25 % (+0.24 [−0.32, +0.76]).
   - Interior vs linear: **−0.54 to −2.01 dB**.
   - **siren_aniso**:
     - Edge +0.24 to +0.98 dB; the CI includes 0 only at regular 5 %.
     - Interior −1.23 to +0.35 dB, so much smaller interior losses than siren.
     - Background −0.00 to +0.83 dB.
   - For comparison, biharmonic edge gains are +0.09 to +0.64 dB.
   - So the edge advantage of SIREN is real in this data. It is partly cancelled by interior failures, which are the "ringing / blobs between rows" side of H2.
4. **The SIREN effect depends on the session** (T3/T4; n = 3, so this is descriptive):
   - Gains are concentrated in A1 and A3. Example: isotropic siren edge Δ in A1 +0.60 to +1.86 dB.
   - In **C (confluent cells)**, both SIRENs are close to linear on all pixels (siren −0.50 to +0.21; siren_aniso −0.44 to +0.21). Edge gains there are small (siren +0.02 to +1.10; siren_aniso +0.10 to +0.56). siren_aniso loses in C background at regular 10–25 % (−0.65, −1.27 dB).
   - The largest isotropic-siren interior losses are in A1 (−1.24 to −4.79 dB). There the cell interior is a small, bright region (cell fraction about 5 %) where smooth-blob failures dominate.
5. **SIREN is underfit under the leakage-free stopping rule** (§4.5). Its measured-row error is close to its missing-row error. This most likely understates what a SIREN could do, but this protocol cannot quantify by how much.
6. **H3 is supported on this small sample.** Ensemble spread ranks the worst-error pixels well: AUROC 0.81–0.83 overall, 0.74 on edges, vs 0.52–0.59 for distance; spread wins in 10/10 frames.

### Hypothesis verdicts

| Hypothesis | Verdict |
|---|---|
| H1: linear/PCHIP match or beat SIREN at 25–50 % | **Not supported** on pooled data: both SIRENs are +0.4 to +0.6 dB over linear. The practical difference is small and is driven by A1/A3 edges. |
| H2: at 5–10 % all methods degrade most at edges; SIREN may help at edges or ring | **Supported, both halves.** Edges are worst. Isotropic siren helps edges (+0.64 to +1.08 dB at 5–10 %) but loses in interiors (−1.49 to −2.01 dB). siren_aniso reduces the interior loss. |
| H3: ensemble spread predicts \|error\| better than distance to the nearest row | **Supported** (10 frames, regular masks, isotropic siren). |

### Hypotheses for later work (not tested here)
- A longer or differently selected training schedule would raise SIREN accuracy on measured rows and reduce interior blobs.
- The SIREN edge gain comes from following oblique edges across rows, which 1-D per-column interpolation cannot do. Biharmonic partly can, which is consistent with its smaller edge gains.

### Caveats
- **Scan axis is assumed.** Rows are assumed to be scan lines.
- **No physical units.** Frames are min–max stretched over *all* rows of the original image. Because that stretch used every row, the [0,1] scale itself carries a little information from the hidden rows (identical for all methods).
- **Otsu regions** are visibly imperfect for A1 neurites and confluent C frames.
- **Random-mask extrapolation.** Random masks can leave the top or bottom band unmeasured. Linear and PCHIP then extrapolate a constant, while biharmonic and SIREN extrapolate smoothly. Part of the random-mask differences, in both directions, comes from this; see fig3, worst case 3. It was not separated out.
- **Small sample.** 24 frames from 3 sessions; frame-level CIs only.
- **Timing under GPU sharing.** Per-fit times in the full run are inflated by sharing the GPU (§6).

## 8. Should we proceed with a temporal residual INR (E02)?

**Recommendation: yes, proceed to E02. But treat the classical temporal baseline, not the INR, as the primary contender, and give the residual INR one pre-registered chance to beat it.** This is Keshav's decision; E02 has not been started.

**Reasons:**
1. **The single-frame INR gain is small and costly.**
   - At its best, a spatial SIREN gives about +0.4 to +0.6 dB over linear on all pixels at 25–50 %, and about +0.6 to +1.1 dB on edges, at 10⁴–10⁵ × the cost.
   - At the low budgets where help is most needed, biharmonic beats both SIRENs on all pixels.
   - E01 therefore gives no reason to expect a spatial INR to be the main source of improvement.
2. **The temporal prior looks like a much bigger lever.**
   - The E00 audit pilot (40 A pairs, regular rows; pilot only, a different protocol) found an intensity-aligned previous frame plus interpolated residual at 33.1 dB vs linear 29.8 dB at 5 %, and 34.6 vs 33.4 dB at 10 %.
   - That is about +1 to +3 dB at low budgets, larger than any E01 effect.
   - The question E02 asks — does the previous frame help? — matters more than the choice of interpolator.
3. **There is a plausible mechanism for a residual INR.**
   - The residual (current − aligned previous) should be concentrated where cells move, i.e. at edges.
   - Edges are the one region where the SIREN showed a consistent gain here, in every budget and pattern (isotropic siren +0.64 to +1.11 dB).
   - So the residual INR is worth one test. To earn its place it must beat "aligned previous frame + biharmonic or linear residual", not only linear.
4. **Points to decide before E02** (decisions for Keshav, not tuned here):
   - Use **siren_aniso** as the INR configuration (smaller interior failures).
   - Use **biharmonic** as the E01-best single-frame comparator.
   - The **stopping rule** (§4.5) handicaps every INR. Either keep it unchanged, so E01 and E02 stay comparable, or pre-register a different leakage-free rule with its own pilot. Do not adjust it after seeing E02 test results.
   - E02 needs **consecutive-frame pairs**. A1/A3 have timestamps. Whether C is a time series is not established, and the A3 scene cuts must be excluded from pairs.
   - Report per-session results again: the C session behaved differently in E01.

## Deviations from the protocol (with reasons)

1. **Scale-down per the §8 rule.** Seeds became regular {0} and random {0, 1}, and frames 8 per session (24) instead of 15 (45). Reason: the default plan was about 7 GPU-h against an about-2 h budget.
2. **siren_aniso added.** This is the single allowed variant (§5), triggered by ringing and blobs in pilot 1 on dev data. y-scale n/H, fixed and not tuned. Logged as a separate method.
3. **Bootstrap blocks** = `frame_order // 10` within session, using the *original* sequence index. Reason: with 8 frames per session spaced 5–34 frames apart, "10 consecutive selected frames" would cover a whole session and give a degenerate CI; this was seen in the pilot, where the CI had zero width.
4. **Internal-validation rows** are drawn from interior measured rows, never the first or last measured row. This was an implementation choice not fixed by §5, made so that validation does not become extrapolation.
5. **Batched training** of ω₀ candidates and variants, numerically equivalent to separate fits (unit-tested).
6. **Ensemble frames** are 10 of the 24 frames, not 10 of the 45, following deviation 1.
7. **Execution.** The full run used 3 concurrent shards on one GPU, which inflates per-fit timings (§6).
8. **Post-hoc tables** (`scripts/e01_extra.py`) were added after the run on request. They read only saved outputs: no new fits and no data loading.
9. **Software environment.** torch was pinned to 2.14.1+cu126, because the default CUDA-13 wheel has no kernels for the V100S. The first pilot attempt failed on this and on a mask-saving bug; it is recorded as failed.
