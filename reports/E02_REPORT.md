# E02 report — temporal reconstruction with the previous frame

**Run:** `E02_full_20261216-043530` (commit `10fff72`, clean inputs).
- GPU job 25067655: 1 h 54 min, of which 1.87 h was the GPU phase. Cap 3 GPU-h. 49/49 tests passed.
- Summary job 25068454.

**Supporting runs:**
- Pilot v2.2 `E02_pilot22_20261216-035300` provides C, D, E and the uncurated run.
- `E01_rescore_validregion_20261216-035300`.

**Protocol:** `reports/E02_PROTOCOL.md` v2.2, where §11 overrides §1–§10. All data is dev only (A1, A3, C). No calibration or test file was loaded; the split guard passed.

**Tables and figures:** `results/E02/E02_full_20261216-043530/tables.md` and `figures/`. All numbers below are copied from those files.

> **Reading guide.** S1 uses a fully measured previous frame, so it is an **upper bound**. The primary metric is PSNR on the **valid region**: missing pixels excluding row 0 and column 0. The scale is [0,1] with R = 1. Absolute PSNR is **not comparable across frames**, because frames have different intensity ranges (D below). The primary statistic is the **paired ΔPSNR** on identical frames and masks, reported as mean [95 % block-bootstrap CI].

## Summary

1. **At 5 % rows, the previous frame helps a lot.** In S1, `persist_bih` beats biharmonic by +3.74 dB with random masks and +2.29 dB with regular masks. At 10 % the gain is +1.01 dB (random) and −0.62 dB (regular). At 25 % the effect reverses to −1.48 and −2.30 dB.
   - Session C, the confluent cells with an unknown frame interval, gets almost no benefit at any budget.
2. **Residual SIREN (`res_siren`) does not beat classical residual interpolation where it matters (H3 not supported).**
   - It does slightly better on edges.
   - On changed pixels it loses 0.2–0.6 dB at 5 and 10 %.
3. **Warm-started SIREN (`warm_siren`) is the most accurate method at 10 and 25 %.**
   - It beats biharmonic by +0.8 to +1.7 dB, and `persist_bih` by +0.7 to +3.1 dB.
   - In the chain it beats `res_siren` by about 0.4 dB (random) and 3 dB (regular).
   - It is **not** cheaper: amortised over a 9-frame chain it costs 1.65 s per frame, against 0.32 s for `res_siren`. So H4 fails on cost.
4. **In a realistic chain, no temporal method beats biharmonic at the same total row budget (H5 rejected).**
   - Spreading the keyframe's rows over all frames (19 % per frame) wins by 1.6–5.3 dB.
   - This is the most important practical result: a full keyframe followed by sparse frames is an inefficient way to spend rows.
5. **The gate never fired on curated eval pairs**, so gated and ungated results are identical. In the uncurated run it fired on 10 of 10 scene cuts and 0 of 281 curated pairs.
6. **The border fix (C) changed no conclusion.** Clean inputs moved `warm_siren` by −0.12 dB on the pilot, every other method by at most 0.01 dB, and no ranking changed.

---

## 1. What was implemented
- **`src/ftg/methods/temporal.py`:**
  - Robust intensity alignment with the gate. Since v2.2, row 0 and column 0 are excluded from the alignment.
  - `persist`, `persist_lin` and `persist_bih`.
  - Residual SIREN.
  - The warm-start base fit (it can be restricted to a subset of rows), an exact last-layer remap, and fine-tuning.
  - A batched schedule grid with 50-step checkpoints.
- **`src/ftg/border.py`:** the valid-region mask, clean-input transforms (drop row 0 from the measured rows, crop column 0, pad the output back), and valid-region metrics, including the secondary columns `psnr_allpx_*` and `psnr_rng_all`.
- **`src/ftg/e02.py`:** one runner that applies the same method code to both input arms ("orig" and "clean").
- **`scripts/e02_run.py`:** phases prepare / pilot_gpu / uncurated / full_gpu / e01_rescore.
- **`scripts/e02_summarize.py`:** the tables and figures for this report.
- **Tests:** 49 pass. They cover:
  - E01's tests;
  - the extended leakage test (hidden rows replaced by noise leave the outputs, the alignment and the gate decision unchanged), run through the runner in both arms;
  - the warm-start remap identity (within 1e-5);
  - valid-region metrics ignoring row 0 and column 0;
  - clean-arm outputs being independent of input row 0 and column 0;
  - border-excluded alignment matching the clean arm.

## 2. Method formulations
- **Alignment (§4, §11.1):**
  - Least-squares fit I[obs] ≈ a·P[obs] + b over measured pixels, excluding row 0 and column 0.
  - One robust refit after dropping residuals larger than 3 × 1.4826 × MAD.
  - P_al = a·P + b.
- **Gate:** fires if a ≤ 0 or R²_obs < 0.25. When it fires, the temporal method falls back to its spatial counterpart (`persist*` → biharmonic, `res_siren` and `warm_siren` → `siren_global`). Thresholds are fixed and were not tuned.
- **`persist`:** P_al on the missing rows.
- **`persist_lin` and `persist_bih`:** P_al plus linear or biharmonic interpolation of the residual R = I − P_al on the measured rows.
- **`siren_global`:** E01's `siren_aniso` (3 × 256, Sitzmann init, Adam at lr 1e-4, y scaled by n/H) with a single global schedule.
- **`res_siren`:** the same network fitted to the standardised residual R; the reconstruction is P_al + R̂.
- **`warm_siren`:**
  - A base network g_P is fitted to P in P's standardised units for 2000 steps (fixed).
  - It is remapped exactly to the current frame's units by scaling and shifting the last layer, with s = a·σ_P/σ_I and t = (a·μ_P + b − μ_I)/σ_I.
  - It is then fine-tuned on the current frame's measured rows.
  - With 0 fine-tune steps, it returns the network's rendering of a·P + b.
- **Common to all methods:** every method pastes back the measured rows.
- **Clean inputs (C decision, §11.3):**
  - Row 0 is treated as unmeasured and column 0 is cropped, for the fit, the alignment, the SIREN loss and the warm-start base fit.
  - The output's row 0 and column 0 are copied from row 1 and column 1. They lie outside the valid region, so this never affects a metric.
- **Global schedule (§5.3, §11.2):**
  - Grid: ω₀ ∈ {5, 10, 30}; steps every 50 from 50 to 1000, plus 2000 and 3000; warm fine-tune steps ∈ {0, 50, …, 500, 1000}.
  - Chosen by the median valid-region PSNR on the tune pairs. Ties at 0.01 dB go to fewer steps, then to the smaller ω₀.
  - Frozen in `schedule.json` before any eval pair was fitted.

| budget | method | ω₀ | steps | tune median (dB) |
|---|---|---|---|---|
| 5 % | siren_global | 5 | 400 | 27.89 |
| 5 % | res_siren | 5 | 150 | 31.30 |
| 5 % | warm_siren | 5 (base) | **0** (prior only) | 31.18 |
| 10 % | siren_global | 10 | 500 | 31.14 |
| 10 % | siren_iso (E01b) | 5 | 450 | 30.80 |
| 10 % | res_siren | 5 | 200 | 31.90 |
| 10 % | warm_siren | 10 (base) | 100 | 31.62 |
| 25 % | siren_global | 10 | 500 | 37.73 |
| 25 % | res_siren | 5 | 650 | 33.64 |
| 25 % | warm_siren | 10 (base) | 100 | 36.77 |

- **Grid edges:**
  - No chosen setting is 3000 steps.
  - ω₀ = 5, the grid minimum, was chosen for `res_siren` at every budget, for `siren_global` at 5 % and for `siren_iso`. That is not every method, so §11.2 does not apply.
  - Following §11.2, the grid was not extended. Section 10 lists this as a limitation.
- **Asymmetry:** the classical methods have no tuning, which favours the INRs (§5.3).

## 3. Pairs, masks, exclusions, representativeness
- **Pairs:** 12 tune pairs (4 per session, from the first 25 % of each session) and 36 eval pairs (12 per session, at least 3 frames after the tune window).
- **Masks:** for each budget (5 / 10 / 25 %), regular seed 0, random seed 0 and random seed 1. All are saved files shared by every method, giving 108 (pair, mask) configurations per budget.

| session | consecutive pairs | skipped frame | scene cut (NCC) | curated | eval pairs by stratum |
|---|---|---|---|---|---|
| A1 | 42 | 8 | 0 | 34 | 12 × NCC ≥ 0.97 |
| A3 | 269 | 57 | 4 (A3_092 0.40, A3_163 0.38, A3_239 −0.07, A3_240 −0.26) | 208 | 9 × ≥ 0.97, 3 × 0.90–0.97 |
| C | 45 | 5 | 1 (C_038 0.51) | 39 | 12 × "C interval unverified" |

- **No eval pair falls in the 0.60–0.90 stratum,** so results for moderate change rest on C and on the uncurated run.
- **The 0.90–0.97 stratum has only 3 pairs.**
- **Representativeness (R6):**
  - The curated pairs are single-interval pairs with no scene cut, from three sessions of two cell preparations. Conclusions apply to that regime.
  - A1 and A3 frames change very little between consecutive scans (median NCC ≥ 0.97), which makes the temporal prior strong. C changes more per step.
  - The uncurated run (§8) covers skipped frames and scene cuts.

## 4. Results against biharmonic and `persist_bih` (S1, upper bound)

### 4.1 Paired ΔPSNR against biharmonic, pooled, valid region

| method | ran 5 % | reg 5 % | ran 10 % | reg 10 % | ran 25 % | reg 25 % |
|---|---|---|---|---|---|---|
| linear | −0.82 [−1.17, −0.52] | −0.59 [−0.74, −0.42] | −1.07 [−1.20, −0.95] | −0.55 [−0.66, −0.45] | −0.75 [−0.91, −0.59] | −0.40 [−0.44, −0.36] |
| persist | +3.90 [+3.05, +4.78] | +0.67 [−0.25, +1.56] | −0.26 [−1.15, +0.59] | −3.39 [−4.33, −2.50] | −4.62 [−5.56, −3.74] | −7.36 [−8.27, −6.53] |
| persist_lin | +3.91 [+3.37, +4.49] | +1.74 [+1.13, +2.36] | +1.14 [+0.58, +1.66] | −0.97 [−1.31, −0.61] | −1.36 [−1.63, −1.10] | −2.51 [−2.79, −2.31] |
| **persist_bih** | **+3.74** [+2.99, +4.50] | **+2.29** [+1.66, +2.92] | **+1.01** [+0.45, +1.54] | **−0.62** [−0.94, −0.26] | −1.48 [−1.77, −1.21] | −2.30 [−2.59, −2.09] |
| siren_global | −0.88 [−1.19, −0.57] | −0.49 [−0.65, −0.32] | −0.33 [−0.48, −0.19] | +0.30 [+0.19, +0.41] | +0.44 [+0.23, +0.65] | +0.15 [−0.02, +0.32] |
| res_siren | +4.58 [+3.91, +5.32] | +2.19 [+1.51, +2.89] | +1.58 [+0.95, +2.17] | −0.62 [−1.07, −0.16] | −0.60 [−0.93, −0.28] | −1.77 [−2.06, −1.52] |
| **warm_siren** | +3.89 [+3.02, +4.87] | +0.68 [−0.23, +1.58] | **+1.71** [+1.34, +2.04] | **+1.11** [+0.89, +1.34] | **+1.57** [+1.20, +1.92] | **+0.78** [+0.65, +0.92] |

- **Gated variants are identical** to the ungated ones in every cell: the gate fired 0 times in 324 eval configurations (§8).
- **`warm_siren` at 5 % is the prior alone** (0 fine-tune steps), so it behaves like `persist`: +3.89 vs +3.90 dB with random masks, and +0.68 vs +0.67 dB with regular masks.

### 4.2 By session (`persist_bih` and the two INRs; full tables in `tables.md`)

| session | method | ran 5 % | reg 5 % | ran 10 % | reg 10 % | ran 25 % | reg 25 % |
|---|---|---|---|---|---|---|---|
| A1 | persist_bih | +5.96 | +5.06 | +3.34 | +1.15 | −0.31 (CI spans 0) | −2.17 |
| A1 | res_siren | +6.86 | +5.23 | +4.23 | +1.99 | +1.42 | −0.98 |
| A1 | warm_siren | +6.63 | +4.67 | +2.89 | +2.24 | +3.19 | +1.53 |
| A3 | persist_bih | +5.18 | +2.87 | +1.14 | −0.65 | −1.60 | −2.42 |
| A3 | res_siren | +5.98 | +2.74 | +1.87 | −0.70 (CI spans 0) | −0.86 | −1.93 |
| A3 | warm_siren | +5.32 | +1.26 (CI spans 0) | +1.75 | +1.27 | +1.59 | +0.74 |
| C | persist_bih | +0.07 (CI spans 0) | −1.08 | −1.44 | −2.35 | −2.54 | −2.32 |
| C | res_siren | +0.90 | −1.39 | −1.36 | −3.16 | −2.37 | −2.41 |
| C | warm_siren | −0.28 (CI spans 0) | **−3.89** | +0.47 | −0.19 | −0.07 (CI spans 0) | +0.08 (CI spans 0) |

- **Session matters more than method.**
  - In A1, every temporal method gains 3–7 dB at 5 %.
  - In C, the residual methods lose at every budget above 5 % random.
  - In C, `warm_siren` at best ties biharmonic. At 5 % regular it loses 3.9 dB, because the 0-step prior is plain persistence on frames that change a lot.
- **By stratum:**
  - On NCC ≥ 0.97 pairs (21 pairs), `persist_bih` gains +6.05, +4.37, +2.51 and +0.39 dB at random 5 %, regular 5 %, random 10 % and regular 10 %.
  - On NCC 0.90–0.97 pairs (3 pairs) the gains are +2.22, +1.16, +0.31 and −0.73 dB, with wide CIs.
  - The benefit falls steeply as the frame-to-frame change grows.

### 4.3 Against `persist_bih` (INR claims), pooled

| method | region | ran 5 % | reg 5 % | ran 10 % | reg 10 % | ran 25 % | reg 25 % |
|---|---|---|---|---|---|---|---|
| res_siren | all | +0.84 [+0.56, +1.14] | −0.09 [−0.19, +0.02] | +0.57 [+0.36, +0.77] | −0.00 [−0.26, +0.25] | +0.88 [+0.69, +1.07] | +0.53 [+0.36, +0.73] |
| res_siren | edge | +0.41 [+0.12, +0.72] | −0.07 [−0.18, +0.04] | +0.25 [+0.04, +0.46] | +0.09 [−0.16, +0.37] | +0.84 [+0.65, +1.05] | +0.63 [+0.39, +0.90] |
| res_siren | changed | −0.22 [−0.39, −0.05] | −0.46 [−0.56, −0.35] | −0.30 [−0.51, −0.11] | −0.59 [−0.83, −0.37] | +0.46 [+0.29, +0.62] | +0.30 [+0.11, +0.50] |
| warm_siren | all | +0.15 [−0.32, +0.66] | −1.60 [−2.09, −1.11] | +0.70 [+0.36, +1.02] | +1.72 [+1.25, +2.15] | +3.05 [+2.75, +3.38] | +3.09 [+2.84, +3.39] |
| warm_siren | edge | −0.10 [−0.59, +0.42] | −1.03 [−1.44, −0.61] | +0.97 [+0.66, +1.30] | +1.56 [+1.15, +1.93] | +2.95 [+2.58, +3.31] | +2.80 [+2.51, +3.10] |
| warm_siren | changed | −0.99 [−1.64, −0.32] | −1.95 [−2.79, −1.07] | +1.81 [+1.50, +2.14] | +2.88 [+2.41, +3.34] | +3.54 [+3.24, +3.88] | +3.44 [+3.08, +3.85] |

- **Changed pixels:** `res_siren` loses to `persist_bih` here at 5 and 10 %. It interpolates the residual no better than biharmonic does.
- **Why `warm_siren` behaves differently:** it is not constrained to P_al + residual. Fine-tuning lets it depart from the prior where the measured rows disagree. That is why it wins on changed pixels from 10 % up, and why at 25 % it beats biharmonic while every residual method loses.

### 4.4 Figures (`results/E02/E02_full_20261216-043530/figures/`)
- `fig1` PSNR vs budget per region (S1, upper bound).
- `fig2` representative pair.
- `fig3` best and worst `res_siren` − `persist_bih` cases.
- `fig4` changed region.
- `fig5` chain.
- `fig6` H6 scatter.
- `fig7` generalisation curves.
- `fig9` cost vs accuracy.

The uncurated figure (fig8) and the C/D figures are in the pilot22 run folder. Two cosmetic defects:
- In `fig5`, the legend overlaps some lines in the random panel.
- `fig9` plots median absolute PSNR, which is not paired. Use the paired tables to compare methods.

## 5. E01b and generalisation curves: what limits single-frame SIREN
**E01b:** the global schedule applied to E01's own 16 eval-window frames and saved masks, orig arm. The table gives the median paired Δ against E01's numbers for the same (frame, mask, method), valid region.

| method | 5 % ran / reg | 10 % ran / reg | 25 % ran / reg |
|---|---|---|---|
| siren_aniso | +0.01 / +0.15 | +0.21 / +0.33 | +0.08 / −0.09 |
| siren (isotropic) | — | +0.29 / +0.67 | — |
| biharmonic (reproducibility) | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |

- **Biharmonic reproduces E01 exactly:** max |Δ| = 0 over 96 (frame, budget, mask) cases.
- **The global schedule moves median SIREN performance by at most +0.67 dB.**
  - The per-frame range is wide (−4.4 to +5.5 dB): E01's per-image stopping sometimes failed badly, and sometimes the global setting is wrong for a frame.
- **`siren_global` still does not beat biharmonic in S1:**
  - −0.88 to −0.33 dB at 5–10 % random and at 5 % regular;
  - +0.15 to +0.44 dB at 10 % regular and at 25 %.
- **Conclusion (R1):** E01's deficit was mainly a limit of the representation at these budgets, not of the stopping rule. A single-frame SIREN roughly ties biharmonic.

**Generalisation curves** (tune pairs, valid region):
- Missing-pixel PSNR peaks between 100 and 1600 steps.
- Training on to 3000 steps loses 0.2–2.3 dB, for example −1.74 dB for `siren_global` at ω₀ 10 and 10 %, and −2.07 dB at 25 %.
- So the network keeps fitting the measured rows while getting worse in between, which is overfitting along y.
- The `warm_siren` fine-tune peaks early (0–100 steps) and loses 1.1–3.5 dB by 1000 steps.

## 6. S2 at matched effective budget
**Setup:** 4 chains of 10 frames: A1 starts 26 and 33 (overlapping by 3 frames), A3 starts 92 and 204. f = 10 %, f_eff = (1 + 9 × 0.10)/10 = 19 %.

The table gives the mean ΔPSNR over sparse frames, [95 % CI over chain × mask units], and the fraction of frames won.

| method | vs biharmonic (reg) | vs biharmonic (ran) | vs biharmonic@f_eff (reg) | vs biharmonic@f_eff (ran) |
|---|---|---|---|---|
| persist_bih | −1.31 [−2.36, −0.22] | +0.94 [+0.06, +1.81] | −4.54 [−5.48, −3.75], 0 % | −2.56 [−3.77, −1.44], 10 % |
| res_siren | −2.02 [−3.42, −0.69] | +1.44 [+0.37, +2.52] | −5.26 [−6.60, −3.99], 0 % | −2.06 [−3.41, −0.89], 22 % |
| siren_global | +0.39 [+0.06, +0.78] | −0.39 [−0.62, −0.12] | −2.84 [−3.33, −2.22], 0 % | −3.89 [−4.78, −2.99], 10 % |
| **warm_siren** | **+0.93** [+0.21, +1.47] | **+1.86** [+1.44, +2.22] | **−2.30** [−3.11, −1.49], 0 % | **−1.64** [−2.65, −0.71], 31 % |

- **Static regular grid:**
  - `persist_bih` and `res_siren` lose about 1.5 and 2.7 dB over the chain.
  - This happens because errors in the same unmeasured rows accumulate in P (fig5).
  - `warm_siren` and `siren_global` stay flat.
- **Random masks:** new rows every frame refresh the prior, so the temporal methods gain more. This points directly at E03's shifted grids.
- **Matched-budget comparator:** biharmonic using the same total rows spread evenly (19 % per frame) beats every method on almost every frame.
- **The gate never fired in S2.**

## 7. Runtime (one V100S, uncontended, single process)

| item | seconds |
|---|---|
| warm_siren base fit (2000 steps, fixed) | 13.4 |
| warm_siren fine-tune at 10 % (100 steps) / at 25 % | 0.16 / 0.21 |
| warm_siren at 5 % (0 steps) | 0.00 |
| warm_siren S1 per pair (base + fine-tune) | 13.6 |
| **warm_siren S2 amortised** per sparse frame: (base + Σ fine-tunes)/9 | **1.65** |
| res_siren per frame at 5 / 10 / 25 % | 0.24 / 0.32 / 1.32 |
| siren_global per frame at 5 / 10 / 25 % | 0.64 / 0.79 / 1.01 |
| classical methods (CPU) | < 0.1 |

- **Fine-tuning alone is cheaper than a full `res_siren` fit** (0.16 vs 0.32 s), but the 13.4 s base fit dominates.
- **Break-even:** amortisation would need about 84 sparse frames per keyframe, from 13.4 / (0.32 − 0.16).
- **The base-fit length was fixed at 2000 steps, not tuned.** The base fit reaches a median PSNR of 39.1 dB against P; this is the ceiling on the warm start. A shorter base fit is an obvious cost lever but was not tested.

## 8. Uncurated sensitivity and gate (pilot v2.2, 10 % regular seed 0, classical)

| category | n | gate fired | persist_bih − biharmonic, valid (median; clean arm) |
|---|---|---|---|
| curated | 281 | 0 (0.00 %) | A1 +0.98, A3 −1.21, C −2.40 |
| skipped frame | 65 | 0 | A1 −1.27, A3 −2.03, C −1.59 |
| scene cut | 10 | **10** | ungated −0.26 (A3), −1.49 (C); gated 0.00 |

- **Curated pairs:** across all 281, at 10 % regular, `persist_bih` beats biharmonic only in A1. This agrees with §4.2.
- **Skipped frames:** two-interval gaps always hurt, and the gate does not catch them (R²_obs median 0.92).
- **Scene cuts:** the gate catches all 10, so the gated method falls back to biharmonic.
- **Eval pairs (§4):** the gate fired 0 of 324 times. R²_obs had a median of 0.94–0.98 in A1 and A3 and 0.64 in C, with a minimum of 0.29 (C).
- **Post hoc thresholds** (0.10 / 0.40, never used): firing rates of 0 % and 1 %.
- **Conclusion:** the gate works as a scene-cut detector. It is not a detector of "prior slightly worse than spatial", which is the failure that actually costs dB in C and in skipped frames.

## 9. Verdicts on H1–H6

| ID | Verdict | Evidence |
|---|---|---|
| H1 | **Partly supported** | Pooled `persist_bih` beats biharmonic at 5 % (+3.74 / +2.29) and 10 % random (+1.01), but loses at 10 % regular (−0.62 [−0.94, −0.26]). Holds in A1 at every 5–10 % condition. Fails in C. |
| H2 | **Supported** | The gain shrinks with budget in every session. It reverses at 25 % pooled (−1.48 / −2.30), and already at 10 % for regular masks in A3 and C. |
| H3 | **Not supported** | `res_siren` vs `persist_bih`: all pixels never worse than −0.09 dB, so the 0.3 dB margin is met. Edge: better in 4 of 6 conditions with CI > 0. **Changed: worse at 5 and 10 %** (−0.22 to −0.59, all CIs < 0); better only at 25 %, where both lose to biharmonic. |
| H4 | **Not supported on cost** (accuracy exceeded) | In S2, `warm_siren` is above `res_siren` by +0.42 dB (random) and +2.95 dB (regular). These are differences of means against the same biharmonic reference; no CI was computed. In S1 at 10 % it is +0.13 / +1.72 dB above. But the amortised cost of 1.65 s per frame is about 5× that of `res_siren` (0.32 s), not lower. |
| H5 | **Rejected** | The best temporal method (`warm_siren`) loses to biharmonic@f_eff by −2.30 [−3.11, −1.49] (regular) and −1.64 [−2.65, −0.71] (random). Every temporal method loses. |
| H6 | **Supported pooled only** | Spearman ρ: pooled 0.79 (`persist_bih`) and 0.78 (`res_siren`). Within session it is mostly below 0.5: A1 0.42 / 0.10, A3 0.53 / 0.57, C 0.23 / 0.26. The pooled ρ is driven by differences between sessions and budgets. |
| E01b | Small change | The global schedule changes SIREN by ≤ +0.67 dB in the median and leaves biharmonic unchanged, so E01's deficit is mainly a representation limit. |

- **H6 caveat for E05:** an alarm based only on residual RMS will rank sessions, not frames within a session.

## 10. Diagnostics C, D, E, and the E01 re-score

### C — border sensitivity (§11.3; pilot v2.2, 10 %, 6 tune pairs × 2 patterns, plus 356 uncurated pairs)
Median paired Δ (clean − orig, valid region):

| method | Δ |
|---|---|
| biharmonic | 0.00 |
| persist_bih | −0.00 |
| siren_global | +0.00 |
| res_siren | −0.01 |
| warm_siren | **−0.12** |
| uncurated biharmonic, persist_bih, persist_bih_g | 0.00 each |

- **Rankings against biharmonic** were unchanged in both readings (which side of biharmonic, and full order).
- **Decision:** `warm_siren` exceeded 0.1 dB, so under the pre-registered rule **every method uses clean inputs** in the full run.
- **Effect:** effective measured rows fell by one only when row 0 was in the mask (1 of 12 configurations; 20 → 19 rows).
- **Not tuning:** this was a pre-registered consequence, not a choice. It does not affect any conclusion.

### D — corner maximum (documentation, §11.4; dev frames)

| session | frames | corner = frame max | valid max (median) | p1–p99 range (median) |
|---|---|---|---|---|
| A1 | 43 | 43/43 | 0.53 | 0.43 |
| A3 | 270 | 270/270 | 0.59 | 0.49 |
| C | 46 | 0/46 | 1.00 | 0.79 |

- **In group A**, the min–max stretch is set by the single corner pixel. The real image content therefore occupies only about half of [0,1].
- **Correlation of range with biharmonic's absolute PSNR:** pooled Pearson −0.53; A1 −0.54, A3 −0.14, C −0.07.
- **Absolute PSNR is not comparable across frames or sessions with different ranges.** For example, C's lower absolute PSNR partly reflects its larger range.
- **Paired ΔPSNR is the primary statistic.**
- The secondary column `psnr_rng_all` (R = reference p1–p99 range, evaluation only) is in `summary.csv`. The [0,1] scale and R = 1 are unchanged.

### E — gate recheck (§11.5)
- **Result:** with the border-excluded alignment, the gate flagged 10/10 scene cuts and 0/281 curated pairs. This passes (the criteria were ≥ 9/10 and ≤ 1 %).
- **Same as before:** the result is identical to the gate under the old alignment.
- **Thresholds** were not re-tuned.

### E01 re-score (§11.1 A4)
- **Scope:** E01's saved seed-0 reconstructions, re-scored on the valid region. No model was refitted.
- **Paired Δ against linear** changes by at most 0.38 dB. No sign and no conclusion of E01 changes.
- **Absolute medians** rise by up to 2.4 dB.
- **Random seed 1** was never saved, so it stays all-pixel.

## 11. Limitations
1. **S1 is an upper bound:** the previous frame is fully measured. S2 is the realistic setting, and there the temporal prior loses at matched budget.
2. **Small sample:** three sessions of two preparations (A1 and A3 share one). Only 3 eval pairs fall in NCC 0.90–0.97 and none in 0.60–0.90. In C the frame interval is unknown.
3. **Grid edge:** ω₀ = 5, the grid minimum, was chosen for `res_siren` at every budget, for `siren_global` at 5 % and for `siren_iso`. Lower ω₀ might do better. Following §11.2, the grid was not extended.
4. **The `warm_siren` base fit (2000 steps) was not tuned.** Its cost dominates H4.
5. **A1 chain overlap:** the two A1 chains share 3 frames, because only starts 26–33 were eligible. The S2 CIs come from 4 (regular) or 8 (random) chain × mask units, so they are coarse.
6. **Tuning asymmetry:** the INR schedules were tuned on dev tune pairs; the classical methods have nothing to tune.
7. **Changed region:** it is defined using all rows of I, for evaluation only. With small n per session, the block bootstrap within session is approximate.
8. **Random seed 1 of E01** could not be re-scored on the valid region.
9. **Test data:** one A4 test frame is known, from the reviewer's deviation, to be truncated (191 constant bottom rows). Under §11.7 no exclusion rule is added, and E06 will evaluate it as is.

## 12. Deviations (all logged in PROGRESS.md)
1. **A1 chain overlap:** the second A1 chain overlaps the first by 3 frames (eligible starts are only 26–33).
2. **E01b arms:** E01b ran on orig inputs, as E01 did, so the comparison stays exactly paired. The clean arm is reported as well.
3. **Where uncurated, D and E come from:** these were taken from pilot v2.2 rather than repeated, because they do not depend on the schedule.
4. **C ranking:** the C rule's ranking criterion was evaluated two ways (side of biharmonic and full order). Both were unchanged.
5. **Clean-arm padding:** the clean arm pads output row 0 and column 0 from row 1 and column 1, outside the valid region.
6. **Schedule tie-break:** after "fewer steps", the smaller ω₀ wins.
7. **Failed first launch:** `E02_full_20261216-042351` failed through my own launch error (missing `--run-id`; the CPU wrapper swallowed the exit code). It is recorded in the registry. The wrapper was fixed, and the run was relaunched under a new ID with an unchanged plan.
8. **Reviewer's deviation:** the Mac reviewer computed border statistics on test files. It is recorded in PROGRESS as written. No further test inspection and no exclusion rule follow from it.

## 13. Recommendation (E03 or a change of course)
The decision belongs to Keshav. E03 has not been started.

1. **The keyframe-plus-sparse design is the wrong way to spend rows (H5).**
   - At equal total rows, spreading them evenly beats every keyframe method by 1.6 dB or more.
   - Any E03 comparison must therefore be made at the same rows per frame, with no full keyframe.
   - Its main comparator should be per-frame biharmonic at that budget, alongside space-time classical interpolation.
2. **Shifted grids are well motivated.** Random masks, which refresh the rows each frame, gave the temporal methods about 1 dB more in S2 than the static grid. On a static grid, the residual methods also drift downward over the chain. E03's shifted-grid question addresses exactly this.
3. **For the INR arm, carry forward `warm_siren`, not `res_siren`.**
   - `warm_siren` was the only method that beat biharmonic at 10 and 25 % in S1 and the best temporal method in S2.
   - `res_siren` added little over `persist_bih` and lost on changed pixels.
   - A space-time f(x, y, t) INR is the natural extension of warm-starting.
   - It should be judged against shifted-grid biharmonic and space-time classical interpolation, under a 0.3 dB practical-relevance margin.
4. **Keep E03 to a small pilot**, as the roadmap says, because the evidence so far does not favour INRs:
   - single-frame SIREN only ties biharmonic;
   - the only INR win depends on a temporal prior that loses at matched budget.
   - If the pilot shows no gain over shifted-grid classical interpolation, the defensible course is to drop INRs from reconstruction. The effort would then go to E04 and E05 (uncertainty and adaptive scanning), with biharmonic or `persist_bih` as the reconstruction engine.
5. **For E05:** the gate is a good scene-cut detector. Residual RMS ranks errors only between sessions (H6), so a within-session alarm needs a better signal.
