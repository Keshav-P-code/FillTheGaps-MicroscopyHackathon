# E02 — Temporal reconstruction: does the previous frame help, and can a residual INR exploit it?

**Status: v2.2, 2026-12-16. v2 (pilot approved with review points R1–R7, answered in §0) is amended by §11: amendments A and B (v2.1) and addendum v2.2 (C, D, E and revised go criteria), all approved by Keshav after the pilot review (`reports/E02_PILOT_REVIEW.md`). The full run launches automatically only if every §11.6 go criterion holds.** This protocol is pre-registered: log any deviation in `reports/PROGRESS.md` with its reason. The v1 draft is kept as `reports/E02_PROTOCOL_v1_draft.md`.

Builds on E01 (`results/E01_REPORT.md`, run `E01_full_20261215-211702`). Everything not stated here follows `reports/E01_PROTOCOL.md`: data loading, [0,1] scale, mask construction, regions, metrics, the leakage interface and test, and output layout.

**Priorities, per Keshav:**
1. Does a residual INR add value beyond classical residual reconstruction (H3)?
2. Can warm-starting reduce computational cost (H4)?

Everything else is supporting or control work and is cut first if compute is short.

## 0. Review points and how v2 responds
| # | Review point | Assessment | Change in v2 |
|---|---|---|---|
| R1 | The E01 loss curves show poor generalisation between measured rows, not necessarily undertraining. | **Agreed. v1 over-attributed SIREN's E01 deficit to the stopping rule.** In E01, internal-validation MSE was flat from about step 100 while training MSE kept falling. More steps improved the fit to measured rows but not the prediction of held-out rows, which points to the network's inductive bias between rows. A better stopping rule can only fix the part of the deficit that comes from stopping at a bad point. | E01b is reframed as a measurement with no expected direction (§1). The schedule's checkpoint curves on tune pairs are a reported result in their own right: missing-pixel PSNR vs steps shows directly whether longer training helps, plateaus or hurts (§6). The report may not attribute the deficit to the stopping rule unless E01b shows it. |
| R2 | Run E01b on identical E01 images and masks, and include isotropic SIREN if feasible. | **Agreed.** Using the same images and saved masks gives an exact paired comparison with E01's numbers. One constraint: the schedule is tuned on E02 tune pairs, and some E01 frames lie in that time window. | E01b uses the E01 frames outside the tune window plus a 3-frame buffer (16 frames: A1 5, A3 6, C 5) with the saved E01 masks (§5.3). `siren_aniso` at 5/10/25 %. Isotropic `siren` at 10 % only, as a cost-limited addition with the first-cut position in the reduction order. |
| R3 | Find a sensible fallback when the fitted scale is negative or the alignment is unreliable, without using hidden pixels. | **Agreed. v1 had no fallback** and just used the fit. | Robust fit (one outlier-trimmed refit), a gate fixed a priori on observable quantities only, and a fallback to the method's own spatial counterpart. Gated and ungated results are both reported, together with the gate firing rate (§4). |
| R4 | Handle the change of target normalisation between consecutive frames in warm-start, and report initial, fine-tune and amortised cost separately. | **Agreed, and v1 had a real bug.** v1 standardised P_al with the current frame's statistics, but P_al depends on the current mask, so the "cached" base fit could not be reused across budgets or patterns, nor along a chain. | The base network represents P in P's own units. The alignment and the change of normalisation are applied exactly as an affine map on the last layer, with a unit test that the remapped network reproduces P_al before fine-tuning. Three costs are reported (§5.2). |
| R5 | Keep S1 and S2 distinct; report effective budgets that include keyframes. | **Agreed. v2 also strengthens it:** a fair comparison for the chain is a single-frame method given the same total number of rows. | S1 is labelled an upper bound in every table and figure. S2 adds `biharmonic@f_eff`, biharmonic at the chain's effective budget on every frame (§3). |
| R6 | Document scene-cut exclusions; curated pairs are not representative of all temporal changes. | **Agreed.** | A mandatory exclusions table, plus an **uncurated sensitivity run** of the classical methods on all consecutive dev pairs, including scene cuts and skipped-frame gaps. It is cheap (CPU) and also tests whether the gate catches real scene cuts (§2, §6). |
| R7 | Keep gradients as a possible acquisition-policy ablation; their redundancy with uncertainty is not established. | **Agreed.** It does not affect E02 (no acquisition here). | Roadmap E05 now lists a gradient-only arm alongside uncertainty-only and the mixture. The gradient must come from the current reconstruction, never the reference. |

**My own additional change (v2):** a matched-total-budget comparator for S2 (see R5). Without it, a temporal chain gets more rows in total than the single-frame method it is compared against, which favours the temporal method.

## 1. Questions and hypotheses
**Q1.** With the previous frame available, how much better can we reconstruct the missing rows than with the best single-frame method (biharmonic)? At which budgets?
**Q2 (priority).** Does an INR exploit the temporal prior better than classical residual interpolation, by fitting the residual or by warm-starting, and does warm-starting save compute?
**Q3.** Does the gain survive in a realistic chain, at a matched total budget?

| ID | Hypothesis (falsifiable) |
|---|---|
| H1 | Aligned previous frame + biharmonic residual beats biharmonic on all missing pixels at 5 % and 10 % rows (S1). |
| H2 | The temporal gain shrinks with budget and may reverse by 25 % (audit pilot crossover at about 25 %). |
| H3 (priority) | Residual SIREN beats the best classical residual method on **edge** and **changed** pixels, losing no more than 0.3 dB on all pixels. |
| H4 (priority) | Warm-started SIREN is within 0.3 dB (all pixels) of residual SIREN at lower **amortised** compute (S2). |
| H5 | In a 10-frame causal chain at 10 % rows, the best temporal method beats biharmonic at the **same effective budget** (`biharmonic@f_eff`) on the chain's sparse frames. |
| H6 (diagnostic) | The residual RMS on measured rows (observable) is rank-correlated with the method's missing-pixel error across pairs, Spearman ρ ≥ 0.5. This motivates the E05 alarm. |
| E01b (control, no expected direction) | On identical E01 frames and masks, how much does the global schedule change `siren_aniso` (and isotropic `siren` at 10 %) relative to E01? A small change would mean the E01 deficit is mainly a generalisation limit of the representation, not the stopping rule (R1). |

The 0.3 dB margins in H3 and H4 are a judgement of practical relevance, fixed now.

## 2. Data, pairs and strata (dev split only)
- A **pair** is (previous frame P, current frame I) from the same session, consecutive in acquisition order.
- **A1 and A3** (timestamped): curated pairs require Δt = one acquisition interval (≤ 10 min; nominal 8.3 min). The 65 skipped-frame pairs (Δt 16.7–33.3 min) are excluded from the curated set but included in the uncurated sensitivity run.
- **Scene cuts:** a curated pair is excluded if the full-frame NCC (64×64 thumbnails) is < 0.6. This curation uses full reference frames and applies equally to every method. In deployment a scene cut has to be detected from measured rows: that is the gate (§4) and later the E05 alarm.
- **Change strata (evaluation only):** NCC [0.6, 0.9), [0.9, 0.97), ≥ 0.97. Results are reported per stratum.
- **C:** index-consecutive pairs only (40 pairs; indices 5, 16, 21, 25 and 41 are missing). The frame interval is **unknown** and the change per step is larger (median NCC 0.84), so C is its own stratum, "interval unverified". The scene-cut rule is the same.
- **Tune vs eval (disjoint, separated in time):**
  - Tune pool: pairs whose current frame lies in the **first 25 %** of the session's frame order.
  - Eval pool: pairs whose current frame is at least 3 frames after the end of the tune window.
  - Select **4 tune pairs and 12 eval pairs per session** (A1, A3, C), evenly spaced.
- **Mandatory exclusions table** in the report: per session, the number of consecutive pairs, excluded for skipped frames, excluded as scene cuts (with their NCC values), and the number per stratum.
- **Representativeness statement (R6):** the curated pairs are single-interval pairs without scene cuts, from three sessions of two cell preparations. Conclusions apply to that regime. The uncurated run (§6) shows what happens outside it.
- Write `results/E02/<run>/pairs_manifest.csv` (pair id, session, P, I, Δt, NCC, stratum, tune/eval/uncurated, exclusion reason).
- **Never load calibration or test files.** The E01 split guard stays on.

## 3. Settings
- **S1, "full previous frame"** (main analysis; **an upper bound**, labelled as such in every table and figure). P is the fully measured previous frame.
- **S2, "causal chain"** (realism).
  - One full keyframe, then 9 sparse frames. Each is reconstructed with **the method's own previous reconstruction** as P (for `warm_siren`, its previous fine-tuned network).
  - Regular masks keep the same rows every frame (static grid; shifting the grid is E03). Random masks draw new rows each frame.
  - **Effective budget** including the keyframe: f_eff = (1 + 9f)/10; at f = 10 % this is 19 %. Every S2 table states both f and f_eff.
  - **Matched comparator `biharmonic@f_eff`:** biharmonic on every chain frame at n = max(2, round(f_eff·H)) rows (same pattern rule and seed scheme), so both arms use the same total number of rows over the chain. Plain biharmonic at f is also reported.
  - 2 chains per A session (A1, A3), from eval-pool frames. C is excluded (interval unverified).
- **Budgets:** S1 5 %, 10 %, 25 %. S2 10 %.
- **Patterns:** regular and random. **Mask seeds:** regular {0}, random {0, 1}. Masks are generated with E01's stable crc32 rule and saved; every method reads the same files.

## 4. Intensity alignment, gate and fallback (R3)
Every frame is min–max stretched, so P must be mapped onto I's intensity scale. Only I's measured rows are used.
1. **Fit:** least squares I[obs] ≈ a·P[obs] + b. Then **one robust refit**: drop measured pixels with |residual| > 3 × 1.4826 × MAD of the residuals (cells that moved), and refit on the rest. P_al = a·P + b.
2. **Gate (fixed a priori, not tuned):** the alignment is *unreliable* if a ≤ 0 **or** R²_obs < 0.25, where R²_obs is the fraction of variance of I[obs] explained by P_al[obs] over **all** measured pixels.
3. **Fallback:** when the gate fires, each temporal method returns its **own spatial counterpart**:
   - `persist`, `persist_lin`, `persist_bih` → `biharmonic`
   - `res_siren`, `warm_siren` → `siren_global`

   Reasoning: an unreliable prior should not be used, and the best available single-frame method is the safe default. Two alternatives were rejected:
   - offset-only alignment (a = 1), because scale is exactly what the per-frame stretch changes;
   - a measured-row cross-validation selector, because with 10 rows at 5 % it is very noisy. It is logged as an idea for E05.
4. **Reporting:** results for both the ungated methods and the gated `*_g` variants, which are what a deployed system would use. Also the gate firing rate per session, stratum and budget, and the distributions of a and R²_obs. Because the gate only swaps in outputs that are computed anyway, gating adds no fits.
5. **Post hoc only:** a sensitivity table of the results under other thresholds (R²_obs 0.1 and 0.4), labelled post hoc. It is never used to change the pre-registered gate.

## 5. Methods
All methods receive only `obs_rows`, `obs_values`, H and P (S1: full previous frame; S2: previous reconstruction or model). The data-consistency paste-back of measured rows applies to all. **Extended leakage test:** replacing hidden rows of I with noise must leave every output unchanged, including the gate decision and the fitted alignment.

### 5.1 Method list
| # | Name | Definition |
|---|---|---|
| 1 | `linear` | E01 linear (anchor to E01) |
| 2 | `biharmonic` | E01 biharmonic, **the single-frame comparator to beat** |
| 3 | `persist` | P_al on missing rows |
| 4 | `persist_lin` | P_al + per-column linear interpolation of the residual R = I − P_al on measured rows |
| 5 | `persist_bih` | P_al + biharmonic inpainting of R. **The classical residual reference for the INR claims.** |
| 6 | `siren_global` | Spatial `siren_aniso` (E01 architecture, y scaled by n/H) with the global schedule |
| 7 | `res_siren` | `siren_aniso` fitted to R on measured rows; recon = P_al + R̂ |
| 8 | `warm_siren` | Base network for P, remapped to the current frame (§5.2), then fine-tuned on I's measured rows |
| 3g–8g | `*_g` | Gated versions of 3–5, 7 and 8 (§4) |

Common SIREN settings (6–8): 3 × 256, Sitzmann init, Adam lr 1e-4, full batch, init seed 0. Targets are standardised from measured values only. For `res_siren`: the mean and std of R on measured rows, with std floored at 1e-3. No ensembles (they are E04). Only the anisotropic variant is used for the temporal INRs; isotropic SIREN appears only in E01b.

### 5.2 Warm-start normalisation and cost (R4)
- **Base network g_P:** fitted to P in **P's own standardised units**, u_P = (P − μ_P)/σ_P, where μ_P and σ_P are statistics of the fully known P (S1) or of the previous reconstruction (S2). 2000 steps, fixed, not tuned. Because the input y-scaling n/H depends on the budget, the base fit is cached per (P, budget) and is independent of the current frame's mask and pattern.
- **Exact remap to the current frame:** standardise the current target with its measured-row statistics, z = (I − μ_I)/σ_I. With the alignment I ≈ a·P + b, the prior in z-units is
  z_prior = s·g_P + t, with s = a·σ_P/σ_I and t = (a·μ_P + b − μ_I)/σ_I.
  This is applied exactly by scaling the last linear layer's weights and bias by s and adding t to its bias.
- **Unit test:** before fine-tuning, the remapped network's output de-standardised with (μ_I, σ_I) equals a·P̂ + b on all pixels to within 1e-5 on the [0,1] scale, where P̂ = μ_P + σ_P·g_P is the base network's own rendering of P. Passing it proves the normalisation handling is correct. Separately, log the base fit's PSNR against P: the warm start can be no better than this.
- **S2:** the previous frame's fine-tuned network is the next base. Its output units are the previous frame's z-units, so the same remap is applied with the previous frame's (μ, σ) and the alignment fitted between the previous reconstruction and the current measured rows.
- If the gate fires, `warm_siren` is still run and reported ungated; `warm_siren_g` returns `siren_global`.
- **Costs (seconds and steps):**
  1. *initial* — base fit;
  2. *fine-tune* — per frame;
  3. *amortised* per sparse frame in S2 — (base fit of the keyframe + Σ fine-tunes)/9;
  4. S1 per pair — base + fine-tune, and fine-tune only.

  They are compared with `res_siren` and `siren_global`, which need a full fit every frame. The H4 cost comparison uses the amortised cost.

### 5.3 Global schedule (replaces E01's per-image holdout) and E01b
- Per method (6, 7, 8) and budget, choose **one** setting:
  - `siren_global` and `res_siren`: ω₀ ∈ {10, 30} × steps ∈ {250, 500, 1000, 2000, 3000};
  - `warm_siren`: fine-tune steps ∈ {50, 100, 250, 500, 1000}, with ω₀ fixed to the base network's (the base fit uses the ω₀ chosen for `siren_global` at that budget).
- One training run per configuration records every step checkpoint, so selection costs no extra fits.
- **Criterion:** median PSNR on all missing pixels over the S1 **tune** pairs, regular and random pooled. Ties go to fewer steps.
- Write the choice to `results/E02/<run>/schedule.json` **before** any eval pair is fitted. Eval, S2 and E01b runs read it and must not change it.
- Why this is not leakage: one global setting is chosen on dev tune pairs, which is what the dev split is for; no per-image choice uses that image's hidden rows; tune and eval pairs are disjoint and separated in time. The classical methods have nothing to tune, an asymmetry in INR's favour that the report must state.
- **Edge of the grid:** if the chosen steps value is the grid maximum (3000) or ω₀ = 10 is chosen everywhere, report it as a limitation. **Do not extend the grid in E02.**
- **E01b (R1, R2):**
  - Frames: the E01 frames whose frame order lies outside the tune window + 3-frame buffer (16 frames: A1 orders 18–42, A3 77–269, C 19–45). Uses E01's **saved masks**: regular seed 0 and random seed 0.
  - `siren_aniso` at 5/10/25 % uses the global schedule of `siren_global`.
  - Isotropic `siren` at 10 % only, with its own schedule chosen on the tune pairs' current frames by the same rule (spatial only).
  - Report ΔPSNR against E01's own numbers for the same (frame, mask, method), plus `biharmonic` recomputed as a reproducibility check (it must match E01 exactly).

**Not in scope** (log as ideas, do not run): motion compensation or optical flow; multi-frame history; ensembles; adaptive row selection; a measured-row CV gate; schedule-grid extensions.

## 6. Evaluation
- E01 metrics and regions (background / interior / edge / high-gradient, Otsu on the reference, evaluation only), on missing pixels.
- **Changed** region (evaluation only): the top 10 % of |I − P_al*|, where P_al* is aligned with all rows of I.
- Paired ΔPSNR per pair against **biharmonic** (primary) and against **persist_bih** (for INR claims). Block bootstrap within session (blocks = `frame_order // 10`, 5000 resamples). Results per session, per stratum and pooled, for ungated and gated variants.
- **Generalisation curves (R1):** for SIREN methods on tune pairs, missing-pixel PSNR vs steps alongside the measured-row training MSE vs steps. Report the step of peak missing-pixel PSNR and the PSNR lost by running to 3000 steps.
- **H6:** per (pair, budget, pattern), ‖R[obs]‖ vs the missing-pixel RMSE of `persist_bih` and `res_siren`; Spearman ρ, pooled and per session.
- **S2:** PSNR vs chain position (1–9) per method, against `biharmonic` and `biharmonic@f_eff`, with f and f_eff stated.
- **Uncurated sensitivity (R6, classical only, CPU):**
  - Pairs: all consecutive dev pairs in A1, A3 and C, including skipped-frame gaps and scene cuts.
  - Settings: 10 % regular seed 0; `biharmonic`, `persist_bih` and `persist_bih_g`.
  - Report: ΔPSNR vs biharmonic by category (curated / skipped frame / scene cut) and the gate's firing rate per category. Firing on scene cuts is detection; firing on curated pairs is false alarms.
- Runtime per fit, uncontended where possible; record whether shards shared a GPU.

## 7. Compute
**Cap for the full E02: about 3 GPU-hours.** If the pilot-based estimate exceeds it, reduce in this order and log each step:
1. E01b isotropic SIREN dropped.
2. Random mask seeds → 1.
3. E01b frames → 3 per session.
4. Eval pairs → 8 per session.
5. SIREN methods dropped at 25 % (classical methods keep it).

Priority methods (`persist_bih`, `res_siren`, `warm_siren`, `biharmonic`) are never cut.

## 8. Outputs
- `results/E02/<run_id>/`:
  - config.json (with git commit)
  - pairs_manifest.csv, exclusions.csv, schedule.json, masks
  - alignment.csv (a, b, R²_obs, gate per pair, budget and mask)
  - metrics_per_pair.csv, summary.csv
  - paired_vs_biharmonic.csv, paired_vs_persist_bih.csv
  - checkpoint_curves.csv, e01b.csv, h6.csv, chain_metrics.csv, uncurated.csv
  - runtime.csv (initial / fine-tune / amortised for warm_siren)
  - figures/, report.json
- Figures:
  1. PSNR vs budget per region (S1, labelled upper bound).
  2. Representative pairs: P, I, measured rows, biharmonic, persist_bih, res_siren, warm_siren, |error|.
  3. Best and worst res_siren − persist_bih cases.
  4. Changed-region panel.
  5. S2 PSNR vs chain position, with biharmonic@f_eff.
  6. H6 scatter.
  7. Generalisation curves.
  8. Uncurated sensitivity by category, with gate firing.
  9. Cost: accuracy vs amortised seconds per frame.

## 9. Pilot (run first, then stop and report to Keshav)
**Scope:**
- 6 tune pairs (2 per session), 10 % rows, regular and random seed 0, all methods including gated variants, with the full checkpoint grid. The schedule chosen here is **provisional**, labelled as such, and not reused by the full run.
- One S2 chain of 4 frames (A3), including `biharmonic@f_eff`.
- E01b mini: 4 E01b frames at 10 % regular, `siren_aniso` and isotropic `siren`, using the provisional schedule.
- The full uncurated sensitivity run (CPU, cheap), in a separate CPU job.

**Checks:**
- The extended leakage test passes, including the gate and alignment.
- The warm-start remap unit test passes.
- Biharmonic reproduces E01 exactly on E01b frames.
- Alignment coefficients are sane, and the gate firing rate is reported.
- `persist` and `persist_bih` match the audit pilot's order of magnitude on A pairs.
- Checkpoint and generalisation curves exist.
- Uncontended seconds per fit: base, fine-tune and full fit.

**Pilot report:** save results, figures, implementation notes and interpretation under `results/E02/<pilot_run>/` and append to `reports/PROGRESS.md`. Include a compute estimate for the full run against the 3 GPU-hour cap, with any reductions needed under §7. Then **stop**: the full E02 run needs Keshav's go-ahead.

## 10. Final report (after the full run)
`reports/E02_REPORT.md` must answer:
1. What was implemented.
2. The formulation of each method, including alignment, gate and warm-start remap.
3. Pairs and masks, with the exclusions table and the representativeness statement.
4. Results against biharmonic and persist_bih, per session and stratum, gated and ungated.
5. E01b and the generalisation curves: what limits single-frame SIREN.
6. S2 at matched effective budget.
7. Runtime, including warm-start initial, fine-tune and amortised costs.
8. Uncurated sensitivity and gate behaviour.
9. Verdicts on H1–H6.
10. A recommendation for E03 or a change of course.

**Do not start E03.**

## 11. Amendments after the pilot (v2.1 and v2.2, 2026-12-16; approved by Keshav)
Source: `reports/E02_PILOT_REVIEW.md`, which reviews pilot `E02_pilot_20261216-023917`. Where §11 conflicts with §1–§10, §11 wins. §11.6 replaces the go rule in §9.

### 11.1 Amendment A — border artifacts (evaluation and alignment; v2.1)
Finding (dev frames):
- Pixel (0,0) is the global maximum (1.0) of every group-A frame.
- Column 0 is anomalous in every group.
- Row 0 is often anomalous.
- Row 0 is consistent between consecutive frames, so persistence copies the artifact while spatial methods have to extrapolate it.

Changes:
1. **Valid evaluation region.** All metrics, regions, the changed region and paired statistics are computed on missing pixels **excluding row 0 and column 0**. The rule is identical for every frame and method and is fixed before any further results. All-pixel numbers are kept as a secondary column.
2. **Alignment.** Row 0 and column 0 are excluded from the (a, b) fit and from R²_obs. This uses measured rows only. Gate thresholds are unchanged.
3. **Masks and methods unchanged.** Row 0 can still be measured and pasted back. The same saved masks are used.
4. **Re-score E01.** Use E01's saved seed-0 reconstructions under the valid region (CPU, no refits). Report whether any E01 conclusion changes. Seeds whose reconstructions were not saved stay all-pixel.
5. **Data audit.** Add a "Border artifacts" section to `reports/DATA_AUDIT.md`, crediting the review.

### 11.2 Amendment B — schedule grid (tune pairs only; v2.1)
1. **Steps** are selected from every 50-step checkpoint from 50 to 1000, plus 2000 and 3000. The `warm_siren` fine-tune grid is {0, 50, 100, …, 500, 1000}, where 0 is the remapped prior with no fine-tuning.
2. **ω₀ grid** becomes {5, 10, 30}. If ω₀ = 5 is chosen everywhere, report it as a limitation and do not extend the grid further.
3. **Selection** follows §5.3 (median, ties at 0.01 dB → fewer steps; frozen in schedule.json before eval), using the **valid-region** PSNR.

### 11.3 C — border sensitivity diagnostic (v2.2)
Three arms, with the same saved masks and the same provisional schedule:
1. **orig/orig:** original inputs, all-pixel evaluation.
2. **orig/valid:** original inputs, valid-region evaluation (A).
3. **clean/valid:** row 0 and column 0 removed from the **inputs**. They are treated as unmeasured: dropped from the fit, the alignment and the SIREN loss, including the warm-start base fit on P. Evaluation is valid-region. The input rule is fixed and never chosen per image. Report the effective row count.

Scope: the 6 pilot tune pairs × regular/random at 10 % (`biharmonic`, `persist_bih`, `siren_global`, `res_siren`, `warm_siren`; GPU), and the uncurated run (`biharmonic`, `persist_bih`, `persist_bih_g`; CPU).

**Decision rule (fixed in advance):**
- For each method, compare arm 3 with arm 2: the median paired ΔPSNR on the valid region, and the ranking of methods against biharmonic.
- If **every** method has |median Δ| ≤ 0.1 dB **and** the ranking is unchanged, the full run keeps the original inputs.
- Otherwise the full run uses clean inputs for **every** method. This is logged as a pre-registered consequence of C, not as tuning.

### 11.4 D — corner maximum (documentation only; v2.2)
For dev frames (A1, A3, C), report:
- the valid-region maximum and 1st–99th percentile range on [0,1], and their spread per session;
- the across-frame correlation between that range and biharmonic's absolute PSNR.

The report states that absolute PSNR is not comparable across frames with different ranges, and that paired ΔPSNR is the primary statistic. There is an optional secondary column, a valid-range PSNR with R = the reference's 1st–99th percentile range (evaluation only). The [0,1] scale and R = 1 are unchanged.

### 11.5 E — gate recheck (v2.2)
Re-run the uncurated gate statistics with the border-excluded alignment (A2).
- **Expected:** ≥ 9/10 scene cuts flagged, and ≤ 1 % of the 281 curated pairs flagged.
- If either fails, stop and report. Do not re-tune the thresholds.

### 11.6 Go criteria for the full run (replace §9's go rule and the v2.1 list)
After re-running the pilot with A–E under a new run ID, launch the full run without waiting for Keshav only if all of these hold:
1. All tests pass, including a valid-region test (row 0 and column 0 are ignored by every metric) and a clean-input test (in arm 3, changing row 0 or column 0 of the inputs leaves the output unchanged).
2. Biharmonic (arm 1) reproduces E01 exactly on the all-pixel metric.
3. The gate recheck (E) passes.
4. The chosen steps are not 3000. If ω₀ = 5 is at the grid edge everywhere, note it and continue.
5. The re-estimated full run is ≤ 3 GPU-h, with §7 reductions applied if not.
6. Before launch, PROGRESS.md records the pilot v2.2 tables, the C decision and its numbers, the D summary, the gate recheck and the reviewer's test-inspection deviation.

If any criterion fails, stop and report. The full run ends with `reports/E02_REPORT.md`, which also covers C, D and E. **Do not start E03.**

### 11.7 Test data (v2.2, K4/K5)
- No further inspection of test files (A4, E) before E06.
- No exclusion rule is added for the truncated A4 frame: any such rule would be motivated by having seen it. In E06 every test frame is evaluated as is, and a truncated frame is reported as a known data property.
