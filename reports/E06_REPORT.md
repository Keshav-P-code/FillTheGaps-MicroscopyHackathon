# E06 report: final evaluation on the test split (run once)

**Go:** Keshav, 2026-12-16 (explicit approval). **Run:** `results/E06/E06_20261216-205900` (Slurm job 25073822, 16 CPUs, 6 min). It was run **once**, with the command in `FREEZE.md` §7.

**Code:** identical to the frozen commit `a3b4236`. Every file the run imports (`src/`, `scripts/e06_run.py`, `scripts/e05_run.py`, `scripts/e04_common.py`) is unchanged; see deviation 1 for the recorded commit.

**Not changed, before or after the results:** method, settings, comparators and metrics.

**Summary:** `results/E06/E06_20261216-205900/summary/` (`tables.md`, CSVs, `summary.json`, figures).

**Data:**

| session | frames | size | rows at 5 / 10 / 25 % |
|---|---|---|---|
| A4 | 57 | 200 × 300 | 10 / 20 / 50 |
| E | 27 | 256 × 256 | 13 / 26 / 64 |

- Whole sessions, in frame order, with the online trust gate. Every frame is evaluated as is.
- **E is a transfer test.** It has a different frame size and setup, and is not in the calibration split.

**Policies:**
- P7 (frozen);
- primary comparators: P0 (regular static rows) and P2 (shifted rows);
- secondary comparators: P7stale and P7flip.

**Statistics:**
- Whole-frame valid-region PSNR, with measured pixels counted at error 0.
- Paired per-frame ΔPSNR with frame-block bootstrap CIs (blocks of 5).
- Pooled = frame-weighted over both sessions, with a session-stratified block bootstrap.

## 1. Primary result: P7 vs P0 and P2 (whole-frame ΔPSNR, dB [95 % CI])

| comparison | budget | A4 | E (transfer) | pooled | frames > 0 |
|---|---|---|---|---|---|
| **P7 − P0** | 5 % | −0.01 [−0.32, +0.27] | **+1.20** [+0.54, +1.84] | **+0.38** [+0.06, +0.68] | 60 % |
| **P7 − P0** | 10 % | +0.03 [−0.37, +0.35] | +0.99 [−0.23, +1.79] | +0.34 [−0.11, +0.70] | 70 % |
| **P7 − P0** | 25 % | **+0.51** [+0.21, +0.77] | +0.72 [−0.15, +1.56] | **+0.58** [+0.20, +0.90] | 85 % |
| P7 − P2 | 5 % | +0.15 [−0.26, +0.55] | +1.33 [+0.71, +1.99] | +0.53 [+0.17, +0.89] | 65 % |
| P7 − P2 | 10 % | +0.16 [−0.01, +0.32] | +0.76 [−0.43, +1.50] | +0.35 [−0.03, +0.64] | 75 % |
| P7 − P2 | 25 % | +0.68 [+0.48, +0.88] | +1.09 [+0.48, +1.71] | +0.81 [+0.58, +1.04] | 87 % |
| P2 − P0 | 5 % | −0.16 [−0.38, +0.03] | −0.14 [−0.26, −0.01] | −0.15 [−0.31, −0.02] | 38 % |
| P2 − P0 | 10 % | −0.13 [−0.43, +0.09] | +0.23 [+0.05, +0.37] | −0.02 [−0.21, +0.14] | 48 % |
| P2 − P0 | 25 % | −0.18 [−0.39, −0.03] | −0.37 [−0.80, −0.04] | −0.24 [−0.44, −0.08] | 42 % |

**Absolute whole-frame PSNR** (dB, 5 / 10 / 25 %):

| policy | A4 | E |
|---|---|---|
| P0 | 41.07 / 45.16 / 48.92 | 30.79 / 34.14 / 38.42 |
| P7 | 41.06 / 45.19 / 49.42 | 31.99 / 35.13 / 39.14 |

A4 is much easier than the dev A sessions (P0 at 10 %: 45.2 dB on A4 vs 36.3 dB on dev A).

**Reading:**
- **P7 shows no statistically significant deterioration relative to P0 in any evaluated session–budget combination (A4 at 5 %: −0.01 [−0.32, +0.27] dB).** No formal non-inferiority test was pre-registered or run. Pooled over the test split it is better at 5 % and 25 % (CIs above 0). At 10 % the CI includes 0.
- **The test gain is smaller than on dev.** Pooled it is +0.34 to +0.58 dB, against about +1 dB on dev A and +0.7 to +1.8 dB on A2/D.
- **On A4, P7 gains nothing at 5 and 10 %**, and +0.5 dB at 25 %.
- **On E**, a different setup, P7 gains +0.7 to +1.2 dB. The CI excludes 0 only at 5 %; E has 27 frames.
- **Shifted rows:** P2 generally did not improve on regular sampling; E at 10 % (+0.23 [+0.05, +0.37] dB) is a positive exception. Overall range −0.24 to +0.23 dB.
- **P7 is above P2 in every session and budget**, pooled +0.35 to +0.81 dB (CI includes 0 only at 10 %, and in A4 at 5–10 % and E at 10 %).

**Why A4 shows little whole-frame gain** (region ΔPSNR P7 − P0, A4, 5 / 10 / 25 %):
- interior +2.70 / +0.90 / +0.67;
- edge +2.76 / +1.86 / +1.27;
- high-gradient +1.22 / +0.81 / +0.82;
- background **−0.76 / −0.58 / +0.29**.

So P7 improves the cell substantially, but in A4 the flat background dominates the frame and loses at 5–10 % when rows are moved off it. Whole-frame PSNR, the pre-registered primary metric, weighs those two effects by area. E's regions are positive except the background at 25 % (−0.20). Full table: `summary/tables.md`.

**Missed-change rate** (changed components with mean |e| > τ = 0.0253), P0 → P7:

| session | 5 % | 10 % | 25 % |
|---|---|---|---|
| A4 | 0.243 → 0.211 | 0.095 → 0.076 | 0.008 → 0.006 |
| E | 0.600 → 0.559 | 0.403 → 0.350 | 0.169 → 0.097 |

P7 has the lowest or near-lowest rate in every cell.

**A4 frame 0086 sensitivity** (footnote): this is the frame with 191 constant rows, a data defect.
- It is the **last** A4 frame, so dropping its own row is an exact sensitivity analysis: no later policy decision depends on it.
- P7 loses −7.0 dB on it at 10 % and −4.0 dB at 25 %, against P0.
- Without it, P7 − P0 on A4 is −0.01 / **+0.16** / +0.59 dB and pooled +0.38 / **+0.43 [+0.01, +0.77]** / +0.63 dB.
- The conclusions do not change. Without this frame the 10 % pooled CI just excludes 0. That is reported as a sensitivity result only, not as the result.

## 2. Secondary result: controls (P7 − P7stale, P7 − P7flip)

| comparison | budget | A4 | E | pooled |
|---|---|---|---|---|
| P7 − P7stale | 5 % | +0.56 [+0.23, +0.89] | +0.63 [+0.09, +1.39] | +0.58 [+0.29, +0.91] |
| P7 − P7stale | 10 % | +0.09 [−0.04, +0.22] | +0.27 [−0.66, +1.02] | +0.15 [−0.11, +0.41] |
| P7 − P7stale | 25 % | +0.52 [+0.32, +0.71] | +0.66 [+0.13, +1.43] | +0.57 [+0.34, +0.84] |
| P7 − P7flip | 5 % | +1.10 [+0.49, +1.68] ⁱ | +2.16 [+1.00, +3.26] | +1.44 [+0.89, +1.97] ⁱ |
| P7 − P7flip | 10 % | +1.24 [+0.79, +1.71] ⁱ | +1.55 [+0.21, +2.68] | +1.34 [+0.82, +1.85] ⁱ |
| P7 − P7flip | 25 % | +1.12 [+0.84, +1.39] | +1.61 [+0.69, +2.59] | +1.28 [+0.92, +1.63] |
| P7stale − P0 | 5 / 10 / 25 % | −0.57 / −0.06 / −0.01 | +0.57 / +0.72 / +0.06 | −0.20 / +0.19 / +0.01 |
| P7flip − P0 | 5 / 10 / 25 % | −1.11 / −1.21 / −0.61 | −0.96 / −0.57 / −0.89 | −1.06 / −1.00 / −0.70 |

ⁱ = flip control inconclusive there (median TV < 0.15). The pooled flip rule requires both sessions to be conclusive.

**Flip diagnostics** (vs the P7 choice from the same history; median [5–95 %]):

| session | budget | TV | row overlap | conclusive? |
|---|---|---|---|---|
| A4 | 5 % | 0.120 [0.04, 0.17] | 0.20 | no |
| A4 | 10 % | 0.141 [0.05, 0.18] | 0.10 | no |
| A4 | 25 % | 0.157 [0.08, 0.20] | 0.30 | yes |
| E | 5 / 10 / 25 % | 0.237 / 0.246 / 0.264 | 0.00 / 0.12 / 0.27 | yes |

**Stale diagnostics:** median TV vs P7 is 0.09–0.11 on A4 and 0.03–0.05 on E. In E, the gate resets re-anchor the stale density twice.

**The pre-registered reading rules** (`results/E05/E05ctl_20261216-193718/reading_rules.json`) are applied per session, unchanged:
- **Static vs tracking:** the tracking claim stands on A4, on E and pooled.
  - P7 − P7stale is > 0.2 dB with CI > 0 at 5 % and 25 %, and ≤ 0.2 dB only at 10 % (2 of 3 budgets, the same clarification as on dev).
  - Under a strict "every budget" reading it would be "mixed", because 10 % fails in every session, as it did on dev.
  - **On A4 the static density alone does not help** (P7stale − P0 = −0.57 / −0.06 / −0.01 dB). All of P7's A4 gain at 25 % comes from updating the density as the cell drifts (`fig3_timeline_A4_10pct.png`).
  - This differs from dev A, where the static part was about 70–80 % of the gain.
- **Location vs shape and borders:**
  - **E:** conclusive at all three budgets, with P7 − P7flip = +2.16 / +1.55 / +1.61 dB (≥ 0.5 dB), so **the morphology claim stands on E.**
  - **A4:** conclusive only at 25 % (+1.12 dB), one budget, so the result is **inconclusive**. Pooled: also inconclusive.
  - P7flip is clearly worse than P0 on A4 (−0.6 to −1.2 dB). That is descriptive only; no claim rests on it.
- **No row-position claim is made for A1** (dev) or anywhere else the flip is inconclusive.

## 3. Uncertainty: UC conformal intervals (A2 + D quantiles, frozen)

Mean of the per-frame coverage of missing valid pixels:

| policy | session | budget | cov 0.5 | cov 0.9 (5th pct, min frame) | cov 0.95 | mean width 0.9 |
|---|---|---|---|---|---|---|
| P0 | A4 | 5 / 10 / 25 % | 0.60 / 0.55 / 0.50 | 0.943 / 0.934 / 0.916 (min 0.87) | 0.977 / 0.971 / 0.963 | 0.024 / 0.013 / 0.008 |
| P7 | A4 | 5 / 10 / 25 % | 0.58 / 0.56 / 0.51 | 0.928 / 0.932 / 0.924 (min 0.84) | 0.966 / 0.968 / 0.967 | 0.022 / 0.012 / 0.008 |
| P0 | E | 5 / 10 / 25 % | 0.62 / 0.60 / 0.57 | 0.963 / 0.952 / 0.937 (min 0.89) | 0.987 / 0.979 / 0.972 | 0.043 / 0.021 / 0.012 |
| P7 | E | 5 / 10 / 25 % | 0.65 / 0.63 / 0.60 | 0.967 / 0.957 / 0.948 (min 0.92) | 0.985 / 0.980 / 0.977 | 0.040 / 0.020 / 0.012 |

- **A4 (in-distribution check):** coverage at nominal 0.9 is 0.92–0.94, and 0.96–0.98 at 0.95. The intervals are **slightly conservative**. No per-frame coverage at 0.9 is below 0.84.
- **E (transfer test):** coverage is 0.94–0.97 at 0.9, and 0.57–0.65 at 0.5. The intervals **over-cover**: they are conservative and wider than needed on this unseen 256 × 256 setup. That is the safe direction, but it is not calibration. No recalibration was done. Coverage held on E, but nothing guarantees it on other setups.
- Coverage is about the same under every policy, including P7's non-uniform masks. The E04 limitations still apply: no pixel-level or conditional guarantee, and edges under-covered on dev. Test coverage was not broken down by region, because §6 did not specify that.

## 4. Gate, runtime and failure cases
- **Trust gate:** fired only on A4 frame 0086 (the constant-row defect) and on E frames 15 and 19 (abrupt scene changes, 1 − NCC = 0.94). It fired on the same frames for every policy. After each E reset, P7 used regular rows for one frame and then resumed.
- **Runtime:** median 1.0–1.6 s per frame for the M0 reconstruction and about 3–6 ms for the P7, P7stale or P7flip row choice. UC maps add up to about 3 s (CPU).
- **Failure cases** (`failure_cases/`, built from the saved masks after the run; analysis only):
  1. **E frame 32 at 10 %: P7 − P0 = −8.8 dB**, the largest single-frame loss. It occurs only at that budget; at 5 % and 25 % P7 is +0.4 / +0.5 dB on the same frame.
     - **Cause:** E frame 32 contains a **burned-in scale bar** (a bright horizontal line, bottom left), which is an image annotation, not topography. At 10 % one of P7's rows passes through it. The biharmonic fill spreads those bright values into a large blob (`E06_failure_E_k25_f0.10.png`); P0's rows happen to miss the bar.
     - This is a data artefact that any row sampler can hit. Nothing was masked or changed after seeing it.
     - It is the main reason the E 10 % CI for P7 − P0 reaches below 0. In a pipeline for real use, annotation overlays must be removed before scanning or evaluation.
  2. **E frame 15, an abrupt scene change:** P7 placed rows from the previous scene's density, losing −1.6 / +0.7 / −6.1 dB at 5 / 10 / 25 %. The gate fires after this frame is acquired; a causal policy cannot avoid this one-frame cost.
  3. **A4 frame 0086 (data defect):** −7.0 dB at 10 %.

## 5. Conclusion
- **On unseen test data, the frozen pipeline helps less than on dev.**
  - Morphology-informed adaptive row placement (P7) shows no statistically significant deterioration relative to P0 in any evaluated session–budget combination (A4 at 5 %: −0.01 [−0.32, +0.27] dB). This is not a formal non-inferiority claim; none was pre-registered or tested.
  - Pooled gain: +0.38 / +0.34 / +0.58 dB at 5 / 10 / 25 % (CIs > 0 at 5 % and 25 %).
  - It is clearly positive on E (+0.7 to +1.2 dB) and only +0.5 dB on A4 at 25 %, with nothing at 5–10 %.
  - The dev result of about +1 dB **did not fully transfer.** The test effect is about one-third to one-half of the dev effect.
- **What the gain comes from on test:** tracking matters more than on dev.
  - On A4 a fixed frame-0 density gives nothing, and P7 − P7stale ≈ +0.5 dB at 5 and 25 %.
  - The location claim is supported on E (P7 − P7flip +1.6 to +2.2 dB) and inconclusive on A4.
- **Regions vs the whole frame:** P7 consistently improves the cell interior, edges and high-gradient regions (+0.7 to +2.8 dB on A4). On A4 that is partly paid for in the flat background. Whole-frame PSNR is the pre-registered primary metric and is the one reported.
- **Uncertainty:** the UC conformal intervals are slightly conservative on A4 (0.92–0.94 at 0.9) and more conservative on E (0.94–0.97), the transfer test.
- **Data artefact found on test:** at least E frame 32 carries a burned-in scale bar; I did not check the other E frames, to keep the test analysis minimal. When a measured row crosses it, the reconstruction fails badly (−8.8 dB on one frame). Such overlays were not handled anywhere in the pipeline.
- **Not supported:** a general benefit of shifted rows. P2 generally did not improve on regular sampling; E at 10 % (+0.23 [+0.05, +0.37] dB) is a positive exception. "Fewer rows needed" is not re-estimated on test and is not claimed.

## 6. Deviations and notes (logged)
1. **Recorded commit.** `config_test.json` records commit `a3edba3`, clean. That is HEAD at the time the config was written, at the **end** of the run: `git_info` reads HEAD then, not at start.
   - Timeline: the job was submitted at 20:59:00 and started at 21:00:10 from `154557e`. `a3edba3` was committed at 21:00:47 and the run ended at 21:06:26.
   - `154557e` differs from the frozen `a3b4236` only in reports. `a3edba3` adds only `scripts/e06_summarize.py`, which the run does not import.
   - `git diff a3b4236 a3edba3 -- src tests scripts/e06_run.py scripts/e05_run.py scripts/e04_common.py` is empty, so the executed code is the frozen code whichever commit is read.
   - **General provenance weakness, noted for future runs:** the configs record HEAD at write time, not at start.
2. **Slurm wall time.** `--time=03:00:00` was added to the §7 command so the single run could not be killed by the 1-hour default. It does not change the computation.
3. **Summary statistics were defined before the results were read.** `scripts/e06_summarize.py` was committed at `a3edba3` (21:00:47), before the E06 job finished (21:06:26) and before any result was read. It fixes:
   - the pooled definition (frame-weighted, session-stratified block bootstrap);
   - the per-session application of the reading rules (A4 as the A-type test session);
   - the pooled flip rule (both sessions conclusive).
4. **Summary v1 had a table-formatting bug.** The sensitivity section printed region rows without labels. It is kept as `summary_v1_tablebug/`. v2 (`summary/`, job 25073926, commit `8443461`) only filters that table; all statistics are identical (checked by diff).
5. **Failure-case figures** (`scripts/e06_failure_figs.py`, job 25073955) were made after the results, from the saved masks. They are analysis only, nothing was re-run or tuned, and the frames were chosen as the worst per-frame values.
6. **The fig5 example strip** (`summary/figures/fig5_A4_examples.png`) autoscales each panel. The reference panel looks dimmer than the reconstructions. That is a display choice only.
7. **Controls provenance (from the review addendum).** The control run `E05ctl_20261216-193718` recorded `dirty: true` with an empty diff patch, which reflects only an untracked, unused script (`reports/E05_REPORT.md` deviation 12).
8. **No claim about row position for A1** (review addendum note 1). On dev A1 the cell is centred, the flip is inconclusive, and P7flip gains as much as P7.
