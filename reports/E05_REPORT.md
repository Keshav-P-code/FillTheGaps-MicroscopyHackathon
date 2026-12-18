# E05 report: adaptive next-frame row selection

**Run:** `results/E05/E05_20261216-161447` (summary in `summary/`). **Plan:** `reports/E04_E06_PLAN.md` §4 plus amendment v1.1. CPU only.

**Data:**
- choices on dev only: gate O1 and tuning on the E03 tune segments; policy family chosen on the dev tune and eval segments;
- A2 + D used only for an untuned confirmation run;
- no A4 or E file loaded.

**Commits** (clean; no E05 method change between them):

| phase | commit | job |
|---|---|---|
| O1 | `9b417af` | 25071870 |
| tune | `6804ab5` | 25071871 |
| eval | `09f29f9` | 25072116 |
| calib | `09f29f9` | 25072117 |

**Tests:** `tests/test_e05.py` (40 at the E05 runs; 52 after the controls were added, §9) passes. It covers:
- the exact budget and candidate rows 1…H−1 for every policy, on 200×300 and 256×256 frames;
- causality: rows for frame t do not depend on frames ≥ t;
- leakage: unmeasured rows and column 0 never matter;
- the trust gate resetting to P0;
- the shape of the P7 and weight functions.

**Setup:**
- **Rows:** n = round(f·(H−1)) rows every frame from rows 1…H−1, with no keyframes.
- **Engine:** M0, per-frame biharmonic of that frame's own rows (clean inputs).
- **History policies:** they use P0 rows on frame 0 and after a fired E02 trust gate.
- **Metric:** whole-frame valid-region PSNR, with measured pixels counted at error 0.
  - Region scores use all valid pixels of the region (§8 A7). With equal n, whole-frame and missing-pixel ΔPSNR are identical.
- **Statistics:** pooled A = 5 eval segments with a segment-bootstrap CI; A1 and C use frame-block bootstraps (blocks of 5).
- **Fixed settings:** m = 3 rows (D1 rule) and ℓ = 20 px (E04).

## 1. Gate O1 (dev tune; P0, P2, PO)
- **PO beat P0** by +0.49 / +0.34 / +0.31 dB (grad²) and +0.39 / +0.24 / +0.23 dB (bending) at 5 / 10 / 25 % in pooled A.
- **O1 passes, narrowly** (≥ 0.3 dB at some budget).
- **P2 (shifted)** was within ±0.2 dB of P0.

## 2. Tuning (dev tune; median over A tune segment × budget of the segment-mean Δ vs P0)
- **P5:** grad² ε 0.2 → +0.26; bending ε 0.2 → +0.25; ε 0.5 → +0.03 to +0.05. **Frozen: grad², ε = 0.2.**
- **P7** at that setting: γ = 0.5 → **+1.11**; γ = 1 → +0.93. **Frozen: γ = 0.5.**
- **P6** (λ_c = 1): +0.19, below P5, so λ_c = 0 is selected. The P6 arm is still reported.
- **Amendment-A1 stop rule:** not triggered (P7 is +1.0 to +1.3 dB at every budget).
- **PO is a greedy heuristic, not a bound.** On tune, PO (P5 fed the true next frame) is beaten by the causal P7, as amendment A1 anticipated.

## 3. Dev eval (whole-frame ΔPSNR vs P0)

| policy | 5 % | 10 % | 15 % | 25 % |
|---|---|---|---|---|
| P1 random (s0 / s1) | −4.1 / −3.6 | −3.3 / −3.8 | −3.5 / −3.6 | −2.7 / −2.4 |
| P2 shifted | −0.07 | −0.08 | −0.10 | +0.03 |
| P3 stationary GP-IVR | −0.45 | −0.64 | −0.49 | −0.49 |
| P4 max-uncertainty (naive) | −9.3 | −10.6 | −11.0 | −11.4 |
| P5 morphology-weighted IVR | +0.17 [−0.22, +0.54] | +0.15 [−0.10, +0.41] | +0.17 | +0.23 [+0.05, +0.45] |
| P6 = P5 + temporal change | +0.49 [+0.01, +0.98] | +0.08 | +0.09 | +0.22 |
| **P7 equidistribution** | **+1.12 [+0.49, +1.71]** | **+0.97 [+0.44, +1.51]** | **+1.02 [+0.47, +1.61]** | **+1.07 [+0.54, +1.73]** |
| PO oracle (P5 with true W) | −0.13 | +0.10 | +0.12 | +0.31 |

- Pooled A, with segment-bootstrap 95 % CIs where shown.
- **P7 by session:**
  - A1: +1.41 / +1.88 / +2.07 / +2.15 dB (block CIs all > 0);
  - A3: +1.05 / +0.75 / +0.76 / +0.80 dB;
  - **C (confluent control): +0.14 / +0.45 / +0.33 / +0.36 dB.** The plan expected no gain in C. There is a small one, smaller than in A, with the CI crossing 0 at 5 % and 25 %.
- **P7 by region** (pooled A, measured pixels at error 0):
  - interior +0.9 to +1.7 dB, edge +1.0 to +1.4, background +0.6 to +1.0, high-gradient +1.0 to +1.2, changed pixels +0.9 to +1.1.
  - **P7 gains everywhere, including the background**, because its density keeps an ε floor and γ = 0.5 flattens it.
- **Absolute PSNR** (A, whole frame):
  - P0: 31.9 / 36.3 / 38.4 / 40.8 dB at 5 / 10 / 15 / 25 %;
  - P7: 33.1 / 37.3 / 39.6 / 41.9 dB.
- **Rows to target (simulated):**
  - On the coarse grid {5, 10, 15, 25 %}, P7 reaches P0's 10 % and 25 % PSNR at 10 % and 25 %. The grid is too coarse to show savings.
  - Linear interpolation of P7's PSNR-vs-budget curve reaches P0@10 % at about 8.8 % rows and P0@25 % at about 20 % rows.
  - That is **≈ 12 % and ≈ 20 % fewer simulated rows**. It is an interpolation on dev A, labelled as such; there is no claim about instrument time.
- **Missed-change rate** (our own definition; τ = 0.0253 from P0 at 10 % on dev tune):
  - P7 lowers it in A from 0.39 to 0.37 at 10 % and from 0.16 to 0.08 at 25 %;
  - in C from 0.67 to 0.65 (10 %); unchanged at 25 %.
- **Why P4 fails:** P4 (the top-n rows by u) clusters its rows inside the most uncertain gap (`fig3_acquisition_timelines.png`).
  - The clustered frames trip the trust gate 31 % of the time, so it oscillates between clusters and P0 resets.
  - This is the "highest uncertainty vs expected reduction" comparison: P5 and P7 spread rows, P4 does not.
- **P3 vs P0:** P3 (stationary GP variance) is −0.5 dB, slightly worse than even spacing. Greedy IVR on a GP with an unknown mean pushes rows away from the borders.
- **Runtime:**
  - policy cost: P7 0.002 s per frame, P5 / PO 0.006 s;
  - reconstruction: about 0.9 s per frame;
  - the UC uncertainty (for coverage and P4): about 1.6 s per frame.
- **Trust gate:** it never fired for P0–P3 or P5–P7 on dev eval.

## 4. E04 intervals under the policies' masks (distribution-shift check)
- UC with the A2 + D quantiles at nominal 0.9 covers 0.907 / 0.918 / 0.924 under P7's masks (5 / 10 / 25 %), against 0.900 / 0.910 / 0.910 under P0.
  - Per-frame 5th percentile: 0.83 / 0.86 / 0.90. Widths are unchanged.
- Coverage drops only for the clustered P4 masks (0.72–0.76) and for random masks at 5 % (0.87).
- **No recalibration is needed for the frozen policy.**

## 5. Untuned confirmation on calibration sessions (A2, D; whole sessions, online gate)

| policy | A2 5 / 10 / 25 % | D 5 / 10 / 25 % |
|---|---|---|
| P2 | +0.07 / −0.16 / +0.04 | −0.13 / −0.11 / +0.07 |
| P5 | +0.60 / +0.25 / +0.19 | +0.96 / +0.77 / +0.49 |
| **P7** | **+1.08 / +1.23 / +0.69** | **+1.81 / +1.82 / +1.42** |
| PO | +0.50 / +0.12 / +0.23 | +0.55 / +0.62 / +0.54 |

- Frame-block bootstrap CIs: P7's are all above 0 (A2 at 25 %: [+0.31, +1.11]).
- The gate never fired.
- UC coverage at 0.9 under P7: 0.934 / 0.926 / 0.908.
- **The dev result replicates on held-out groups**, including group D, which was never used for any choice.

## 6. Conclusion (revised after the controls in §9)
- **P7's gain comes mostly from a morphology-informed non-uniform row density, with a smaller, real tracking component.**
  - **Static part:** a density computed once from frame 0 and held fixed (P7stale) already gains +0.74 to +0.79 dB over regular rows in pooled dev A. That is about 70–80 % of P7's +0.97 to +1.12 dB.
  - **Tracking part:** updating the density from the previous frame adds a further +0.19 to +0.36 dB in pooled dev A (CIs above 0 at all three budgets).
    - It grows with time since the anchor frame, and is largest after the cell moves (A3_e0 frames 16–19, after the cell jumps; D, where the cell drifts).
    - It is about 0 on A2, where the cell barely moves.
  - **Location:** a mirrored density in the wrong place (P7flip) loses 1.1 to 1.4 dB against P7 in A3, the only dev A session where the flip control is conclusive. The gain is therefore tied to where the cell is, not only to the density's shape or the frame borders. A1 and C are inconclusive for this control.
  - **No claim about row position is made for A1.** There the cell is centred, so shape/border and location cannot be separated, and the mirrored density gains as much as P7 (+1.2 to +1.8 dB vs P0). A1's gain shows that a non-uniform density helps there, not that its location matters.
- **Pre-registered reading** (§9.3): the tracking rule applies (P7 − P7stale > 0.2 dB with CI > 0 at 2 of 3 budgets), and the morphology claim stands. Both rest on the clarifications written before the run.
- **The frozen P7** places rows at the quantiles of a density built from the previous reconstruction's smoothed gradient: ε = 0.2 floor, γ = 0.5, ±3-row dilation. It gains about +1 dB whole-frame PSNR in pooled dev A at every budget (CIs > 0), +0.7 to +1.8 dB on A2 and D, and less in the confluent control C.
- **Per-frame biharmonic stays the reconstruction.** Time is used only for where to scan, as E03 suggested.
- Greedy GP variance reduction (P5) and the naive maximum-uncertainty rule (P4) are clearly worse than simple equidistribution.

### 6a. Original conclusion wording (before the controls; superseded, kept for the record)
> - **Previous-frame morphology improves row placement at matched budgets.**
>   - The frozen P7 places rows at the quantiles of a density built from the previous reconstruction's smoothed gradient: ε = 0.2 floor, γ = 0.5, ±3-row dilation.
>   - It gains about +1 dB whole-frame PSNR in pooled dev A at every budget (CIs > 0), +0.7 to +1.8 dB on A2 and D, and less in the confluent control C.
> - **Per-frame biharmonic stays the reconstruction.** Time is used only for where to scan, as E03 suggested.
> - Greedy GP variance reduction (P5) and the naive maximum-uncertainty rule (P4) are clearly worse than simple equidistribution.

The review (`reports/E04_E05_REVIEW.md`) pointed out that "previous-frame morphology improves row placement" assumed tracking and had not been tested against a static density or a shape-only artefact. §9 tests both.

## 7. Deviations and choices (logged)
1. **Selection pools only A tune segments.** C, the negative control, is excluded from the tuning criterion; it is still reported.
2. **Frozen policy family (P7 over P5) chosen on dev.** It was best on both dev tune and dev eval; the plan names P5 as the main candidate but lets dev decide among P5–P7.
3. **The P6 arm** was run with λ_c = 1 even though λ_c = 0 was selected, so the comparison is reported.
4. **Rows-to-target:** the coarse grid result is reported as specified. The interpolated row savings are an extra, labelled descriptive number.
5. **The optional within-frame sequential arm was not run** (scope and time box).
6. **Region rows_in_*:** the fraction of measured pixels in each region is logged per frame (diagnostic only).
7. **Calibration sessions** were run as whole sequences with the online gate and no manual scene-cut splitting. The gate never fired.
8. **Missed-change threshold τ:** from P0 components at 10 % on dev tune, using O1 + tune component files.
9. **Controls (§9), reading-rule clarifications.** The review's rules left three details open. They were fixed in `scripts/e05_controls.py` (`READING_RULES`, committed in `26c1a62`) and written to `reading_rules.json` before any result:
   - the tracking rule (> 0.2 dB, CI > 0) is judged at ≥ 2 of 3 budgets, mirroring the static rule;
   - the flip rule (≥ 0.5 dB) is likewise judged at ≥ 2 of 3 budgets;
   - when a session's flip control is inconclusive (median TV < 0.15), the pooled-A flip rule uses only the conclusive A sessions.
10. **Controls, diagnostics definition.** The TV distance and row overlap compare each control with the P7 choice computed from the **same** previous reconstruction (counterfactual P7 on the control's own history). They measure how different the control is, not trajectory divergence.
11. **Controls, failed job.** Test job 25073154 failed on a bug in my new test: its synthetic scene cut made the gate fire on two consecutive frames, so frame 6 correctly used P0. The test was fixed to a single cut (`5d7d0bb`). The dependent run and summary jobs (25073160–1) were cancelled before starting and resubmitted.
12. **Provenance: the dirty flag on the control run (the walkthrough run is clean).**
   - `config_eval.json` and `config_calib.json` of `E05ctl_20261216-193718` record `dirty: true` with an empty diff patch.
   - `git_info` checks `git status --porcelain src scripts tests`, which also counts untracked files. At submission the only such file was the then-untracked `scripts/build_deliverable.py`, which the run does not use.
   - The executed code is therefore commit `a390127` as recorded. The frame-by-frame reproduction of P0 and P7 (max |Δ| = 0) confirms it.

## 8. Outputs for the walkthrough
`summary/`:
- `tables.md` and `summary.json`;
- `paired_vs_P0.csv` (whole, region, changed, missing);
- `psnr_vs_budget.csv`, `rows_to_target.csv`, `missed_change.csv`, `runtime_gate.csv`, `delta_by_change_magnitude.csv`, `coverage_under_policies.csv`, `calib_confirmation.csv`, `failure_cases.csv`.

`summary/figures/`:
- fig1 PSNR vs budget;
- fig2 Δ vs P0 with CIs;
- fig3 acquisition timelines over the cell kymograph;
- fig4 demo strip (P0 vs P5 rows and reconstructions).

Raw data:
- `*_per_frame.csv`, `*_components.csv`, `*_coverage.csv`;
- masks for every policy and budget;
- full reconstructions of A3_e0 and A2 for every policy (`recon/`).

## 9. Controls: tracking vs static density vs shape (after the review)

**Run:** `results/E05/E05ctl_20261216-193718` (summary in `summary/`; job 25073185, summary 25073186; code `a390127`, policies added in `26c1a62`). The same dev eval segments and A2/D whole sessions as E05, at 5 / 10 / 25 %. P7 and all settings are unchanged.

**Reproduction:** P0 and P7 reproduce the frozen E05 run frame by frame (744 frame rows, maximum |Δ| = 0.000 dB). The trust gate never fired for any policy.

**Controls** (`ftg.e05`, the same ε, γ, m and σ as P7):
- **P7stale:** P7's density from frame 0's P0-measured reconstruction, held fixed; recomputed only after a fired trust gate.
- **P7flip:** P7's density from the previous frame, mirrored W(y) → W(H − y) over rows 1…H−1.
- **Tests** (`tests/test_e05.py`, 52 passing):
  - both controls: exact budget and candidate rows on 200 × 300 and 256 × 256, causality, leakage;
  - a symmetric W gives the same rows under flip and P7; flipping mirrors the placement exactly;
  - P7stale's density is fixed from frame 0 and re-anchored after a reset.

### 9.1 Whole-frame ΔPSNR (dB) [95 % CI; segment bootstrap for pooled A, frame blocks of 5 per session]

| comparison | budget | pooled A (dev) | A1 | A3 | C | A2 (confirm.) | D (confirm.) |
|---|---|---|---|---|---|---|---|
| P7 − P7stale | 5 % | **+0.36** [+0.20, +0.56] | +0.22 | +0.40 | +0.06 | +0.08 [−0.20, +0.43] | +3.61 [+2.32, +5.01] |
| P7 − P7stale | 10 % | **+0.19** [+0.13, +0.24] | +0.10 | +0.21 | +0.41 | +0.30 [+0.08, +0.57] | +2.37 [+1.64, +3.10] |
| P7 − P7stale | 25 % | **+0.33** [+0.20, +0.46] | +0.25 | +0.35 | +0.42 | −0.02 [−0.44, +0.38] | +1.86 [+1.36, +2.36] |
| P7 − P7flip | 5 % | +1.27 [+0.25, +2.48] | +0.18 ⁱ | +1.54 ⁱ | +0.54 ⁱ | +0.28 ⁱ | +5.04 [+3.56, +6.52] |
| P7 − P7flip | 10 % | +1.13 [+0.40, +1.91] | +0.04 ⁱ | **+1.40** | +0.94 ⁱ | +0.40 ⁱ | +3.48 [+2.54, +4.43] |
| P7 − P7flip | 25 % | +0.94 [+0.52, +1.38] | +0.32 ⁱ | **+1.09** | +0.93 ⁱ | +0.09 ⁱ | +2.43 [+1.82, +3.06] |
| P7stale − P0 | 5 / 10 / 25 % | +0.76 / +0.79 / +0.74 | +1.20 / +1.78 / +1.90 | +0.65 / +0.54 / +0.46 | +0.08 / +0.04 / −0.06 | +1.00 / +0.93 / +0.71 | −1.80 / −0.55 / −0.43 |
| P7flip − P0 | 5 / 10 / 25 % | −0.14 / −0.16 / +0.13 | +1.23 / +1.84 / +1.83 | −0.49 / −0.65 / −0.29 | −0.40 / −0.49 / −0.57 | +0.80 / +0.83 / +0.60 | −3.23 / −1.66 / −1.01 |

ⁱ = flip control **inconclusive** in that session and budget (median TV < 0.15, §9.2). No claim rests on these cells. The per-session CIs are in `summary/tables.md`.

**Region scores (pooled dev A, P7 − P7stale / P7 − P7flip):** every region is positive at every budget.
- P7 − P7stale: interior +0.23 to +0.56, edge +0.18 to +0.36, background +0.09 to +0.26, changed pixels +0.15 to +0.40 dB.
- P7 − P7flip: interior +0.74 to +2.08, edge +0.95 to +1.30 dB.
- The full table is in `summary/tables.md`.

**By frame index** (`summary/figures/fig9_delta_by_frame.png`, `summary/delta_by_frame.csv`):
- P7 − P7stale starts at 0 on frame 1, where the two policies coincide, and grows over the segment as the cell moves away from where it was in frame 0. It reaches about +0.5 dB late in dev A segments and +4 to +8 dB late in D.
- P7 − P7flip is about +1.2 dB from frame 1 in A. Its later values are dominated by A1_e0, the only segment longer than 20 frames, where the flip is inconclusive.

### 9.2 Is P7flip actually different from P7? (Keshav's addendum)
Both quantities are measured per frame against the P7 choice from the same history: the TV distance ½Σ|ρ_P7 − ρ_flip|, and the fraction of flip rows that are also P7 rows. Values are the median [5–95 %].

| session | 5 % TV | 10 % TV | 25 % TV | row overlap 5 / 10 / 25 % | flip conclusive? |
|---|---|---|---|---|---|
| A1 (dev) | 0.09 [0.05, 0.14] | 0.06 [0.04, 0.12] | 0.06 [0.05, 0.13] | 0.00 / 0.20 / 0.45 | no |
| A3 (dev) | 0.146 [0.05, 0.21] | 0.154 [0.05, 0.23] | 0.159 [0.05, 0.21] | 0.00 / 0.10 / 0.28 | 10 %, 25 % only (5 % misses the 0.15 threshold by 0.004) |
| C (dev) | 0.12 [0.07, 0.15] | 0.14 [0.07, 0.17] | 0.15 [0.06, 0.19] | 0.00 / 0.10 / 0.22 | no (25 % median 0.147) |
| A2 (confirm.) | 0.06 [0.04, 0.15] | 0.07 [0.05, 0.15] | 0.07 [0.04, 0.13] | 0.20 / 0.28 / 0.40 | no |
| D (confirm.) | 0.30 [0.12, 0.35] | 0.30 [0.13, 0.35] | 0.28 [0.13, 0.35] | 0.00 / 0.10 / 0.28 | yes |

- **Why A1 and A2 are inconclusive:** their cells span much of the frame height, roughly symmetrically, so mirroring barely moves the density. Low row overlap at small budgets reflects shifted quantile positions, not a different density. P7flip − P0 in A1 (+1.2 to +1.8 dB) is close to P7 − P0, as expected from a near-symmetric density. **So no row-position (location) claim is made for A1.**
- **The 0.15 TV threshold is strict** given the ε floor and γ = 0.5 flattening. Even where the control is "inconclusive", flipped rows overlap P7's rows only 0–45 % of the time. The pre-registered verdict is kept; the overlap is descriptive only.
- **P7stale vs P7, for reference:** median TV 0.04–0.09 in dev and A2, and 0.20 in D. The stale density drifts slowly, except where the cell moves.
- **Example figure:** `summary/figures/fig8_density_P7_vs_flip.png` (A3_e0, frame 12 at 10 %): both densities over the reconstruction, with both row sets.
  - The frame is the median-TV frame of the flip run. The densities are drawn from P7's own previous reconstruction, so the TV shown is 0.22, not the run median of 0.15.
  - It shows why TV stays modest even in A3: the sharpest peak (the cell's lower edge, rows 95–110) sits near mid-height, so mirroring barely moves it. Only the upper-body band (rows 25–75) moves to the empty lower half.

### 9.3 Reading rules (fixed before results) and what they give
- **Static vs tracking:**
  - P7 − P7stale ≤ 0.2 dB pooled A at only **1 of 3** budgets (10 %: +0.19), so the "static density" rule does not apply.
  - P7 − P7stale > 0.2 dB with CI > 0 at **2 of 3** budgets (5 %, 25 %), so **the tracking claim stands.**
  - This uses the ≥ 2-of-3 clarification (deviation 9). Read strictly as "at every budget", the 10 % value of +0.19 dB would make it "mixed" instead.
  - The size matters more than the label: **tracking is 20–32 % of P7's gain over P0 in dev A** (+0.19 to +0.36 of +0.97 to +1.12 dB). The rest is the morphology-informed static density.
- **Location vs shape and borders:**
  - The flip control is conclusive only in A3 at 10 % and 25 %. There P7 − P7flip = **+1.40 [+0.66, +2.15]** and **+1.09 [+0.61, +1.61]** dB, ≥ 0.5 dB at 2 budgets, so **the morphology claim stands.** It is not attributed to shape or borders.
  - It rests on A3 only. A1 and C give no evidence either way, and A3 at 5 % is inconclusive by 0.004 in TV; the threshold was not moved.
  - The untuned confirmation on D, where the flip is conclusive, agrees strongly (+2.4 to +5.0 dB).
- **Scene changes, with examples:**
  - A3_e0 (`fig7_timeline_P7_stale_flip.png`): the cell jumps down at frame 16. P7 moves its dense band within one frame; P7stale keeps sampling the old band. Frames 18–19 are among the largest P7 − P7stale frames in dev A (+1.23 and +1.18 dB at 10 %).
  - Other large frames: A3_e3 frames 14 and 18–19 (+1.15 to +1.43 dB), during visible whole-cell motion (1 − NCC with the previous frame 0.10–0.13).
  - In D, the cell drifts across the session and a frozen frame-0 density ends up worse than regular rows (P7stale − P0 = −1.8 to −0.4 dB). Tracking is what keeps P7 ahead there.

### 9.4 Outputs
`summary/`:
- `tables.md`, `summary.json`;
- `paired_controls.csv` (whole + regions, both roles), `delta_by_frame.csv`, `control_diagnostics.csv`, `stale_largest_frames_A_10pct.csv`.

`summary/figures/`:
- fig7 acquisition timeline (P0 / P7 / P7stale / P7flip, A3_e0, 10 %);
- fig8 density overlay;
- fig9 Δ by frame index.

Raw data: `*_per_frame.csv` (with `tv_vs_p7` and `overlap_vs_p7`), masks, and A3_e0 / A2 reconstructions.

### 9.5 Walkthrough failure cases (dev only)
`results/WALKTHROUGH/WT_20261216-193502/` (job 25073179):
- **P7's worst frames vs P0:**
  - A3_e3 frame 1 (−0.99 dB) and C_e0 frame 4 (−0.71 dB), both at 10 %.
  - Both are texture-filled fields where a non-uniform density only gives up regular spacing.
- **E04's lowest-coverage frames:** A3_e3 frame 10 at 5 % random rows (coverage 0.615) and C_e0 frame 7 at 10 % random rows (0.772).
  - The rows leave a large unmeasured band. M0 extrapolates badly there, while UC stays too narrow.
