# E03 report: causal spatiotemporal reconstruction at equal rows per frame (closed)

**Status:** closed 2026-12-16 by Keshav's decision (`reports/E04_E06_PLAN.md` §0). Only phase 0 (CPU, classical) was run. **Phase 1a (`fact_siren`) was not run**, so there is no neural result.
**Sources:**
- `results/E03/E03_phase0_20261216-112544/PHASE0_NOTES.md`: full numbers and the 12 logged deviations;
- `reports/E03_PHASE0_REVIEW.md`: Keshav's review, integrity checks and the oracle ceiling;
- protocol `reports/E03_PROTOCOL.md` v2.

**Integrity:**
- code at commit `698117c` (clean);
- 75/75 tests passing (leakage, causality, clean inputs, coverage, golden-rank lists, ALS identifiability, disconnected graph);
- dev only (split guard; the review rechecked the manifest);
- no GPU;
- about 3.1 core-hours.

## Question
With the same number of rows per frame and no keyframe, can the history of earlier frames beat per-frame biharmonic inpainting? The rows are on static, golden-rank shifted or random grids.

## Result
- **No. G0 fails clearly.**
- Pooled A1 + A3 eval segments, shifted grid, whole-sequence paired ΔPSNR vs per-frame biharmonic. CIs are bootstraps over segments.

| method | 5 % | 10 % | 25 % |
|---|---|---|---|
| R1 last-measured rows + biharmonic residual | −5.17 | **−6.39** [−9.33, −3.46] | −9.16 [−12.04, −6.81] |
| R2 / R2rw / R3 sliding-window low-rank | −10 to −12 | −14.0 to −15.0 | −12.0 to −13.6 |

- **Biharmonic does not care about the grid scheme.**
  - Shifted − static: −0.06 to −0.18 dB.
  - Random − static: −2.8 to −3.6 dB.
- **The losses sit on rows that were measured earlier** (−9 to −17 dB). Rows never measured are about equal to biharmonic.
- **Even the freshest history adds nothing.** At segment position 2, with a uniform one-frame-old prior, R1 only ties biharmonic: 37.2 vs 37.2 dB, A3 at 10 % shifted.
- **C (confluent control)** loses at least as much.
- **Fully known frames are low rank only over short windows.** In A3, rank 2 falls from 38 to 31 dB as the window grows from 5 to 20 frames. C is not low rank.

## Why the methods failed: design limitations, not code errors
1. **R1's prior mixes row ages.**
   - On a shifted grid, the rows measured at frame t are always the oldest rows in the prior.
   - The alignment and residual therefore estimate an s-frame change and add it to younger neighbouring rows.
   - The protocol should have specified a prior of uniform age. The uniform-age case (position 2) still only ties biharmonic, so the conclusion stands.
2. **R2 is unidentifiable by construction.**
   - With W ∈ {s, 2s}, each row is observed 1–2 times, no more than the rank.
   - On regular grids the row × frame observation graph also splits into s disconnected blocks (tested).
   - The ridge then shrinks the predictions, and the reconstructions come out dark.
   - **R2's failure is therefore not evidence against factorized INRs, or against low-rank structure in the data.** It shows only that discrete completion on regular grids with these windows is ill-posed. A continuous spatial basis would couple neighbouring rows, and that was never tested.

## Ceiling for phase 1a (from the review; not run)
- **Mac oracle:** the basis is the SVD of 8 fully known past frames, plus a biharmonic residual.
  - It gives +2 to +5 dB at 5 % in A (+1.7 to +2.5 in A1 at 10 %).
  - It gives about 0 or less in A3 at 10 %, and it loses in C.
- A basis learned from sparse past rows can know less than this oracle.
- Phase 1a was not run, by Keshav's decision. No INR or tensor-factorisation work follows in E04–E06.

## What E03 implies for E04/E05
- **Time is useful for deciding *where* to scan, not *what* to fill.** What persists across frames is the coarse structure: the cell's position and outline, and the background plane. The fine detail decorrelates within one frame interval (about 8 min).
- **Per-frame spatial reconstruction stays the engine** (biharmonic, M0).
- E05 tests whether the previous frame can place rows better than a regular grid.
- **A stationary Gaussian process's posterior variance ignores data values**, so adaptive row selection needs a data-dependent weight. This is E04/E05's design.
