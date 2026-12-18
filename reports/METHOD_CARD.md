# Method card: Fill the Gaps (Challenge 1.2)

**Task.** A scanning-probe microscope (SICM-like topography of living cells) measures only some scan lines (rows) per frame. We reconstruct the full frame, attach a calibrated uncertainty, and choose which rows to scan in the next frame. Numbers are from dev and calibration data unless marked **test**; the test split (A4, E) was evaluated **once** (E06, `E06_REPORT.md`). Intensities are min–max stretched per frame, so there are no physical units.

## Pipeline (frozen at commit `a3b4236`; details in `FREEZE.md`)
| step | what | why |
|---|---|---|
| Reconstruct | per-frame **biharmonic inpainting** (M0) of that frame's own measured rows | Beat GMRF, column GP, single-frame SIRENs (E01) and classical temporal priors on dev (E01–E04); a factorized INR was not tested; classical low-rank completion did not beat biharmonic in E03 phase 0. No training data needed. |
| Uncertainty | **UC**: log-linear combination of 10 cheap maps (GMRF SD, gap geometry, gap discrepancy, bending and gradient of M0 and the previous M0, …) | AUROC 0.91 for flagging the top-10 % errors at 10 % rows (single maps: 0.63–0.86) |
| Calibrate | **split conformal** half-width q_α · UC, quantiles from A2 + D, per budget | Dev coverage at nominal 0.9: 0.89 / 0.91 / 0.92 |
| Acquire | **P7**: next-frame rows at the quantiles of a density ∝ (smoothed \|∇M0\|² of the previous reconstruction)^0.5, plus a 20 % uniform floor | dev: about +1 dB whole-frame PSNR over regular rows at equal row count (test: +0.34 to +0.58 dB pooled) |
| Safety | **trust gate**: if the new rows disagree with the previous reconstruction (fit slope ≤ 0 or R² < 0.25), fall back to regular rows | Never fired for P7 on dev or calibration data |

## Test result (E06, run once, frozen pipeline)
- **P7 vs regular rows (P0), whole frame:** pooled test +0.38 [+0.06, +0.68] / +0.34 [−0.11, +0.70] / +0.58 [+0.20, +0.90] dB at 5 / 10 / 25 %.
  - E (transfer setup): +1.20 / +0.99 / +0.72 dB.
  - A4: −0.01 / +0.03 / +0.51 dB. P7 helps the cell (interior and edges +0.7 to +2.8 dB) but loses some flat background.
  - **The test gain is about a third to a half of the dev gain.** P7 shows no statistically significant deterioration relative to P0 in any evaluated session–budget combination (A4 at 5 %: −0.01 [−0.32, +0.27] dB); no formal non-inferiority test was pre-registered or run. Its mean is above P2 in every session and budget. P2 generally did not improve on regular sampling; E at 10 % (+0.23 [+0.05, +0.37] dB) is a positive exception.
- **Controls on test:** tracking matters more than on dev; on A4 a fixed frame-0 density gives no gain. The location claim is supported on E (P7 − P7flip +1.6 to +2.2 dB) and inconclusive on A4.
- **Coverage at nominal 0.9:** A4 0.92–0.94 (slightly conservative); E 0.94–0.97 (transfer test, conservative).
- **Worst test frame:** a row crossing a burned-in scale bar in E (−8.8 dB).

## Development results (whole-frame PSNR, measured pixels at error 0; 95 % bootstrap CIs)
- **P7 vs regular rows (P0), dev A:**
  - +1.12 [+0.43, +1.71] dB at 5 % rows;
  - +0.97 [+0.44, +1.51] dB at 10 %;
  - +1.07 [+0.54, +1.73] dB at 25 %.
- **Untuned confirmation:** A2 +0.7 to +1.2 dB; D +1.4 to +1.8 dB.
- **Confluent control C:** +0.1 to +0.45 dB.
- **Where the gain comes from (E05 controls):**
  - a density computed once from frame 0 and held fixed already gives +0.74 to +0.79 dB;
  - updating it every frame (tracking) adds +0.19 to +0.36 dB, more after the cell moves (on D, a frozen density ends up worse than regular rows);
  - mirroring the density to the wrong place costs 1.1 to 1.4 dB, in the one dev session where that control is conclusive (A3).
- **Interpolated (simulated) rows to reach regular-row quality, dev A only:** about 12 % fewer rows than P0 at 10 %, and about 20 % fewer at 25 %. Not instrument time.
- **Runtime:** about 1 s per frame for M0 + P7; at most 3.3 s with all uncertainty maps (CPU).

## Limitations and failure cases (see `figures/*FAILURE*`)
- **Uncertainty under-covers:** at cell edges (0.79–0.84 at nominal 0.9), in C at low budgets, and under large unmeasured gaps (worst dev frame 0.62). The quantiles are not a pixel-level or conditional guarantee.
- **P7 loses** on texture-filled frames (worst dev frame −0.99 dB vs P0), where a non-uniform density only gives up regular spacing.
- **Group E** (256 × 256, a different setup) is not in the calibration split; its coverage (0.94–0.97 at 0.9) is a transfer result, not a guarantee.
- **Image annotations** (a burned-in scale bar in E) are not handled; a row crossing one ruins that frame's fill.
- **Naive "scan where uncertainty is highest"** clusters rows and loses about 10 dB. GP variance reduction and random rows are also worse than regular rows.
- **Untested:** motion compensation (an oracle-flow warp did not beat biharmonic, so it was not built) and learned priors (a factorized INR was not tested; classical low-rank completion did not beat biharmonic in E03 phase 0). This leaves room for future work, not a negative result about them.
- **Rows assumed to be scan lines** (fast axis x); not confirmed.

