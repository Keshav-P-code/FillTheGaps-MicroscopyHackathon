**Figure X. The final sparse-scanning pipeline, frozen before the single held-out test evaluation (E06).** All images are real outputs for one development frame (sequence A3, frame t = 9, 10 % of rows), recomputed with the frozen code and checked against the saved run.

**(A) Sparse acquisition.**
- Each frame measures a fixed budget of scan lines (rows): 20 of 199 at 10 %.
- The first frame uses regular rows. Later frames use rows chosen as in (D).

**(B) Reconstruction.**
- Each frame is filled from its own measured rows by biharmonic inpainting (M0), a minimum-bending fill that keeps measured values exactly.
- M0 is the reconstruction engine.

**(C) Uncertainty.** This branch reports uncertainty but does not influence which rows are scanned.
- *(C1)* A Gaussian Markov random field with a biharmonic-type prior is conditioned only on the measured rows y_O (black arrow from A). It gives a posterior mean (μ ≈ M0), a posterior SD and posterior samples.
- *(C2)* Ten indicators (four shown) also use reconstructed information: the measured rows, M0ₜ (teal arrow from B) and M0ₜ₋₁. A log-linear model combines them into a single uncertainty map, UC, which is scaled into split-conformal intervals M0 ± q_α·UC.
- *Offline steps (dashed).* The combination weights β were fitted once on development data. The conformal quantile q_α was computed once on the separate calibration sessions (A2, D). Both were frozen before testing.

**(D) Adaptive acquisition (P7).** The rows of frame t + 1 are chosen before that frame is scanned, using only M0 of frame t. UC and the GMRF variance are not used.
- **Row density:**
  1. The smoothed squared gradient of M0ₜ is summed into a row-importance profile W(y).
  2. W(y) is turned into a sampling density ρ(y) with 20 % uniform exploration.
  3. The n rows are placed at equal steps of the density's cumulative distribution.
- **Order of steps:** the selected rows are measured in frame t + 1 first, and only then is the trust gate evaluated. A robust fit of the new rows against M0ₜ (rows ≈ a·M0ₜ + b) passes unless a ≤ 0 or R² < 0.25. On a pass, P7 chooses the rows of frame t + 2; on a fail, frame t + 2 uses regular rows (P0). Either way, the measured rows of frame t + 1 enter (A) as the next frame.

**Colour scales** show the plotted quantities, all on the [0, 1] intensity scale:
- posterior SD: linear;
- UC and the conformal half-width h_α: one shared log scale;
- the gradient map g: in (intensity/px)², power-law stretched;
- the four indicators: each map has its own log scale, so the bar shows only low → high.

**Implementation details** (frozen; see Methods):
- Row 0 and column 0 are excluded as a scan-start artefact.
- The GMRF uses Q = LᵀL + εI, where L is the 5-point Laplacian with Neumann boundaries and ε = 10⁻⁸ × the mean diagonal. Its posterior SD is estimated from 64 samples.
- The ten UC indicators are:
  - GMRF SD;
  - distance to the nearest measured row;
  - gap length;
  - column-GP SD (ℓ = 20 px);
  - gap discrepancy;
  - gradient and bending of M0ₜ;
  - gradient and bending of M0ₜ₋₁;
  - |M0 − column GP|.
- Each indicator is floored at its dev-tune 1st percentile. A variant without the previous-frame terms is used on the first frame and after a gate reset.
- q₀.₉ = 2.96 at 10 % rows.
- P7 builds its density in five steps:
  1. Smooth with a Gaussian (σ = 3 px).
  2. Normalise to mean 1.
  3. Apply a ±3-row maximum filter.
  4. Apply the per-pixel floor w = 0.8·g′/mean(g′) + 0.2.
  5. Set ρ(y) = 0.8·W(y)^0.5 / Σ W^0.5 + 0.2/(H − 1). Colliding rows move to the nearest free row.

**Evaluation-only values for the frame shown:**
- whole-frame PSNR: 37.2 dB with P7 rows vs 35.9 dB with regular rows;
- 90 % interval coverage: 0.94;
- trust gate: a = 1.00, R² = 0.99 (pass).

**Test result (E06):** P7 − P0 = +0.38 / +0.34 / +0.58 dB at 5 / 10 / 25 % rows, pooled. The 95 % interval excludes zero at 5 and 25 % but not at 10 %.

Intensities are min–max stretched per frame, so no physical heights are implied.
