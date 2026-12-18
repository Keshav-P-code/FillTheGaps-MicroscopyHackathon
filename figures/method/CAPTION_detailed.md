**Figure X. The frozen sparse-scanning pipeline, as evaluated once on the held-out test split (E06).**

Every image is a real intermediate output for one development frame: sequence A3 (dev), frame t = 9, 10 % of rows. They were recomputed with the frozen code (commit `a3b4236`), and the recomputed reconstruction and next-frame rows match the saved E05 run exactly.

**(A) Sparse acquisition.**
- Each frame measures n = round(f(H − 1)) scan lines (rows) from rows 1…H − 1. For f = 10 % and H = 200, that is 20 of 199 rows. Row 0 and column 0 carry a scan-start artefact and are never used.
- Frame 0, and any frame after a trust-gate reset, uses regular rows (P0). Later frames use rows chosen by the policy in D.
- The kymograph shows the rows measured in each frame of the sequence.
- The full frame (dashed grey) is used only for evaluation and is never an input to any method.

**(B) Reconstruction.**
- Each frame is filled independently from its own measured rows by biharmonic inpainting, M0 (scikit-image `inpaint_biharmonic`). This is a minimum-bending fill: it solves Δ²x̂ = 0 at unmeasured pixels and keeps measured values exactly.
- M0 is the reconstruction engine of the final pipeline. It needs no training.

**(C) Probabilistic reconstruction and calibrated uncertainty.** This branch reports uncertainty and does not influence which rows are scanned.
- *(C1) GMRF posterior.* A Gaussian Markov random field with precision Q = LᵀL + εI (L: 5-point Laplacian with Neumann boundaries; ε = 10⁻⁸ × the mean diagonal of LᵀL) gives a posterior mean μ, a posterior SD (from 64 samples) and posterior samples.
  - Under this operator, μ is exactly the minimiser of ‖Lx‖² subject to the measured rows.
  - It agrees with M0 empirically (median |ΔPSNR| 0.04 dB on dev), so M0 remains the reconstruction.
  - The posterior samples are model-based and uncalibrated.
- *(C2) Combined uncertainty and conformal intervals.*
  - Ten cheap indicators are computed online from the frame's own rows, M0, and the previous frame's M0; six are shown.
  - They are combined into UC by a log-linear model: log UC = β₀ + Σᵢ βᵢ log max(uᵢ, fᵢ).
  - Split-conformal intervals M0 ± q_α·max(UC, f) are formed from UC.
- *Offline parameters (dashed box).* The coefficients β and floors fᵢ were fitted once on dev tune data. The quantiles q_α (q₀.₉ = 2.96 at 10 % rows) were computed once on the calibration sessions A2 and D. All were frozen before testing.
- The interval misses (red) are evaluation-only; the frame shown has coverage 0.94 at nominal 0.90.
- The coverage is empirical and marginal, with no pixel-level or conditional guarantee. Coverage was lower at cell edges on dev (0.79–0.84).

**(D) Morphology-informed adaptive acquisition (P7).**
- The rows for frame t + 1 are chosen before that frame is scanned, using only the reconstruction M0ₜ (information from frames ≤ t). The policy does not use UC or the GMRF variance.
- Steps:
  1. Compute g = G_σ=3 ∗ |∇M0ₜ|², the smoothed squared gradient.
  2. Normalise g, max-filter it over ±3 rows, and floor it: w = (1 − ε)·g′/mean(g′) + ε.
  3. Sum each row to get the row importance W(y) = Σₓ w(x, y).
  4. Form the row density ρ(y) = (1 − ε)·W(y)^γ / Σ W^γ + ε/(H − 1), with γ = 0.5 and ε = 0.2. The ε term is a uniform exploration share (grey).
  5. Place rows at the CDF quantiles (i + ½)/n; a collision moves to the nearest free row.
- *Trust gate.* After frame t + 1's rows are measured, they are compared with M0ₜ by a robust fit yₜ₊₁ ≈ a·M0ₜ + b on those rows only.
  - If a ≤ 0 or R² < 0.25, the history is reset and frame t + 2 uses regular rows.
  - For the frame shown, a = 1.00 and R² = 0.99, so the gate passes.
- *Feedback.* The selected rows are measured, t advances, and the loop repeats.

**Evaluation results (for context).**
- *This frame (evaluation only):* P7 gives 37.2 dB whole-frame PSNR against 35.9 dB for regular rows.
- *Test split (E06):* P7 − P0 is +0.38 / +0.34 / +0.58 dB at 5 / 10 / 25 % rows, pooled. Only two of the three CIs exclude zero.

Intensities are min–max stretched per frame, so no physical heights are implied.
