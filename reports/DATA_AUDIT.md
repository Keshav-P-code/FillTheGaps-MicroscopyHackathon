# E00 — Data audit (2026-12-15)

Status: lightweight inspection only. Scripts: `scripts/audit/` (run with cwd = `data/Images`). Montages: `results/E00_audit/`.

## Provenance
- Only inputs: `Images.zip` (extracted unchanged to `data/Images/`) and the research plan.
- No README, starter kit, mask generator, metric code, split definition, metadata or licence.
- `Untitled.ipynb` only loads/plots two nonexistent files (`train_image.tiff`, `reconstructed_masked_image.tiff.tiff`). No baseline code.
- `Thumbs.db` is a Windows artifact (ignore).

## Modality (inferred from appearance, to be confirmed with organizer)
All images appear to be **scanning-ion-conductance-style topography of living adherent cells** (fibroblast-like cells; neurons/neurites in the 2022 group). **No STEM and no atomic-lattice data.** Gwyddion export (`.gwy` in names).

## Groups (590 image files)
| Group | Files | Size / dtype | Time info | Notes |
|---|---|---|---|---|
| A `2020-06-*.gwy16bit.png` | 391 | 200×300 uint16 | timestamp in name; Δt = 8.3 min | 4 recording sessions (43, 21, 270, 57 frames); 13 scene cuts / field-of-view changes (NCC < 0.8) |
| B `2022-*.tiff` | 46 | 256×256 **RGB uint8** (R=G=B) | timestamps; mostly isolated frames over 11 days | 8-bit quantisation (69–256 levels); visible partial-frame / band artifacts; 1 exact duplicate pair (`2022-04-22_15-40-51__0002r` = `…15-40-56__0003r`); 1 edited variant (`…0004r-1newedit.tif`) |
| C `NNN.gwy (2).tiff` | 46 | 200×300 uint16 | index only (gaps in numbering) | confluent cell layer; consecutive NCC median 0.83 (larger changes per step) |
| D `NNN.gwy.tiff` | 80 | 200×300 uint16 | index only | single-cell time-lapse; consecutive NCC 0.988 |
| E `NN.gwy.tiff` | 27 | 256×256 uint16 | index only | single-cell time-lapse; consecutive NCC 0.980 |

No cross-group near-duplicates were found (max thumbnail NCC < 0.98).

## Critical properties
1. **Every frame is min–max stretched to 0–65535 (or 0–255).** There are no physical height units, and intensity scales are not comparable between frames. Any temporal model needs a per-frame intensity alignment estimated from observed pixels only.
2. **Scan lines are rows.** Median |dI/dy| = 2× |dI/dx|, consistent with row-to-row offsets. Streaks and sheared cell edges suggest x is the fast axis. "Skip a line" = skip a row. Confirm with the organizer.
3. **Artifacts:** line glitches, tip "shadows" and step discontinuities, sheared edges from cell motion during acquisition, partial and blank frames (e.g. `2020-06-17_02-01-52__0086`, 801 unique values).
4. **Background dominates.** Global PSNR is driven by flat substrate. Edge and cell regions must be reported separately.

## Diagnostic baselines (40 random consecutive pairs from group A, regular rows, PSNR on missing rows, [0,1] scale)
| Rows kept | Linear row interpolation (all / edge) | Previous frame (affine-aligned on observed rows) + interpolated residual (all / edge) |
|---|---|---|
| 50% | 39.5 / 29.8 | 37.9 / 29.1 |
| 25% | 37.1 / 28.0 | 36.7 / 27.9 |
| 10% | 33.4 / 25.1 | 34.6 / 26.6 |
| 5% | 29.8 / 22.8 | 33.1 / 25.6 |

At 25%, random rows give 35.3 dB versus 37.1 dB for regular rows. "Edge" = top 10% of the true gradient magnitude within missing rows. These are pilot numbers (n = 40 pairs, one session-dominated group), not final results.

## Border artifacts (added 2026-12-16; found by the E02 pilot review, `reports/E02_PILOT_REVIEW.md`)
The E00 audit missed this. Statistics below are on **dev frames only** (A1, A3, C; 359 frames), from `results/E02/E02_pilot22_20261216-035300/frame_stats.csv`. The reviewer's own check also covered other groups (see the PROGRESS deviation of 2026-12-16).

| Session | Pixel (0,0) is the frame maximum | Row-0 step / median row step: median [IQR]; share > 5× | Column-0 step / median column step: median [IQR] |
|---|---|---|---|
| A1 (43) | 43/43 | 2.0 [1.9, 2.2]; 2 % | 8.3 [7.0, 10.3] |
| A3 (270) | 270/270 | 8.1 [1.7, 19.4]; 54 % | 17.1 [15.1, 20.8] |
| C (46) | 0/46 | 12.7 [7.2, 18.1]; 89 % | 13.4 [11.6, 14.9] |

- **Corner pixel.** In group A, pixel (0,0) is the global maximum (1.0) and sets the per-frame min–max stretch. The real signal's valid-region maximum is a median 0.53 (A1) and 0.59 (A3). How much of [0,1] the signal uses varies from frame to frame (p1–p99 range 0.31–0.70 in A3).
- **Column 0** is anomalous in every session; **row 0** is often anomalous. Both are consistent with a scan-start artifact. Row 0 is consistent between consecutive frames, so persistence copies the artifact while a spatial method has to extrapolate it.
- **Consequence:** from E02 v2.1 on, all metrics use the **valid region**: missing pixels excluding row 0 and column 0 (E02 protocol §11.1). E01's saved seed-0 reconstructions were re-scored this way (`results/E01/E01_rescore_validregion_20261216-035300/`). No E01 paired conclusion changed.
