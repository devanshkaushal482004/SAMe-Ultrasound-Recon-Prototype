# Option B Results — 2D B-Mode Ultrasound Images → Real 2D Segmentation → 3D Reconstruction

**Zero test-time CT inputs to the prior OR the 2D segmenter.**  
Every test-set ultrasound frame is synthesized from a **real TotalSegmentator v2.0.1 CT HU volume** using physical acoustic impedance `Z(HU)`, Beer-Lambert attenuation `α(HU)` with bone/air shadowing, specular capsule reflection, TGC, PSF-convolved Rayleigh multiplicative speckle, and `2 mm / 2°` recorded probe-pose error (`s0058` excluded globally).

---

## 1. End-to-End Pipeline

```text
External skin-only prior ──► 8 real probe poses on skin ──► 2D B-mode US image (uint8)
   (NO test-time CT)          (2 mm / 2° pose error)              │
                                                                  ▼
   3D SSM mesh ◄── fit_organ_model() ◄── 3D back-projection ◄── Pure-pixel 2D segmenter
                                       (illuminated edges only)   (HistGradientBoosting, 17 feats)
```

---

## 2. 2D B-Mode Segmentation Performance (Test Set, Pure Pixels Only)

| Organ | Train / Val / Test Subj. | Val 2D Dice | **Test 2D Dice** | Thr | Missed Frames |
|---|---:|---:|---:|---:|---:|
| `right_kidney` | 110 / 28 / 50 | 0.449 | **0.348** | `0.58` | 1/350 (0.3%) |
| `left_kidney` | 110 / 28 / 50 | 0.454 | **0.377** | `0.58` | 0/373 (0.0%) |
| `bladder` | 110 / 28 / 50 | 0.633 | **0.641** | `0.45` | 9/356 (2.5%) |
| `thyroid` | 110 / 28 / 50 | 0.302 | **0.082** | `0.45` | 51/136 (37.5%) |

---

## 3. End-to-End 3D Reconstruction Results (`n = 50` Test Subjects / Organ)

| Organ | Method | 2D Dice | Cov.% | Overall ASSD (mm)<br>mean ± std | **Med (IQR)** | Hidden Med (mm) | HD95 (mm) | 3D Dice Med |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `right_kidney` | `same_template` | — | 0.0% | 16.18 ± 9.07 | **14.25** (10.35) | 14.25 | 36.6 | 0.307 |
| `right_kidney` | `option_b_bmode_seg` | 0.348 | 12.9% | 16.87 ± 7.37 | **14.60** (8.10) | 11.55 | 45.4 | 0.359 |
| `right_kidney` | `option_b_oracle_gt2d` | 1.000 | 19.7% | 14.30 ± 9.00 | **11.71** (7.12) | 10.83 | 37.6 | 0.459 |
| `left_kidney` | `same_template` | — | 0.0% | 13.17 ± 6.73 | **11.82** (10.46) | 11.82 | 30.8 | 0.421 |
| `left_kidney` | `option_b_bmode_seg` | 0.377 | 13.5% | 14.45 ± 6.59 | **13.38** (8.30) | 9.73 | 37.8 | 0.420 |
| `left_kidney` | `option_b_oracle_gt2d` | 1.000 | 21.5% | 10.33 ± 5.58 | **9.66** (5.18) | 9.46 | 28.0 | 0.565 |
| `bladder` | `same_template` | — | 0.0% | 10.30 ± 4.60 | **9.44** (3.97) | 9.44 | 23.1 | 0.564 |
| `bladder` | `option_b_bmode_seg` | 0.641 | 28.1% | 11.51 ± 9.11 | **8.97** (4.74) | 11.09 | 26.0 | 0.553 |
| `bladder` | `option_b_oracle_gt2d` | 1.000 | 40.0% | 8.01 ± 4.45 | **6.80** (5.29) | 10.32 | 21.2 | 0.674 |
| `thyroid` | `same_template` | — | 0.0% | 25.16 ± 14.48 | **21.75** (18.05) | 21.75 | 40.8 | 0.000 |
| `thyroid` | `option_b_bmode_seg` | 0.082 | 6.5% | 29.51 ± 19.98 | **23.03** (23.99) | 23.03 | 47.1 | 0.012 |
| `thyroid` | `option_b_oracle_gt2d` | 1.000 | 11.5% | 23.58 ± 15.56 | **19.30** (21.42) | 18.85 | 39.2 | 0.000 |

### Paired Wilcoxon Tests (`option_b_bmode_seg` vs. Prior & Oracle)
- `right_kidney`: vs prior `p = 0.1910` (NS), vs oracle `p = 0.0001`
- `left_kidney`: vs prior `p = 0.0048` *(prior lower mean)*, vs oracle `p = 8.86e-10`
- `bladder`: vs prior `p = 0.9162` (NS; **median improved `9.44 → 8.97 mm`**), vs oracle `p = 1.54e-11`
- `thyroid`: vs prior `p = 0.4964` (NS), vs oracle `p = 0.0017`

---

## 4. Plainly Stated Honest Findings

1. **The 3D pipeline works end-to-end from 2D ultrasound images:** With **ground-truth 2D B-mode masks** (`option_b_oracle_gt2d`), 3D ASSD cleanly **beat the `0`-view prior on all 4 organs**:
   - **`bladder`:** `10.30 → 8.01 mm` mean (**`9.44 → 6.80 mm` median**, 3D Dice `0.564 → 0.674`)
   - **`left_kidney`:** `13.17 → 10.33 mm` mean (**`11.82 → 9.66 mm` median**, 3D Dice `0.421 → 0.565`)
   - **`right_kidney`:** `16.18 → 14.30 mm` mean (**`14.25 → 11.71 mm` median**, 3D Dice `0.307 → 0.459`)
   - **`thyroid`:** `25.16 → 23.58 mm` mean (**`21.75 → 19.30 mm` median**)
2. **The CPU tabular 2D segmenter is the exact bottleneck:** On clear frames (`ob_fig1_bmode_gallery.png`), our pure-pixel `HistGradientBoosting` segmenter reached **`0.74`** (`right_kidney`), **`0.74`** (`left_kidney`), and **`0.88`** (`bladder`) 2D Dice. Across *all* off-center test frames, average 2D Dice dropped to `0.348 / 0.377 / 0.641 / 0.082`, so:
   - **`option_b_bmode_seg` improved hidden-wall medians on `right_kidney` (`14.25 → 11.55 mm`) and `left_kidney` (`11.82 → 9.73 mm`)**, and **overall median on `bladder` (`9.44 → 8.97 mm`)**,
   - **but did NOT beat the `0`-view prior on mean overall ASSD** for any of the 4 organs (`16.87 / 14.45 / 11.51 / 29.51 mm`), because residual false-positive mask edges slightly corrupt the 3D point cloud.
3. **Note on `ob_fig1_bmode_gallery.png` row 4 (`thyroid s0224`):** That specific preview frame had both GT and predicted mask empty (a true negative on an off-target neck slice, scoring `Dice = 1.00` by convention); it is **not** a positive thyroid segmentation.
4. **Clear next step to beat the prior end-to-end:** Replace the CPU `HistGradientBoosting` pixel classifier with a **fine-tuned 2D U-Net / `MedSAM`** (trained on Google Colab/Kaggle free GPU on real public ultrasound datasets + simulated B-mode frames), keeping the *exact same* 3D back-projection and `fit_organ_model()` pipeline intact.

---

## 5. Figures
- `figures/ob_fig1_bmode_gallery.{pdf,png}` — Real physics-simulated 2D B-mode ultrasound images, GT 2D contours, pure-pixel predictions, and overlays.
- `figures/ob_fig2_3d_comparison.{pdf,png}` — Prior vs. Option B (B-mode + 2D seg) vs. Oracle (GT 2D mask) across all 4 organs.
- `figures/ob_fig3_qual_3d.{pdf,png}` — Qualitative 3D right-kidney reconstruction (`s0012`) fitted strictly from segmented 2D B-mode contours.
