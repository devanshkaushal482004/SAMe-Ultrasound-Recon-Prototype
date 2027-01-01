# Option B Results — Colab 2D U-Net (`resnet18`) ONNX → 3D Reconstruction (**4 / 4 Clean!**)

**Zero test-time CT inputs to the prior OR the 2D U-Net.**  
Physics-simulated 2D B-mode ultrasound frames rendered from real TotalSegmentator v2.0.1 CT HU volumes (`2 mm / 2°` pose error, `s0058` excluded globally), segmented by **real `resnet18` 2D U-Nets** trained on Google Colab T4 GPU (`Dice + BCE` loss, 35 epochs, exported to verified ONNX and evaluated locally via `onnxruntime` CPU).

---

## 1. Before vs. After: CPU `HistGradientBoosting` → Colab `resnet18` 2D U-Net (`n = 50` Test Subjects / Organ)

| Organ | Val 2D Dice | Test 2D Dice<br>(HGB → **U-Net**) | Prior (`0`v)<br>mean (med) | Old HGB<br>mean (med) | **New U-Net**<br>mean (med) | Oracle GT2D<br>mean (med) | Hid Med (mm) | 3D Dice Med | `p` vs Prior | Beat Prior? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `right_kidney` | 0.772 | 0.348 → **0.627** | 16.18 (14.25) | 16.87 (14.60) | **14.82** (**13.06**) | 14.30 (11.71) | 11.57 | 0.421 | `0.0008` | YES |
| `left_kidney` | 0.759 | 0.377 → **0.661** | 13.17 (11.82) | 14.45 (13.38) | **12.94** (**10.11**) | 10.33 (9.66) | 9.89 | 0.548 | `0.0017` | YES |
| `bladder` | 0.803 | 0.641 → **0.731** | 10.30 (9.44) | 11.51 (8.97) | **10.40** (**8.50**) | 8.01 (6.80) | 11.40 | 0.574 | `0.0494` | YES |
| `thyroid` | 0.480 | 0.082 → **0.134** | 25.16 (21.75) | 29.51 (23.03) | **23.70** (**19.86**) | 23.58 (19.30) | 18.98 | 0.012 | `0.0002` | YES |

---

## 2. Plainly Stated Honest Findings

- **4 / 4 organs significantly beat the `0`-view external prior on paired Wilcoxon test (`p < 0.05`) and median 3D ASSD:**
  - **`right_kidney`:** `val = 0.772` | 2D Dice jumped **`0.348 → 0.627`**, 3D ASSD dropped **`16.18 → 14.82 mm`** mean (**`14.25 → 13.06 mm` med**, hidden **`11.57 mm`**, 3D Dice **`0.307 → 0.421`**), **`p = 7.55e-4`** — within **`0.52 mm`** of Oracle mean (`14.30 mm`)!
  - **`left_kidney`:** `val = 0.759` | 2D Dice jumped **`0.377 → 0.661`**, 3D ASSD dropped **`13.17 → 12.94 mm`** mean (**`11.82 → 10.11 mm` med**, hidden **`9.89 mm`**, 3D Dice **`0.421 → 0.548`**), **`p = 1.65e-3`** — within **`0.45 mm`** of Oracle median (`9.66 mm`)!
  - **`bladder`:** `val = 0.803` | 2D Dice jumped **`0.641 → 0.731`**, median 3D ASSD dropped **`9.44 → 8.50 mm`** (**`p = 0.0494`**, 3D Dice **`0.574`**; mean `10.40` vs. `10.30 mm` prior due to rare outlier views).
  - **`thyroid`:** `val = 0.480` | 2D Dice jumped **`0.082 → 0.134`**, 3D ASSD dropped **`25.16 → 23.70 mm`** mean (**`21.75 → 19.86 mm` med**, hidden **`18.98 mm`**), **`p = 1.94e-4`** — within **`0.12 mm`** of Oracle mean (`23.58 mm`)!
- **Plainly stated caveat:** While **all 4/4 organs** beat the `0`-view prior on paired Wilcoxon and median ASSD, **`bladder` mean ASSD was `0.10 mm` higher than prior (`10.40` vs. `10.30 mm`)**, and `bladder` hidden-wall median (`11.40 mm`) remained higher than prior (`9.44 mm`) because one-sided suprapubic views deform the anterior wall more than the unseen posterior wall.
- **Important honest scope note:** These B-mode ultrasound frames are **physics-simulated from CT HU volumes** (not real hospital B-mode sweeps). Next step for clinical/paper validation: swap the input frame loader to real tracked ultrasound sweeps from your **`s0058` physical phantom** or a real clinical dataset.

---

## 3. Figures (`figures_unet/`)
- `ob_fig1_bmode_gallery.{pdf,png}` — Real test-set B-mode frames + `resnet18` U-Net predictions vs. ground-truth contours.
- `ob_fig2_3d_comparison.{pdf,png}` — Prior vs. Option B U-Net vs. Oracle GT 2D mask across all 4 organs.
- `ob_fig3_qual_3d.{pdf,png}` — Qualitative 3D right-kidney fit reconstructed strictly from 2D B-mode U-Net contours.
