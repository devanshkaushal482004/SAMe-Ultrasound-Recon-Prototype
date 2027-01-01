# Full TotalSegmentator v2.0.1 Extension Results — Right-Kidney Shape Reconstruction & Dynamic Next-Best-View

**Reference context:** *SAMe: A Semantic Anatomy Mapping Engine for Robotic Ultrasound* (Zhang et al., `arXiv:2604.25646v2`).  
**Dataset:** Full **TotalSegmentator v2.0.1** (`1,228` CT volumes; Zenodo `10.5281/zenodo.10047292`, CC BY 4.0).  
**Split (`seed = 42`, `60/15/25`):** **`555` eligible subjects** → **`train = 333`, `val = 83`, `test = 139`** (`s0058` permanently excluded).  
**Previous archive:** Outputs from the earlier `TotalSegmentator_dataset_small_v201` run (`66` eligible subjects) are archived untouched under `same_extension_results/archive_small_v201/`.

> **Scope note:** Only anatomy baselines, ultrasound visibility, online feedback-loop localization, right-kidney statistical shape model (SSM) reconstruction, and closed-loop next-best-view (NBV) experiments on the held-out test set are reported here. Language/clinical-text experiments, interactive demo results, and unit-test counts are intentionally excluded.

---

## 1. Housekeeping, Provenance & Logged Fallbacks

1. **Dataset mirror fallback (logged):** The Zenodo concept DOI `10.5281/zenodo.6802613` redirects to TotalSegmentator `v3.0.0` (37.4 GB, 1,939 CTs), whereas exact `v2.0.1` is Zenodo `10.5281/zenodo.10047292` (23.6 GB, 1,228 CTs). Direct Zenodo throughput was `1.25–2.20 MB/s` and the official Dropbox mirror was `0.26 MB/s`. We downloaded the exact verbatim `v2.0.1` archive (1,228 CTs + 117 multi-label masks) from the CC BY 4.0 Hugging Face mirror **`YongchengYAO/TotalSegmentator-CT-Lite`** (`Masks.zip`: `0.823 GB`, `10.85 MB/s`; `Images.zip`: `22.597 GB`, `26.87 MB/s`).
2. **Ultrasound simulator fallback:** `SonoGymLite` is not installed in this environment. Observations were generated using the corrected Step 3 first-hit, bone- and air-occluded ray-casting model (`max depth = 15 cm`, Gaussian surface noise `σ = 1.5 mm`, probe pose perturbation `2 mm / 2°`).
3. **Full covariance regularization fallback:** For `proposed_shape_prior`, the joint parameter vector `[t (3), rotvec_delta (3), log_s (1), shape_b (146)]` has dimension `D = 153`, which exceeds the validation split size `n_val = 83`. An unregularized sample covariance would be rank-deficient and non-invertible. We therefore used **`LedoitWolf` shrinkage** (`shrinkage = 0.556`, mean `|off-diagonal correlation| = 0.035`), preserving the full `153 × 153` covariance matrix (not diagonal) while guaranteeing positive definiteness for Cholesky whitening.
4. **Secret / repo housekeeping:** No `.git` directory exists in this workspace (no commit history to scan). Earlier working-tree scanning found `0` hardcoded secrets on disk, and `.env` is listed in `.gitignore`.
5. **Solver & volume-Dice engineering fixes:** Replaced sparse LU factorization in non-rigid registration with warm-started Conjugate Gradient (`cg`, `rtol = 1e-3, maxiter = 50`); replaced `K = 146` finite-difference Jacobians with an exact vectorized analytical Jacobian; standardized the 10-D skeleton features in `fit_organ_prior` and tuned Ridge `alpha` on `val` (preventing outlier explosion on `s0069`-type cases); clipped warm-start vectors strictly inside `least_squares` bounds; and computed 3D Dice via intersection-bbox-only chunked convex-hull volume estimation to avoid OOM on far-apart outlier meshes.

---

## 2. Dataset & Clean Subject Split (`splits.json`)

Scanning all **`1,228`** TotalSegmentator v2.0.1 multi-label volumes yielded **`555` eligible subjects** (`673` excluded):

| Exclusion Reason | Count |
|---|---:|
| Missing `right_kidney` | 446 |
| Right kidney truncated at z-border (`> 50` voxels) | 203 |
| Right kidney too small (`< 200` voxels) | 19 |
| No non-empty rib segmentation masks | 3 |
| No non-empty vertebrae segmentation masks | 1 |
| Permanently reserved for physical kidney phantom (`s0058`) | 1 |
| **Total excluded** | **673** |
| **Eligible complete subjects (`seed = 42`, `60/15/25`)** | **555** (`train = 333`, `val = 83`, `test = 139`) |

Organ availability across the 555 eligible subjects: `aorta: 555`, `ivc: 555`, `liver: 555`, `right_kidney: 555`, `pancreas: 554`, `lung: 551`, `left_kidney: 550`, `spleen: 550`, `heart: 522`, `bladder: 469`, `thyroid: 320`.

---

## 3. Step 2 — Anatomy Baselines (Test Set, All 11 Organs)

### 3.1 Overall Summary (`n = 1,426` Test Subject–Organ Pairs)

| Method | Centroid Error (mm)<br>mean ± std (median) | Scale Error (%)<br>mean ± std (median) | 3D IoU<br>mean ± std (median) | Infer (ms) |
|---|---:|---:|---:|---:|
| `global_mean_shape` | 39.16 ± 37.95 (29.73) | 33.86 ± 42.61 (23.26) | 0.266 ± 0.179 (0.266) | 1.58 |
| `skin_only` | 40.25 ± 30.44 (33.35) | 34.26 ± 42.87 (23.31) | 0.247 ± 0.173 (0.242) | 1.97 |
| **`pca_subspace`** | **28.53 ± 20.86 (23.84)** | 33.96 ± 41.62 (23.62) | **0.300 ± 0.172 (0.293)** | 1.99 |
| `template_mean` | 51.75 ± 42.08 (41.53) | **30.39 ± 48.46 (19.40)** | 0.202 ± 0.162 (0.181) | 0.74 |
| `same_linear` | 33.81 ± 32.72 (27.14) | 33.68 ± 41.15 (22.89) | 0.281 ± 0.177 (0.274) | 2.20 |

- **Overall paired relative centroid reduction (`same_linear` vs. `template_mean`, `n = 1,426`):** **`34.67%`** (`95%` bootstrap CI: **`[31.84%, 37.22%]`**).
- **Right-kidney paired relative centroid reduction (`n = 139`):** **`38.86%`** (`95%` bootstrap CI: **`[32.54%, 44.38%]`**).
- *Context only (different dataset and cohort):* `arXiv:2604.25646` reported `31.6%` relative reduction on healthy whole-body `Quadra-HC` scans; these TotalSegmentator numbers are from a clinical CT cohort with varied FOV and pathology and are not described as matching or confirming the paper's figure.

### 3.2 Per-Organ Test Results: `same_linear` vs. `template_mean` (Paired Wilcoxon + Holm Correction)

| Organ | `n_test` | `template_mean` Cent. (mm)<br>mean ± std (med) | `same_linear` Cent. (mm)<br>mean ± std (med) | `same_linear` Scale (%) | `same_linear` IoU | `p_holm` (cent.) | `p_holm` (scale) | `p_holm` (IoU) | Sig. Imp. (cent.)? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `aorta` | 139 | 66.17 ± 48.15 (52.52) | 41.43 ± 33.83 (33.85) | 75.90 ± 53.87 | 0.234 ± 0.132 | `3.88e-9` | `7.53e-22` | `0.7294` | **Yes** |
| `bladder` | 118 | 25.53 ± 10.91 (25.15) | 15.03 ± 9.15 (13.22) | 24.24 ± 19.80 | 0.396 ± 0.145 | `2.50e-9` | `4.48e-9` | `1.62e-8` | **Yes** |
| `heart` | 128 | 66.97 ± 43.94 (56.28) | 45.08 ± 73.87 (32.21) | 28.76 ± 54.16 | 0.290 ± 0.175 | `1.15e-15` | `1.39e-4` | `1.04e-12` | **Yes** |
| `ivc` | 139 | 36.34 ± 37.54 (25.95) | 24.19 ± 22.25 (18.34) | 57.20 ± 19.01 | 0.207 ± 0.101 | `2.84e-9` | `9.74e-18` | `0.0034` | **Yes** |
| `left_kidney` | 139 | 44.38 ± 30.75 (38.47) | 28.61 ± 15.20 (26.01) | 24.61 ± 13.35 | 0.292 ± 0.150 | `4.34e-11` | `2.51e-12` | `2.30e-8` | **Yes** |
| **`right_kidney`** | **139** | **56.53 ± 42.36 (46.65)** | **34.56 ± 23.43 (28.65)** | **28.22 ± 48.29** | **0.248 ± 0.146** | **`6.88e-12`** | **`2.30e-20`** | **`3.50e-10`** | **Yes** |
| `liver` | 139 | 58.39 ± 53.53 (44.34) | 44.53 ± 31.90 (35.07) | 23.00 ± 15.27 | 0.328 ± 0.146 | `1.42e-8` | `0.0849` | `1.44e-5` | **Yes** |
| `lung` | 135 | 62.30 ± 35.25 (56.55) | 36.83 ± 26.96 (29.22) | 31.04 ± 54.36 | 0.481 ± 0.196 | `8.89e-17` | `1.30e-10` | `8.24e-17` | **Yes** |
| `pancreas` | 138 | 42.89 ± 37.62 (32.30) | 32.81 ± 19.68 (28.07) | 19.02 ± 24.29 | 0.190 ± 0.173 | `3.58e-4` | `0.4563` | `0.7294` | **Yes** |
| `spleen` | 135 | 58.54 ± 47.90 (48.11) | 37.54 ± 22.25 (33.58) | 31.94 ± 43.72 | 0.224 ± 0.151 | `1.42e-8` | `1.70e-13` | `4.12e-10` | **Yes** |
| `thyroid` | 77 | 46.63 ± 33.43 (36.16) | 26.15 ± 18.28 (23.29) | 17.06 ± 11.99 | 0.167 ± 0.175 | `1.42e-8` | `0.0031` | `2.17e-6` | **Yes** |

**Plainly stated (Step 2):**
- All **11 / 11** organs improved significantly in centroid error over `template_mean` (`p_holm ≤ 3.58e-4`).
- However, **`pca_subspace` (all trunk joints) outperformed `same_linear` (3 nearest joints) overall** on centroid error (`28.53` vs. `33.81 mm` mean; `23.84` vs. `27.14 mm` median) and 3D IoU (`0.300` vs. `0.281`), and `template_mean` had the lowest overall anisotropic scale error (`30.39%` vs. `33.68%`). Full-skeleton conditioning reduced variance on clinical outliers (e.g., `heart` std dropped from `73.87 mm` in `same_linear` to `21.69 mm` in `pca_subspace`).

---

## 4. Step 3 — Corrected Single-Window Visibility & Feedback Loop

### 4.1 Corrected Single-Window Visibility (`139` Test Subjects, Bone + Air Occlusion, Max Depth `15 cm`)

Visible surface is computed strictly as first-hit, front-facing mesh faces inside a single probe window (`25 × 13` discrete rays, conservative lower bound on fine meshes), occluded by real CT bone and air masks:

| Organ | `n_test` | Visible Surface (%)<br>mean ± std | Max Seen (%) | Rays Blocked (%)<br>mean ± std | Bone (%) | Air (%) |
|---|---:|---:|---:|---:|---:|---:|
| `lung` | 135 | 0.30 ± 0.31 | 1.58 | 5.02 ± 14.28 | 5.02 | 0.00 |
| `liver` | 138 | 0.34 ± 0.52 | 3.68 | 30.34 ± 42.37 | 2.98 | 27.36 |
| `heart` | 128 | 0.45 ± 1.43 | 10.37 | 52.49 ± 48.13 | 2.85 | 49.64 |
| `aorta` | 137 | 0.47 ± 0.87 | 7.44 | 47.40 ± 47.25 | 3.12 | 44.28 |
| `ivc` | 138 | 1.23 ± 0.99 | 6.59 | 24.76 ± 39.27 | 1.82 | 22.93 |
| `spleen` | 135 | 1.40 ± 2.07 | 14.20 | 38.92 ± 44.67 | 3.94 | 34.97 |
| `pancreas` | 136 | 2.75 ± 1.91 | 9.63 | 22.86 ± 36.47 | 0.86 | 22.00 |
| **`right_kidney`** | **139** | **2.83 ± 1.50** | **10.25** | **12.72 ± 29.65** | **1.63** | **11.09** |
| `left_kidney` | 139 | 2.89 ± 1.40 | 7.25 | 10.25 ± 26.12 | 2.97 | 7.28 |
| `bladder` | 117 | 4.52 ± 1.80 | 10.35 | 2.04 ± 10.45 | 0.00 | 2.04 |
| `thyroid` | 77 | 9.70 ± 4.33 | 18.00 | 12.98 ± 24.22 | 2.33 | 10.65 |

### 4.2 Right-Kidney Online Feedback Loop (`n = 139` Test Subjects, Realistic Noisy Observations)

| Touch | Online Updated Centroid Error (mm)<br>mean ± std | Static Prior (mm) | Acceptance Rate (%) |
|---:|---:|---:|---:|
| 0 | 39.99 ± 96.22 | 39.99 | 100.0 |
| 1 | 32.24 ± 96.74 | 39.99 | 82.7 |
| 2 | 31.27 ± 96.72 | 39.99 | 84.2 |
| 4 | 31.16 ± 96.72 | 39.99 | 84.2 |
| 6 | 31.11 ± 96.72 | 39.99 | 84.2 |
| 8 | **31.05 ± 96.72** | 39.99 | 83.5 |

*Note:* The mean error drops by `8.94 mm` (`−22.4%`) within 8 touches; the large standard deviation (`±96.7 mm`) is driven by the extreme unstandardized outlier `s0048` whose initial prior misses by `179–1,516 mm` (see Section 7).

---

## 5. Step 5 — Right-Kidney SSM & Shape-Conditioned Prior Reconstruction

### 5.1 Statistical Shape Model & Prior QA (`train = 333`, `val = 83`)

- **Template:** `s1241` (`1,452` vertices, `2,900` faces, `mean_rms = 3.29 cm`).
- **Non-rigid correspondence QA:** mean symmetric error **`2.42 mm`**, max **`9.05 mm`**.
- **PCA subspace (≥95% variance):** **`K = 146` modes** explaining **`95.03%`** variance.
- **Leave-one-out PCA vertex error:** **`1.59 ± 0.68 mm`**.
- **New `proposed_shape_prior`:** 44-D skeleton + body Ridge regression (`best_alpha = 500.0` tuned on `val`) predicting `[t (3), rotvec_delta (3), log_s (1), b (146)]` with full `LedoitWolf` validation residual covariance (`shrinkage = 0.556`, mean `|off-diag corr| = 0.035`).
- **Pose-only baseline `proposed_map`:** standardized 10-D 3-joint Ridge (`best_alpha = 1.0`, `val_sigma_pos_mm = [56.14, 28.23, 26.39]`, `val_sigma_log_scale = 0.2908`) + diagonal PCA eigenvalue prior.
- **Mean CPU runtime (`proposed_shape_prior`):** **`0.766 ± 0.346 s / fit`**.

### 5.2 Test-Set Results (`n = 139`, Hidden-Surface ASSD = Primary Metric)

Wilcoxon + Holm-Bonferroni p-values compare `proposed_shape_prior` against each baseline at the same observed fraction (`*` marks cases where the baseline *beat* `proposed_shape_prior`).

| Seen (Tgt / Ach.) | Method | Overall ASSD (mm)<br>mean ± std (med) | **Hidden ASSD (mm)**<br>mean ± std (med) | Seen ASSD (mm) | HD95 (mm)<br>mean ± std | 3D Dice<br>mean ± std | Centroid (mm)<br>mean ± std | `p_holm` ASSD | `p_holm` Hidden |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **0% (0.00%)** | `same_template` | 26.87 ± 124.87 (12.76) | 27.59 ± 125.52 (12.53) | — | 51.26 ± 126.78 | 0.367 ± 0.176 | 42.93 ± 127.25 | `1.11e-7` | `0.0014` |
| 0% (0.00%) | `template_icp` | 18.14 ± 42.15 (11.32) | 19.58 ± 42.79 (12.83) | — | 37.27 ± 45.98 | 0.370 ± 0.200 | 36.25 ± 46.10 | `0.5035` | `0.4899` |
| 0% (0.00%) | `ssm_no_prior` | 18.18 ± 42.19 (11.45) | 19.63 ± 42.87 (12.69) | — | 37.28 ± 46.01 | 0.370 ± 0.199 | 36.25 ± 46.10 | `0.5035` | `0.4899` |
| 0% (0.00%) | `proposed_map` | 18.07 ± 42.57 (11.29) | 18.58 ± 43.76 (11.64) | — | 36.67 ± 46.88 | **0.394 ± 0.207** | 36.25 ± 46.10 | `0.5035` | `0.0282` |
| 0% (0.00%) | **`proposed_shape_prior`** | **15.80 ± 16.70 (11.14)** | **17.43 ± 17.29 (11.78)** | — | **33.66 ± 22.06** | 0.383 ± 0.197 | **33.31 ± 23.02** | — | — |
| **5% (4.76%)** | `same_template` | 26.87 ± 124.87 (12.76) | 28.65 ± 125.31 (13.50) | 18.80 | 51.26 ± 126.78 | 0.367 ± 0.176 | 42.93 ± 127.25 | `1.51e-10` | `0.0124` |
| 5% (4.76%) | `template_icp` | 15.42 ± 10.24 (13.70) | 18.79 ± 10.74 (17.30) | 4.88 | 36.13 ± 15.50 | 0.311 ± 0.178 | 29.53 ± 15.65 | `3.79e-16` | `2.87e-10` |
| 5% (4.76%) | `ssm_no_prior` | 12.35 ± 10.34 (10.14) | 14.36 ± 10.08 (12.56) | 2.36 | 29.51 ± 15.30 | 0.393 ± 0.137 | 24.64 ± 15.16 | `0.0060` | `9.88e-9`* |
| 5% (4.76%) | `proposed_map` | 12.48 ± 10.15 (10.30) | **13.46 ± 10.01 (11.42)** | 2.45 | 29.87 ± 14.85 | **0.405 ± 0.142** | 24.78 ± 15.14 | `0.0007` | **`2.03e-19`*** |
| 5% (4.76%) | **`proposed_shape_prior`** | **12.03 ± 10.45 (9.80)** | 15.45 ± 10.44 (13.12) | **2.32** | **28.46 ± 14.37** | 0.387 ± 0.129 | **24.51 ± 15.09** | — | — |
| **10% (9.50%)** | `same_template` | 26.87 ± 124.87 (12.76) | 29.31 ± 125.20 (14.23) | 19.39 | 51.26 ± 126.78 | 0.367 ± 0.176 | 42.93 ± 127.25 | `3.18e-16` | `6.52e-5` |
| 10% (9.50%) | `template_icp` | 13.67 ± 10.32 (11.71) | 17.18 ± 10.80 (14.85) | 5.19 | 31.46 ± 15.60 | 0.358 ± 0.190 | 26.40 ± 15.97 | `6.01e-15` | `1.11e-6` |
| 10% (9.50%) | `ssm_no_prior` | 10.94 ± 10.26 (8.79) | 14.15 ± 10.13 (12.15) | **2.42** | 27.07 ± 14.60 | 0.446 ± 0.129 | 22.94 ± 15.12 | `8.85e-7` | `0.0013`* |
| 10% (9.50%) | `proposed_map` | 11.12 ± 10.16 (9.00) | **13.38 ± 10.05 (11.48)** | 2.47 | 27.31 ± 14.66 | **0.453 ± 0.138** | 23.09 ± 15.08 | `6.19e-7` | **`2.22e-16`*** |
| 10% (9.50%) | **`proposed_shape_prior`** | **10.82 ± 10.57 (8.59)** | 14.73 ± 10.50 (12.35) | 2.43 | **26.18 ± 14.55** | 0.451 ± 0.127 | **22.90 ± 15.06** | — | — |
| **30% (28.52%)** | `same_template` | 26.87 ± 124.87 (12.76) | 30.91 ± 124.85 (15.86) | 22.35 | 51.26 ± 126.78 | 0.367 ± 0.176 | 42.93 ± 127.25 | `1.15e-19` | `9.74e-17` |
| 30% (28.52%) | `template_icp` | 8.19 ± 10.71 (5.99) | 11.18 ± 10.58 (9.60) | 4.21 | 20.28 ± 15.69 | 0.630 ± 0.187 | **14.09 ± 16.15** | `0.0294` | `0.0020`* |
| 30% (28.52%) | `ssm_no_prior` | **7.92 ± 10.72 (5.70)** | 11.63 ± 10.40 (9.60) | **2.57** | 20.76 ± 15.28 | 0.641 ± 0.162 | 16.27 ± 15.53 | `0.0004` | `0.2179` |
| 30% (28.52%) | `proposed_map` | 8.07 ± 10.67 (5.82) | **10.84 ± 10.30 (8.71)** | 2.63 | 21.10 ± 15.62 | 0.642 ± 0.167 | 16.38 ± 15.52 | `0.0004` | **`4.31e-14`*** |
| 30% (28.52%) | **`proposed_shape_prior`** | 7.93 ± 11.06 **(5.55)** | 12.06 ± 10.85 (9.80) | 2.59 | **19.95 ± 15.06** | **0.646 ± 0.163** | 16.26 ± 15.54 | — | — |
| **50% (47.43%)** | `same_template` | 26.87 ± 124.87 (12.76) | 31.64 ± 124.83 (17.12) | 24.11 | 51.26 ± 126.78 | 0.367 ± 0.176 | 42.93 ± 127.25 | `5.02e-20` | `1.34e-18` |
| 50% (47.43%) | `template_icp` | 7.11 ± 10.87 (4.78) | 10.42 ± 10.76 (8.03) | 4.24 | 17.74 ± 15.99 | 0.699 ± 0.188 | **10.72 ± 16.54** | `6.35e-12` | `0.1679` |
| 50% (47.43%) | `ssm_no_prior` | **6.40 ± 11.00 (4.11)** | 9.75 ± 10.58 (7.82) | **2.49** | 16.44 ± 15.85 | 0.756 ± 0.185 | 11.94 ± 16.09 | `0.0232` | `0.5674` |
| 50% (47.43%) | `proposed_map` | 6.48 ± 10.87 (4.23) | **9.11 ± 10.48 (7.05)** | 2.53 | 16.56 ± 15.80 | 0.752 ± 0.190 | 11.92 ± 16.10 | `0.0003` | **`6.23e-11`*** |
| 50% (47.43%) | **`proposed_shape_prior`** | 6.46 ± 11.34 **(4.05)** | 10.11 ± 11.12 (7.66) | 2.50 | **15.89 ± 15.60** | **0.761 ± 0.186** | 12.00 ± 16.10 | — | — |

**Plainly stated (Step 5):**
- **Where `proposed_shape_prior` won:** It cut the `0%` prior-only error variance by **`2.5×–7.5×`** (`std 16.70 mm` vs. `42.57 mm` for `proposed_map` and `124.87 mm` for `same_template`), dropped the extreme `s0048` prior-only error by **`10×`** (`1,482.7 → 149.8 mm`), achieved the **lowest median overall ASSD at every fraction (`11.14, 9.80, 8.59, 5.55, 4.05 mm`)**, achieved the **lowest HD95 at all 5 levels (`33.66 → 15.89 mm`)**, achieved the **highest Dice at `30%` (`0.646`) and `50%` (`0.761`)**, and significantly beat all 4 baselines on overall ASSD at `5%` and `10%` (`p_holm ≤ 0.0060`).
- **Where `proposed_shape_prior` did NOT beat a baseline:** On **hidden-surface ASSD (primary metric)**, the simpler diagonal PCA prior **`proposed_map` consistently beat `proposed_shape_prior`** at `5%, 10%, 30%,` and `50%` seen (`p_holm ≤ 6.23e-11`; e.g., `9.11` vs. `10.11 mm` mean and `7.05` vs. `7.66 mm` median at `50%`). Because `n_val = 83 < D = 153`, the Ledoit-Wolf full covariance under-regularizes weakly observed tail shape modes relative to exact `b_k / √λ_k` shrinkage. At `30%` and `50%`, `template_icp` also achieved better centroid error (`14.09 / 10.72 mm` vs. `16.26 / 12.00 mm`, `p_holm ≤ 2.14e-8`).

---

## 6. Step 6 — Fixed Dynamic Next-Best-View & Consistency Check

Fixes applied: (1) candidate clinical skin poses recomputed around the **current estimated kidney center** after every view; (2) same observation-centroid warm start as Step 5; (3) candidate scored by normalized expected variance reduction over **not-yet-observed** surface minus angular-similarity penalty (`w = 0.35`); (4) cumulative observed surface % logged after every view.

### 6.1 Metrics vs. Number of Ultrasound Views (`n = 139` Test Subjects, `random_valid` = 5 Seeds)

| View | `proposed_nbv`<br>ASSD / Hid / Dice / Cov% | `fixed_sweep`<br>ASSD / Hid / Dice / Cov% | `random_valid` (5 seeds)<br>ASSD / Hid / Dice / Cov% |
|---:|---:|---:|---:|
| 0 | 15.80 / 17.43 / 0.383 / 0.0% | 15.80 / 17.43 / 0.383 / 0.0% | 15.80 / 17.40 / 0.383 / 0.0% |
| 1 | **8.85** / **12.16** / **0.608** / **26.4%** | 11.10 / 14.18 / 0.471 / 15.3% | 10.18 / 13.25 / 0.579 / 21.0% |
| 2 | **7.28** / **10.51** / **0.710** / **38.7%** | 9.31 / 12.70 / 0.549 / 24.4% | 8.68 / 12.16 / 0.655 / 31.9% |
| 3 | **6.49** / **10.15** / **0.730** / **45.1%** | 8.62 / 12.23 / 0.586 / 29.3% | 8.08 / 11.80 / 0.684 / 38.2% |
| 4 | **6.33** / **10.42** / **0.737** / **47.7%** | 8.11 / 11.95 / 0.614 / 33.2% | 7.81 / 11.77 / 0.698 / 41.8% |
| 6 | **6.20** / **10.73** / **0.742** / **50.4%** | 7.50 / 11.60 / 0.652 / 38.7% | 7.21 / 11.57 / 0.719 / 46.8% |
| 8 | **6.20** / **11.00** / **0.741** / **51.8%** | 6.96 / 11.41 / 0.686 / 44.7% | 6.93 / 11.62 / 0.725 / 49.3% |

- **View 8 medians:** `proposed_nbv` **`4.51 mm`** (hid `9.34`, Dice **`0.778`**, cov **`54.23%`**) vs. `fixed_sweep` `5.16 mm` (hid `9.93`, Dice `0.715`, cov `47.48%`) vs. `random_valid` `4.54 mm` (hid `9.39`, Dice `0.766`, cov `52.20%`).
- **Views needed to reach `ASSD < 3.0 mm`:** **`None`** for all 3 strategies within 8 views.

### 6.2 Paired Wilcoxon Tests (`proposed_nbv` vs. Baselines at Views 4 and 8)

| Comparison | `p_assd` | `p_hidden_assd` | `p_coverage` |
|---|---:|---:|---:|
| View 4 vs. `fixed_sweep` | **`8.65e-21`** | **`2.41e-15`** | **`6.73e-23`** |
| View 4 vs. `random_valid` | **`7.24e-11`** | **`8.66e-5`** | **`7.15e-21`** |
| View 8 vs. `fixed_sweep` | **`1.02e-19`** | **`1.18e-4`** | **`3.46e-22`** |
| View 8 vs. `random_valid` | **`2.79e-5`** | `0.1032` **(NS)** | **`2.38e-12`** |

### 6.3 Equal-Coverage Consistency Check (vs. Step 5 Interpolated at Final Coverage)

| Strategy | Final Coverage (%) | NBV Final ASSD (mm) | Step 5 Interp. ASSD (mm) | Ratio (`NBV / Step 5`) | `> 20%` Worse? |
|---|---:|---:|---:|---:|:---:|
| `proposed_nbv` | 51.75% | **6.20** | 6.46 | **`0.959×`** (4.1% better) | **No (PASS)** |
| `fixed_sweep` | 44.65% | 6.96 | 6.68 | `1.042×` | **No (PASS)** |
| `random_valid` | 49.28% | 6.93 | 6.46 | `1.072×` | **No (PASS)** |

**Plainly stated (Step 6):**
- Fixing dynamic re-aiming and angular-diversity penalties **completely reversed** the earlier small-dataset failure: **`proposed_nbv` beat both `fixed_sweep` and `random_valid` on overall ASSD and coverage at both 4 and 8 views (`p ≤ 2.79e-5`)**, cut zero-observation episodes to **`1/139`**, and **passed the consistency check** (`0.959×` of Step 5 error at equal coverage).
- However, at view 8, **`proposed_nbv` hidden-surface ASSD was NOT significantly better than `random_valid` (`p = 0.1032`, NS)**, and **no strategy reached `ASSD < 3.0 mm` within 8 views** because one-sided abdominal/flank access limits maximum reachable kidney surface to ~52%.

---

## 7. Failure Cases & Root Causes

1. **Extreme anatomy/coordinate outlier (`s0048`):** Produced `178.95–341.89 mm` right-kidney error in Step 2 (`heart: 806.2 mm`, `aorta: 290.9 mm`, `liver: 264.7 mm`), **`1,482.66 mm`** `same_template` ASSD in Step 5 (`499.13 mm` `proposed_map` at 0%, **`149.84 mm` `proposed_shape_prior` at 0%**), and `0` observed hits across all 8 views in Step 6 (`150.43 mm` ASSD, `Dice = 0.000`). Once given `5–50%` observations in Step 5, the warm start reduced `s0048` to `6.70–7.33 mm`. This single subject dominates mean std across Steps 2, 3b, 5, and 6.
2. **Single-window prior misses (`7/139` subjects in Step 5):** `s0445, s0536, s0555, s0665, s0805, s1023, s1289` received **`0` observed points** from the single-window prior miss, causing Step 5 worst-case `s0536` (`ASSD = 89.76 mm`, `Dice = 0.000`). Step 6 dynamic re-aiming recovered **5 of those 7** (`s0536 → 5.62 mm`, `s0555 → 5.96 mm`, `s1289 → 6.55 mm`, `s0445 → 7.76 mm`), leaving only `s0048` (`0` hits) and `s1023` (`1` hit, `61.33 mm`).
3. **One-sided hidden-wall saturation (Step 6):** Even after `proposed_nbv` reaches `~52%` coverage, the anterior/medial wall remains shadowed by bowel gas and vertebral bone; hidden-surface ASSD slightly crept from `10.15 mm` (view 3) to `11.00 mm` (view 8) as fitting focused tightly on the richly observed flank surface with an under-regularized `LedoitWolf` tail covariance.
4. **Qualitative picks (`30%` seen, `proposed_shape_prior`):** Best **`s0916`** (`ASSD = 3.23 mm`, `hidden = 4.82 mm`), median **`s0668`** (`5.55 mm`, `10.34 mm`), worst **`s0536`** (`89.76 mm`, `87.46 mm`; zero-obs miss).

---

## 8. Figures & Deliverables

All figures are saved as both vector **`.pdf`** and 300-DPI **`.png`** in `same_extension_results/figures/`:

1. `fig1_pipeline_overview.{pdf,png}` — Closed-loop pipeline with shape-conditioned prior and dynamic NBV.
2. `fig6_visibility_per_organ.{pdf,png}` — Corrected per-organ visibility with real bone and air occlusion.
3. `fig_feedback_loop_rk.{pdf,png}` — Right-kidney online Bayesian feedback loop (`n = 139`, mean ± std).
4. `fig_reconstruction_bars.{pdf,png}` — Overall ASSD, hidden-surface ASSD, and Dice across `0/5/10/30/50%` seen.
5. `fig5_qualitative_kidneys.{pdf,png}` — Best (`s0916`), median (`s0668`), and worst (`s0536`) test kidneys at `30%` seen.
6. `fig4_nbv_assd_vs_views.{pdf,png}` — Overall ASSD, hidden-surface ASSD, and cumulative coverage vs. views (`0..8`).

Additional deliverables in `same_extension_results/`:
- `splits.json` — Fixed `seed = 42`, `333 / 83 / 139` subject split + full exclusion log.
- `tables/{anatomy_baselines, anatomy_overall_summary, visibility_per_organ, feedback_loop_rk, reconstruction_results, nbv_results}.csv`
- `cache_full/{step2_stats, ssm_qa, step5_meta, step6_nbv_summary}.json`
- `RESULTS.pdf` — Formatted publication-style PDF copy of this report.

---

## 9. Exact Reproducible Commands

Run from repository root using the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -u same_extension_results\scripts\download_full_totalseg.py
.\.venv\Scripts\python.exe -u same_extension_results\scripts\v2_prepare_full.py scan
.\.venv\Scripts\python.exe -u same_extension_results\scripts\v2_prepare_full.py prepare
.\.venv\Scripts\python.exe -u same_extension_results\scripts\v2_step2_baselines.py
.\.venv\Scripts\python.exe -u same_extension_results\scripts\v2_step3_visibility.py
.\.venv\Scripts\python.exe -u same_extension_results\scripts\v2_step5_shape_prior.py
.\.venv\Scripts\python.exe -u same_extension_results\scripts\v2_step6_nbv.py
.\.venv\Scripts\python.exe -u same_extension_results\scripts\v2_step7_figures.py
```
