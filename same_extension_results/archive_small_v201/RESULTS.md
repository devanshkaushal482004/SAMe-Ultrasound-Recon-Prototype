# Right-Kidney Full-Shape Reconstruction & Next-Best-View Extension of SAMe

**Reference Context:** *SAMe: A Semantic Anatomy Mapping Engine for Robotic Ultrasound* (Zhang et al., `arXiv:2604.25646v2`).  
**Scope:** Anatomy priors (11 organs + right kidney), visibility audit, right-kidney online Bayesian feedback loop, full right-kidney statistical shape model (SSM) reconstruction from partial ultrasound observations, and closed-loop next-best-view (NBV) selection.  
**Out of Scope:** Language/clinical-text grounding, demo workstation results, and unit-test counts are intentionally excluded from this report.

---

## 1. Housekeeping, Fallbacks & Log

### Secret / Token Scan (Step 0)
- **Git history:** No `.git` directory exists in this workspace, so no git commit history exists to scan.
- **Working-tree scan:** Scanned all source, config, script, and markdown files (excluding `.venv/`, `data/raw/`, `data/processed/`, and binary PDFs) for Gemini (`AQ.*`, `AIza*`), Anthropic (`sk-ant-*`), Hugging Face (`hf_*`), Oracle (`ocid1.*`), private-key headers, and hardcoded credential assignments.
- **Result:** **`0` secrets found on disk.** `.env` is listed in `.gitignore`. *(Reminder: any API keys/tokens previously pasted into chat sessions should still be rotated as standard hygiene.)*

### Logged Fallbacks & Deviations
1. **`SonoGymLite` simulator unavailable locally:** Step 4 fell back to the corrected Step 3 first-hit, front-facing, bone-and-air-occluded ray-casting observation model operating directly on raw TotalSegmentator v2.0.1 NIfTI meshes.
2. **Dataset eligible count (`66` vs. nominal `102`):** After permanently excluding `s0058` (reserved for a separate physical phantom), requiring cached skin + real skeleton + `right_kidney`, requiring non-empty raw `rib_*` and `vertebrae_*` masks, and excluding **`20` subjects whose right kidney was truncated at the CT volume z-border** (`107–1,048` voxels touching the top or bottom slice), exactly **`66` complete subjects** remained. A fixed seeded split (`seed = 42`) preserving the requested `54 : 15 : 33` ratio produced **`train = 35`, `val = 10`, `test = 21`**.
3. **Installed packages:** `open3d`, `pyvista`, `pycpd`, and `statsmodels` are not installed; all registration (Laplacian-regularized non-rigid deformation), statistics (paired Wilcoxon signed-rank, Holm-Bonferroni correction, 10,000-resample bootstrap CI), and geometry (`trimesh`, `skimage`, `scipy`, `numpy`) were implemented without external dependencies.
4. **Visibility audit bugs fixed (Step 3):** The original demo visibility helper (`same_proto/viewer/acoustic.py`) inflated visibility (e.g., `100%` on thyroid) by (i) marking exit-wall (`far_pt`) hits as seen, (ii) expanding every hit into a `1.0 cm` 3D sphere, and (iii) ignoring air/lung/trachea/colon-gas occlusion. The new evaluator (`obs_model.py`) also fixed inward-wound Marching Cubes signed-volume normals (`mesh.volume < 0`).
5. **SSM alignment bugs caught during build (Step 5):** (i) Principal-axis flipping caused bean-shaped pole/hilum flips in the kidney SSM; switched to anatomically locked ACS-frame ICP initialization. (ii) A Procrustes rotation transpose (`X @ R` vs. `X @ R.T`) inflated leave-one-out PCA vertex error from `2.15 mm` to `9.59 mm`; fixed and verified via leave-one-out check.
6. **Prior calibration for MAP reconstruction (Step 5):** Using underestimated training-split residuals (`[8.0, 18.6, 18.4] mm`) together with `soft_l1` loss trapped the initial MAP fit at outlier priors. Switched to exact Gaussian MAP (`loss = "linear"`), validation-split calibrated prior std (`[10.05, 31.08, 17.60] mm`, zero test leakage), and observation-centroid warm start.
7. **Discrete-ray conservative visibility vs. continuous coverage:** In Step 3 single-window auditing, discrete `33 × 17 = 561` rays sample only the specific mesh triangles hit, yielding a conservative lower bound on large fine-triangulated organs (liver, lung, heart). For Step 5 controlled `10% / 30% / 50%` experiments, face-center bone+air-occluded visibility achieved exact target coverages (`10.01%`, `30.05%`, `50.13%`).

---

## 2. Dataset & Fixed Split (`splits.json`)

- **Source:** `TotalSegmentator_dataset_small_v201` (CC BY 4.0, Zenodo `10.5281/zenodo.10047263`).
- **Cached subjects scanned:** `102`
- **Excluded (`36` subjects):**
  - `s0058` (`1`): permanently excluded — reserved for separate physical kidney phantom.
  - Missing `right_kidney` in cached organs (`12`): `s0223, s0310, s0363, s0419, s0425, s0481, s0573, s0582, s0999, s1042, s1359, s1399`.
  - Missing real skeleton/bone cloud (`3`): `s0454, s0815, s1378`.
  - Right kidney truncated at CT z-border (`20`, `> 50` voxels on slice `0` or `-1`): `s0357, s0407, s0511, s0522, s0747, s0811, s0866, s0908, s0914, s1144, s1164, s1167, s1221, s1245, s1337, s1353, s1370, s1385, s1389, s1401`.
- **Eligible complete subjects:** **`66`**
- **Fixed split (`seed = 42`):** **`train = 35`, `val = 10`, `test = 21`** (all reported metrics use the **`test`** set only).

---

## 3. Step 2 — Anatomy Baselines (Test Set, All 11 Organs + Right Kidney)

Five methods matching the anatomy ablation structure of `arXiv:2604.25646`:
1. `global_mean_shape` — Ridge regression from global skin bounding-box dimensions only (no local skeleton).
2. `skin_only` — Ridge regression from skin cross-section widths, AP depths, and centroids at 3 trunk heights.
3. `pca_subspace` — Ridge regression from PCA-compressed full trunk joint coordinates (95% train variance).
4. `template_mean` — unconditioned population mean placement/scale with `SO(3)` mean rotation.
5. `same_linear` — SAMe 10-D explicit features from the 3 nearest trunk-whitelist joints.

Ridge regularization `alpha` was selected strictly on the `val` split.

### 3.1 Overall Summary Across All Test `(Subject, Organ)` Pairs (`n = 224`)

| Method | Centroid Error (mm) `mean ± std` | Centroid Median (mm) | Scale Error (%) `mean ± std` | Scale Median (%) | 3D IoU `mean ± std` | 3D IoU Median | Mean CPU Infer (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `global_mean_shape` | `30.30 ± 15.95` | `27.54` | `18.18 ± 29.23` | `13.08` | `0.331 ± 0.204` | `0.342` | `0.56` |
| `skin_only` | `32.50 ± 19.36` | `28.93` | `19.36 ± 29.14` | `13.85` | `0.315 ± 0.200` | `0.309` | `0.56` |
| `pca_subspace` | `28.73 ± 17.15` | `23.58` | `18.12 ± 27.45` | `13.22` | `0.341 ± 0.196` | `0.333` | `0.74` |
| `template_mean` | `37.45 ± 19.92` | `35.07` | `19.33 ± 29.53` | `13.91` | `0.261 ± 0.201` | `0.273` | `0.11` |
| `same_linear` | `31.07 ± 24.37` | `23.41` | `18.14 ± 27.11` | `13.19` | `0.335 ± 0.214` | `0.341` | `0.56` |

*(Exact full-precision `std` and `median` for every method/organ are stored in `tables/anatomy_overall_summary.csv` and `tables/anatomy_baselines.csv`.)*

- **Overall paired relative centroid-error reduction (`same_linear` vs. `template_mean`, `n = 224` pairs):** **`17.05%` (`95%` bootstrap CI: `[8.97%, 24.46%]`, 10,000 resamples).**
- **Right-kidney paired relative centroid-error reduction (`n = 21`):** **`1.65%` (`95%` bootstrap CI: `[-24.31%, 23.79%]`).**
- *Context only (different datasets, not directly comparable):* Zhang et al. (`arXiv:2604.25646`) reported `31.6%` relative reduction on healthy whole-body `Quadra-HC` controls.

### 3.2 Per-Organ Test Results: `same_linear` vs. `template_mean` (Paired Wilcoxon + Holm-Bonferroni)

| Organ | `n_test` | Template Mean (mm) | SAMe Linear (mm) | Template Median (mm) | SAMe Median (mm) | SAMe Scale Err. (%) | SAMe IoU | `p_raw` (centroid) | `p_holm` (centroid) | `p_holm` (IoU) | Sig. Improved? (`p_holm < 0.05`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ivc` | `21` | `36.74 ± 15.08` | `20.88 ± 13.86` | `36.34` | `16.33` | `15.74 ± 17.18` | `0.337 ± 0.185` | `0.00043` | **`0.0047`** | **`0.0089`** | **Yes** |
| `pancreas` | `21` | `42.13 ± 12.98` | `31.16 ± 13.61` | `38.30` | `33.63` | `17.62 ± 10.59` | `0.195 ± 0.200` | `0.00375` | **`0.0375`** | `0.3656` | **Yes** |
| `lung` | `20` | `49.96 ± 17.52` | `29.54 ± 31.06` | `49.01` | `18.92` | `11.66 ± 5.85` | `0.579 ± 0.202` | `0.01208` | `0.1087` | `0.0502` | No (NS) |
| `left_kidney` | `20` | `34.78 ± 12.67` | `27.25 ± 13.30` | `31.72` | `22.90` | `16.61 ± 13.36` | `0.312 ± 0.173` | `0.01718` | `0.1375` | `0.0502` | No (NS) |
| `thyroid` | `17` | `42.29 ± 9.61` | `28.75 ± 19.22` | `42.17` | `21.46` | `17.82 ± 10.54` | `0.150 ± 0.113` | `0.03479` | `0.2435` | **`0.0089`** | No (centroid NS; scale `p_holm=0.0032`, IoU sig.) |
| `heart` | `20` | `38.63 ± 18.38` | `32.61 ± 17.30` | `33.50` | `31.13` | `13.33 ± 8.59` | `0.392 ± 0.198` | `0.20245` | `1.0000` | `1.0000` | No (NS) |
| `bladder` | `21` | `18.86 ± 10.68` | `16.81 ± 12.53` | `17.24` | `12.84` | `18.02 ± 11.93` | `0.418 ± 0.151` | `0.41198` | `1.0000` | `0.9428` | No (NS) |
| `aorta` | `21` | `40.55 ± 39.77` | `41.94 ± 51.05` | `29.45` | `21.86` | `22.50 ± 22.86` | `0.405 ± 0.204` | `0.58540` | `1.0000` | `0.9428` | No (NS; worse mean) |
| `spleen` | `21` | `35.42 ± 17.73` | `35.40 ± 17.43` | `31.32` | `36.10` | `35.59 ± 78.01` | `0.226 ± 0.191` | `0.60915` | `1.0000` | `1.0000` | No (NS) |
| `liver` | `21` | `36.99 ± 18.09` | `40.29 ± 20.83` | `33.53` | `36.72` | `16.88 ± 13.27` | `0.384 ± 0.188` | `0.63330` | `1.0000` | `1.0000` | No (NS; worse mean) |
| `right_kidney` | `21` | `37.10 ± 16.34` | `36.48 ± 21.69` | `37.34` | `28.38` | `13.10 ± 7.54` | `0.264 ± 0.201` | `0.75929` | `1.0000` | `1.0000` | No (NS) |

**Plainly stated:** On this 66-subject clean split, **only `2 / 11` organs (`ivc`, `pancreas`)** achieved statistically significant centroid-error improvement after Holm-Bonferroni correction. **`right_kidney` did not improve significantly (`p_holm = 1.00`).** Overall, `same_linear` achieved the best median centroid error (`23.41 mm`), but **`pca_subspace` (`28.73 mm`)** and **`global_mean_shape` (`30.30 mm`)** achieved lower mean centroid error because `same_linear` exhibited higher extrapolation variance on `aorta` and `liver` with `n_train = 35`.

---

## 4. Step 3 — Corrected Single-Window Visibility & Right-Kidney Feedback Loop

### 4.1 Corrected Single-Window Visibility (Test Set, Max Depth `15 cm`, Bone + Air Occlusion)

| Organ | `n_test` | Visible Surface Area (%) `mean ± std` | Max Seen (%) | Organ-Aimed Rays Blocked (%) `mean ± std` | Blocked by Bone (%) | Blocked by Air (%) |
|---|---:|---:|---:|---:|---:|---:|
| `lung` | `20` | `0.62 ± 1.18` | `5.22` | `35.72 ± 34.56` | `35.72` | `0.00` |
| `liver` | `21` | `1.00 ± 0.61` | `2.92` | `18.32 ± 29.57` | `16.85` | `1.47` |
| `heart` | `20` | `1.03 ± 1.18` | `3.44` | `72.33 ± 34.82` | `37.68` | `34.65` |
| `aorta` | `21` | `1.73 ± 2.38` | `7.72` | `44.20 ± 47.46` | `14.98` | `29.22` |
| `ivc` | `20` | `5.09 ± 2.97` | `9.18` | `4.23 ± 12.41` | `0.00` | `4.23` |
| `spleen` | `21` | `6.50 ± 7.48` | `34.84` | `18.59 ± 28.46` | `6.11` | `12.48` |
| `right_kidney` | `21` | `6.65 ± 3.63` | `11.61` | `22.43 ± 40.39` | `0.58` | `21.85` |
| `left_kidney` | `20` | `7.95 ± 1.92` | `10.51` | `6.11 ± 18.57` | `0.62` | `5.49` |
| `pancreas` | `20` | `8.24 ± 4.72` | `13.63` | `17.17 ± 33.37` | `0.00` | `17.17` |
| `bladder` | `21` | `9.16 ± 3.54` | `20.03` | `2.29 ± 8.93` | `0.00` | `2.29` |
| `thyroid` | `17` | `21.59 ± 4.89` | `27.77` | `5.06 ± 6.52` | `2.24` | `2.82` |

*(No organ reaches 100%; `thyroid` dropped from the previous buggy `100.0%` down to `21.59% ± 4.89%`. See `figures/fig6_visibility_per_organ.pdf`.)*

### 4.2 Right-Kidney Online Bayesian Feedback Loop (All 21 Test Subjects, Realistic Observations)

Replaces the earlier single-case ground-truth CT liver test using `OnlineBayesianUpdater` driven by Step 4 noisy partial-surface observations (`σ = 1.5 mm`, pose error `2 mm / 2°`, bone/air shadow gating):

| Touches | `n_test` | Updated Error (mm) `mean ± std` | Static Prior Error (mm) | Update Acceptance Rate (%) |
|---:|---:|---:|---:|---:|
| `0` | `21` | `36.66 ± 19.05` | `36.66` | `100.0` |
| `1` | `21` | `26.72 ± 16.59` | `36.66` | `76.2` |
| `2` | `21` | `25.06 ± 16.60` | `36.66` | `71.4` |
| `3` | `21` | `24.51 ± 16.46` | `36.66` | `71.4` |
| `4` | `21` | `23.95 ± 16.27` | `36.66` | `76.2` |
| `5` | `21` | `23.88 ± 16.21` | `36.66` | `76.2` |
| `6` | `21` | `23.89 ± 16.18` | `36.66` | `71.4` |
| `7` | `21` | `23.82 ± 16.13` | `36.66` | `76.2` |
| `8` | `21` | `23.94 ± 16.06` | `36.66` | `76.2` |

---

## 5. Step 5 — Right-Kidney SSM & Full-Shape Reconstruction (Main Contribution)

### Statistical Shape Model QA (`35` training right kidneys, `cache/ssm_qa.json`)
- **Template subject:** `s1397` (`1,558` vertices, `3,112` faces, Taubin-smoothed).
- **Non-rigid registration correspondence QA:** mean symmetric surface error **`1.49 mm`**, worst training kidney **`3.25 mm`**.
- **PCA (`≥ 95%` variance):** **`K = 26` modes** explain **`95.58%`** of shape variance (`mean_rms = 3.59 cm`).
- **Training leave-one-out PCA vertex error:** **`2.15 ± 0.54 mm`**.
- **Mean reconstruction runtime (CPU, per test case):** **`0.168 ± 0.027 s`**.

### Test-Set Reconstruction Results (`n = 21` kidneys, `σ = 1.5 mm` noise, `2 mm / 2°` pose error)

| Surface Seen (Target / Achieved) | Method | ASSD (mm) `mean ± std` | HD95 (mm) `mean ± std` | Dice `mean ± std` | Centroid Err. (mm) `mean ± std` | Seen / Hidden ASSD (mm) | `p_holm` ASSD (vs. Proposed) | `p_holm` Centroid (vs. Proposed) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`10%` (`10.01%`)** | `same_template` | `17.82 ± 11.51` | `40.27 ± 20.84` | `0.265 ± 0.192` | `41.37 ± 21.48` | `9.77 / 17.55` | **`0.00048`** | **`0.00025`** |
| **`10%` (`10.01%`)** | `template_icp` | `10.48 ± 2.98` | `24.94 ± 7.36` | `0.352 ± 0.139` | `23.40 ± 9.27` | `4.73 / 11.90` | **`0.00016`** | **`0.01602`** |
| **`10%` (`10.01%`)** | `ssm_no_prior` | `8.25 ± 1.88` | `22.71 ± 6.74` | `0.370 ± 0.094` | `20.59 ± 7.89` | `2.67 / 11.83` | `0.7854` (NS) | `0.2029` (NS) |
| **`10%` (`10.01%`)** | **`proposed_map`** | **`8.28 ± 1.84`** | **`22.77 ± 6.68`** | **`0.357 ± 0.081`** | **`20.68 ± 7.73`** | **`2.66 / 11.95`** | — | — |
| **`30%` (`30.05%`)** | `same_template` | `17.82 ± 11.51` | `40.27 ± 20.84` | `0.265 ± 0.192` | `41.37 ± 21.48` | `11.70 / 19.38` | **`0.000006`** | **`0.000006`** |
| **`30%` (`30.05%`)** | `template_icp` | `6.68 ± 2.29` | `18.28 ± 7.13` | `0.535 ± 0.161` | `12.74 ± 6.39` | `4.29 / 7.95` | `0.4058` (NS) | `0.7474` (NS) |
| **`30%` (`30.05%`)** | `ssm_no_prior` | `5.96 ± 0.68` | `17.49 ± 3.06` | `0.505 ± 0.072` | `13.77 ± 3.36` | `3.04 / 9.77` | `0.6578` (NS) | `0.7474` (NS) |
| **`30%` (`30.05%`)** | **`proposed_map`** | **`5.94 ± 0.67`** | **`17.29 ± 3.00`** | **`0.495 ± 0.063`** | **`13.78 ± 3.29`** | **`3.03 / 9.77`** | — | — |
| **`50%` (`50.13%`)** | `same_template` | `17.82 ± 11.51` | `40.27 ± 20.84` | `0.265 ± 0.192` | `41.37 ± 21.48` | `13.65 / 19.66` | **`0.000003`** | **`0.000003`** |
| **`50%` (`50.13%`)** | `template_icp` | `4.47 ± 1.39` | `11.75 ± 4.33` | `0.665 ± 0.117` | `5.61 ± 2.38` | `3.66 / 5.89` | `1.0000` (NS) | **`0.00235`** *(ICP better)* |
| **`50%` (`50.13%`)** | `ssm_no_prior` | `4.32 ± 0.77` | `12.05 ± 2.94` | `0.662 ± 0.079` | `7.91 ± 2.05` | `2.89 / 7.67` | `0.9896` (NS) | **`0.04599`** |
| **`50%` (`50.13%`)** | **`proposed_map`** | **`4.29 ± 0.76`** | **`11.91 ± 2.96`** | **`0.655 ± 0.073`** | **`7.80 ± 2.18`** | **`2.88 / 7.63`** | — | — |

**Plainly stated — what beat baselines and what did NOT:**
- `proposed_map` **significantly outperformed `same_template`** across all fractions (`−53.5%`, `−66.6%`, `−75.9%` ASSD; `p_holm ≤ 0.00048`).
- `proposed_map` **significantly outperformed `template_icp` at `10%` seen** (`8.28` vs. `10.48 mm`, `p_holm = 0.00016`), and achieved the lowest mean and tightest variance ASSD at `30%` and `50%`, **but differences vs. `template_icp` were NOT significant on ASSD at `30%` (`p_holm = 0.41`) or `50%` (`p_holm = 1.00`)**.
- **`proposed_map` did NOT significantly outperform `ssm_no_prior`** at any surface fraction (`p_holm ≥ 0.66` ASSD) — because with observation-centroid warm start and wide calibrated prior std (`[10.1, 31.1, 17.6] mm`), observed points dominate the SAMe prior.
- **`template_icp` beat `proposed_map` on centroid error at `50%` (`5.61` vs. `7.80 mm`, `p_holm = 0.0024`) and slightly on Dice (`0.665` vs. `0.655`, NS).** The seen/hidden breakdown reveals why: the proposed SSM fits the **seen** patch tightly (`2.88 mm` vs. `3.66 mm`), but with `K = 26` modes and one-sided observations, the **hidden** back wall pulls slightly inward (`7.63 mm` vs. `5.89 mm`).

**Qualitative picks (`30%` seen, `figures/fig5_qualitative_kidneys.pdf`):** Best `s0727` (`4.80 mm`), Median `s1364` (`5.89 mm`), Worst `s0344` (`7.26 mm`).

---

## 6. Step 6 — Closed-Loop Next-Best-View Comparison (Up to 8 Views)

Candidate poses: `12` clinical right-side skin windows (`subcostal`, `intercostal`, `posterolateral flank`). `random_valid` averages `5` fixed seeds per subject before computing inter-subject std.

| Views | `proposed_nbv` ASSD (mm) | `fixed_sweep` ASSD (mm) | `random_valid` ASSD (mm) | `proposed_nbv` Dice | `fixed_sweep` Dice | `random_valid` Dice |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `18.52 ± 11.99` | `18.52 ± 11.99` | `18.43 ± 11.86` | `0.242` | `0.242` | `0.242` |
| `1` | **`14.96 ± 10.64`** | `15.88 ± 10.07` | `14.92 ± 8.33` | `0.245` | `0.231` | `0.234` |
| `2` | `14.20 ± 9.82` | `14.03 ± 9.45` | `14.32 ± 8.47` | `0.243` | `0.269` | `0.249` |
| `4` | `13.97 ± 9.68` | `12.94 ± 8.70` | `13.30 ± 8.53` | `0.254` | `0.283` | `0.277` |
| `6` | `13.43 ± 9.43` | `12.80 ± 8.84` | `12.92 ± 8.61` | `0.271` | `0.295` | `0.293` |
| `8` | `13.14 ± 9.33` | **`12.24 ± 8.78`** | `12.73 ± 8.64` | `0.275` | **`0.317`** | `0.300` |

- **Views required to reach `ASSD < 3.0 mm`:** **`None`** for all three strategies within 8 views.
- **View 8 paired Wilcoxon tests:**
  - `proposed_nbv` vs. `fixed_sweep`: `p = 0.5257` (not significant; **`fixed_sweep` had lower mean ASSD**).
  - `proposed_nbv` vs. `random_valid`: `p = 0.7593` (not significant; **`random_valid` had lower mean ASSD**).
- **Plainly stated:** **`proposed_nbv` did NOT beat `fixed_sweep` or `random_valid`.** Only on view `1` did it outperform `fixed_sweep` (`14.96` vs. `15.88 mm`) by avoiding an initially occluded subcostal window (`64` vs. `23` hit points).

---

## 7. Failure Cases & Likely Causes

1. **Zero-observation catastrophic miss (`s1358`, Step 6):** `prior["t0"]` missed the real kidney by **`87.97 mm`**, leaving `0` hit points across all 8 views (`ASSD = 46.96 mm`, `Dice = 0.000`). Candidate skin poses were computed once around the initial SAMe prior centroid and **never re-aimed** as the scan progressed.
2. **Severe prior misses reducing multi-view coverage (`s0903`, `s0344`, Step 6):** `s0903` (`65.15 mm` centroid error, `100` pts) and `s0344` (`52.37 mm` centroid error, `147` pts) grazed only one edge of the kidney because static poses aimed at the wrong prior centroid.
3. **Greedy view clustering vs. geometric diversity (Step 6):** `proposed_nbv` accumulated **more** points than `fixed_sweep` (`449` vs. `385` by view 8) yet achieved **worse** ASSD (`13.14` vs. `12.24 mm`), because high-visibility flank poses clustered on the same side of the kidney while `fixed_sweep` naturally spanned opposite anterior/lateral/posterior windows.
4. **One-sided hidden-wall collapse (`s0344` worst at `30%`, `s1348`, `s1379`, Step 5):** On `s0344`, seen ASSD was `3.25 mm` while hidden ASSD was **`14.40 mm`**. With `K = 26` PCA modes from only `35` training kidneys, one-sided observations under-constrain the unobserved wall, explaining why rigid `template_icp` outperformed the SSM on centroid error at `50%` seen.
5. **High variance in 3-joint linear priors (`aorta`, `liver`, `lung`, Step 2):** With `n_train = 35`, 10-D features from only 3 nearest trunk joints extrapolated poorly on extreme body shapes (`lung std = 31.06 mm`, `aorta std = 51.05 mm`).

---

## 8. Figures & Deliverables

### Figures (`same_extension_results/figures/`, vector PDF + 300 DPI PNG)
1. `fig1_pipeline_overview.{pdf,png}` — Closed-loop pipeline overview (SAMe prior → simulated view → shape update → next view).
2. `fig4_nbv_assd_vs_views.{pdf,png}` — ASSD (mm) vs. number of ultrasound views for all 3 strategies (mean ± shaded std band).
3. `fig5_qualitative_kidneys.{pdf,png}` — Best (`s0727`), median (`s1364`), and worst (`s0344`) test kidneys at `30%` surface seen, colored by distance to ground truth (mm).
4. `fig6_visibility_per_organ.{pdf,png}` — Corrected single-window visible surface (%) and bone/air blocked rays (%) across all 11 organs.
5. `fig_feedback_loop_rk.{pdf,png}` — Right-kidney online Bayesian feedback loop across all 21 test subjects.
6. `fig_reconstruction_bars.{pdf,png}` — ASSD (mm) and 3D Dice across `10%`, `30%`, `50%` surface seen.

### Tables (`same_extension_results/tables/`)
- `anatomy_baselines.csv` (Step 2 per-organ table with Holm-corrected Wilcoxon p-values)
- `anatomy_overall_summary.csv` (Step 2 overall summary)
- `visibility_per_organ.csv` (Step 3 corrected visibility audit)
- `feedback_loop_rk.csv` (Step 3b right-kidney feedback loop)
- `reconstruction_results.csv` (Step 5 reconstruction at `10/30/50%` with Holm-corrected Wilcoxon p-values)
- `nbv_results.csv` (Step 6 NBV comparison across `0..8` views)

---

## 9. Exact Reproducible Commands

Run from repository root using the project virtual environment:

```powershell
# Step 1: Build clean, z-border-checked subject split (s0058 excluded)
.\.venv\Scripts\python.exe -u same_extension_results\scripts\step1_build_splits.py

# Step 2: Anatomy baselines (5 methods x 11 organs, Wilcoxon + Holm, bootstrap CI)
.\.venv\Scripts\python.exe -u same_extension_results\scripts\step2_anatomy_baselines.py

# Step 3: Corrected first-hit bone+air-occluded visibility audit (also caches occluders)
.\.venv\Scripts\python.exe -u same_extension_results\scripts\step3_visibility_audit.py

# Step 5 (+ Step 3b): Right-kidney SSM build, reconstruction (10/30/50%), and feedback loop
.\.venv\Scripts\python.exe -u same_extension_results\scripts\step5_ssm_reconstruct.py

# Step 6: Closed-loop Next-Best-View vs. Fixed Sweep vs. Random (5 seeds, up to 8 views)
.\.venv\Scripts\python.exe -u same_extension_results\scripts\step6_nbv.py

# Step 7: Generate all vector PDF + 300 DPI PNG figures
.\.venv\Scripts\python.exe -u same_extension_results\scripts\step7_make_figures.py
```
