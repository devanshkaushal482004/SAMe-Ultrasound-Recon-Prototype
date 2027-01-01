# SAMe Extension — Canonical Benchmark Protocol (v2 — Single Source of Truth)

**Effective date:** 2027-01-01  
**Status:** Active protocol for all Phase 1–5 runs. All earlier reports under `archive_v1_reports/` used superseded assumptions and must **not** be mixed into comparisons with v2 numbers.

---

## 1. Dataset & Strict Split Governance
- **Source:** Full **TotalSegmentator v2.0.1** (`Zenodo 10.5281/zenodo.6802613`), `1,228` CTs → **`555` eligible** subjects (`train = 333`, `val = 83`, `test = 139`, `seed = 42`, saved in `splits.json`).
- **Permanent phantom hold-out:** **`s0058`** (69 yr F, thorax–abdomen–pelvis, right kidney `161.3 mL`, complete, 0 cysts) is **permanently excluded from EVERY train, validation, and test split**. It is reserved strictly for independent physical-phantom validation.
- **No test-set peeking:** All hyperparameters, Ridge `alpha`, covariance shrinkage, confidence thresholds, and outlier gates must be tuned strictly on `train` / `val` only.

## 2. Strict Test-Time Input Firewall
At test time, models and reconstruction loops may read **ONLY**:
1. **External skin-surface features** computed strictly in a **skin-anchored coordinate frame** (depth-camera stand-in — **ZERO** internal CT `pelvis_root`, hips, sacrum, spine, ribs, or organ masks!).
2. **Ultrasound observations** (simulated B-mode frames + noisy probe pose `2 mm / 2°`, or real tracked phantom/clinical B-mode sweeps).

CT volumes & organ masks remain allowed **only** for:
- Training shape/vessel priors and ultrasound segmenters
- Simulating acoustic bone/air occlusion and physics-based B-mode frames
- Computing ground-truth evaluation metrics after reconstruction finishes

## 3. Target Organs (`10` Ultrasound-Accessible Organs)
- **Solid / hollow PCA SSMs (`8`):** `right_kidney`, `left_kidney`, `liver`, `spleen`, `gallbladder`, `bladder`, `pancreas`, `thyroid`
- **Tubular vessel centerline + radius models (`2`):** `aorta`, `ivc` (with weighted radius variance)
- **Explicit exclusions:**
  - `lungs`: air reflects ~99.9% of ultrasound waves; full 3D lung mesh reconstruction is physically infeasible from B-mode alone.
  - `heart`: separate echocardiography track requiring apical/parasternal windows and ECG-gating (not static abdominal sweeps).

## 4. Unified Scan & Simulation Protocol
- **Probe origin:** Always ray-cast onto the patient's real `skin_v` surface (never floating at fixed `13 cm`).
- **No GT shortcuts:** No GT-centered test probes, no GT-centered Step 5 probes, and no direct GT-mesh face sampling fallback.
- **Active scanning:** "Scout → re-center → occlusion-aware NBV" (with organ-specific scan budgets: `12–16` views for `liver`, transverse + longitudinal sweeps for `aorta`/`ivc`, high-frequency linear probe for `thyroid`).
- **B-mode simulation:** Matched two-way attenuation & TGC, domain randomization on gain/speckle/attenuation/shadow softness, zero-padded shifts (no `np.roll`), no horizontal flip for asymmetric organs, and `30–40%` hard-negative empty/shadow/wrong-organ frames during training.

## 5. Canonical Metrics (Reported Together for Every Organ)
- **Surface accuracy:** Symmetric **ASSD (mm)**, **symmetric hidden-surface ASSD (mm)**, **HD95 (mm)**, and **centroid error (mm)**.
- **Volumetric overlap:** **True voxelized 3D Dice** and **true voxelized 3D IoU** (convex-hull Dice/IoU retired!).
- **Reliability & abstention:** **Organ HIT rate** (`≥1` view hits GT), **HIT-only metrics**, **ALL-subject metrics**, **MISSED-only hallucinated points**, and **empty-frame false-positive rate**.
- **Statistics:** Mean ± std, median (IQR), paired Wilcoxon signed-rank test with Holm-Bonferroni correction. Do not claim improvement unless `p_holm < 0.05`.
- **Qualitative plots:** Always programmatic **best / median / worst** cases (never hardcoded subject index `0`).

## 6. Clinical / Safety Principles
- Always display **seen (measured)** vs. **predicted (hidden)** surface walls separately with uncertainty shading.
- CSG / language mapping stays decoupled from the shape benchmark, separates `gallbladder` from `liver`, and keeps a clinician confirming the target organ before scanning.
- All API keys/tokens stay strictly in `.env` (gitignored) or OS environment variables — never hardcoded or committed.
