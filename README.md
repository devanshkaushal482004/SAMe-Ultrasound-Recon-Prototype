# SAMe-Ultrasound-Recon-Prototype

> **Research-Only Medical Disclaimer:** For research and educational purposes only. **Not** approved as a medical device and **not** intended for clinical diagnosis or patient care.  
> **Active Protocol:** See [`same_extension_results/CANONICAL_PROTOCOL.md`](same_extension_results/CANONICAL_PROTOCOL.md) and [`same_extension_results/PIPELINE_REVERSE_ENGINEERING_AUDIT.pdf`](same_extension_results/PIPELINE_REVERSE_ENGINEERING_AUDIT.pdf). Superseded v1 reports are archived under `same_extension_results/archive_v1_reports/`.  
> **Note on Open-Source Reuse:** No `LICENSE` file is attached to this repo yet; third-party datasets retain their own upstream licenses (**TotalSegmentator v2.0.1**: CC BY 4.0, **Uberon**: CC BY 3.0, **MedCaseReasoning**: MIT, **PMC-Patients**: CC BY-NC-SA 4.0) and are **not** redistributed here.

Modular, equation-faithful prototype of **SAMe: A Semantic Anatomy Mapping Engine for Robotic Ultrasound** (`arXiv:2604.25646v2`, Zhang et al., 2026), built on **authentic open datasets** and extended with SAMe's missing **online Bayesian refinement loop (`Eq. 28`)**.

> **Important Transparency / Path B Disclaimer**
> - The original paper's CSG backend (`SAMe-DB`) was distilled from **`MIMIC-IV-Note v2.2`**, which is a controlled-access PhysioNet corpus requiring credentialed access, CITI training, and a DUA.
> - This prototype uses **Path B** — the **exact same `(s, d, o, a, b)` 5-tuple schema, 3-stage leak-free distillation design, Faiss retrieval, and dynamic task-type `τ` inference** populated from **authentic, openly licensed data**:
>   1. **PMC-Patients** (`zhengyun21/PMC-Patients`, **CC BY-NC-SA 4.0**): real peer-reviewed PubMed Central clinical case summaries.
>   2. **Uberon Anatomy Ontology** (`basic.obo`, OBO Foundry, **CC BY 3.0**): official `UBERON:` IDs, synonyms, and `part_of` hierarchies for SAMe's 11 core organs.
> - Offline CSG metrics reported by this repo are **NOT directly comparable** to the paper's Fig. 4 MIMIC-IV-Note results.
> - ARI/ATI currently include a synthetic torso/11-organ test harness (`same_proto/ari/cohort.py`) so everything runs immediately on CPU without multi-GB CT downloads, alongside a drop-in `load_real_ct_meshes_dir()` loader for real **TCIA Healthy-Total-Body-CTs** / **Quadra-HC** Marching-Cubes meshes.

---

## Architecture (`target → anatomy → action → update`)

| Module | Paper Refs | What Is Implemented |
|---|---|---|
| `same_proto/csg/` | Eq. (1), Sec. 4.3 | Uberon parser, 3-stage leak-free PMC-Patients distiller `(s, d, o, a, b)`, Faiss dense index (`fastembed` ONNX BGE-small or `tfidf_svd`), dynamic `τ` inference, patient-level held-out evaluator |
| `same_proto/ari/` | Eqs. (2), (9)–(23) | Row-vector ACS frame, Kabsch rigid alignment, centroid displacement `Δc`, anisotropic log-scale `ℓ`, `SO(3)` chordal mean `R̄_k`, IQR (`1.5×`) outlier filter, nearest-3 trunk-whitelist 10-D feature vector, OLS/Ridge + `σ²_pos, σ²_scale, Σ_{Δc,k}` |
| `same_proto/ati/` | Eqs. (3), (24)–(29), (44)–(51) | Anterior ray projection (`+e_z`), hemisphere `Q`, normal-ray alignment `s_align`, rib-cage bone clearance `s_skel`, top `K_cand=3` 6-DoF contact poses in explicit `ControlState ζ_k` |
| `same_proto/update/` | **Eq. (28) (Novel)** | `OnlineBayesianUpdater` (`ζ_k^+ = F(ζ_k, y)`): 6-DoF Kalman filter with Joseph covariance update, Mahalanobis gating, rib/bowel-gas shadow rejection, and superior-inferior respiratory noise inflation |

---

## Quickstart (Windows PowerShell)

```powershell
# 1. Environment (already installed in .venv/)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Download authentic open datasets (~557 MB total: Uberon 12 MB + PMC-Patients 545 MB)
.\.venv\Scripts\python.exe scripts\download_data.py

# 3. Build Path B CSG backend (Stanford MedCaseReasoning + Uberon + Faiss + official split eval)
.\.venv\Scripts\python.exe scripts\build_csg.py --eval-split val+test --embedder fastembed

# 4. Run end-to-end prototype + benchmark
.\.venv\Scripts\python.exe scripts\run_same.py --benchmark

# 5. Run unit & integration tests
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Verified Prototype Results (Local CPU, Intel i7-12700, 16 GB RAM, No GPU)

### 1. CSG — Stanford **`zou-lab/MedCaseReasoning`** (MIT, replacing `MIMIC-IV-Note v2.2`) + **Uberon** (CC BY 3.0)
*(Old `PMC-Patients`-trained CSG artifacts were cleared and retrained from scratch on `MedCaseReasoning` with fixed kidney laterality.)*
- **Source:** `medcasereasoning_core.csv` (`205.16 MB`, `14,489` peer-reviewed cases, MIT license, SHA-256 `887274683b81d81f48f335ff0f87d56dac6ed8ea09b4bb5aa2b3979f5a1a88b8`).
- **Distilled core-organ units:** **`3,498`** (official Stanford splits: **`train=3,133`**, **`val=104`**, **`test=261`**; `0` PMCID overlap).
- **Per-organ counts:** `aorta: 110`, `bladder: 87`, `heart: 827`, `ivc: 18`, `left_kidney: 190`, `liver: 594`, `lung: 885`, `pancreas: 263`, `right_kidney: 178`, `spleen: 150`, `thyroid: 196`.
- **Uberon grounding:** `0` invalid organ/location IDs; **`3,801 / 3,832` (`99.2%`)** location mentions linked to official `UBERON:` IDs.
- **Official `val+test` evaluation (`365` held-out cases, explicit organ words masked from queries, NOT MIMIC-IV-Note v2.2):**

| Metric | Baseline (No RAG) | MedCaseReasoning RAG | Delta |
|---|---:|---:|---:|
| `organ_top1_acc` | `0.3918` | **`0.6493`** | **`+0.2575`** |
| `organ_f1_macro` | `0.3918` | **`0.5863`** | **`+0.1945`** |
| `organ_f1_micro` | `0.3918` | **`0.5607`** | **`+0.1689`** |
| `location_f1_macro` *(see note)* | `0.0335` | **`0.3286`** | **`+0.2951`** |
| `location_f1_micro` *(see note)* | `0.0393` | **`0.3222`** | **`+0.2829`** |
| `location_recall_macro` | `0.0406` | **`0.5443`** | **`+0.5037`** |
| `overgeneration_macro` *(lower better)* | `0.9699` | **`0.7484`** | **`-0.2215`** |
| `subset_acc` | `0.0082` | **`0.0740`** | **`+0.0658`** |

- **Strict subregion-only evaluation (`100` cases, NO organ-name fallback):** `organ_top1_acc` **`0.7700`** (`+0.3200`), `organ_f1_macro` **`0.6900`** (`+0.2400`), `location_f1_macro` **`0.2327`** (`+0.1104`), `location_f1_micro` **`0.2506`** (`+0.1148`), `location_recall_macro` **`0.4067`** (`+0.2584`).
- **OOD abstention gate (`--min-sim 0.72` default in `run_same.py`):** `"I sprained my left ankle playing basketball yesterday"` → `ABSTAINED (0.643 < 0.720)`.

### 2. ARI + ATI — **Real TotalSegmentator v2.0.1 Human CTs** (Zenodo `10.5281/zenodo.10047263`, **CC BY 4.0**)
*(Synthetic ellipsoid torso generator has been replaced in `scripts/run_same.py` with **102 real human CT scans**: `102/102` real Marching-Cubes skin surfaces, `99/102` real rib-cage/sternum/vertebra bone clouds, Table-S1 Marching Cubes defaults, and Table-S2 geometry-derived trunk skeletal keypoints.)*

- **Disjoint patient split (`65%` train / `35%` held-out test, `11` organs, `338` real test organ pairs):**

| Method | Overall Centroid (mm) | `x / y / z` (mm) | Scale Err (%) | Support IoU (11 organs) |
|---|---:|---:|---:|---:|
| `template_mean` | `48.32` | `11.05 / 40.28 / 14.40` | `28.66` | `0.227` |
| `same_linear` (Eqs. 19–23) | **`32.71`** *(`-32.3%`)* | **`8.70 / 24.18 / 12.98`** | **`22.69`** *(`-20.8%`)* | **`0.331`** *(`+45.8%`)* |

- **Notable per-organ real-CT gains (`template_mean → same_linear`):**
  - `heart`: `64.37 → 29.38 mm` (`scale 8.67%`, `IoU 0.454`)
  - `left_kidney`: `45.90 → 27.49 mm` (`scale 12.95%`, `IoU 0.272`)
  - `right_kidney`: `35.43 → 32.60 mm` (`scale 13.27%`, `IoU 0.221`)
  - `ivc`: `32.20 → 20.12 mm` (`IoU 0.349`)
  - `thyroid`: `50.24 → 25.03 mm` (`IoU 0.041 → 0.217`)
  - `bladder`: `19.08 → 18.95 mm` (`IoU 0.409`)
  - `liver`: `50.57 → 44.75 mm` (`scale 13.00%`, `IoU 0.336`)
  - `lung`: `67.35 → 45.56 mm` (`IoU 0.562`)
  - `pancreas`: `42.56 → 30.05 mm` (`IoU 0.180`)
  - `spleen`: `43.99 → 32.94 mm` (`IoU 0.253`)
  - `aorta`: `81.10 → 49.06 mm` (`IoU 0.184 → 0.379`)
- **Online ARI CPU latency:** **`0.167 ms`** (liver-only), **`1.168 ms`** (all 11 organs); ATI on real skin & rib-cage meshes **`~85.9–113.7 ms`**.
- **Optional Eq. (28) extension (`--simulate-updates N`, NOT in published paper):** remains available in `same_proto/update/bayesian.py` (off by default: `--simulate-updates 0`).

### 3. Tests
- `pytest -q`: **`8 passed in 2.70s`**.

