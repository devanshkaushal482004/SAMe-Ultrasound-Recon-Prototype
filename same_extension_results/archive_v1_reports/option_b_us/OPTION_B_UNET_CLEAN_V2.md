# Option B Clean v2 Results — Honest Audit & Fix (Val-Tuned Gates + 3D Consensus Filter)

Zero retraining, zero test-set peeking (empty-frame confidence gates tuned strictly on the `val` split), zero test-time CT inputs.

## 1. HIT-Only Reconstruction (Where the Probe Actually Saw the Organ)
| Organ | Hit Rate | Prior Med | Old v1 Med | **Clean v2 Med** | Oracle Med | v2 HD95 Mean | v2 3D Dice | Better / Worse | `p` vs Prior |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `right_kidney` | 45/50 | 13.60 | 12.44 | **11.97** | 11.37 | 33.45 | 0.451 | 34/9 | `0.0013` |
| `left_kidney` | 48/50 | 11.53 | 9.80 | **9.90** | 9.29 | 27.89 | 0.549 | 34/9 | `5.23e-05` |
| `bladder` | 47/50 | 8.98 | 8.30 | **8.03** | 6.38 | 23.08 | 0.599 | 27/16 | `0.0450` |
| `thyroid` | 21/50 | 13.48 | 10.56 | **9.48** | 8.11 | 25.78 | 0.280 | 14/1 | `0.0012` |

## 2. ALL-50 Audit + Empty-Frame Hallucination Drop (v1 → v2)
| Organ | Prior mean (med) | **Clean v2 mean (med)** | HD95 v1 → **v2** (prior) | Missed Pts v1 → **v2** | Empty FP Frames | `p` (ALL 50) |
|---|---:|---:|---:|---:|---:|---:|
| `right_kidney` | 16.18 (14.25) | **15.18 (13.03)** | 39.69 → **36.89** (pr 36.62) | 483 → **52** | 5/48 | `0.0142` (YES) |
| `left_kidney` | 13.17 (11.82) | **12.07 (10.26)** | 33.49 → **29.44** (pr 30.82) | 486 → **297** | 9/25 | `0.0010` (YES) |
| `bladder` | 10.30 (9.44) | **9.74 (8.95)** | 25.55 → **24.52** (pr 23.14) | 353 → **44** | 6/42 | `0.0821` (NS) |
| `thyroid` | 25.16 (21.75) | **24.17 (19.52)** | 40.41 → **39.27** (pr 40.82) | 417 → **46** | 22/261 | `0.0014` (YES) |

## 3. `s0004` Before → After (Why You Asked About That Yellow Lobe!)
- **Old v1:** stray up-left cyan streak pulled the mesh → `ASSD = 16.75 mm`, `HD95 = 54.58 mm`, `3D Dice = 0.335`.
- **Clean v2:** stray streak completely removed (`330` clean points) → **`ASSD = 11.97 mm` (`-4.78 mm`)**, **`HD95 = 37.8 mm` (`-16.8 mm`)**, **`3D Dice = 0.45` (`+0.115`)** — within `0.80 mm` of Oracle (`11.17 mm`).

## 4. Plainly Stated Remaining Limitations
- **`bladder` ALL-50** is `p = 0.0821` (not significant across all 50 because of `3/50` missed scans; mean improved `10.30 → 9.74 mm`, HIT-only is significant at `p = 0.0450`).
- **`thyroid` external prior** misses the organ completely in **`29/50` (`58%`)** of patients — HIT-only (`21/50`) jumps strongly (`13.48 → 9.48 mm`, `14` improved / `1` worse, `p = 0.0012`).
- **`left_kidney` missed scans (`2/50`)** still leaked `297` hallucinated points (`EmptyFP = 9/25`).
- All B-mode frames are **physics-simulated from CT HU volumes** (next real-world validation: `s0058` physical phantom / tracked clinical ultrasound sweeps).
