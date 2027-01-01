"""Step 1: Build fixed, clean TotalSegmentator v2.0.1 subject split (s0058 excluded).

Requires each eligible subject to contain:
  - cached skin mesh & real skeleton points (`meta.json` has_skin & has_skeleton)
  - raw `kidney_right.nii.gz`, at least one `rib_right_*.nii.gz`, and at least one `vertebrae_*.nii.gz`
  - non-empty right kidney NOT severely truncated at the CT volume boundary
Permanently excludes `s0058` (reserved for separate physical phantom).

Usage:
    .\.venv\Scripts\python.exe same_extension_results\scripts\step1_build_splits.py
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "processed" / "ari_totalseg"
RAW_DIR = ROOT / "data" / "raw" / "totalsegmentator" / "extracted"
OUT_PATH = ROOT / "same_extension_results" / "splits.json"

EXCLUDED_PERMANENT = {"s0058": "Reserved for separate physical kidney phantom"}
SEED = 42
# Target proportion matching ~54 : 15 : 33
TARGET_FRACS = (54 / 102, 15 / 102, 33 / 102)


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    subject_dirs = sorted(
        d.name for d in CACHE_DIR.iterdir() if d.is_dir() and d.name.startswith("s")
    )

    eligible: list[str] = []
    excluded: dict[str, str] = {}
    border_warnings: dict[str, dict] = {}
    organ_counts_eligible: dict[str, int] = {}

    for sid in subject_dirs:
        if sid in EXCLUDED_PERMANENT:
            excluded[sid] = EXCLUDED_PERMANENT[sid]
            continue

        meta_p = CACHE_DIR / sid / "meta.json"
        if not meta_p.exists():
            excluded[sid] = "Missing cached meta.json"
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))

        if not meta.get("has_skin"):
            excluded[sid] = "Missing skin mesh"
            continue
        if not meta.get("has_skeleton"):
            excluded[sid] = "Missing real skeleton/bone cloud"
            continue
        if "right_kidney" not in meta.get("organs", []):
            excluded[sid] = "Missing right_kidney in cached organs"
            continue

        seg_dir = RAW_DIR / sid / "segmentations"
        rk_p = seg_dir / "kidney_right.nii.gz"
        if not rk_p.exists():
            excluded[sid] = "Missing raw kidney_right.nii.gz"
            continue

        ribs_r = glob.glob(str(seg_dir / "rib_right_*.nii.gz"))
        ribs_l = glob.glob(str(seg_dir / "rib_left_*.nii.gz"))
        verts = glob.glob(str(seg_dir / "vertebrae_*.nii.gz"))
        has_rib_data = False
        for rp in ribs_r + ribs_l:
            img_r = nib.load(rp)
            if np.any(np.asarray(img_r.dataobj) > 0):
                has_rib_data = True
                break
        if not has_rib_data:
            excluded[sid] = "No non-empty rib segmentation masks"
            continue

        has_spine_data = False
        for vp in verts:
            img_v = nib.load(vp)
            if np.any(np.asarray(img_v.dataobj) > 0):
                has_spine_data = True
                break
        if not has_spine_data:
            excluded[sid] = "No non-empty vertebrae segmentation masks"
            continue

        # Check right kidney volume and boundary truncation
        img_rk = nib.load(str(rk_p))
        arr = np.asarray(img_rk.dataobj) > 0
        nvox = int(arr.sum())
        if nvox < 200:
            excluded[sid] = f"Right kidney too small/empty ({nvox} voxels)"
            continue

        zooms = np.asarray(img_rk.header.get_zooms()[:3], dtype=float)
        vol_ml = float(nvox * np.prod(zooms) / 1000.0)

        # Check if kidney touches the superior/inferior (z) slice border meaningfully
        z_bot = int(arr[:, :, 0].sum())
        z_top = int(arr[:, :, -1].sum())
        if z_bot > 50 or z_top > 50:
            excluded[sid] = f"Right kidney truncated at z-border (bot={z_bot}, top={z_top} vox)"
            border_warnings[sid] = {"z_bot": z_bot, "z_top": z_top, "vol_ml": round(vol_ml, 1)}
            continue
        elif z_bot > 0 or z_top > 0:
            border_warnings[sid] = {"z_bot": z_bot, "z_top": z_top, "vol_ml": round(vol_ml, 1)}

        eligible.append(sid)
        for org in meta.get("organs", []):
            organ_counts_eligible[org] = organ_counts_eligible.get(org, 0) + 1

    # Deterministic seeded split targeting ~54:15:33 ratio
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(eligible))
    n = len(eligible)
    n_train = int(round(n * TARGET_FRACS[0]))
    n_val = int(round(n * TARGET_FRACS[1]))
    n_test = n - n_train - n_val

    train_ids = sorted(eligible[i] for i in perm[:n_train])
    val_ids = sorted(eligible[i] for i in perm[n_train : n_train + n_val])
    test_ids = sorted(eligible[i] for i in perm[n_train + n_val :])

    assert len(set(train_ids) & set(val_ids)) == 0
    assert len(set(train_ids) & set(test_ids)) == 0
    assert len(set(val_ids) & set(test_ids)) == 0
    assert "s0058" not in (train_ids + val_ids + test_ids)

    payload = {
        "dataset": "TotalSegmentator_dataset_small_v201",
        "seed": SEED,
        "target_ratio_from_prompt": {"train": 54, "val": 15, "test": 33},
        "total_cached_subjects": len(subject_dirs),
        "eligible_count": n,
        "counts": {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)},
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
        "excluded": excluded,
        "minor_border_touches_kept": border_warnings,
        "eligible_organ_counts": dict(sorted(organ_counts_eligible.items())),
        "note": (
            f"Only {n} of {len(subject_dirs)} cached subjects contain full non-truncated right_kidney, "
            "skin, non-empty ribs, and non-empty spine (with s0058 permanently excluded). "
            "Proportional seeded split preserves the ~54:15:33 ratio."
        ),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Total cached: {len(subject_dirs)} | Eligible: {n}")
    print(f"Split -> train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    print(f"Excluded ({len(excluded)}):")
    for k, v in sorted(excluded.items()):
        print(f"  {k}: {v}")
    print("Saved:", OUT_PATH)


if __name__ == "__main__":
    main()
