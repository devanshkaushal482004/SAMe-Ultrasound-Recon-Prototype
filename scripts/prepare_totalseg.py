"""Extract & cache real TotalSegmentator v2.0.1 CT scans -> SAMe ARI/ATI meshes (.npz).

Steps:
  1. Unzip `Totalsegmentator_dataset_small_v201.zip` (102 real human CTs, CC BY 4.0)
     into `data/raw/totalsegmentator/extracted/` (skipping if already extracted).
  2. Run Table-S1 Marching Cubes + Table-S2 geometry-derived trunk skeletal keypoints
     + real rib-cage/spine bone cloud extraction per CT.
  3. Cache compact `.npz` + `meta.json` per subject under `data/processed/ari_totalseg/`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from same_proto.ari.totalsegmentator import process_totalseg_subject, save_subject_cache


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare real TotalSegmentator v2.0.1 CT meshes for SAMe ARI/ATI.")
    parser.add_argument("--zip-path", type=str, default=str(ROOT / "data" / "raw" / "totalsegmentator" / "Totalsegmentator_dataset_small_v201.zip"))
    parser.add_argument("--max-subjects", type=int, default=102, help="Max real CT subjects to convert.")
    parser.add_argument("--min-organ-voxels", type=int, default=800)
    args = parser.parse_args()

    zip_path = Path(args.zip_path)
    ext_dir = ROOT / "data" / "raw" / "totalsegmentator" / "extracted"
    cache_dir = ROOT / "data" / "processed" / "ari_totalseg"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not ext_dir.exists() or not any(ext_dir.glob("s*")):
        if not zip_path.exists():
            print(f"ERROR: Zip not found at {zip_path}")
            return 1
        print(f"[1/2] Extracting {zip_path.name} ({zip_path.stat().st_size / 1e9:.2f} GB)...")
        ext_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(ext_dir)
        print(f"      Extracted in {time.perf_counter() - t0:.1f}s")

    # Handle both `extracted/s0001` and `extracted/<subdir>/s0001` layouts
    subj_dirs = sorted(p for p in ext_dir.rglob("s[0-9][0-9][0-9][0-9]") if p.is_dir() and (p / "segmentations").exists())
    if not subj_dirs:
        print(f"ERROR: No TotalSegmentator subject dirs found under {ext_dir}")
        return 1
    subj_dirs = subj_dirs[: args.max_subjects]
    print(f"[2/2] Processing {len(subj_dirs)} real human CT subjects -> Marching Cubes (Table S1) & ACS (Table S2)...")

    t1 = time.perf_counter()
    organ_counts: Counter[str] = Counter()
    kept = 0
    with_skin = 0
    with_skel = 0

    for idx, sdir in enumerate(subj_dirs, start=1):
        out_meta = cache_dir / sdir.name / "meta.json"
        if out_meta.exists():
            m = json.loads(out_meta.read_text(encoding="utf-8"))
            kept += 1
            organ_counts.update(m["organs"])
            with_skin += int(m.get("has_skin", False))
            with_skel += int(m.get("has_skeleton", False))
            continue
        subj = process_totalseg_subject(sdir, min_organ_voxels=args.min_organ_voxels, include_skin=True, include_skeleton=True)
        if subj is None:
            continue
        save_subject_cache(subj, cache_dir)
        kept += 1
        organ_counts.update(subj["organs_world"].keys())
        with_skin += int(subj["skin_world"] is not None)
        with_skel += int(subj["skeleton_points_world"] is not None)
        if idx % 10 == 0 or idx == len(subj_dirs):
            print(f"      [{idx}/{len(subj_dirs)}] kept={kept} (skin={with_skin}, skel={with_skel}) elapsed={time.perf_counter()-t1:.1f}s")

    summary = {
        "source": "TotalSegmentator v2.0.1 small (Zenodo 10.5281/zenodo.10047263, CC BY 4.0)",
        "subjects_scanned": len(subj_dirs),
        "subjects_cached": kept,
        "subjects_with_skin": with_skin,
        "subjects_with_real_skeleton": with_skel,
        "organ_counts": dict(sorted(organ_counts.items())),
        "elapsed_sec": round(time.perf_counter() - t1, 2),
    }
    (cache_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TotalSegmentator Real CT Cache Summary ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
