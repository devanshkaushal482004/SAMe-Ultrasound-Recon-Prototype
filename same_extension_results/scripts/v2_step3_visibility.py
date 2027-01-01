"""Follow-up Step 3: Corrected visibility audit on FULL TotalSegmentator v2.0.1 test set.

Reuses cached occluders (`same_extension_results/cache_full/occluders/occ_*.npz`) and runs
in parallel across 8 workers. Saves `tables/visibility_per_organ.csv`.
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from same_proto.schemas import ACSFrame, CORE_ORGANS
from same_proto.viewer.acoustic import ORGAN_WINDOWS_ACS, find_organ_skin_candidates
from obs_model import build_ray_grid_for_pose, cast_visibility_and_observations

CACHE_DIR = ROOT / "data" / "processed" / "ari_totalseg_full"
EXT_DIR = ROOT / "same_extension_results"
SPLITS_PATH = EXT_DIR / "splits.json"
OCC_CACHE = EXT_DIR / "cache_full" / "occluders"
TABLES_DIR = EXT_DIR / "tables"
CACHE_OUT = EXT_DIR / "cache_full"


def _audit_one(sid: str) -> list[dict]:
    meta = json.loads((CACHE_DIR / sid / "meta.json").read_text(encoding="utf-8"))
    z = np.load(CACHE_DIR / sid / "meshes.npz")
    acs = ACSFrame(np.asarray(meta["acs_origin"], dtype=np.float64), np.asarray(meta["acs_rotation"], dtype=np.float64))
    skin_v = np.asarray(z["skin_v"], dtype=np.float64)
    skin_f = np.asarray(z["skin_f"], dtype=np.int32)
    skel_pts = np.asarray(z["skel_pts"], dtype=np.float64)
    zo = np.load(OCC_CACHE / f"occ_{sid}.npz")
    bone_m = trimesh.Trimesh(zo["bv"], zo["bf"], process=False) if "bv" in zo.files and len(zo["bv"]) > 0 else None
    air_m = trimesh.Trimesh(zo["av"], zo["af"], process=False) if "av" in zo.files and len(zo["av"]) > 0 else None

    rows = []
    for organ in CORE_ORGANS:
        vk, fk = f"org_{organ}_v", f"org_{organ}_f"
        if vk not in z.files:
            continue
        ov = np.asarray(z[vk], dtype=np.float64)
        of = np.asarray(z[fk], dtype=np.int32)
        org_m = trimesh.Trimesh(vertices=ov, faces=of, process=False)
        cands, _ = find_organ_skin_candidates(organ, ov.mean(axis=0), acs, skin_v, skin_f, skel_pts, k_cand=1)
        if not cands:
            continue
        best = cands[0]
        win_cfg = ORGAN_WINDOWS_ACS.get(organ, ORGAN_WINDOWS_ACS["pancreas"])[0]
        pt = best["probe_type"]
        md = min(15.0, float(best["depth_cm"]))
        ro, rd = build_ray_grid_for_pose(
            np.asarray(best["contact_world"], dtype=np.float64),
            np.asarray(best["ray_world"], dtype=np.float64),
            acs.rotation[1], probe_type=pt, fan_deg=float(win_cfg["fan_deg"]),
            elev_deg=28.0 if pt != "linear" else 22.0, n_az=25, n_el=13,
        )
        res = cast_visibility_and_observations(
            org_m, bone_m, None if organ == "lung" else air_m, ro, rd, max_depth_cm=md, noise_sigma_mm=0.0
        )
        na = res["rays_aimed_at_organ"]
        rows.append({
            "subject": sid, "organ": organ,
            "surface_seen_pct": res["surface_seen_pct"],
            "rays_blocked_pct": res["rays_blocked_pct"],
            "rays_blocked_bone_pct": (100.0 * res["rays_blocked_bone"] / na) if na > 0 else 0.0,
            "rays_blocked_air_pct": (100.0 * res["rays_blocked_air"] / na) if na > 0 else 0.0,
        })
    return rows


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    test_ids = splits["test"]
    print(f"Running parallel visibility audit across {len(test_ids)} test subjects x 11 organs...", flush=True)
    t0 = time.time()
    all_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for i, chunk in enumerate(ex.map(_audit_one, test_ids, chunksize=2), 1):
            all_rows.extend(chunk)
            if i % 25 == 0 or i == len(test_ids):
                print(f"  audited {i}/{len(test_ids)} [{time.time()-t0:.1f}s]", flush=True)

    df_raw = pd.DataFrame(all_rows)
    df_sum = (
        df_raw.groupby("organ")
        .agg(
            n_test=("subject", "count"),
            surface_seen_mean_pct=("surface_seen_pct", "mean"),
            surface_seen_std_pct=("surface_seen_pct", "std"),
            surface_seen_max_pct=("surface_seen_pct", "max"),
            rays_blocked_mean_pct=("rays_blocked_pct", "mean"),
            rays_blocked_std_pct=("rays_blocked_pct", "std"),
            rays_blocked_bone_mean_pct=("rays_blocked_bone_pct", "mean"),
            rays_blocked_air_mean_pct=("rays_blocked_air_pct", "mean"),
        )
        .reset_index()
        .sort_values("surface_seen_mean_pct", ascending=True)
    )
    df_sum.to_csv(TABLES_DIR / "visibility_per_organ.csv", index=False)
    df_raw.to_csv(CACHE_OUT / "step3_visibility_per_subject.csv", index=False)
    print("\n=== CORRECTED VISIBILITY (FULL v2.0.1 TEST SET) ===")
    print(df_sum.to_string(index=False))
    print(f"Done in {(time.time()-t0)/60:.2f} min")


if __name__ == "__main__":
    main()
