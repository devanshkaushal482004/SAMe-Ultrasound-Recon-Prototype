"""Step 3: Audit per-organ visibility with corrected first-hit, bone+air-occluded ray casting.

Evaluates ALL 11 core organs on the test split (using raw TotalSegmentator NIfTI bone + air
occluder meshes and real cached skin + organ meshes).
Strictly marks ONLY first-hit front-facing organ faces inside the probe footprint (max 15 cm),
NOT exit walls and NOT 1.0 cm spheres.

Saves:
  same_extension_results/tables/visibility_per_organ.csv
  same_extension_results/cache/step3_visibility_raw.json
"""

from __future__ import annotations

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
from obs_model import build_ray_grid_for_pose, cast_visibility_and_observations, load_occluder_meshes

CACHE_DIR = ROOT / "data" / "processed" / "ari_totalseg"
SPLITS_PATH = ROOT / "same_extension_results" / "splits.json"
OUT_DIR = ROOT / "same_extension_results"
TABLES_DIR = OUT_DIR / "tables"
OCC_CACHE = OUT_DIR / "cache" / "occluders"


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "cache").mkdir(parents=True, exist_ok=True)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    test_ids = splits["test"]
    print(f"Auditing corrected visibility across {len(test_ids)} test subjects x 11 organs...")

    t_start = time.time()
    # Preload & cache occluders once for all test subjects
    occluders: dict[str, tuple[trimesh.Trimesh | None, trimesh.Trimesh | None]] = {}
    for i, sid in enumerate(test_ids, 1):
        occluders[sid] = load_occluder_meshes(sid, cache_dir=OCC_CACHE)
        if i % 5 == 0 or i == len(test_ids):
            print(f"  loaded occluders {i}/{len(test_ids)} ({time.time() - t_start:.1f}s)")

    raw_rows: list[dict] = []
    for i, sid in enumerate(test_ids, 1):
        meta = json.loads((CACHE_DIR / sid / "meta.json").read_text(encoding="utf-8"))
        z = np.load(CACHE_DIR / sid / "meshes.npz")
        acs = ACSFrame(
            origin=np.asarray(meta["acs_origin"], dtype=np.float64),
            rotation=np.asarray(meta["acs_rotation"], dtype=np.float64),
        )
        skin_v = np.asarray(z["skin_v"], dtype=np.float64)
        skin_f = np.asarray(z["skin_f"], dtype=np.int32)
        skel_pts = np.asarray(z["skel_pts"], dtype=np.float64) if "skel_pts" in z.files else None
        bone_m, air_m = occluders[sid]

        for organ in CORE_ORGANS:
            vk, fk = f"org_{organ}_v", f"org_{organ}_f"
            if vk not in z.files or fk not in z.files:
                continue
            ov = np.asarray(z[vk], dtype=np.float64)
            of = np.asarray(z[fk], dtype=np.int32)
            org_mesh = trimesh.Trimesh(vertices=ov, faces=of, process=False)
            target_c = ov.mean(axis=0)

            cands, _ = find_organ_skin_candidates(
                organ=organ,
                target_world=target_c,
                acs=acs,
                skin_verts=skin_v,
                skin_faces=skin_f,
                skel_pts=skel_pts,
                k_cand=1,
            )
            if not cands:
                continue
            best = cands[0]
            win_cfg = ORGAN_WINDOWS_ACS.get(organ, ORGAN_WINDOWS_ACS["pancreas"])[0]
            probe_type = best["probe_type"]
            max_depth = min(15.0, float(best["depth_cm"]))
            fan_deg = float(win_cfg["fan_deg"])

            origins, dirs = build_ray_grid_for_pose(
                origin_cm=np.asarray(best["contact_world"], dtype=np.float64),
                beam_dir=np.asarray(best["ray_world"], dtype=np.float64),
                up_hint=acs.rotation[1],
                probe_type=probe_type,
                fan_deg=fan_deg,
                elev_deg=28.0 if probe_type != "linear" else 22.0,
                n_az=33,
                n_el=17,
            )
            res = cast_visibility_and_observations(
                organ_mesh_cm=org_mesh,
                bone_mesh_cm=bone_m,
                air_mesh_cm=air_m,
                origins_cm=origins,
                dirs=dirs,
                max_depth_cm=max_depth,
                noise_sigma_mm=0.0,
            )
            # For lung itself, lung mesh shouldn't self-occlude! Re-cast bone-only for lung.
            if organ == "lung":
                res = cast_visibility_and_observations(
                    organ_mesh_cm=org_mesh,
                    bone_mesh_cm=bone_m,
                    air_mesh_cm=None,
                    origins_cm=origins,
                    dirs=dirs,
                    max_depth_cm=max_depth,
                    noise_sigma_mm=0.0,
                )

            raw_rows.append({
                "subject": sid,
                "organ": organ,
                "window": best["window_name"],
                "probe_type": probe_type,
                "max_depth_cm": max_depth,
                "surface_seen_pct": res["surface_seen_pct"],
                "rays_aimed_at_organ": res["rays_aimed_at_organ"],
                "rays_hit_visible": res["rays_hit_visible"],
                "rays_blocked_pct": res["rays_blocked_pct"],
                "rays_blocked_bone_pct": (100.0 * res["rays_blocked_bone"] / res["rays_aimed_at_organ"]) if res["rays_aimed_at_organ"] > 0 else 0.0,
                "rays_blocked_air_pct": (100.0 * res["rays_blocked_air"] / res["rays_aimed_at_organ"]) if res["rays_aimed_at_organ"] > 0 else 0.0,
            })
        print(f"  subject {sid} ({i}/{len(test_ids)}) done [{time.time() - t_start:.1f}s]")

    df_raw = pd.DataFrame(raw_rows)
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
    df_raw.to_csv(OUT_DIR / "cache" / "step3_visibility_per_subject.csv", index=False)
    print("\n=== CORRECTED PER-ORGAN VISIBILITY (TEST SET) ===")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
