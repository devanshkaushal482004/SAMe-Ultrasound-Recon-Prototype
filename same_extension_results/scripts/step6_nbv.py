"""Step 6: Closed-loop Next-Best-View (NBV) selection for right-kidney reconstruction.

Compares three strategies over up to 8 ultrasound views (starting from view 0 = SAMe prior):
  1. proposed_nbv : picks unvisited clinical skin pose maximizing expected uncertainty reduction
                    (sum of posterior vertex variance sigma_v^2 over estimated kidney vertices
                    predicted visible from that pose without bone/air occlusion)
  2. fixed_sweep  : fixed clinical window order (subcostal -> intercostal -> flank sweep)
  3. random_valid : random unvisited valid clinical poses averaged across 5 fixed seeds

Saves:
  same_extension_results/tables/nbv_results.csv
  same_extension_results/cache/step6_nbv_raw.csv
  same_extension_results/cache/step6_nbv_summary.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from same_proto.schemas import ACSFrame
from obs_model import (
    _normalize,
    build_ray_grid_for_pose,
    cast_visibility_and_observations,
    load_occluder_meshes,
    perturb_pose,
)
from step5_ssm_reconstruct import (
    NOISE_SIGMA_MM,
    OCC_CACHE,
    ROT_ERR_DEG,
    SEED,
    SPLITS_PATH,
    TABLES_DIR,
    CACHE_DIR,
    CACHE_ARI,
    TRANS_ERR_MM,
    compute_surface_metrics,
    extract_rk_mesh_world_cm,
    fit_ssm_map,
    load_acs_and_joints,
    load_ssm,
    predict_same_prior_for_subject,
)

MAX_VIEWS = 8
RANDOM_SEEDS = (101, 202, 303, 404, 505)


def sample_clinical_skin_candidates(
    target_world: np.ndarray,
    acs: ACSFrame,
    skin_v: np.ndarray,
    skin_f: np.ndarray,
    n_candidates: int = 12,
) -> list[dict]:
    """Sample clinically valid right-side skin windows (subcostal, intercostal, flank) over kidney.

    Ordered cleanly from anterior-subcostal -> lateral-intercostal -> posterolateral flank
    so `fixed_sweep` follows a deterministic clinical sweep order.
    """
    # Fixed clinical azimuth/elevation fan in ACS (+x = patient left, +y = superior, +z = anterior)
    # Right kidney sits on -x side of trunk.
    dirs_spec = [
        ("Subcostal Anterior-Lat 1", (-0.62, -0.25, 0.74)),
        ("Subcostal Anterior-Lat 2", (-0.75, -0.10, 0.65)),
        ("Subcostal Lateral",        (-0.88, -0.20, 0.43)),
        ("Intercostal Lateral Low",  (-0.96, -0.10, 0.25)),
        ("Intercostal Lateral Mid",  (-0.99,  0.05, 0.12)),
        ("Intercostal Lateral High", (-0.94,  0.22, 0.25)),
        ("Intercostal Post-Lat Low", (-0.95, -0.15, -0.26)),
        ("Intercostal Post-Lat Mid", (-0.96,  0.05, -0.28)),
        ("Flank Posterior 1",        (-0.86, -0.15, -0.49)),
        ("Flank Posterior 2",        (-0.82,  0.10, -0.56)),
        ("Flank Posterior 3",        (-0.68, -0.05, -0.73)),
        ("Flank High Posterior",     (-0.70,  0.22, -0.68)),
    ][:n_candidates]

    cands = []
    # Find skin contact point closest to ray exit on skin mesh
    skin_rel = skin_v - target_world[None, :]
    for name, d_acs in dirs_spec:
        dw = _normalize(np.asarray(d_acs, dtype=np.float64) @ acs.rotation)
        proj = skin_rel @ dw
        lat = np.linalg.norm(skin_rel - proj[:, None] * dw[None, :], axis=1)
        # Prefer skin vertices strictly outside (proj > 2 cm) and close to the ray axis
        mask = (proj > 2.0) & (proj < 20.0)
        if np.any(mask):
            idxs = np.where(mask)[0]
            scores = lat[idxs] + 0.05 * np.abs(proj[idxs] - 10.0)
            best_i = int(idxs[int(np.argmin(scores))])
            q = skin_v[best_i]
        else:
            scores = -proj + 2.0 * lat
            q = skin_v[int(np.argmin(scores))]
        dist = float(np.linalg.norm(target_world - q))
        if dist < 1.5 or dist > 22.0:
            continue
        ray_in = _normalize(target_world - q)
        cands.append({
            "name": name,
            "origin_w": q.copy(),
            "beam_dir_w": ray_in,
            "dist_cm": dist,
        })
    return cands


def score_candidate_nbv(
    cand: dict,
    est_v_w: np.ndarray,
    est_f: np.ndarray,
    est_std_mm: np.ndarray,
    bone_m: trimesh.Trimesh | None,
    air_m: trimesh.Trimesh | None,
    up_hint: np.ndarray,
    visited_mask: np.ndarray | None = None,
) -> float:
    """Estimate expected uncertainty reduction (sum of sigma_v^2 over newly visible est vertices)."""
    est_mesh = trimesh.Trimesh(vertices=est_v_w, faces=est_f, process=False)
    ro, rd = build_ray_grid_for_pose(
        cand["origin_w"], cand["beam_dir_w"], up_hint,
        probe_type="convex", fan_deg=55.0, elev_deg=34.0, n_az=13, n_el=7,
    )
    res = cast_visibility_and_observations(
        est_mesh, bone_m, air_m, ro, rd, max_depth_cm=15.0, noise_sigma_mm=0.0
    )
    vis_faces = res["visible_face_mask"]
    if not np.any(vis_faces):
        return 0.0
    vis_verts = np.unique(est_f[vis_faces].ravel())
    var = (est_std_mm ** 2)
    if visited_mask is not None:
        # Strong bonus for covering NOT-yet-observed regions of the kidney
        weight = np.where(visited_mask[vis_verts], 0.15, 1.0)
        return float(np.sum(var[vis_verts] * weight))
    return float(np.sum(var[vis_verts]))


def run_single_episode(
    strategy: str,
    ssm: dict,
    gt_m_w: trimesh.Trimesh,
    gt_v_l: np.ndarray,
    gt_f: np.ndarray,
    acs: ACSFrame,
    prior: dict,
    raw_tmpl_f: np.ndarray,
    cands: list[dict],
    bone_m: trimesh.Trimesh | None,
    air_m: trimesh.Trimesh | None,
    seed: int,
    val_sigma_pos: np.ndarray | None = None,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    n_c = len(cands)
    n_views = min(MAX_VIEWS, n_c)

    rows = []
    # View 0: SAMe prior (no observations)
    v_cur, std_cur, th_cur = fit_ssm_map(ssm, np.empty((0, 3)), prior, use_same_prior=True)
    m0 = compute_surface_metrics(v_cur, ssm["faces"], gt_v_l, gt_f, None, seed=seed)
    rows.append({
        "view": 0,
        "assd_mm": m0["assd_mm"],
        "hd95_mm": m0["hd95_mm"],
        "dice": m0["dice"],
        "centroid_err_mm": m0["centroid_err_mm"],
        "chosen_idx": -1,
        "chosen_name": "prior_only",
        "n_obs_total": 0,
    })

    visited_cands: set[int] = set()
    visited_verts = np.zeros(len(v_cur), dtype=bool)
    all_obs_l: list[np.ndarray] = []

    fixed_order = list(range(n_c))
    rand_order = rng.permutation(n_c).tolist()

    for v_step in range(1, n_views + 1):
        if strategy == "fixed_sweep":
            chosen = fixed_order[v_step - 1]
        elif strategy == "random_valid":
            chosen = rand_order[v_step - 1]
        elif strategy == "proposed_nbv":
            est_v_w = acs.local_to_world(v_cur)
            best_score = -1.0
            chosen = next(i for i in range(n_c) if i not in visited_cands)
            for ci in range(n_c):
                if ci in visited_cands:
                    continue
                sc = score_candidate_nbv(
                    cands[ci], est_v_w, ssm["faces"], std_cur, bone_m, air_m, acs.rotation[1], visited_verts
                )
                if sc > best_score:
                    best_score = sc
                    chosen = ci
        else:
            raise ValueError(strategy)

        visited_cands.add(chosen)
        cand = cands[chosen]

        # Realistic noisy view at the chosen pose (Step 4 obs model)
        op, dp, up = perturb_pose(cand["origin_w"], cand["beam_dir_w"], acs.rotation[1], TRANS_ERR_MM, ROT_ERR_DEG, rng)
        ro, rd = build_ray_grid_for_pose(op, dp, up, probe_type="convex", fan_deg=55.0, elev_deg=34.0, n_az=19, n_el=11)
        obs = cast_visibility_and_observations(
            gt_m_w, bone_m, air_m, ro, rd, max_depth_cm=15.0, noise_sigma_mm=NOISE_SIGMA_MM, rng=rng
        )
        if len(obs["obs_points_cm"]) > 0:
            pts_l = acs.world_to_local(obs["obs_points_cm"])
            # Subsample each view moderately to keep multi-view weighting balanced & fast
            if len(pts_l) > 120:
                idx = np.linspace(0, len(pts_l) - 1, 120, dtype=int)
                pts_l = pts_l[idx]
            all_obs_l.append(pts_l)
            # Mark estimated vertices close to observed points as visited
            d_v, _ = cKDTree(pts_l).query(v_cur, k=1)
            visited_verts |= d_v <= 0.6

        obs_cat = np.vstack(all_obs_l) if all_obs_l else np.empty((0, 3))
        v_cur, std_cur, th_cur = fit_ssm_map(
            ssm, obs_cat, prior, use_same_prior=True, obs_sigma_cm=NOISE_SIGMA_MM / 10.0,
            sigma_pos_override=val_sigma_pos, n_outer=3, init_state=None if len(all_obs_l) == 1 else th_cur,
        )
        mv = compute_surface_metrics(v_cur, ssm["faces"], gt_v_l, gt_f, obs_cat, seed=seed + v_step)
        rows.append({
            "view": v_step,
            "assd_mm": mv["assd_mm"],
            "hd95_mm": mv["hd95_mm"],
            "dice": mv["dice"],
            "centroid_err_mm": mv["centroid_err_mm"],
            "chosen_idx": chosen,
            "chosen_name": cand["name"],
            "n_obs_total": len(obs_cat),
        })
    return rows


def views_to_threshold(mean_assd_by_view: pd.Series, thr_mm: float = 3.0) -> int | None:
    for v, val in mean_assd_by_view.items():
        if float(val) < thr_mm:
            return int(v)
    return None


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    test_ids = splits["test"]
    ssm = load_ssm()
    qa = json.loads((CACHE_DIR / "ssm_qa.json").read_text(encoding="utf-8"))
    raw_tmpl_f = extract_rk_mesh_world_cm(qa["template_subject"], step_size=1, sigma=0.8, taubin_iters=10).faces.astype(np.int32)

    # Calibrate out-of-sample prior std strictly on validation split (zero test leakage)
    val_errs = []
    for vsid in splits["val"]:
        v_acs, v_jw = load_acs_and_joints(vsid)
        v_gt = v_acs.world_to_local(extract_rk_mesh_world_cm(vsid, step_size=2, sigma=0.8, taubin_iters=8).vertices).mean(axis=0)
        v_pr = predict_same_prior_for_subject(ssm, v_acs, v_jw)
        val_errs.append(v_pr["t0"] - v_gt)
    val_sigma_pos = np.maximum(np.std(np.vstack(val_errs), axis=0, ddof=1), 0.5)

    print(f"Running NBV comparison on {len(test_ids)} test kidneys (up to {MAX_VIEWS} views, 5 random seeds)...")
    t0 = time.time()
    all_rows = []
    for ti, sid in enumerate(test_ids, 1):
        acs, jw = load_acs_and_joints(sid)
        gt_m_w = extract_rk_mesh_world_cm(sid, step_size=2, sigma=0.8, taubin_iters=8)
        gt_m_eval = extract_rk_mesh_world_cm(sid, step_size=1, sigma=0.8, taubin_iters=10)
        gt_v_l = acs.world_to_local(gt_m_eval.vertices)
        gt_f = gt_m_eval.faces.astype(np.int32)

        z = np.load(CACHE_ARI / sid / "meshes.npz")
        skin_v = np.asarray(z["skin_v"], dtype=np.float64)
        skin_f = np.asarray(z["skin_f"], dtype=np.int32)
        bone_m, air_m = load_occluder_meshes(sid, cache_dir=OCC_CACHE)

        prior = predict_same_prior_for_subject(ssm, acs, jw)
        cands = sample_clinical_skin_candidates(acs.local_to_world(prior["t0"]), acs, skin_v, skin_f, n_candidates=12)
        if len(cands) < 4:
            print(f"  SKIP {sid}: only {len(cands)} valid candidates")
            continue

        # 1) Proposed NBV
        ep_nbv = run_single_episode("proposed_nbv", ssm, gt_m_w, gt_v_l, gt_f, acs, prior, raw_tmpl_f, cands, bone_m, air_m, seed=SEED + ti, val_sigma_pos=val_sigma_pos)
        for r in ep_nbv:
            r.update({"subject": sid, "strategy": "proposed_nbv", "seed": SEED + ti})
            all_rows.append(r)

        # 2) Fixed clinical sweep
        ep_fix = run_single_episode("fixed_sweep", ssm, gt_m_w, gt_v_l, gt_f, acs, prior, raw_tmpl_f, cands, bone_m, air_m, seed=SEED + ti, val_sigma_pos=val_sigma_pos)
        for r in ep_fix:
            r.update({"subject": sid, "strategy": "fixed_sweep", "seed": SEED + ti})
            all_rows.append(r)

        # 3) Random valid poses (5 seeds)
        for rseed in RANDOM_SEEDS:
            ep_rnd = run_single_episode("random_valid", ssm, gt_m_w, gt_v_l, gt_f, acs, prior, raw_tmpl_f, cands, bone_m, air_m, seed=rseed + ti, val_sigma_pos=val_sigma_pos)
            for r in ep_rnd:
                r.update({"subject": sid, "strategy": "random_valid", "seed": rseed + ti})
                all_rows.append(r)

        print(f"  NBV subject {sid} ({ti}/{len(test_ids)}) done [{time.time() - t0:.1f}s]")

    df_raw = pd.DataFrame(all_rows)
    df_raw.to_csv(CACHE_DIR / "step6_nbv_raw.csv", index=False)

    # First average random_valid over the 5 seeds per subject/view so std reflects inter-subject spread cleanly
    df_subj = (
        df_raw.groupby(["strategy", "subject", "view"])
        .agg(
            assd_mm=("assd_mm", "mean"),
            hd95_mm=("hd95_mm", "mean"),
            dice=("dice", "mean"),
            centroid_err_mm=("centroid_err_mm", "mean"),
            n_obs_total=("n_obs_total", "mean"),
        )
        .reset_index()
    )
    df_sum = (
        df_subj.groupby(["strategy", "view"])
        .agg(
            n_test=("subject", "count"),
            assd_mean_mm=("assd_mm", "mean"),
            assd_std_mm=("assd_mm", "std"),
            hd95_mean_mm=("hd95_mm", "mean"),
            hd95_std_mm=("hd95_mm", "std"),
            dice_mean=("dice", "mean"),
            dice_std=("dice", "std"),
            centroid_mean_mm=("centroid_err_mm", "mean"),
            n_obs_mean=("n_obs_total", "mean"),
        )
        .reset_index()
    )
    df_sum.to_csv(TABLES_DIR / "nbv_results.csv", index=False)

    thr_summary = {}
    for strat in ("proposed_nbv", "fixed_sweep", "random_valid"):
        s = df_sum[df_sum["strategy"] == strat].sort_values("view").set_index("view")["assd_mean_mm"]
        thr_summary[strat] = {
            "views_to_assd_lt_3mm": views_to_threshold(s, 3.0),
            "final_assd_mean_mm": float(s.iloc[-1]),
            "final_assd_std_mm": float(df_sum[(df_sum["strategy"] == strat) & (df_sum["view"] == s.index[-1])]["assd_std_mm"].iloc[0]),
        }
    (CACHE_DIR / "step6_nbv_summary.json").write_text(json.dumps(thr_summary, indent=2), encoding="utf-8")

    print("\n=== NBV SUMMARY (ASSD mm vs Views) ===")
    print(df_sum[["strategy", "view", "n_test", "assd_mean_mm", "assd_std_mm", "dice_mean", "n_obs_mean"]].to_string(index=False))
    print("\nViews to reach ASSD < 3.0 mm:", thr_summary)


if __name__ == "__main__":
    main()
