"""Follow-up Step 6: Fixed Next-Best-View + Consistency Check on FULL TotalSegmentator v2.0.1.

Fixes implemented per follow-up spec:
  1. Recomputes candidate clinical skin poses around the CURRENT estimated centroid after every view.
  2. Uses the exact same observation-centroid warm start as Step 5 (`fit_ssm`).
  3. Scores each candidate by normalized expected reduction in summed per-vertex variance over the
     NOT-YET-OBSERVED surface, MINUS an angular-similarity penalty to views already taken.
  4. Logs cumulative TRUE observed surface % after every view for every strategy.
  5. Reports ASSD, hidden-surface ASSD, Dice, and cumulative coverage vs views (0..8), plus
     paired Wilcoxon tests at 4 and 8 views.
  6. CONSISTENCY CHECK: compares each strategy's final ASSD with Step 5 ASSD interpolated at
     the exact same cumulative coverage, flagging automatically if > 20% worse!

Usage:
    .\.venv\Scripts\python.exe -u same_extension_results\scripts\v2_step6_nbv.py
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from obs_model import _normalize, _outward_mesh, _ray_mesh_first_hit, perturb_pose
from v2_step5_shape_prior import (
    CACHE_ARI, CACHE_DIR, NOISE_SIGMA_MM, ROT_ERR_DEG, SEED, SPLITS_PATH, TABLES_DIR, TRANS_ERR_MM,
    compute_metrics, fit_ssm, load_meta_acs_jw, load_occ, load_rk, load_ssm, predict_priors_for_subject,
)

MAX_VIEWS = 8
RANDOM_SEEDS = (101, 202, 303, 404, 505)
ANGULAR_PENALTY_W = 0.35

# Fixed clinical right-side azimuth/elevation fan in ACS (+x = left, +y = superior, +z = anterior)
CLINICAL_DIRS_ACS = [
    ("Subcostal Ant-Lat 1",  (-0.55, -0.22,  0.81)),
    ("Subcostal Ant-Lat 2",  (-0.74, -0.10,  0.66)),
    ("Subcostal Lateral",    (-0.88, -0.18,  0.44)),
    ("Intercostal Lat Low",  (-0.96, -0.10,  0.26)),
    ("Intercostal Lat Mid",  (-0.99,  0.05,  0.13)),
    ("Intercostal Lat High", (-0.94,  0.22,  0.26)),
    ("Intercostal PL Low",   (-0.95, -0.15, -0.27)),
    ("Intercostal PL Mid",   (-0.96,  0.06, -0.27)),
    ("Flank Posterior 1",    (-0.86, -0.16, -0.49)),
    ("Flank Posterior 2",    (-0.82,  0.12, -0.56)),
    ("Flank Posterior 3",    (-0.66, -0.05, -0.75)),
    ("Flank High Posterior", (-0.68,  0.22, -0.70)),
]


def build_candidates_around(target_world: np.ndarray, acs, skin_v: np.ndarray) -> list[dict]:
    """Recompute valid clinical skin contact candidates aimed at the CURRENT organ estimate."""
    rel = skin_v - target_world[None, :]
    cands = []
    for name, d_acs in CLINICAL_DIRS_ACS:
        dw = _normalize(np.asarray(d_acs, dtype=np.float64) @ acs.rotation)
        proj = rel @ dw
        lat = np.linalg.norm(rel - proj[:, None] * dw[None, :], axis=1)
        ok = (proj > 2.0) & (proj < 22.0)
        if np.any(ok):
            idxs = np.where(ok)[0]
            best_i = int(idxs[int(np.argmin(lat[idxs] + 0.04 * np.abs(proj[idxs] - 10.0)))])
            q = skin_v[best_i]
        else:
            q = skin_v[int(np.argmin(-proj + 2.0 * lat))]
        dist = float(np.linalg.norm(target_world - q))
        if 1.5 <= dist <= 22.0:
            cands.append({"name": name, "origin_w": q.copy(), "beam_dir_w": _normalize(target_world - q), "dir_acs": dw})
    return cands


def observe_view_faces(
    gt_mesh_w: trimesh.Trimesh,
    bone_m: trimesh.Trimesh | None,
    air_m: trimesh.Trimesh | None,
    origin_w: np.ndarray,
    beam_dir_w: np.ndarray,
    noise_sigma_mm: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Consistent with Step 5: face-center bone+air-occluded visibility inside probe FOV (<= 15 cm)."""
    fc = gt_mesh_w.triangles_center
    fn = gt_mesh_w.face_normals
    vecs = fc - origin_w[None, :]
    dists = np.linalg.norm(vecs, axis=1)
    dirs_f = vecs / np.maximum(dists[:, None], 1e-8)
    front = np.einsum("ij,ij->i", fn, dirs_f) < -0.10
    in_fov = np.einsum("ij,j->i", dirs_f, beam_dir_w) > np.cos(np.deg2rad(35.0))
    cand_idx = np.where(front & in_fov & (dists <= 15.0))[0]
    if cand_idx.size == 0:
        return np.empty((0, 3), dtype=np.float64), np.zeros(len(gt_mesh_w.faces), dtype=bool)

    orig_arr = np.broadcast_to(origin_w, (cand_idx.size, 3)).copy()
    dir_arr = dirs_f[cand_idx]
    t_b, _, _ = _ray_mesh_first_hit(orig_arr, dir_arr, bone_m, max_depth_cm=15.0)
    t_a, _, _ = _ray_mesh_first_hit(orig_arr, dir_arr, air_m, max_depth_cm=15.0)
    clear = np.minimum(t_b, t_a) >= (dists[cand_idx] - 0.15)
    ok_idx = cand_idx[clear]
    vis_mask = np.zeros(len(gt_mesh_w.faces), dtype=bool)
    if ok_idx.size == 0:
        return np.empty((0, 3), dtype=np.float64), vis_mask
    vis_mask[ok_idx] = True
    noise_d = rng.normal(0.0, noise_sigma_mm / 10.0, size=(ok_idx.size, 1))
    pts_w = fc[ok_idx] + noise_d * dirs_f[ok_idx]
    return pts_w, vis_mask


def score_nbv_candidate(
    cand: dict,
    est_mesh_w: trimesh.Trimesh,
    est_std_mm: np.ndarray,
    unobs_vert_mask: np.ndarray,
    bone_m: trimesh.Trimesh | None,
    air_m: trimesh.Trimesh | None,
    taken_dirs: list[np.ndarray],
) -> float:
    """Expected reduction in summed per-vertex variance over not-yet-observed surface,
    minus angular-similarity penalty to views already taken."""
    fc = est_mesh_w.triangles_center
    fn = est_mesh_w.face_normals
    vo, vd = cand["origin_w"], cand["beam_dir_w"]
    vecs = fc - vo[None, :]
    dists = np.linalg.norm(vecs, axis=1)
    dirs_f = vecs / np.maximum(dists[:, None], 1e-8)
    front = np.einsum("ij,ij->i", fn, dirs_f) < -0.10
    in_fov = np.einsum("ij,j->i", dirs_f, vd) > np.cos(np.deg2rad(35.0))
    cand_idx = np.where(front & in_fov & (dists <= 15.0))[0]
    if cand_idx.size == 0:
        gain = 0.0
    else:
        # Subsample up to 120 faces for snappy scoring
        if cand_idx.size > 120:
            cand_idx = cand_idx[np.linspace(0, cand_idx.size - 1, 120, dtype=int)]
        orig_arr = np.broadcast_to(vo, (cand_idx.size, 3)).copy()
        dir_arr = dirs_f[cand_idx]
        t_b, _, _ = _ray_mesh_first_hit(orig_arr, dir_arr, bone_m, max_depth_cm=15.0)
        t_a, _, _ = _ray_mesh_first_hit(orig_arr, dir_arr, air_m, max_depth_cm=15.0)
        ok_idx = cand_idx[np.minimum(t_b, t_a) >= (dists[cand_idx] - 0.15)]
        if ok_idx.size == 0:
            gain = 0.0
        else:
            verts = np.unique(est_mesh_w.faces[ok_idx].ravel())
            new_v = verts[unobs_vert_mask[verts]]
            total_unobs_var = max(float(np.sum((est_std_mm[unobs_vert_mask]) ** 2)), 1e-6)
            gain = float(np.sum((est_std_mm[new_v]) ** 2)) / total_unobs_var if new_v.size > 0 else 0.0

    # Angular similarity penalty: discourage clustering near already taken viewing directions
    if taken_dirs:
        max_cos = max(float(np.dot(vd, td)) for td in taken_dirs)
        penalty = ANGULAR_PENALTY_W * max(0.0, max_cos)
    else:
        penalty = 0.0
    return gain - penalty


def run_episode(
    strategy: str,
    ssm: dict,
    gt_m_w: trimesh.Trimesh,
    gt_v_l: np.ndarray,
    gt_f_eval: np.ndarray,
    acs,
    skin_v: np.ndarray,
    prior: dict,
    bone_m: trimesh.Trimesh | None,
    air_m: trimesh.Trimesh | None,
    seed: int,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    areas = gt_m_w.area_faces
    total_area = max(float(areas.sum()), 1e-8)

    # View 0: shape-conditioned prior (0 observations)
    v_cur, std_cur, th_cur = fit_ssm(ssm, np.empty((0, 3)), prior, mode="proposed_shape_prior")
    m0 = compute_metrics(v_cur, ssm["faces"], gt_v_l, gt_f_eval, None, seed=seed)
    rows = [{"view": 0, "assd_mm": m0["assd_mm"], "hidden_assd_mm": m0["hidden_assd_mm"], "dice": m0["dice"], "centroid_err_mm": m0["centroid_err_mm"], "coverage_pct": 0.0, "n_obs_total": 0}]

    cum_vis_faces = np.zeros(len(areas), dtype=bool)
    unobs_verts = np.ones(len(v_cur), dtype=bool)
    all_obs_l: list[np.ndarray] = []
    taken_dirs: list[np.ndarray] = []
    taken_names: set[str] = set()
    fixed_order = [nm for nm, _ in CLINICAL_DIRS_ACS]
    rand_order = [fixed_order[i] for i in rng.permutation(len(fixed_order))]

    for v_step in range(1, MAX_VIEWS + 1):
        # FIX 1: Recompute candidate poses around the CURRENT estimated centroid!
        cur_c_w = acs.local_to_world(v_cur.mean(axis=0))
        cands = build_candidates_around(cur_c_w, acs, skin_v)
        avail = [c for c in cands if c["name"] not in taken_names]
        if not avail:
            avail = cands
        if not avail:
            break

        if strategy == "fixed_sweep":
            chosen = next((c for nm in fixed_order if nm not in taken_names for c in avail if c["name"] == nm), avail[0])
        elif strategy == "random_valid":
            chosen = next((c for nm in rand_order if nm not in taken_names for c in avail if c["name"] == nm), avail[0])
        else:
            est_m_w = _outward_mesh(acs.local_to_world(v_cur), ssm["faces"].copy())
            best_sc, chosen = -1e9, avail[0]
            for c in avail:
                sc = score_nbv_candidate(c, est_m_w, std_cur, unobs_verts, bone_m, air_m, taken_dirs)
                if sc > best_sc:
                    best_sc, chosen = sc, c

        taken_names.add(chosen["name"])
        taken_dirs.append(chosen["beam_dir_w"].copy())

        # Realistic noisy view with pose error
        op, dp, _ = perturb_pose(chosen["origin_w"], chosen["beam_dir_w"], acs.rotation[1], TRANS_ERR_MM, ROT_ERR_DEG, rng)
        pts_w, vis_mask = observe_view_faces(gt_m_w, bone_m, air_m, op, dp, NOISE_SIGMA_MM, rng)
        if len(pts_w) > 0:
            cum_vis_faces |= vis_mask
            pts_l = acs.world_to_local(pts_w)
            if len(pts_l) > 100:
                pts_l = pts_l[np.linspace(0, len(pts_l) - 1, 100, dtype=int)]
            all_obs_l.append(pts_l)
            d_v, _ = cKDTree(pts_l).query(v_cur, k=1)
            unobs_verts &= (d_v > 0.6)

        obs_cat = np.vstack(all_obs_l) if all_obs_l else np.empty((0, 3))
        # FIX 2: Same observation-centroid warm start as Step 5!
        v_cur, std_cur, th_cur = fit_ssm(ssm, obs_cat, prior, mode="proposed_shape_prior", obs_sigma_cm=NOISE_SIGMA_MM / 10.0, n_outer=3, init_state=None)
        mv = compute_metrics(v_cur, ssm["faces"], gt_v_l, gt_f_eval, obs_cat, seed=seed + v_step)
        cov_pct = 100.0 * float(areas[cum_vis_faces].sum()) / total_area
        rows.append({"view": v_step, "assd_mm": mv["assd_mm"], "hidden_assd_mm": mv["hidden_assd_mm"], "dice": mv["dice"], "centroid_err_mm": mv["centroid_err_mm"], "coverage_pct": cov_pct, "n_obs_total": len(obs_cat)})
    return rows


def _run_subject_all(args: tuple[str, int]) -> list[dict]:
    sid, ti = args
    ssm = load_ssm()
    acs, _ = load_meta_acs_jw(sid)
    gt_m_ray = _outward_mesh(load_rk(sid, step=2).vertices.copy(), load_rk(sid, step=2).faces.copy())
    gt_m_eval = load_rk(sid, step=1)
    gt_v_l = acs.world_to_local(gt_m_eval.vertices)
    gt_f_eval = gt_m_eval.faces.astype(np.int32)
    z = np.load(CACHE_ARI / sid / "meshes.npz")
    skin_v = np.asarray(z["skin_v"], dtype=np.float64)
    bone_m, air_m = load_occ(sid)
    prior = predict_priors_for_subject(ssm, sid)

    out = []
    for r in run_episode("proposed_nbv", ssm, gt_m_ray, gt_v_l, gt_f_eval, acs, skin_v, prior, bone_m, air_m, SEED + ti):
        r.update({"subject": sid, "strategy": "proposed_nbv", "seed": SEED + ti})
        out.append(r)
    for r in run_episode("fixed_sweep", ssm, gt_m_ray, gt_v_l, gt_f_eval, acs, skin_v, prior, bone_m, air_m, SEED + ti):
        r.update({"subject": sid, "strategy": "fixed_sweep", "seed": SEED + ti})
        out.append(r)
    for rs in RANDOM_SEEDS:
        for r in run_episode("random_valid", ssm, gt_m_ray, gt_v_l, gt_f_eval, acs, skin_v, prior, bone_m, air_m, rs + ti):
            r.update({"subject": sid, "strategy": "random_valid", "seed": rs + ti})
            out.append(r)
    return out


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    test_ids = splits["test"]
    print(f"Running fixed NBV comparison across {len(test_ids)} test kidneys (8 views, 5 random seeds, 8 workers)...", flush=True)
    t0 = time.time()
    all_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for i, chunk in enumerate(ex.map(_run_subject_all, [(s, i) for i, s in enumerate(test_ids, 1)], chunksize=1), 1):
            all_rows.extend(chunk)
            if i % 1 == 0 or i == len(test_ids):
                print(f"  NBV {i}/{len(test_ids)} [{(time.time()-t0)/60:.2f} min]", flush=True)

    df_raw = pd.DataFrame(all_rows)
    df_raw.to_csv(CACHE_DIR / "step6_nbv_raw.csv", index=False)

    df_subj = df_raw.groupby(["strategy", "subject", "view"]).agg(
        assd_mm=("assd_mm", "mean"), hidden_assd_mm=("hidden_assd_mm", "mean"),
        dice=("dice", "mean"), centroid_err_mm=("centroid_err_mm", "mean"),
        coverage_pct=("coverage_pct", "mean"), n_obs_total=("n_obs_total", "mean"),
    ).reset_index()

    df_sum = df_subj.groupby(["strategy", "view"]).agg(
        n_test=("subject", "count"),
        assd_mean_mm=("assd_mm", "mean"), assd_std_mm=("assd_mm", "std"),
        hidden_assd_mean_mm=("hidden_assd_mm", "mean"), hidden_assd_std_mm=("hidden_assd_mm", "std"),
        dice_mean=("dice", "mean"), dice_std=("dice", "std"),
        coverage_mean_pct=("coverage_pct", "mean"), coverage_std_pct=("coverage_pct", "std"),
        n_obs_mean=("n_obs_total", "mean"),
    ).reset_index()
    df_sum.to_csv(TABLES_DIR / "nbv_results.csv", index=False)

    # Wilcoxon tests at view 4 and view 8
    wilcox = {}
    for vw in (4, 8):
        p_df = df_subj[(df_subj["strategy"] == "proposed_nbv") & (df_subj["view"] == vw)].sort_values("subject")
        for base in ("fixed_sweep", "random_valid"):
            b_df = df_subj[(df_subj["strategy"] == base) & (df_subj["view"] == vw)].sort_values("subject")
            pa = float(stats.wilcoxon(p_df["assd_mm"], b_df["assd_mm"]).pvalue)
            ph = float(stats.wilcoxon(p_df["hidden_assd_mm"], b_df["hidden_assd_mm"]).pvalue)
            pc = float(stats.wilcoxon(p_df["coverage_pct"], b_df["coverage_pct"]).pvalue)
            wilcox[f"view_{vw}_vs_{base}"] = {"p_assd": pa, "p_hidden_assd": ph, "p_coverage": pc}

    # CONSISTENCY CHECK vs Step 5 ASSD at equal coverage
    df5 = pd.read_csv(TABLES_DIR / "reconstruction_results.csv")
    s5 = df5[df5["method"] == "proposed_shape_prior"].sort_values("achieved_frac_mean_pct")
    s5_cov = s5["achieved_frac_mean_pct"].to_numpy()
    s5_assd = s5["assd_mean_mm"].to_numpy()
    s5_hid = s5["hidden_assd_mean_mm"].to_numpy()

    cons = {}
    for strat in ("proposed_nbv", "fixed_sweep", "random_valid"):
        sub = df_sum[df_sum["strategy"] == strat].sort_values("view")
        last = sub.iloc[-1]
        cov_f = float(last["coverage_mean_pct"])
        nbv_a = float(last["assd_mean_mm"])
        step5_a_at_cov = float(np.interp(cov_f, s5_cov, s5_assd))
        step5_h_at_cov = float(np.interp(cov_f, s5_cov, s5_hid))
        ratio = nbv_a / max(step5_a_at_cov, 1e-6)
        v3 = sub[sub["assd_mean_mm"] < 3.0]["view"]
        cons[strat] = {
            "final_view": int(last["view"]),
            "final_coverage_pct": cov_f,
            "final_assd_mm": nbv_a,
            "final_hidden_assd_mm": float(last["hidden_assd_mean_mm"]),
            "step5_interp_assd_mm": step5_a_at_cov,
            "step5_interp_hidden_mm": step5_h_at_cov,
            "ratio_nbv_over_step5": ratio,
            "gt_20pct_worse": bool(ratio > 1.20),
            "views_to_assd_lt_3mm": int(v3.iloc[0]) if len(v3) > 0 else None,
        }

    meta = {"wilcoxon": wilcox, "consistency_check": cons, "elapsed_min": (time.time() - t0) / 60.0}
    (CACHE_DIR / "step6_nbv_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== STEP 6 NBV SUMMARY (FULL v2.0.1) ===")
    print(df_sum[["strategy", "view", "assd_mean_mm", "hidden_assd_mean_mm", "dice_mean", "coverage_mean_pct"]].to_string(index=False))
    print("\n=== WILCOXON (4 & 8 VIEWS) ===")
    print(json.dumps(wilcox, indent=2))
    print("\n=== CONSISTENCY CHECK (NBV vs STEP 5 AT EQUAL COVERAGE) ===")
    print(json.dumps(cons, indent=2))


if __name__ == "__main__":
    main()
