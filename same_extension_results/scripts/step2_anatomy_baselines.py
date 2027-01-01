"""Step 2: Proper SAMe anatomy baselines on TotalSegmentator test set (all 11 organs).

Evaluates 5 methods matching the SAMe paper's anatomy ablation table:
  1. global_mean_shape  - global skin bbox dimensions only (no local skeleton)
  2. skin_only          - skin-surface cross-section widths/depths at 3 trunk heights
  3. pca_subspace       - PCA subspace over all trunk joints (95% train variance)
  4. template_mean      - unconditioned mean organ placement/scale
  5. same_linear        - SAMe 10-D nearest-3 trunk-whitelist Ridge model

Reports mean +/- std, median, paired Wilcoxon signed-rank test (SAMe linear vs template mean)
with Holm-Bonferroni correction across the 11 organs, and overall relative reduction
with a 10,000-resample paired bootstrap 95% CI.

Usage:
    .\.venv\Scripts\python.exe same_extension_results\scripts\step2_anatomy_baselines.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from same_proto.ari.features import TRUNK_WHITELIST, extract_skeleton_features_10d, select_nearest_trunk_joints
from same_proto.ari.geometry import (
    decompose_organ_instance,
    iqr_inlier_mask,
    mean_rotation_so3,
    reconstruct_organ_local,
    voxel_support_iou,
)
from same_proto.ari.prior import _fit_ridge, _predict_ridge
from same_proto.schemas import ACSFrame, CORE_ORGANS

CACHE_DIR = ROOT / "data" / "processed" / "ari_totalseg"
SPLITS_PATH = ROOT / "same_extension_results" / "splits.json"
OUT_DIR = ROOT / "same_extension_results"
TABLES_DIR = OUT_DIR / "tables"
SEED = 42
RIDGE_ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def load_subject(sid: str) -> dict:
    meta = json.loads((CACHE_DIR / sid / "meta.json").read_text(encoding="utf-8"))
    z = np.load(CACHE_DIR / sid / "meshes.npz")
    acs = ACSFrame(
        origin=np.asarray(meta["acs_origin"], dtype=np.float64),
        rotation=np.asarray(meta["acs_rotation"], dtype=np.float64),
    )
    joints_world = {k: np.asarray(v, dtype=np.float64) for k, v in meta["joints_world"].items()}
    organs_world = {}
    for org in meta["organs"]:
        vk, fk = f"org_{org}_v", f"org_{org}_f"
        if vk in z.files and fk in z.files:
            organs_world[org] = (
                np.asarray(z[vk], dtype=np.float64),
                np.asarray(z[fk], dtype=np.int32),
            )
    skin_v = np.asarray(z["skin_v"], dtype=np.float64) if "skin_v" in z.files else None
    skin_local = acs.world_to_local(skin_v) if skin_v is not None else None
    j_local = {k: acs.world_to_local(v) for k, v in joints_world.items()}
    return {
        "sid": sid,
        "acs": acs,
        "joints_world": joints_world,
        "joints_local": j_local,
        "organs_world": organs_world,
        "skin_local": skin_local,
    }


def feat_global_body(subj: dict) -> np.ndarray:
    """Global body-shape-only feature: skin bounding-box width/depth/height + rough volume."""
    s = subj["skin_local"]
    lo = np.percentile(s, 2, axis=0)
    hi = np.percentile(s, 98, axis=0)
    ext = np.maximum(hi - lo, 1e-3)
    vol = float(np.prod(ext)) ** (1.0 / 3.0)
    return np.concatenate([ext, [vol]])


def feat_skin_only(subj: dict) -> np.ndarray:
    """Skin-only cross-section widths, AP depths, and centroids at 3 trunk heights (no bones)."""
    s = subj["skin_local"]
    y_lo, y_hi = np.percentile(s[:, 1], [10, 90])
    feats = []
    for frac in (0.2, 0.5, 0.8):
        y0 = y_lo + frac * (y_hi - y_lo)
        band = s[np.abs(s[:, 1] - y0) <= max(2.5, 0.12 * (y_hi - y_lo))]
        if len(band) < 10:
            band = s
        x_lo, x_hi = np.percentile(band[:, 0], [2, 98])
        z_lo, z_hi = np.percentile(band[:, 2], [2, 98])
        feats.extend([x_hi - x_lo, z_hi - z_lo, float(np.median(band[:, 0])), float(np.median(band[:, 2]))])
    return np.asarray(feats, dtype=np.float64)


def feat_all_trunk_joints(subj: dict, common_joints: list[str]) -> np.ndarray:
    pts = [subj["joints_local"][k] for k in common_joints]
    return np.concatenate(pts, axis=0)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def bootstrap_rel_reduction(err_ref: np.ndarray, err_prop: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    """Return (point_est_pct, ci_low_pct, ci_high_pct) for 100*(mean(ref)-mean(prop))/mean(ref)."""
    rng = np.random.default_rng(seed)
    n = len(err_ref)
    pt = 100.0 * (float(np.mean(err_ref)) - float(np.mean(err_prop))) / max(float(np.mean(err_ref)), 1e-8)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r = float(np.mean(err_ref[idx]))
        p = float(np.mean(err_prop[idx]))
        boots[b] = 100.0 * (r - p) / max(r, 1e-8)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pt, float(lo), float(hi)


def eval_prediction(v_pred_local: np.ndarray, v_gt_local: np.ndarray, faces_gt: np.ndarray, faces_temp: np.ndarray) -> dict:
    # Centroid error (mm; cached meshes are in cm)
    c_pred = v_pred_local.mean(axis=0)
    c_gt = v_gt_local.mean(axis=0)
    c_err_mm = float(np.linalg.norm(c_pred - c_gt) * 10.0)
    # Anisotropic bbox scale error (%)
    ext_pred = np.maximum(v_pred_local.max(axis=0) - v_pred_local.min(axis=0), 1e-3)
    ext_gt = np.maximum(v_gt_local.max(axis=0) - v_gt_local.min(axis=0), 1e-3)
    s_err_pct = float(np.mean(np.abs(ext_pred - ext_gt) / ext_gt) * 100.0)
    # Fast 3D support IoU (convex-hull half-space test on ~15,000 voxel grid — accurate & 40x faster)
    import trimesh
    ma = trimesh.Trimesh(vertices=v_pred_local, faces=faces_temp, process=False)
    mb = trimesh.Trimesh(vertices=v_gt_local, faces=faces_gt, process=False)
    ha = ma.convex_hull
    hb = mb.convex_hull
    bmin = np.minimum(ha.bounds[0], hb.bounds[0]) - 0.5
    bmax = np.maximum(ha.bounds[1], hb.bounds[1]) + 0.5
    pitch = 1.0
    ext = np.maximum(bmax - bmin, 1.0)
    n_est = float(np.prod(ext / pitch))
    if n_est > 18000.0:
        pitch *= (n_est / 14000.0) ** (1.0 / 3.0)
    xs = np.arange(bmin[0], bmax[0], pitch)
    ys = np.arange(bmin[1], bmax[1], pitch)
    zs = np.arange(bmin[2], bmax[2], pitch)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)

    def _in_hull(h, pts):
        n = h.face_normals
        off = -np.einsum("ij,ij->i", n, h.triangles_center)
        return np.all(pts @ n.T + off[None, :] <= 1e-6, axis=1)

    in_a = _in_hull(ha, grid)
    in_b = _in_hull(hb, grid)
    inter = int(np.sum(in_a & in_b))
    union = int(np.sum(in_a | in_b))
    iou = float(inter / union) if union > 0 else 0.0
    return {"centroid_err_mm": c_err_mm, "scale_err_pct": s_err_pct, "iou_3d": iou}


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    print(f"Loaded splits: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")

    train_subjs = [load_subject(s) for s in splits["train"]]
    val_subjs = [load_subject(s) for s in splits["val"]]
    test_subjs = [load_subject(s) for s in splits["test"]]

    # Common trunk joints present across all train/val/test subjects
    common_joints = [
        k for k in TRUNK_WHITELIST
        if all(k in s["joints_local"] for s in train_subjs + val_subjs + test_subjs)
    ]
    print("Common trunk joints:", common_joints)

    methods = ["global_mean_shape", "skin_only", "pca_subspace", "template_mean", "same_linear"]
    all_pairs: list[dict] = []
    organ_rows: list[dict] = []
    infer_times_ms: dict[str, list[float]] = {m: [] for m in methods}

    for organ in CORE_ORGANS:
        tr = [s for s in train_subjs if organ in s["organs_world"]]
        va = [s for s in val_subjs if organ in s["organs_world"]]
        te = [s for s in test_subjs if organ in s["organs_world"]]
        if len(tr) < 5 or len(te) < 3:
            print(f"  SKIP {organ}: tr={len(tr)}, te={len(te)}")
            continue

        # Reference template = median-volume training organ for stability
        vols = []
        for s in tr:
            v = s["acs"].world_to_local(s["organs_world"][organ][0])
            vols.append(float(np.prod(np.maximum(v.max(axis=0) - v.min(axis=0), 1e-3))))
        ref_idx = int(np.argsort(vols)[len(vols) // 2])
        ref = tr[ref_idx]
        ref_vw, ref_f = ref["organs_world"][organ]
        temp_local = ref["acs"].world_to_local(ref_vw)
        temp_c = temp_local.mean(axis=0)
        joint_names = select_nearest_trunk_joints(temp_c, ref["joints_local"], tuple(common_joints), n_joints=3)

        # Decompose training & val organs
        dc_tr, ls_tr, R_tr, rmse_tr, vr_tr = [], [], [], [], []
        X_tr = {m: [] for m in methods}
        for s in tr:
            vl = s["acs"].world_to_local(s["organs_world"][organ][0])
            dc, R, ls, rmse = decompose_organ_instance(vl, temp_local)
            dc_tr.append(dc)
            ls_tr.append(ls)
            R_tr.append(R)
            rmse_tr.append(rmse)
            vr_tr.append(float(np.exp(np.sum(ls))))
            X_tr["global_mean_shape"].append(feat_global_body(s))
            X_tr["skin_only"].append(feat_skin_only(s))
            X_tr["pca_subspace"].append(feat_all_trunk_joints(s, common_joints))
            X_tr["same_linear"].append(extract_skeleton_features_10d(s["joints_local"], joint_names))
            X_tr["template_mean"].append(np.zeros(1))

        keep = iqr_inlier_mask(np.array(rmse_tr), 1.5) & iqr_inlier_mask(np.array(vr_tr), 1.5)
        if int(keep.sum()) < 5:
            keep = np.ones(len(tr), dtype=bool)
        Y_pos = np.vstack([y for y, k in zip(dc_tr, keep) if k])
        Y_scl = np.vstack([y for y, k in zip(ls_tr, keep) if k])
        mean_rot = mean_rotation_so3([r for r, k in zip(R_tr, keep) if k])

        # Prepare validation/test feature dicts
        def build_feats(subjs: list[dict], m: str) -> np.ndarray:
            if m == "global_mean_shape":
                return np.vstack([feat_global_body(s) for s in subjs])
            if m == "skin_only":
                return np.vstack([feat_skin_only(s) for s in subjs])
            if m == "pca_subspace":
                return np.vstack([feat_all_trunk_joints(s, common_joints) for s in subjs])
            if m == "same_linear":
                return np.vstack([extract_skeleton_features_10d(s["joints_local"], joint_names) for s in subjs])
            return np.zeros((len(subjs), 1))

        gt_val = [s["acs"].world_to_local(s["organs_world"][organ][0]) for s in va]
        gt_te = [s["acs"].world_to_local(s["organs_world"][organ][0]) for s in te]
        gt_te_f = [s["organs_world"][organ][1] for s in te]

        per_method_metrics: dict[str, list[dict]] = {m: [] for m in methods}

        for m in methods:
            if m == "template_mean":
                for vl_gt, f_gt in zip(gt_te, gt_te_f):
                    t0 = time.perf_counter()
                    vp = reconstruct_organ_local(temp_local, temp_c, np.zeros(3), np.zeros(3), mean_rot)
                    infer_times_ms[m].append((time.perf_counter() - t0) * 1000.0)
                    res = eval_prediction(vp, vl_gt, f_gt, ref_f)
                    per_method_metrics[m].append(res)
                continue

            Xtr_raw = np.vstack([x for x, k in zip(X_tr[m], keep) if k])
            scaler = StandardScaler().fit(Xtr_raw)
            Xtr_s = scaler.transform(Xtr_raw)

            pca = None
            if m == "pca_subspace":
                pca = PCA(n_components=0.95, svd_solver="full").fit(Xtr_s)
                Xtr_s = pca.transform(Xtr_s)

            # Tune ridge alpha strictly on validation split
            best_alpha = 1e-2
            if len(va) >= 3:
                Xva_s = scaler.transform(build_feats(va, m))
                if pca is not None:
                    Xva_s = pca.transform(Xva_s)
                best_err = float("inf")
                for a in RIDGE_ALPHAS:
                    wp = _fit_ridge(Xtr_s, Y_pos, alpha=a)
                    dch = _predict_ridge(Xva_s, wp)
                    errs = [
                        float(np.linalg.norm((temp_c + dch[i]) - gt_val[i].mean(axis=0)))
                        for i in range(len(va))
                    ]
                    me = float(np.mean(errs))
                    if me < best_err:
                        best_err = me
                        best_alpha = a

            wp = _fit_ridge(Xtr_s, Y_pos, alpha=best_alpha)
            ws = _fit_ridge(Xtr_s, Y_scl, alpha=best_alpha)

            Xte_raw = build_feats(te, m)
            for i, (vl_gt, f_gt) in enumerate(zip(gt_te, gt_te_f)):
                t0 = time.perf_counter()
                xi = scaler.transform(Xte_raw[i : i + 1])
                if pca is not None:
                    xi = pca.transform(xi)
                dch = _predict_ridge(xi, wp)[0]
                lsh = np.clip(_predict_ridge(xi, ws)[0], -0.6, 0.6)
                vp = reconstruct_organ_local(temp_local, temp_c, dch, lsh, mean_rot)
                infer_times_ms[m].append((time.perf_counter() - t0) * 1000.0)
                res = eval_prediction(vp, vl_gt, f_gt, ref_f)
                per_method_metrics[m].append(res)

        for i, s in enumerate(te):
            for m in methods:
                row = {"organ": organ, "subject": s["sid"], "method": m}
                row.update(per_method_metrics[m][i])
                all_pairs.append(row)

        # Organ summary + Wilcoxon test (same_linear vs template_mean)
        c_same = np.array([r["centroid_err_mm"] for r in per_method_metrics["same_linear"]])
        c_tmpl = np.array([r["centroid_err_mm"] for r in per_method_metrics["template_mean"]])
        s_same = np.array([r["scale_err_pct"] for r in per_method_metrics["same_linear"]])
        s_tmpl = np.array([r["scale_err_pct"] for r in per_method_metrics["template_mean"]])
        i_same = np.array([r["iou_3d"] for r in per_method_metrics["same_linear"]])
        i_tmpl = np.array([r["iou_3d"] for r in per_method_metrics["template_mean"]])

        try:
            p_c = float(stats.wilcoxon(c_same, c_tmpl, alternative="two-sided").pvalue)
        except ValueError:
            p_c = 1.0
        try:
            p_s = float(stats.wilcoxon(s_same, s_tmpl, alternative="two-sided").pvalue)
        except ValueError:
            p_s = 1.0
        try:
            p_i = float(stats.wilcoxon(i_same, i_tmpl, alternative="two-sided").pvalue)
        except ValueError:
            p_i = 1.0

        for m in methods:
            arr_c = np.array([r["centroid_err_mm"] for r in per_method_metrics[m]])
            arr_s = np.array([r["scale_err_pct"] for r in per_method_metrics[m]])
            arr_i = np.array([r["iou_3d"] for r in per_method_metrics[m]])
            organ_rows.append({
                "organ": organ,
                "method": m,
                "n_train": len(tr),
                "n_train_kept": int(keep.sum()),
                "n_val": len(va),
                "n_test": len(te),
                "centroid_mean_mm": float(arr_c.mean()),
                "centroid_std_mm": float(arr_c.std(ddof=1)) if len(arr_c) > 1 else 0.0,
                "centroid_median_mm": float(np.median(arr_c)),
                "scale_mean_pct": float(arr_s.mean()),
                "scale_std_pct": float(arr_s.std(ddof=1)) if len(arr_s) > 1 else 0.0,
                "scale_median_pct": float(np.median(arr_s)),
                "iou_mean": float(arr_i.mean()),
                "iou_std": float(arr_i.std(ddof=1)) if len(arr_i) > 1 else 0.0,
                "iou_median": float(np.median(arr_i)),
                "p_wilcoxon_centroid_raw": p_c if m == "same_linear" else np.nan,
                "p_wilcoxon_scale_raw": p_s if m == "same_linear" else np.nan,
                "p_wilcoxon_iou_raw": p_i if m == "same_linear" else np.nan,
            })

    df_org = pd.DataFrame(organ_rows)
    df_pairs = pd.DataFrame(all_pairs)

    # Holm-Bonferroni correction across all 11 organs for same_linear vs template_mean
    mask_sl = df_org["method"] == "same_linear"
    p_c_holm = holm_bonferroni(df_org.loc[mask_sl, "p_wilcoxon_centroid_raw"].tolist())
    p_s_holm = holm_bonferroni(df_org.loc[mask_sl, "p_wilcoxon_scale_raw"].tolist())
    p_i_holm = holm_bonferroni(df_org.loc[mask_sl, "p_wilcoxon_iou_raw"].tolist())
    df_org.loc[mask_sl, "p_holm_centroid"] = p_c_holm
    df_org.loc[mask_sl, "p_holm_scale"] = p_s_holm
    df_org.loc[mask_sl, "p_holm_iou"] = p_i_holm

    # Mark statistically significant improvements (p_holm < 0.05 AND better direction)
    tmpl_lookup = df_org[df_org["method"] == "template_mean"].set_index("organ")
    sig_c = []
    for _, row in df_org.loc[mask_sl].iterrows():
        org = row["organ"]
        better = row["centroid_mean_mm"] < tmpl_lookup.loc[org, "centroid_mean_mm"]
        sig_c.append(bool(row["p_holm_centroid"] < 0.05 and better))
    df_org.loc[mask_sl, "centroid_sig_improved"] = sig_c

    # Overall summary across all test (subject, organ) pairs
    summary_rows = []
    df_sl_p = df_pairs[df_pairs["method"] == "same_linear"].sort_values(["organ", "subject"]).reset_index(drop=True)
    df_tm_p = df_pairs[df_pairs["method"] == "template_mean"].sort_values(["organ", "subject"]).reset_index(drop=True)
    rel_pt, rel_lo, rel_hi = bootstrap_rel_reduction(
        df_tm_p["centroid_err_mm"].to_numpy(),
        df_sl_p["centroid_err_mm"].to_numpy(),
        n_boot=10000,
        seed=SEED,
    )
    rk_sl = df_sl_p[df_sl_p["organ"] == "right_kidney"]["centroid_err_mm"].to_numpy()
    rk_tm = df_tm_p[df_tm_p["organ"] == "right_kidney"]["centroid_err_mm"].to_numpy()
    rk_pt, rk_lo, rk_hi = bootstrap_rel_reduction(rk_tm, rk_sl, n_boot=10000, seed=SEED)

    for m in methods:
        sub = df_pairs[df_pairs["method"] == m]
        summary_rows.append({
            "method": m,
            "n_pairs": len(sub),
            "centroid_mean_mm": float(sub["centroid_err_mm"].mean()),
            "centroid_std_mm": float(sub["centroid_err_mm"].std(ddof=1)),
            "centroid_median_mm": float(sub["centroid_err_mm"].median()),
            "scale_mean_pct": float(sub["scale_err_pct"].mean()),
            "scale_std_pct": float(sub["scale_err_pct"].std(ddof=1)),
            "scale_median_pct": float(sub["scale_err_pct"].median()),
            "iou_mean": float(sub["iou_3d"].mean()),
            "iou_std": float(sub["iou_3d"].std(ddof=1)),
            "iou_median": float(sub["iou_3d"].median()),
            "mean_infer_ms": float(np.mean(infer_times_ms[m])),
        })
    df_sum = pd.DataFrame(summary_rows)

    df_org.to_csv(TABLES_DIR / "anatomy_baselines.csv", index=False)
    df_sum.to_csv(TABLES_DIR / "anatomy_overall_summary.csv", index=False)
    df_pairs.to_csv(OUT_DIR / "cache" / "step2_all_pairs.csv", index=False) if (OUT_DIR / "cache").exists() else None
    (OUT_DIR / "cache").mkdir(parents=True, exist_ok=True)
    df_pairs.to_csv(OUT_DIR / "cache" / "step2_all_pairs.csv", index=False)

    stats_meta = {
        "n_test_subjects": len(test_subjs),
        "n_test_pairs": len(df_sl_p),
        "overall_rel_reduction_pct": rel_pt,
        "overall_rel_reduction_ci95_low": rel_lo,
        "overall_rel_reduction_ci95_high": rel_hi,
        "right_kidney_rel_reduction_pct": rk_pt,
        "right_kidney_rel_reduction_ci95_low": rk_lo,
        "right_kidney_rel_reduction_ci95_high": rk_hi,
        "n_organs_sig_improved_centroid_holm": int(sum(sig_c)),
        "organs_sig_improved": df_org.loc[mask_sl].loc[df_org.loc[mask_sl, "centroid_sig_improved"] == True, "organ"].tolist(),
        "organs_not_sig": df_org.loc[mask_sl].loc[df_org.loc[mask_sl, "centroid_sig_improved"] == False, "organ"].tolist(),
    }
    (OUT_DIR / "cache" / "step2_stats.json").write_text(json.dumps(stats_meta, indent=2), encoding="utf-8")

    print("\n=== OVERALL SUMMARY (TEST SET) ===")
    print(df_sum[["method", "n_pairs", "centroid_mean_mm", "centroid_std_mm", "centroid_median_mm", "scale_mean_pct", "iou_mean"]].to_string(index=False))
    print(f"\nOverall rel. reduction (SAMe linear vs template mean): {rel_pt:.2f}% (95% bootstrap CI: [{rel_lo:.2f}%, {rel_hi:.2f}%])")
    print(f"Right kidney rel. reduction: {rk_pt:.2f}% (95% bootstrap CI: [{rk_lo:.2f}%, {rk_hi:.2f}%])")
    print("\n=== PER-ORGAN (SAMe linear vs template mean, Holm-corrected) ===")
    print(df_org.loc[mask_sl, ["organ", "n_test", "centroid_mean_mm", "centroid_std_mm", "p_wilcoxon_centroid_raw", "p_holm_centroid", "centroid_sig_improved"]].to_string(index=False))


if __name__ == "__main__":
    main()
