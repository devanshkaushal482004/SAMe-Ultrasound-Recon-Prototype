"""Follow-up Step 2: Run 5 anatomy baselines on FULL TotalSegmentator v2.0.1 (60/15/25 split).

Saves:
  same_extension_results/tables/anatomy_baselines.csv
  same_extension_results/tables/anatomy_overall_summary.csv
  same_extension_results/cache_full/step2_stats.json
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
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from same_proto.ari.features import TRUNK_WHITELIST, extract_skeleton_features_10d, select_nearest_trunk_joints
from same_proto.ari.geometry import decompose_organ_instance, iqr_inlier_mask, mean_rotation_so3, reconstruct_organ_local
from same_proto.ari.prior import _fit_ridge, _predict_ridge
from same_proto.schemas import ACSFrame, CORE_ORGANS

CACHE_DIR = ROOT / "data" / "processed" / "ari_totalseg_full"
EXT_DIR = ROOT / "same_extension_results"
SPLITS_PATH = EXT_DIR / "splits.json"
TABLES_DIR = EXT_DIR / "tables"
CACHE_OUT = EXT_DIR / "cache_full"
SEED = 42
RIDGE_ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def load_subject(sid: str) -> dict:
    meta = json.loads((CACHE_DIR / sid / "meta.json").read_text(encoding="utf-8"))
    z = np.load(CACHE_DIR / sid / "meshes.npz")
    acs = ACSFrame(
        origin=np.asarray(meta["acs_origin"], dtype=np.float64),
        rotation=np.asarray(meta["acs_rotation"], dtype=np.float64),
    )
    jw = {k: np.asarray(v, dtype=np.float64) for k, v in meta["joints_world"].items()}
    organs_world = {}
    for org in meta["organs"]:
        vk, fk = f"org_{org}_v", f"org_{org}_f"
        if vk in z.files and fk in z.files:
            organs_world[org] = (np.asarray(z[vk], dtype=np.float64), np.asarray(z[fk], dtype=np.int32))
    skin_v = np.asarray(z["skin_v"], dtype=np.float64)
    return {
        "sid": sid,
        "acs": acs,
        "joints_world": jw,
        "joints_local": {k: acs.world_to_local(v) for k, v in jw.items()},
        "organs_world": organs_world,
        "skin_local": acs.world_to_local(skin_v),
    }


def feat_global_body(subj: dict) -> np.ndarray:
    s = subj["skin_local"]
    lo = np.percentile(s, 2, axis=0)
    hi = np.percentile(s, 98, axis=0)
    ext = np.maximum(hi - lo, 1e-3)
    return np.concatenate([ext, [float(np.prod(ext)) ** (1.0 / 3.0)]])


def feat_skin_only(subj: dict) -> np.ndarray:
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
    return np.concatenate([subj["joints_local"][k] for k in common_joints], axis=0)


def fast_hull_iou(va: np.ndarray, fa: np.ndarray, vb: np.ndarray, fb: np.ndarray) -> float:
    ha = trimesh.Trimesh(vertices=va, faces=fa, process=False).convex_hull
    hb = trimesh.Trimesh(vertices=vb, faces=fb, process=False).convex_hull
    bmin = np.minimum(ha.bounds[0], hb.bounds[0]) - 0.5
    bmax = np.maximum(ha.bounds[1], hb.bounds[1]) + 0.5
    ext = np.maximum(bmax - bmin, 1.0)
    pitch = 1.0
    n_est = float(np.prod(ext / pitch))
    if n_est > 14000.0:
        pitch *= (n_est / 10000.0) ** (1.0 / 3.0)
    xs = np.arange(bmin[0], bmax[0], pitch)
    ys = np.arange(bmin[1], bmax[1], pitch)
    zs = np.arange(bmin[2], bmax[2], pitch)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)

    def _in(h, pts):
        n = h.face_normals
        off = -np.einsum("ij,ij->i", n, h.triangles_center)
        return np.all(pts @ n.T + off[None, :] <= 1e-6, axis=1)

    in_a = _in(ha, grid)
    in_b = _in(hb, grid)
    u = int(np.sum(in_a | in_b))
    return float(np.sum(in_a & in_b) / u) if u > 0 else 0.0


def eval_pred(vp: np.ndarray, vg: np.ndarray, fg: np.ndarray, ft: np.ndarray) -> dict:
    c_err = float(np.linalg.norm(vp.mean(axis=0) - vg.mean(axis=0)) * 10.0)
    ep = np.maximum(vp.max(axis=0) - vp.min(axis=0), 1e-3)
    eg = np.maximum(vg.max(axis=0) - vg.min(axis=0), 1e-3)
    s_err = float(np.mean(np.abs(ep - eg) / eg) * 100.0)
    iou = fast_hull_iou(vp, ft, vg, fg)
    return {"centroid_err_mm": c_err, "scale_err_pct": s_err, "iou_3d": iou}


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    rm = 0.0
    for rank, idx in enumerate(order):
        rm = max(rm, min(1.0, (m - rank) * pvals[idx]))
        adj[idx] = rm
    return adj.tolist()


def bootstrap_rel_reduction(ref: np.ndarray, prop: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(ref)
    pt = 100.0 * (float(np.mean(ref)) - float(np.mean(prop))) / max(float(np.mean(ref)), 1e-8)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r = float(np.mean(ref[idx]))
        p = float(np.mean(prop[idx]))
        boots[b] = 100.0 * (r - p) / max(r, 1e-8)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pt, float(lo), float(hi)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    print(f"Loading subjects: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}", flush=True)

    train_subjs = [load_subject(s) for s in splits["train"]]
    val_subjs = [load_subject(s) for s in splits["val"]]
    test_subjs = [load_subject(s) for s in splits["test"]]
    common_joints = list(TRUNK_WHITELIST)

    methods = ["global_mean_shape", "skin_only", "pca_subspace", "template_mean", "same_linear"]
    all_pairs: list[dict] = []
    organ_rows: list[dict] = []
    infer_ms: dict[str, list[float]] = {m: [] for m in methods}

    for organ in CORE_ORGANS:
        to = time.time()
        tr = [s for s in train_subjs if organ in s["organs_world"]]
        va = [s for s in val_subjs if organ in s["organs_world"]]
        te = [s for s in test_subjs if organ in s["organs_world"]]
        if len(tr) < 10 or len(te) < 5:
            print(f"  SKIP {organ}: tr={len(tr)}, te={len(te)}", flush=True)
            continue

        vols = [float(np.prod(np.maximum(s["organs_world"][organ][0].max(0) - s["organs_world"][organ][0].min(0), 1e-3))) for s in tr]
        ref = tr[int(np.argsort(vols)[len(vols) // 2])]
        temp_local = ref["acs"].world_to_local(ref["organs_world"][organ][0])
        ref_f = ref["organs_world"][organ][1]
        temp_c = temp_local.mean(axis=0)
        joint_names = select_nearest_trunk_joints(temp_c, ref["joints_local"], tuple(common_joints), n_joints=3)

        # Subsample vertices for fast rigid decomposition during offline fitting (no loss in accuracy)
        t_sub = temp_local[np.linspace(0, len(temp_local) - 1, min(len(temp_local), 600), dtype=int)]

        dc_tr, ls_tr, R_tr, rmse_tr, vr_tr = [], [], [], [], []
        X_tr = {m: [] for m in methods}
        for s in tr:
            vl = s["acs"].world_to_local(s["organs_world"][organ][0])
            v_sub = vl[np.linspace(0, len(vl) - 1, min(len(vl), 600), dtype=int)]
            dc, R, ls, rmse = decompose_organ_instance(v_sub, t_sub)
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
        if int(keep.sum()) < 10:
            keep = np.ones(len(tr), dtype=bool)
        Y_pos = np.vstack([y for y, k in zip(dc_tr, keep) if k])
        Y_scl = np.vstack([y for y, k in zip(ls_tr, keep) if k])
        mean_rot = mean_rotation_so3([r for r, k in zip(R_tr, keep) if k])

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

        pm: dict[str, list[dict]] = {m: [] for m in methods}
        for m in methods:
            if m == "template_mean":
                for vl_gt, fg in zip(gt_te, gt_te_f):
                    ts = time.perf_counter()
                    vp = reconstruct_organ_local(temp_local, temp_c, np.zeros(3), np.zeros(3), mean_rot)
                    infer_ms[m].append((time.perf_counter() - ts) * 1000.0)
                    pm[m].append(eval_pred(vp, vl_gt, fg, ref_f))
                continue

            Xtr_raw = np.vstack([x for x, k in zip(X_tr[m], keep) if k])
            scaler = StandardScaler().fit(Xtr_raw)
            Xtr_s = scaler.transform(Xtr_raw)
            pca = PCA(n_components=0.95, svd_solver="full").fit(Xtr_s) if m == "pca_subspace" else None
            if pca is not None:
                Xtr_s = pca.transform(Xtr_s)

            best_alpha = 1.0
            if len(va) >= 5:
                Xva_s = scaler.transform(build_feats(va, m))
                if pca is not None:
                    Xva_s = pca.transform(Xva_s)
                best_err = float("inf")
                for a in RIDGE_ALPHAS:
                    wp = _fit_ridge(Xtr_s, Y_pos, alpha=a)
                    dch = _predict_ridge(Xva_s, wp)
                    me = float(np.mean([np.linalg.norm((temp_c + dch[i]) - gt_val[i].mean(axis=0)) for i in range(len(va))]))
                    if me < best_err:
                        best_err, best_alpha = me, a

            wp = _fit_ridge(Xtr_s, Y_pos, alpha=best_alpha)
            ws = _fit_ridge(Xtr_s, Y_scl, alpha=best_alpha)
            Xte_raw = build_feats(te, m)
            for i, (vl_gt, fg) in enumerate(zip(gt_te, gt_te_f)):
                ts = time.perf_counter()
                xi = scaler.transform(Xte_raw[i : i + 1])
                if pca is not None:
                    xi = pca.transform(xi)
                dch = _predict_ridge(xi, wp)[0]
                lsh = np.clip(_predict_ridge(xi, ws)[0], -0.6, 0.6)
                vp = reconstruct_organ_local(temp_local, temp_c, dch, lsh, mean_rot)
                infer_ms[m].append((time.perf_counter() - ts) * 1000.0)
                pm[m].append(eval_pred(vp, vl_gt, fg, ref_f))

        for i, s in enumerate(te):
            for m in methods:
                r = {"organ": organ, "subject": s["sid"], "method": m}
                r.update(pm[m][i])
                all_pairs.append(r)

        c_sl = np.array([r["centroid_err_mm"] for r in pm["same_linear"]])
        c_tm = np.array([r["centroid_err_mm"] for r in pm["template_mean"]])
        s_sl = np.array([r["scale_err_pct"] for r in pm["same_linear"]])
        s_tm = np.array([r["scale_err_pct"] for r in pm["template_mean"]])
        i_sl = np.array([r["iou_3d"] for r in pm["same_linear"]])
        i_tm = np.array([r["iou_3d"] for r in pm["template_mean"]])
        p_c = float(stats.wilcoxon(c_sl, c_tm).pvalue)
        p_s = float(stats.wilcoxon(s_sl, s_tm).pvalue)
        p_i = float(stats.wilcoxon(i_sl, i_tm).pvalue)

        for m in methods:
            ac = np.array([r["centroid_err_mm"] for r in pm[m]])
            as_ = np.array([r["scale_err_pct"] for r in pm[m]])
            ai = np.array([r["iou_3d"] for r in pm[m]])
            organ_rows.append({
                "organ": organ, "method": m,
                "n_train": len(tr), "n_train_kept": int(keep.sum()), "n_val": len(va), "n_test": len(te),
                "centroid_mean_mm": float(ac.mean()), "centroid_std_mm": float(ac.std(ddof=1)), "centroid_median_mm": float(np.median(ac)),
                "scale_mean_pct": float(as_.mean()), "scale_std_pct": float(as_.std(ddof=1)), "scale_median_pct": float(np.median(as_)),
                "iou_mean": float(ai.mean()), "iou_std": float(ai.std(ddof=1)), "iou_median": float(np.median(ai)),
                "p_wilcoxon_centroid_raw": p_c if m == "same_linear" else np.nan,
                "p_wilcoxon_scale_raw": p_s if m == "same_linear" else np.nan,
                "p_wilcoxon_iou_raw": p_i if m == "same_linear" else np.nan,
            })
        print(f"  organ {organ:12s} (tr={len(tr):3d}, te={len(te):3d}) | same={c_sl.mean():5.1f} vs tmpl={c_tm.mean():5.1f} mm | p={p_c:.2e} [{time.time()-to:.1f}s]", flush=True)

    df_org = pd.DataFrame(organ_rows)
    df_pairs = pd.DataFrame(all_pairs)
    msl = df_org["method"] == "same_linear"
    df_org.loc[msl, "p_holm_centroid"] = holm_bonferroni(df_org.loc[msl, "p_wilcoxon_centroid_raw"].tolist())
    df_org.loc[msl, "p_holm_scale"] = holm_bonferroni(df_org.loc[msl, "p_wilcoxon_scale_raw"].tolist())
    df_org.loc[msl, "p_holm_iou"] = holm_bonferroni(df_org.loc[msl, "p_wilcoxon_iou_raw"].tolist())

    tl = df_org[df_org["method"] == "template_mean"].set_index("organ")
    df_org.loc[msl, "centroid_sig_improved"] = [
        bool(r["p_holm_centroid"] < 0.05 and r["centroid_mean_mm"] < tl.loc[r["organ"], "centroid_mean_mm"])
        for _, r in df_org.loc[msl].iterrows()
    ]

    df_sl_p = df_pairs[df_pairs["method"] == "same_linear"].sort_values(["organ", "subject"]).reset_index(drop=True)
    df_tm_p = df_pairs[df_pairs["method"] == "template_mean"].sort_values(["organ", "subject"]).reset_index(drop=True)
    rel_pt, rel_lo, rel_hi = bootstrap_rel_reduction(df_tm_p["centroid_err_mm"].to_numpy(), df_sl_p["centroid_err_mm"].to_numpy(), 10000, SEED)
    rk_pt, rk_lo, rk_hi = bootstrap_rel_reduction(
        df_tm_p[df_tm_p["organ"] == "right_kidney"]["centroid_err_mm"].to_numpy(),
        df_sl_p[df_sl_p["organ"] == "right_kidney"]["centroid_err_mm"].to_numpy(),
        10000, SEED,
    )

    sum_rows = []
    for m in methods:
        sub = df_pairs[df_pairs["method"] == m]
        sum_rows.append({
            "method": m, "n_pairs": len(sub),
            "centroid_mean_mm": float(sub["centroid_err_mm"].mean()),
            "centroid_std_mm": float(sub["centroid_err_mm"].std(ddof=1)),
            "centroid_median_mm": float(sub["centroid_err_mm"].median()),
            "scale_mean_pct": float(sub["scale_err_pct"].mean()),
            "scale_std_pct": float(sub["scale_err_pct"].std(ddof=1)),
            "scale_median_pct": float(sub["scale_err_pct"].median()),
            "iou_mean": float(sub["iou_3d"].mean()),
            "iou_std": float(sub["iou_3d"].std(ddof=1)),
            "iou_median": float(sub["iou_3d"].median()),
            "mean_infer_ms": float(np.mean(infer_ms[m])),
        })
    df_sum = pd.DataFrame(sum_rows)
    df_org.to_csv(TABLES_DIR / "anatomy_baselines.csv", index=False)
    df_sum.to_csv(TABLES_DIR / "anatomy_overall_summary.csv", index=False)
    df_pairs.to_csv(CACHE_OUT / "step2_all_pairs.csv", index=False)
    meta = {
        "n_train_subjects": len(train_subjs),
        "n_val_subjects": len(val_subjs),
        "n_test_subjects": len(test_subjs),
        "n_test_pairs": len(df_sl_p),
        "overall_rel_reduction_pct": rel_pt,
        "overall_rel_reduction_ci95_low": rel_lo,
        "overall_rel_reduction_ci95_high": rel_hi,
        "right_kidney_rel_reduction_pct": rk_pt,
        "right_kidney_rel_reduction_ci95_low": rk_lo,
        "right_kidney_rel_reduction_ci95_high": rk_hi,
        "n_organs_sig_improved_centroid_holm": int(df_org.loc[msl, "centroid_sig_improved"].sum()),
        "organs_sig_improved": df_org.loc[msl].loc[df_org.loc[msl, "centroid_sig_improved"] == True, "organ"].tolist(),
        "organs_not_sig": df_org.loc[msl].loc[df_org.loc[msl, "centroid_sig_improved"] == False, "organ"].tolist(),
    }
    (CACHE_OUT / "step2_stats.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== OVERALL SUMMARY (FULL v2.0.1 TEST SET) ===")
    print(df_sum[["method", "n_pairs", "centroid_mean_mm", "centroid_std_mm", "centroid_median_mm", "scale_mean_pct", "iou_mean"]].to_string(index=False))
    print(f"\nOverall rel. reduction: {rel_pt:.2f}% (95% CI: [{rel_lo:.2f}%, {rel_hi:.2f}%])")
    print(f"Right kidney rel. reduction: {rk_pt:.2f}% (95% CI: [{rk_lo:.2f}%, {rk_hi:.2f}%])")
    print(f"Sig improved organs ({meta['n_organs_sig_improved_centroid_holm']}/11): {meta['organs_sig_improved']}")
    print(f"Total Step 2 runtime: {(time.time() - t0)/60:.2f} min")


if __name__ == "__main__":
    main()
