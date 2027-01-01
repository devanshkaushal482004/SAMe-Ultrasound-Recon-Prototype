"""Stage 2 — Re-run Step 2 Anatomy Baselines: External Skin-Only vs. CT-Skeleton (Upper Bound).

Runs all 5 SAMe baselines across the 10 active organs (lungs & heart excluded: air blocks US;
heart needs echocardiography windows):
  - `external_skin_only`: ZERO test-time CT inputs (65-D skin height map + geometric landmarks + avail flags)
  - `ct_skeleton_upper_bound`: Corrected CT-skeleton features labelled "skeleton from CT (upper bound)"

Also reports mean +/- std, median, IQR, paired Wilcoxon + Holm-Bonferroni, and 95% bootstrap CI.

Saves:
  same_extension_results/tables/mo_step2_external_vs_ct.csv
  same_extension_results/tables/mo_step2_overall_summary.csv
  same_extension_results/cache_mo/mo_step2_stats.json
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
from same_proto.schemas import ACSFrame

PROC = ROOT / "data" / "processed" / "ari_totalseg_full"
EXT = ROOT / "same_extension_results"
CACHE_MO = EXT / "cache_mo"
ORG_CACHE = CACHE_MO / "org_meshes"
TABLES = EXT / "tables"

ALL_ORGANS = ["right_kidney", "left_kidney", "liver", "spleen", "gallbladder", "bladder", "pancreas", "thyroid", "aorta", "ivc"]
SEED = 42
RIDGE_ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 500.0, 2000.0)


def load_ext_features() -> dict[str, np.ndarray]:
    z = np.load(CACHE_MO / "external_features.npz", allow_pickle=False)
    sids = [str(s) for s in z["sids"]]
    feats = np.asarray(z["feats"], dtype=np.float64)
    avail = np.asarray(z["avail"], dtype=np.float64)
    return {s: np.concatenate([feats[i], avail[i]]) for i, s in enumerate(sids)}  # 65-D, ZERO CT internals!


def load_subject_meta(sid: str) -> dict:
    meta = json.loads((PROC / sid / "meta.json").read_text(encoding="utf-8"))
    acs = ACSFrame(np.asarray(meta["acs_origin"], np.float64), np.asarray(meta["acs_rotation"], np.float64))
    jw = {k: np.asarray(v, np.float64) for k, v in meta["joints_world"].items()}
    jl = {k: acs.world_to_local(v) for k, v in jw.items()}
    return {"sid": sid, "acs": acs, "joints_world": jw, "joints_local": jl}


def load_org_local(sid: str, org: str, acs: ACSFrame) -> tuple[np.ndarray, np.ndarray] | None:
    p = ORG_CACHE / f"{sid}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    vk, fk = f"{org}_v", f"{org}_f"
    if vk not in z.files or fk not in z.files:
        return None
    return acs.world_to_local(np.asarray(z[vk], np.float64)), np.asarray(z[fk], np.int32)


def fast_hull_iou(va: np.ndarray, fa: np.ndarray, vb: np.ndarray, fb: np.ndarray) -> float:
    ha = trimesh.Trimesh(va, fa, process=False).convex_hull
    hb = trimesh.Trimesh(vb, fb, process=False).convex_hull
    bmin = np.minimum(ha.bounds[0], hb.bounds[0]) - 0.5
    bmax = np.maximum(ha.bounds[1], hb.bounds[1]) + 0.5
    # Early exit if bounding boxes are disjoint
    if np.any(ha.bounds[1] < hb.bounds[0]) or np.any(hb.bounds[1] < ha.bounds[0]):
        return 0.0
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

    in_a, in_b = _in(ha, grid), _in(hb, grid)
    u = int(np.sum(in_a | in_b))
    return float(np.sum(in_a & in_b) / u) if u > 0 else 0.0


def eval_pred(vp: np.ndarray, vg: np.ndarray, fg: np.ndarray, ft: np.ndarray) -> tuple[float, float, float]:
    c_err = float(np.linalg.norm(vp.mean(0) - vg.mean(0)) * 10.0)
    ep = np.maximum(vp.max(0) - vp.min(0), 1e-3)
    eg = np.maximum(vg.max(0) - vg.min(0), 1e-3)
    s_err = float(np.mean(np.abs(ep - eg) / eg) * 100.0)
    iou = fast_hull_iou(vp, ft, vg, fg)
    return c_err, s_err, iou


def tune_and_fit_ridge(X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, Y_va: np.ndarray) -> tuple[StandardScaler, np.ndarray, float]:
    sc = StandardScaler().fit(X_tr)
    Xt, Xv = sc.transform(X_tr), sc.transform(X_va)
    best_a, best_mse = 10.0, float("inf")
    for a in RIDGE_ALPHAS:
        W = _fit_ridge(Xt, Y_tr, alpha=a)
        mse = float(np.mean((_predict_ridge(Xv, W) - Y_va) ** 2))
        if mse < best_mse:
            best_mse, best_a = mse, a
    return sc, _fit_ridge(Xt, Y_tr, alpha=best_a), best_a


def bootstrap_rel_red(err_base: np.ndarray, err_prop: np.ndarray, n_boot: int = 5000, seed: int = SEED) -> tuple[float, float, float]:
    mb = float(np.mean(err_base))
    mp = float(np.mean(err_prop))
    point = 100.0 * (mb - mp) / max(mb, 1e-9)
    rng = np.random.default_rng(seed)
    n = len(err_base)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        b0 = float(np.mean(err_base[idx]))
        p0 = float(np.mean(err_prop[idx]))
        boots.append(100.0 * (b0 - p0) / max(b0, 1e-9))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * pvals[idx]))
        adj[idx] = val
        prev = val
    return adj.tolist()


def main() -> None:
    t0 = time.time()
    CACHE_MO.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    org_splits = json.loads((CACHE_MO / "mo_organ_splits.json").read_text(encoding="utf-8"))
    ext_map = load_ext_features()
    all_sids = sorted(ext_map.keys())
    print(f"Stage 2: Multi-organ Step 2 (10 organs x 2 feature modes = 20 tasks) on {len(all_sids)} subjects...", flush=True)
    meta_map = {s: load_subject_meta(s) for s in all_sids}

    common_joints = sorted(set.intersection(*[set(meta_map[s]["joints_local"].keys()) for s in all_sids]) & set(TRUNK_WHITELIST))
    if not common_joints:
        common_joints = ["pelvis_root", "spine_1", "spine_2", "left_hip", "right_hip"]

    rows = []
    pair_rows = []
    task_done = 0

    for org in ALL_ORGANS:
        tr_ids = org_splits[org]["train"]
        va_ids = org_splits[org]["val"]
        te_ids = org_splits[org]["test"]

        tr_meshes = {s: load_org_local(s, org, meta_map[s]["acs"]) for s in tr_ids}
        va_meshes = {s: load_org_local(s, org, meta_map[s]["acs"]) for s in va_ids}
        te_meshes = {s: load_org_local(s, org, meta_map[s]["acs"]) for s in te_ids}

        # Pick median-volume training instance as template
        vols = []
        for s in tr_ids:
            v, f = tr_meshes[s]
            vols.append(float(np.prod(v.max(0) - v.min(0))))
        ref_sid = tr_ids[int(np.argsort(vols)[len(vols) // 2])]
        tmpl_v, tmpl_f = tr_meshes[ref_sid]
        tmpl_c = tmpl_v.mean(0)

        # Decompose training instances (with IQR filtering matching SAMe Supplementary)
        dcs, rots, lss, kept_tr = [], [], [], []
        for s in tr_ids:
            v, _ = tr_meshes[s]
            dc, R, ls, _ = decompose_organ_instance(v, tmpl_v)
            dcs.append(dc); rots.append(R); lss.append(ls); kept_tr.append(s)
        dcs_a = np.asarray(dcs)
        lss_a = np.asarray(lss)
        dc_norm = np.linalg.norm(dcs_a, axis=1)
        ls_norm = np.linalg.norm(lss_a, axis=1)
        keep = iqr_inlier_mask(dc_norm) & iqr_inlier_mask(ls_norm)
        if keep.sum() < 15:
            keep = np.ones(len(kept_tr), dtype=bool)
        kept_tr = [kept_tr[i] for i in range(len(kept_tr)) if keep[i]]
        Y_tr_c = dcs_a[keep]
        Y_tr_s = lss_a[keep]
        Y_tr = np.hstack([Y_tr_c, Y_tr_s])
        R_bar = mean_rotation_so3([rots[i] for i in range(len(rots)) if keep[i]])

        # Val targets
        Y_va_c, Y_va_s = [], []
        for s in va_ids:
            dc, _, ls, _ = decompose_organ_instance(va_meshes[s][0], tmpl_v)
            Y_va_c.append(dc); Y_va_s.append(ls)
        Y_va = np.hstack([np.asarray(Y_va_c), np.asarray(Y_va_s)])

        # Select 3 nearest trunk joints for CT-skeleton upper bound
        ref_jl = meta_map[ref_sid]["joints_local"]
        j_names = select_nearest_trunk_joints(tmpl_c + Y_tr_c.mean(0), ref_jl, TRUNK_WHITELIST, n_joints=3)

        # Build feature sets:
        #   - external_skin_only (NO test-time CT!)
        #   - ct_skeleton_upper_bound (label explicitly as upper bound!)
        def ext_global(s):  # global body dims only [torso_h, torso_depth, shoulder_w, hip_w]
            e = ext_map[s]
            return e[[3, 4, 5, 6]]

        def ext_skin(s):  # 7 geometric landmarks + 3 midline depths + 7 avail flags = 17-D
            e = ext_map[s]
            return np.concatenate([e[:10], e[58:65]])

        def ext_full(s):  # full 65-D height map + landmarks + avail
            return ext_map[s]

        def ct_skel10(s):
            return extract_skeleton_features_10d(meta_map[s]["joints_local"], j_names)

        def ct_allj(s):
            return np.concatenate([meta_map[s]["joints_local"][k] for k in common_joints])

        # Train models for both modes
        for mode, primary_fn, pca_fn in [
            ("external_skin_only", ext_full, ext_full),
            ("ct_skeleton_upper_bound", ct_skel10, ct_allj),
        ]:
            X_tr_g = np.vstack([ext_global(s) for s in kept_tr])
            X_va_g = np.vstack([ext_global(s) for s in va_ids])
            X_te_g = np.vstack([ext_global(s) for s in te_ids])
            sc_g, W_g, _ = tune_and_fit_ridge(X_tr_g, Y_tr, X_va_g, Y_va)

            X_tr_sk = np.vstack([ext_skin(s) for s in kept_tr])
            X_va_sk = np.vstack([ext_skin(s) for s in va_ids])
            X_te_sk = np.vstack([ext_skin(s) for s in te_ids])
            sc_sk, W_sk, _ = tune_and_fit_ridge(X_tr_sk, Y_tr, X_va_sk, Y_va)

            X_tr_p = np.vstack([pca_fn(s) for s in kept_tr])
            X_va_p = np.vstack([pca_fn(s) for s in va_ids])
            X_te_p = np.vstack([pca_fn(s) for s in te_ids])
            sc_pca0 = StandardScaler().fit(X_tr_p)
            pca = PCA(n_components=0.95, random_state=SEED).fit(sc_pca0.transform(X_tr_p))
            sc_p, W_p, _ = tune_and_fit_ridge(pca.transform(sc_pca0.transform(X_tr_p)), Y_tr, pca.transform(sc_pca0.transform(X_va_p)), Y_va)

            X_tr_m = np.vstack([primary_fn(s) for s in kept_tr])
            X_va_m = np.vstack([primary_fn(s) for s in va_ids])
            X_te_m = np.vstack([primary_fn(s) for s in te_ids])
            sc_m, W_m, best_a_m = tune_and_fit_ridge(X_tr_m, Y_tr, X_va_m, Y_va)

            mean_y = Y_tr.mean(0)
            method_preds = {
                "template_mean": (np.tile(mean_y, (len(te_ids), 1)), 0.0),
                "global_mean_shape": (_predict_ridge(sc_g.transform(X_te_g), W_g), 0.0),
                "skin_only": (_predict_ridge(sc_sk.transform(X_te_sk), W_sk), 0.0),
                "pca_subspace": (_predict_ridge(sc_p.transform(pca.transform(sc_pca0.transform(X_te_p))), W_p), 0.0),
                "same_linear": (_predict_ridge(sc_m.transform(X_te_m), W_m), 0.0),
            }

            raw_cent: dict[str, np.ndarray] = {}
            for meth, (preds, _) in method_preds.items():
                ce_l, se_l, io_l = [], [], []
                for i, sid in enumerate(te_ids):
                    vg, fg = te_meshes[sid]
                    vp = reconstruct_organ_local(tmpl_v, tmpl_c, preds[i, :3], preds[i, 3:], R_bar)
                    ce, se, io = eval_pred(vp, vg, fg, tmpl_f)
                    ce_l.append(ce); se_l.append(se); io_l.append(io)
                    pair_rows.append({"feature_mode": mode, "organ": org, "subject": sid, "method": meth, "centroid_err_mm": ce, "scale_err_pct": se, "iou_3d": io})
                ce_a, se_a, io_a = np.asarray(ce_l), np.asarray(se_l), np.asarray(io_l)
                raw_cent[meth] = ce_a
                cq1, cq3 = np.percentile(ce_a, [25, 75])
                rows.append({
                    "feature_mode": mode,
                    "organ": org,
                    "method": meth,
                    "n_train_kept": len(kept_tr),
                    "n_val": len(va_ids),
                    "n_test": len(te_ids),
                    "centroid_mean_mm": float(ce_a.mean()),
                    "centroid_std_mm": float(ce_a.std(ddof=1)) if len(ce_a) > 1 else 0.0,
                    "centroid_median_mm": float(np.median(ce_a)),
                    "centroid_iqr_mm": float(cq3 - cq1),
                    "scale_mean_pct": float(se_a.mean()),
                    "scale_std_pct": float(se_a.std(ddof=1)) if len(se_a) > 1 else 0.0,
                    "scale_median_pct": float(np.median(se_a)),
                    "iou_mean": float(io_a.mean()),
                    "iou_std": float(io_a.std(ddof=1)) if len(io_a) > 1 else 0.0,
                    "iou_median": float(np.median(io_a)),
                    "best_alpha": float(best_a_m) if meth == "same_linear" else np.nan,
                })

            # Paired Wilcoxon same_linear vs template_mean
            try:
                p_raw = float(stats.wilcoxon(raw_cent["same_linear"], raw_cent["template_mean"]).pvalue)
            except Exception:
                p_raw = 1.0
            rows[-1]["p_wilcoxon_raw_vs_template"] = p_raw
            task_done += 1
            print(f"  step2 {task_done}/20 ({org}, {mode}): same_linear={raw_cent['same_linear'].mean():.2f}mm (med {np.median(raw_cent['same_linear']):.2f}) vs tmpl={raw_cent['template_mean'].mean():.2f}mm", flush=True)

    df = pd.DataFrame(rows)
    df_p = pd.DataFrame(pair_rows)

    # Holm-Bonferroni per feature mode across the 10 organs
    df["p_holm_vs_template"] = np.nan
    df["sig_improved"] = False
    for mode in ("external_skin_only", "ct_skeleton_upper_bound"):
        mask = (df["feature_mode"] == mode) & (df["method"] == "same_linear")
        idxs = df.index[mask].tolist()
        pvals = [float(df.loc[i, "p_wilcoxon_raw_vs_template"]) for i in idxs]
        ph = holm_bonferroni(pvals)
        for i, p_adj in zip(idxs, ph):
            df.loc[i, "p_holm_vs_template"] = p_adj
            tm_mean = float(df[(df["feature_mode"] == mode) & (df["organ"] == df.loc[i, "organ"]) & (df["method"] == "template_mean")]["centroid_mean_mm"].iloc[0])
            df.loc[i, "sig_improved"] = bool(p_adj < 0.05 and float(df.loc[i, "centroid_mean_mm"]) < tm_mean)

    df.to_csv(TABLES / "mo_step2_external_vs_ct.csv", index=False)
    df_p.to_csv(CACHE_MO / "mo_step2_pairs.csv", index=False)

    # Overall summary by feature mode & method
    ov_rows = []
    stats_out = {"elapsed_min": (time.time() - t0) / 60.0, "modes": {}}
    for mode in ("external_skin_only", "ct_skeleton_upper_bound"):
        sub_m = df_p[df_p["feature_mode"] == mode]
        for meth in ("global_mean_shape", "skin_only", "pca_subspace", "template_mean", "same_linear"):
            ss = sub_m[sub_m["method"] == meth]
            q1, q3 = np.percentile(ss["centroid_err_mm"], [25, 75])
            ov_rows.append({
                "feature_mode": mode,
                "method": meth,
                "n_pairs": len(ss),
                "centroid_mean_mm": float(ss["centroid_err_mm"].mean()),
                "centroid_std_mm": float(ss["centroid_err_mm"].std(ddof=1)),
                "centroid_median_mm": float(ss["centroid_err_mm"].median()),
                "centroid_iqr_mm": float(q3 - q1),
                "scale_mean_pct": float(ss["scale_err_pct"].mean()),
                "scale_std_pct": float(ss["scale_err_pct"].std(ddof=1)),
                "iou_mean": float(ss["iou_3d"].mean()),
                "iou_std": float(ss["iou_3d"].std(ddof=1)),
            })
        t_err = sub_m[sub_m["method"] == "template_mean"].sort_values(["organ", "subject"])["centroid_err_mm"].to_numpy()
        s_err = sub_m[sub_m["method"] == "same_linear"].sort_values(["organ", "subject"])["centroid_err_mm"].to_numpy()
        rel, lo, hi = bootstrap_rel_red(t_err, s_err)
        n_sig = int(df[(df["feature_mode"] == mode) & (df["method"] == "same_linear")]["sig_improved"].sum())
        stats_out["modes"][mode] = {
            "n_pairs": int(len(t_err)),
            "rel_reduction_pct": rel,
            "ci95_low": lo,
            "ci95_high": hi,
            "n_organs_sig_improved": n_sig,
        }
    pd.DataFrame(ov_rows).to_csv(TABLES / "mo_step2_overall_summary.csv", index=False)
    (CACHE_MO / "mo_step2_stats.json").write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    print(f"\nStage 2 DONE in {(time.time()-t0)/60:.2f} min", flush=True)
    print(pd.DataFrame(ov_rows)[["feature_mode", "method", "centroid_mean_mm", "centroid_median_mm", "centroid_iqr_mm", "iou_mean"]].to_string(index=False), flush=True)
    print("Stats:", json.dumps(stats_out, indent=2), flush=True)


if __name__ == "__main__":
    main()
