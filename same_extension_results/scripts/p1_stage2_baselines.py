"""Phase 1 Stage 2 (v2) — Leak-Free Anatomy Baselines & True Voxelized 3D IoU.

Fixes Flaws 2.1, 2.2, 2.3, 2.4 (and measures exact impact of Flaw 1.1 fix!):
  - 2.1 HIGH: Uses TRUE closed-mesh voxelized 3D IoU & Dice (`v2_metrics.true_voxel_iou_and_dice`).
  - 2.2 MEDIUM: Saves exact `kept_tr_v2.json` IQR masks so Stage 3 trains on the EXACT same subjects!
  - 2.3 MEDIUM: Explicitly names `pca_compressed_skin` in external mode so it is never confused with skeleton PCA.
  - 2.4 LOW: Output-standardizes `Y_tr` columns before Ridge alpha tuning so cm translations do not drown log-scales.
  - Evaluates `skin_only_v2` (ZERO CT-origin leak!) next to `ct_skeleton_upper_bound` (labelled upper bound).

Saves under `same_extension_results/tables_v2/` and `same_extension_results/cache_v2/`.
"""

from __future__ import annotations

import os
for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_ev, "1")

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from same_proto.ari.features import TRUNK_WHITELIST, extract_skeleton_features_10d, select_nearest_trunk_joints
from same_proto.ari.geometry import decompose_organ_instance, iqr_inlier_mask, mean_rotation_so3, reconstruct_organ_local
from same_proto.ari.prior import _fit_ridge, _predict_ridge
from same_proto.schemas import ACSFrame
from v2_metrics import true_voxel_iou_and_dice

PROC = ROOT / "data" / "processed" / "ari_totalseg_full"
EXT = ROOT / "same_extension_results"
CACHE_V2 = EXT / "cache_v2"
ORG_CACHE_V2 = CACHE_V2 / "org_meshes"
TABLES_V2 = EXT / "tables_v2"

ALL_ORGANS = ["right_kidney", "left_kidney", "liver", "spleen", "gallbladder", "bladder", "pancreas", "thyroid", "aorta", "ivc"]
RIDGE_ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 500.0, 2000.0, 5000.0)
SEED = 42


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


def bootstrap_rel_red(err_b: np.ndarray, err_p: np.ndarray, n_boot: int = 5000) -> tuple[float, float, float]:
    mb, mp = float(err_b.mean()), float(err_p.mean())
    pt = 100.0 * (mb - mp) / max(mb, 1e-9)
    rng = np.random.default_rng(SEED)
    n = len(err_b)
    bs = [100.0 * (err_b[idx].mean() - err_p[idx].mean()) / max(float(err_b[idx].mean()), 1e-9) for idx in (rng.integers(0, n, size=n) for _ in range(n_boot))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return pt, float(lo), float(hi)


def tune_ridge_standardized(X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, Y_va: np.ndarray):
    """Flaw 2.4 fix: standardize BOTH X and Y columns before tuning Ridge alpha."""
    sc_x = StandardScaler().fit(X_tr)
    sc_y = StandardScaler().fit(Y_tr)
    Xt, Xv = sc_x.transform(X_tr), sc_x.transform(X_va)
    Yt, Yv = sc_y.transform(Y_tr), sc_y.transform(Y_va)
    best_a, best_mse = 10.0, float("inf")
    for a in RIDGE_ALPHAS:
        W = _fit_ridge(Xt, Yt, alpha=a)
        mse = float(np.mean((_predict_ridge(Xv, W) - Yv) ** 2))
        if mse < best_mse:
            best_mse, best_a = mse, a
    return sc_x, sc_y, _fit_ridge(Xt, Yt, alpha=best_a), float(best_a)


def pred_ridge_standardized(X: np.ndarray, sc_x, sc_y, W: np.ndarray) -> np.ndarray:
    return sc_y.inverse_transform(_predict_ridge(sc_x.transform(X), W))


def main() -> None:
    t0 = time.time()
    TABLES_V2.mkdir(parents=True, exist_ok=True)
    org_splits = json.loads((CACHE_V2 / "organ_splits_v2.json").read_text(encoding="utf-8"))
    z_sf = np.load(CACHE_V2 / "skin_features_v2.npz", allow_pickle=False)
    sids_all = [str(s) for s in z_sf["sids"]]
    R_cam = np.asarray(z_sf["R_cam"], np.float64)
    skin_feat_map = {s: np.asarray(z_sf["feats"][i], np.float64) for i, s in enumerate(sids_all)}
    skin_frame_map = {s: ACSFrame(np.asarray(z_sf["skin_origins"][i], np.float64), R_cam) for i, s in enumerate(sids_all)}

    # Load CT-skeleton frames strictly for the labelled `ct_skeleton_upper_bound` row
    ct_meta = {}
    for s in sids_all:
        m = json.loads((PROC / s / "meta.json").read_text(encoding="utf-8"))
        acs_ct = ACSFrame(np.asarray(m["acs_origin"], np.float64), np.asarray(m["acs_rotation"], np.float64))
        jw = {k: np.asarray(v, np.float64) for k, v in m["joints_world"].items()}
        jl = {k: acs_ct.world_to_local(v) for k, v in jw.items()}
        ct_meta[s] = {"acs": acs_ct, "jl": jl}

    common_joints = sorted(set.intersection(*[set(ct_meta[s]["jl"].keys()) for s in sids_all]) & set(TRUNK_WHITELIST))
    if not common_joints:
        common_joints = ["pelvis_root", "spine_1", "spine_2", "left_hip", "right_hip"]

    def _load_in_frame(sid: str, org: str, frame: ACSFrame):
        z = np.load(ORG_CACHE_V2 / f"{sid}.npz")
        return frame.world_to_local(np.asarray(z[f"{org}_v"], np.float64)), np.asarray(z[f"{org}_f"], np.int32)

    kept_tr_save: dict[str, list[str]] = {}
    rows, pair_rows = [], []

    for org in ALL_ORGANS:
        tr_ids, va_ids, te_ids = org_splits[org]["train"], org_splits[org]["val"], org_splits[org]["test"]

        # Template chosen strictly from train median bbox volume
        vols = []
        for s in tr_ids:
            v, _ = _load_in_frame(s, org, skin_frame_map[s])
            vols.append(float(np.prod(v.max(0) - v.min(0))))
        ref_sid = tr_ids[int(np.argsort(vols)[len(vols) // 2])]

        # Consistent IQR outlier filter on skin_frame train targets (saved for Stage 3!)
        tv_sf, tf_sf = _load_in_frame(ref_sid, org, skin_frame_map[ref_sid])
        dcs0, lss0 = [], []
        for s in tr_ids:
            v, _ = _load_in_frame(s, org, skin_frame_map[s])
            dc, _, ls, _ = decompose_organ_instance(v, tv_sf)
            dcs0.append(dc); lss0.append(ls)
        keep_mask = iqr_inlier_mask(np.linalg.norm(dcs0, axis=1)) & iqr_inlier_mask(np.linalg.norm(lss0, axis=1))
        if keep_mask.sum() < 15:
            keep_mask = np.ones(len(tr_ids), dtype=bool)
        kept_tr = [tr_ids[i] for i in range(len(tr_ids)) if keep_mask[i]]
        kept_tr_save[org] = kept_tr

        for mode, frame_map in [
            ("skin_only_v2", skin_frame_map),
            ("ct_skeleton_upper_bound", {s: ct_meta[s]["acs"] for s in sids_all}),
        ]:
            tmpl_v, tmpl_f = _load_in_frame(ref_sid, org, frame_map[ref_sid])
            tmpl_c = tmpl_v.mean(0)
            tr_m = {s: _load_in_frame(s, org, frame_map[s]) for s in kept_tr}
            va_m = {s: _load_in_frame(s, org, frame_map[s]) for s in va_ids}
            te_m = {s: _load_in_frame(s, org, frame_map[s]) for s in te_ids}

            dcs, rots, lss = [], [], []
            for s in kept_tr:
                dc, R, ls, _ = decompose_organ_instance(tr_m[s][0], tmpl_v)
                dcs.append(dc); rots.append(R); lss.append(ls)
            Y_tr = np.hstack([np.asarray(dcs), np.asarray(lss)])
            R_bar = mean_rotation_so3(rots)

            Yv_d = [decompose_organ_instance(va_m[s][0], tmpl_v) for s in va_ids]
            Y_va = np.hstack([np.asarray([x[0] for x in Yv_d]), np.asarray([x[2] for x in Yv_d])])

            if mode == "skin_only_v2":
                # 100% skin-only features in skin_frame!
                def f_glob(s): return skin_feat_map[s][:8]
                def f_mid(s):  return skin_feat_map[s][:14]
                def f_full(s): return skin_feat_map[s]
                sc_g, sy_g, W_g, _ = tune_ridge_standardized(np.vstack([f_glob(s) for s in kept_tr]), Y_tr, np.vstack([f_glob(s) for s in va_ids]), Y_va)
                sc_s, sy_s, W_s, _ = tune_ridge_standardized(np.vstack([f_mid(s) for s in kept_tr]), Y_tr, np.vstack([f_mid(s) for s in va_ids]), Y_va)
                sc_f, sy_f, W_f, ba = tune_ridge_standardized(np.vstack([f_full(s) for s in kept_tr]), Y_tr, np.vstack([f_full(s) for s in va_ids]), Y_va)
                # Explicit Flaw 2.3 name: `pca_compressed_skin`
                sc_p0 = StandardScaler().fit(np.vstack([f_full(s) for s in kept_tr]))
                pca = PCA(n_components=0.95, random_state=SEED).fit(sc_p0.transform(np.vstack([f_full(s) for s in kept_tr])))
                sc_p, sy_p, W_p, _ = tune_ridge_standardized(
                    pca.transform(sc_p0.transform(np.vstack([f_full(s) for s in kept_tr]))), Y_tr,
                    pca.transform(sc_p0.transform(np.vstack([f_full(s) for s in va_ids]))), Y_va,
                )
                preds_map = {
                    "template_mean": np.tile(Y_tr.mean(0), (len(te_ids), 1)),
                    "global_dims_only": pred_ridge_standardized(np.vstack([f_glob(s) for s in te_ids]), sc_g, sy_g, W_g),
                    "skin_profile_14d": pred_ridge_standardized(np.vstack([f_mid(s) for s in te_ids]), sc_s, sy_s, W_s),
                    "pca_compressed_skin": pred_ridge_standardized(pca.transform(sc_p0.transform(np.vstack([f_full(s) for s in te_ids]))), sc_p, sy_p, W_p),
                    "same_linear": pred_ridge_standardized(np.vstack([f_full(s) for s in te_ids]), sc_f, sy_f, W_f),
                }
            else:
                j_names = select_nearest_trunk_joints(tmpl_c + np.asarray(dcs).mean(0), ct_meta[ref_sid]["jl"], TRUNK_WHITELIST, n_joints=3)
                def f_sk(s): return extract_skeleton_features_10d(ct_meta[s]["jl"], j_names)
                def f_aj(s): return np.concatenate([ct_meta[s]["jl"][k] for k in common_joints])
                sc_f, sy_f, W_f, ba = tune_ridge_standardized(np.vstack([f_sk(s) for s in kept_tr]), Y_tr, np.vstack([f_sk(s) for s in va_ids]), Y_va)
                sc_p0 = StandardScaler().fit(np.vstack([f_aj(s) for s in kept_tr]))
                pca = PCA(n_components=0.95, random_state=SEED).fit(sc_p0.transform(np.vstack([f_aj(s) for s in kept_tr])))
                sc_p, sy_p, W_p, _ = tune_ridge_standardized(
                    pca.transform(sc_p0.transform(np.vstack([f_aj(s) for s in kept_tr]))), Y_tr,
                    pca.transform(sc_p0.transform(np.vstack([f_aj(s) for s in va_ids]))), Y_va,
                )
                preds_map = {
                    "template_mean": np.tile(Y_tr.mean(0), (len(te_ids), 1)),
                    "pca_all_joints": pred_ridge_standardized(pca.transform(sc_p0.transform(np.vstack([f_aj(s) for s in te_ids]))), sc_p, sy_p, W_p),
                    "same_linear": pred_ridge_standardized(np.vstack([f_sk(s) for s in te_ids]), sc_f, sy_f, W_f),
                }

            raw_ce = {}
            for meth, preds in preds_map.items():
                cel, sel, iol, dil = [], [], [], []
                for i, sid in enumerate(te_ids):
                    vg, fg = te_m[sid]
                    vp = reconstruct_organ_local(tmpl_v, tmpl_c, preds[i, :3], preds[i, 3:], R_bar)
                    ce = float(np.linalg.norm(vp.mean(0) - vg.mean(0)) * 10.0)
                    ep = np.maximum(vp.max(0) - vp.min(0), 1e-3)
                    eg = np.maximum(vg.max(0) - vg.min(0), 1e-3)
                    se = float(np.mean(np.abs(ep - eg) / eg) * 100.0)
                    # TRUE voxelized 3D IoU & Dice (Flaw 2.1 fix!)
                    iou, di = true_voxel_iou_and_dice(vp, tmpl_f, vg, fg)
                    cel.append(ce); sel.append(se); iol.append(iou); dil.append(di)
                    pair_rows.append({"mode": mode, "organ": org, "subject": sid, "method": meth, "centroid_err_mm": ce, "scale_err_pct": se, "voxel_iou": iou, "voxel_dice": di})
                cea = np.asarray(cel)
                raw_ce[meth] = cea
                q1, q3 = np.percentile(cea, [25, 75])
                rows.append({
                    "mode": mode, "organ": org, "method": meth, "n_train_kept": len(kept_tr), "n_test": len(te_ids),
                    "centroid_mean_mm": float(cea.mean()), "centroid_std_mm": float(cea.std(ddof=1)),
                    "centroid_med_mm": float(np.median(cea)), "centroid_iqr_mm": float(q3 - q1),
                    "scale_mean_pct": float(np.mean(sel)), "voxel_iou_mean": float(np.mean(iol)), "voxel_dice_mean": float(np.mean(dil)),
                    "best_alpha": ba if meth == "same_linear" else np.nan,
                })
            pval = float(stats.wilcoxon(raw_ce["same_linear"], raw_ce["template_mean"]).pvalue)
            rows[-1]["p_raw_vs_tmpl"] = pval
            print(f"  p1_s2 {org:12s} [{mode:23s}] tmpl={raw_ce['template_mean'].mean():5.2f} -> same_lin={raw_ce['same_linear'].mean():5.2f} (med {np.median(raw_ce['same_linear']):5.2f}) | voxIoU={rows[-1]['voxel_iou_mean']:.3f} | p={pval:.2e}", flush=True)

    (CACHE_V2 / "kept_tr_v2.json").write_text(json.dumps(kept_tr_save, indent=2), encoding="utf-8")
    df = pd.DataFrame(rows)
    df_p = pd.DataFrame(pair_rows)
    df["p_holm_vs_tmpl"] = np.nan
    df["sig_improved"] = False
    for mode in ("skin_only_v2", "ct_skeleton_upper_bound"):
        mask = (df["mode"] == mode) & (df["method"] == "same_linear")
        idxs = df.index[mask].tolist()
        ph = holm_bonferroni([float(df.loc[i, "p_raw_vs_tmpl"]) for i in idxs])
        for i, pa in zip(idxs, ph):
            df.loc[i, "p_holm_vs_tmpl"] = pa
            tm = float(df[(df["mode"] == mode) & (df["organ"] == df.loc[i, "organ"]) & (df["method"] == "template_mean")]["centroid_mean_mm"].iloc[0])
            df.loc[i, "sig_improved"] = bool(pa < 0.05 and float(df.loc[i, "centroid_mean_mm"]) < tm)

    df.to_csv(TABLES_V2 / "p1_step2_baselines.csv", index=False)
    df_p.to_csv(CACHE_V2 / "p1_step2_pairs.csv", index=False)

    ov = {}
    for mode in ("skin_only_v2", "ct_skeleton_upper_bound"):
        sub = df_p[df_p["mode"] == mode]
        t_e = sub[sub["method"] == "template_mean"].sort_values(["organ", "subject"])["centroid_err_mm"].to_numpy()
        s_e = sub[sub["method"] == "same_linear"].sort_values(["organ", "subject"])["centroid_err_mm"].to_numpy()
        rel, lo, hi = bootstrap_rel_red(t_e, s_e)
        ov[mode] = {
            "n_pairs": int(len(t_e)),
            "template_mean_mm": round(float(t_e.mean()), 2), "template_med_mm": round(float(np.median(t_e)), 2),
            "same_linear_mean_mm": round(float(s_e.mean()), 2), "same_linear_med_mm": round(float(np.median(s_e)), 2),
            "same_linear_voxel_iou": round(float(sub[sub["method"] == "same_linear"]["voxel_iou"].mean()), 3),
            "rel_reduction_pct": round(rel, 2), "ci95": [round(lo, 2), round(hi, 2)],
            "n_organs_sig": int(df[(df["mode"] == mode) & (df["method"] == "same_linear")]["sig_improved"].sum()),
        }
    (CACHE_V2 / "p1_step2_overall.json").write_text(json.dumps({"elapsed_min": round((time.time() - t0) / 60.0, 2), "modes": ov}, indent=2), encoding="utf-8")
    print(f"\nStage 2 v2 DONE in {(time.time()-t0)/60:.2f} min!\n" + json.dumps(ov, indent=2), flush=True)


if __name__ == "__main__":
    main()
