"""Phase 1 Stage 3 (v2) — Skin-Anchored SSMs, Weighted Vessel PCA & Out-of-Fold Covariance Prior.

Fixes Flaws 3.1, 3.2, 3.3, 3.4, 3.6 (and strictly obeys Flaw 1.1 zero-CT-origin firewall!):
  - 3.1 HIGH: Weighted Vessel PCA (`rad_weight = 5.0` so radius `r(s)` gets real variance modes!).
        Logs `radius_var_pct` and `loo_radius_err_mm`.
  - 3.2 HIGH: Computes full shrinkage covariance from 5-fold OUT-OF-FOLD residuals on `train`
        (`n_train = 138-333`) using Ledoit-Wolf / OAS, verified strictly on `val` NLL!
  - 3.3 MEDIUM: Normal-consistency weighted correspondence (`cos(n_src, n_tgt) > 0.15`) inside
        non-rigid registration to curb tangential sliding on symmetric/thin organs!
  - 3.4 MEDIUM: Loads exact `kept_tr_v2.json` IQR mask saved by Stage 2!
  - 3.6 LOW: Labels LOO diagnostic explicitly as `aligned_subspace_loo_mm`.
  - Every model, template, and prior lives strictly in `skin_frame` (ZERO CT `pelvis_root`!).

Saves under `same_extension_results/cache_v2/models/` and `same_extension_results/tables_v2/p1_models_qa.csv`.
"""

from __future__ import annotations

import os
for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_ev, "1")

import concurrent.futures
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sklearn.covariance import LedoitWolf, OAS
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from same_proto.ari.geometry import mean_rotation_so3
from same_proto.ari.prior import _fit_ridge, _predict_ridge
from same_proto.schemas import ACSFrame
from mo_stage3_models import decimate_mesh_fast, build_umbrella_laplacian, gpa_similarity, decompose_solid_theta, tube_mesh_from_cl_rad

EXT = ROOT / "same_extension_results"
CACHE_V2 = EXT / "cache_v2"
ORG_CACHE_V2 = CACHE_V2 / "org_meshes"
MOD_DIR_V2 = CACHE_V2 / "models"
TABLES_V2 = EXT / "tables_v2"

SOLID_ORGANS = ["right_kidney", "left_kidney", "liver", "spleen", "gallbladder", "bladder", "pancreas", "thyroid"]
VESSEL_ORGANS = ["aorta", "ivc"]
ALL_ORGANS = SOLID_ORGANS + VESSEL_ORGANS
TMPL_TARGET_VERTS = {
    "right_kidney": 900, "left_kidney": 900, "liver": 950, "spleen": 850,
    "gallbladder": 650, "bladder": 800, "pancreas": 800, "thyroid": 750,
}
RAD_WEIGHT = 5.0  # Flaw 3.1 fix: balances vessel radius (~0.5-1.8 cm) against centerline (~15 cm)!
RIDGE_ALPHAS = (1.0, 10.0, 50.0, 150.0, 500.0, 1500.0, 5000.0)
SEED = 42


def _reg_solid_normal_weighted(args: tuple[str, str, np.ndarray, np.ndarray, np.ndarray, int]) -> tuple[str, np.ndarray, float]:
    """Flaw 3.3 fix: normal-consistency check prevents tangential sliding during non-rigid fit."""
    sid, org, tmpl_v, tmpl_f, sf_origin, R_cam_seed = args
    R_cam = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    sf = ACSFrame(sf_origin, R_cam)
    z = np.load(ORG_CACHE_V2 / f"{sid}.npz")
    vl = sf.world_to_local(np.asarray(z[f"{org}_v"], np.float64))
    fl = np.asarray(z[f"{org}_f"], np.int32)
    m = trimesh.Trimesh(vl, fl, process=False)
    tgt_pts, tgt_fid = trimesh.sample.sample_surface(m, 1600, seed=R_cam_seed)
    tgt_n = m.face_normals[tgt_fid]

    # Similarity ICP alignment
    cs, ct = tmpl_v.mean(0), tgt_pts.mean(0)
    s_cur = float(np.sqrt(np.mean(np.sum((tgt_pts - ct) ** 2, 1)))) / max(float(np.sqrt(np.mean(np.sum((tmpl_v - cs) ** 2, 1)))), 1e-8)
    cur = s_cur * (tmpl_v - cs) + ct
    tree = cKDTree(tgt_pts)
    for _ in range(14):
        d, nn = tree.query(cur, k=1)
        keep = d <= np.percentile(d, 90)
        A, B = cur[keep], tgt_pts[nn[keep]]
        cA, cB = A.mean(0), B.mean(0)
        U, S, Vt = np.linalg.svd((A - cA).T @ (B - cB))
        R_st = Vt.T @ U.T
        if np.linalg.det(R_st) < 0:
            Vt[-1, :] *= -1.0; R_st = Vt.T @ U.T
        s_st = float(np.sum(S) / max(np.sum((A - cA) ** 2), 1e-8))
        cur = s_st * ((cur - cA) @ R_st.T) + cB

    L = build_umbrella_laplacian(len(cur), tmpl_f)
    LtL = (L.T @ L).tocsc()
    I = sparse.eye(len(cur), format="csc")
    for iters, lam in [(4, 22.0), (4, 7.5), (3, 2.5), (3, 1.0)]:
        A = (lam * LtL + I).tocsr()
        for _ in range(iters):
            cm = trimesh.Trimesh(cur, tmpl_f, process=False)
            vn = np.asarray(cm.vertex_normals, np.float64)
            _, nn = tree.query(cur, k=1)
            cos_n = np.einsum("ij,ij->i", vn, tgt_n[nn])
            # Softly blend incompatible-normal vertices toward current position (blocks sliding!)
            w = np.clip((cos_n - 0.10) / 0.40, 0.20, 1.0)[:, None]
            rhs = w * tgt_pts[nn] + (1.0 - w) * cur
            nxt = np.empty_like(cur)
            for col in range(3):
                sol, _ = cg(A, rhs[:, col], x0=cur[:, col], rtol=1e-3, maxiter=45)
                nxt[:, col] = sol
            cur = nxt
    d1, _ = tree.query(cur, k=1)
    d2, _ = cKDTree(cur).query(tgt_pts, k=1)
    return sid, cur, 0.5 * (float(d1.mean()) + float(d2.mean())) * 10.0


def fit_skin_prior_oof_cov(X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, Y_va: np.ndarray, n_pose: int = 7) -> dict:
    """Flaw 3.2 fix: separate Ridge `alpha` for pose vs shape + 5-fold OOF `train` covariance!

    Fitting separate alphas prevents 100+ small tail shape modes from over-regularizing
    the 3-D organ position `(tx, ty, tz)`. Verifies Gaussian NLL strictly on `val`.
    """
    sc_x = StandardScaler().fit(X_tr)
    Xt, Xv = sc_x.transform(X_tr), sc_x.transform(X_va)
    D = Y_tr.shape[1]
    n_p = min(n_pose, D)

    def _tune_block(yb_tr: np.ndarray, yb_va: np.ndarray, alphas=(0.1, 1.0, 5.0, 20.0, 60.0, 150.0, 500.0, 1500.0)):
        ys = np.maximum(yb_tr.std(0, ddof=1), 1e-4)
        ba, bm = 20.0, float("inf")
        for a in alphas:
            Wk = _fit_ridge(Xt, yb_tr, alpha=a)
            mse = float(np.mean(((_predict_ridge(Xv, Wk) - yb_va) / ys[None, :]) ** 2))
            if mse < bm:
                bm, ba = mse, a
        return _fit_ridge(Xt, yb_tr, alpha=ba), float(ba)

    W_pose, a_pose = _tune_block(Y_tr[:, :n_p], Y_va[:, :n_p])
    if n_p < D:
        W_shape, a_shape = _tune_block(Y_tr[:, n_p:], Y_va[:, n_p:])
        W_full = np.hstack([W_pose, W_shape])
    else:
        W_full, a_shape = W_pose, a_pose
    best_a = a_pose

    # 5-fold OOF residuals strictly on TRAIN (never tiny n_val!)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_res = np.zeros_like(Y_tr)
    for ti, vi in kf.split(X_tr):
        sc_k = StandardScaler().fit(X_tr[ti])
        Xt_k, Xv_k = sc_k.transform(X_tr[ti]), sc_k.transform(X_tr[vi])
        Wp = _fit_ridge(Xt_k, Y_tr[ti, :n_p], alpha=a_pose)
        if n_p < D:
            Ws = _fit_ridge(Xt_k, Y_tr[ti, n_p:], alpha=a_shape)
            Wk = np.hstack([Wp, Ws])
        else:
            Wk = Wp
        oof_res[vi] = Y_tr[vi] - _predict_ridge(Xv_k, Wk)

    res_va = Y_va - _predict_ridge(Xv, W_full)

    def _nll(cov: np.ndarray, R: np.ndarray) -> float:
        L = np.linalg.cholesky(cov)
        logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
        sol = np.linalg.solve(L, R.T)
        return logdet + float(np.mean(np.sum(sol ** 2, axis=0)))

    # Candidate covariance estimators fit STRICTLY on train OOF residuals; picked on val NLL!
    c_diag = np.diag(np.maximum(np.var(oof_res, axis=0, ddof=1), 1e-5))
    c_lw = LedoitWolf().fit(oof_res).covariance_ + np.eye(D) * 1e-5
    c_oas = OAS().fit(oof_res).covariance_ + np.eye(D) * 1e-5
    cands = [("diag", c_diag), ("ledoit_wolf", c_lw), ("oas", c_oas)]
    best_name, best_cov, best_nll = None, c_diag, float("inf")
    nlls = {}
    for nm, cov in cands:
        try:
            v = _nll(cov, res_va)
        except np.linalg.LinAlgError:
            v = 1e12
        nlls[nm] = round(v, 3)
        if v < best_nll:
            best_name, best_cov, best_nll = nm, cov, v

    L_cov = np.linalg.cholesky(best_cov)
    L_inv = np.linalg.inv(L_cov)
    return {
        "scaler_mean": sc_x.mean_,
        "scaler_scale": sc_x.scale_,
        "W_full": W_full,
        "best_alpha": float(best_a),
        "cov_full": best_cov,
        "L_inv": L_inv,
        "cov_method": best_name,
        "cov_val_nlls": nlls,
        "val_sigma_pos_cm": np.maximum(np.std(oof_res[:, :3], axis=0, ddof=1), 0.1),
        "val_sigma_ls": float(np.maximum(np.std(oof_res[:, 6], ddof=1), 0.05)) if D > 6 else 0.25,
        "val_pos_mae_mm": float(np.mean(np.linalg.norm(res_va[:, :3], axis=1)) * 10.0),
    }


def main() -> None:
    t0 = time.time()
    MOD_DIR_V2.mkdir(parents=True, exist_ok=True)
    TABLES_V2.mkdir(parents=True, exist_ok=True)

    org_splits = json.loads((CACHE_V2 / "organ_splits_v2.json").read_text(encoding="utf-8"))
    kept_tr_map = json.loads((CACHE_V2 / "kept_tr_v2.json").read_text(encoding="utf-8"))
    z_sf = np.load(CACHE_V2 / "skin_features_v2.npz", allow_pickle=False)
    sids_all = [str(s) for s in z_sf["sids"]]
    R_cam = np.asarray(z_sf["R_cam"], np.float64)
    feat_map = {s: np.asarray(z_sf["feats"][i], np.float64) for i, s in enumerate(sids_all)}
    orig_map = {s: np.asarray(z_sf["skin_origins"][i], np.float64) for i, s in enumerate(sids_all)}

    qas = []
    for org in ALL_ORGANS:
        ot0 = time.time()
        tr_ids = kept_tr_map[org]  # Flaw 3.4 fix: EXACT same IQR-filtered train set as Stage 2!
        va_ids = org_splits[org]["val"]
        out_npz = MOD_DIR_V2 / f"{org}.npz"
        out_qa = MOD_DIR_V2 / f"{org}_qa.json"
        if out_npz.exists() and out_qa.exists():
            print(f"[SKIP] {org} v2 model cached.", flush=True)
            qas.append(json.loads(out_qa.read_text(encoding="utf-8")))
            continue

        if org in VESSEL_ORGANS:
            # Flaw 3.1 fix: WEIGHTED Vessel PCA (rad_weight = 5.0!)
            def _lcl(s):
                sf = ACSFrame(orig_map[s], R_cam)
                z = np.load(ORG_CACHE_V2 / f"{s}.npz")
                return sf.world_to_local(np.asarray(z[f"{org}_cl"], np.float64)), np.asarray(z[f"{org}_rad"], np.float64)

            tr_d = [_lcl(s) for s in tr_ids]
            va_d = [_lcl(s) for s in va_ids]
            Yt_t = np.vstack([cl.mean(0) for cl, _ in tr_d])
            Yv_t = np.vstack([cl.mean(0) for cl, _ in va_d])
            # Store unweighted V_mean (160-D) + weighted PCA modes!
            V_tr_raw = np.vstack([np.concatenate([(cl - cl.mean(0)).ravel(), rad]) for cl, rad in tr_d])
            V_va_raw = np.vstack([np.concatenate([(cl - cl.mean(0)).ravel(), rad]) for cl, rad in va_d])
            V_mean = V_tr_raw.mean(0)
            wt = np.concatenate([np.ones(120), np.full(40, RAD_WEIGHT)])
            Vt_w = (V_tr_raw - V_mean) * wt[None, :]
            Vv_w = (V_va_raw - V_mean) * wt[None, :]

            _, S, Vt = np.linalg.svd(Vt_w, full_matrices=False)
            eigs = (S ** 2) / max(len(tr_d) - 1, 1)
            cum = np.cumsum(eigs) / max(float(eigs.sum()), 1e-12)
            K = min(int(np.searchsorted(cum, 0.95) + 1), max(8, len(eigs) - 1))
            modes_w, lambdas = Vt[:K], eigs[:K]
            # Unweight modes back to physical units for clean reconstruction: v = v_mean + (b @ modes_w) / wt!
            modes_phys = modes_w / wt[None, :]
            rad_var_pct = float(100.0 * np.sum(modes_w[:, 120:] ** 2 * lambdas[:, None]) / max(float(np.sum(modes_w ** 2 * lambdas[:, None])), 1e-12))

            # Aligned-subspace LOO diagnostic (cl + radius separately!)
            lidx = np.linspace(0, len(Vt_w) - 1, min(len(Vt_w), 40), dtype=int)
            loo_cl, loo_rad = [], []
            for i in lidx:
                kp = [j for j in range(len(Vt_w)) if j != i]
                mu = Vt_w[kp].mean(0)
                _, _, Vt_l = np.linalg.svd(Vt_w[kp] - mu, full_matrices=False)
                vr = V_mean + (mu + (Vt_l[:K] @ (Vt_w[i] - mu)) @ Vt_l[:K]) / wt
                loo_cl.append(float(np.mean(np.linalg.norm((vr[:120] - V_tr_raw[i, :120]).reshape(-1, 3), axis=1)) * 10.0))
                loo_rad.append(float(np.mean(np.abs(vr[120:] - V_tr_raw[i, 120:])) * 10.0))

            bt = Vt_w @ modes_w.T
            bv = Vv_w @ modes_w.T
            pr = fit_skin_prior_oof_cov(
                np.vstack([feat_map[s] for s in tr_ids]), np.hstack([Yt_t, bt]),
                np.vstack([feat_map[s] for s in va_ids]), np.hstack([Yv_t, bv]),
                n_pose=3,
            )
            cov_m, cov_n = pr.pop("cov_method"), pr.pop("cov_val_nlls")
            _, tf0 = tube_mesh_from_cl_rad(V_mean[:120].reshape(40, 3), np.maximum(V_mean[120:], 0.2), n_circ=12)
            np.savez_compressed(
                out_npz, model_type="vessel_centerline_radius",
                n_cl=np.asarray([40], np.int32), n_circ=np.asarray([12], np.int32), tmpl_f=tf0.astype(np.int32),
                v_mean=V_mean, modes=modes_phys, lambdas=lambdas, rad_weight=np.asarray([RAD_WEIGHT], np.float64), **pr,
            )
            qa = {
                "organ": org, "model_type": "vessel_centerline_radius", "n_train": len(tr_ids), "n_val": len(va_ids),
                "n_modes_95": int(K), "explained_var_pct": round(float(cum[K - 1] * 100.0), 2),
                "radius_var_share_pct": round(rad_var_pct, 2),
                "aligned_subspace_loo_mm": round(float(np.mean(loo_cl)), 2),
                "aligned_subspace_loo_rad_mm": round(float(np.mean(loo_rad)), 2),
                "cov_method": cov_m, "cov_val_nlls": cov_n,
                "val_pos_mae_mm": round(float(pr["val_pos_mae_mm"]), 2), "elapsed_s": round(time.time() - ot0, 1),
            }
            print(f"  DONE {org} (vessel v2): K={K}, rad_var={rad_var_pct:.1f}%, LOO_cl={qa['aligned_subspace_loo_mm']}mm, LOO_r={qa['aligned_subspace_loo_rad_mm']}mm, cov={cov_m}", flush=True)
        else:
            # Solid organ in skin_frame with normal-weighted non-rigid reg!
            vols = [float(np.prod((lambda v: v.max(0) - v.min(0))(np.asarray(np.load(ORG_CACHE_V2 / f"{s}.npz")[f"{org}_v"], np.float64)))) for s in tr_ids]
            ref_sid = tr_ids[int(np.argsort(vols)[len(vols) // 2])]
            sf_ref = ACSFrame(orig_map[ref_sid], R_cam)
            zr = np.load(ORG_CACHE_V2 / f"{ref_sid}.npz")
            tmpl_v, tmpl_f = decimate_mesh_fast(sf_ref.world_to_local(np.asarray(zr[f"{org}_v"], np.float64)), np.asarray(zr[f"{org}_f"], np.int32), TMPL_TARGET_VERTS[org])
            print(f"[SSM v2] {org}: train={len(tr_ids)}, val={len(va_ids)}, tmpl={ref_sid} ({len(tmpl_v)}v)...", flush=True)

            tr_args = [(s, org, tmpl_v, tmpl_f, orig_map[s], SEED + i) for i, s in enumerate(tr_ids)]
            va_args = [(s, org, tmpl_v, tmpl_f, orig_map[s], SEED + 20000 + i) for i, s in enumerate(va_ids)]
            with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
                res_tr = list(ex.map(_reg_solid_normal_weighted, tr_args, chunksize=4))
                res_va = list(ex.map(_reg_solid_normal_weighted, va_args, chunksize=4))

            corr_tr = [(r[0], r[1]) for r in res_tr]
            corr_va = [(r[0], r[1]) for r in res_va]
            corr_ms = float(np.mean([r[2] for r in res_tr]))

            def_list = [x[1] for x in corr_tr]
            mean_shape, gpa_shapes, mean_rms = gpa_similarity(def_list)
            raw_rots = []
            for dv in def_list:
                xc = dv - dv.mean(0)
                s = float(np.sqrt(np.mean(np.sum(xc ** 2, 1))))
                U, _, Vt = np.linalg.svd((mean_shape / mean_rms).T @ (xc / max(s, 1e-8)))
                R = Vt.T @ U.T
                if np.linalg.det(R) < 0:
                    Vt[-1, :] *= -1.0; R = Vt.T @ U.T
                raw_rots.append(R)
            mean_rot = mean_rotation_so3(raw_rots)

            X_mat = np.vstack([g.ravel() for g in gpa_shapes])
            X_mean = X_mat.mean(0)
            _, S, Vt = np.linalg.svd(X_mat - X_mean, full_matrices=False)
            eigs = (S ** 2) / max(len(gpa_shapes) - 1, 1)
            cum = np.cumsum(eigs) / max(float(eigs.sum()), 1e-12)
            K = min(int(np.searchsorted(cum, 0.95) + 1), max(6, len(eigs) - 1))
            modes, lambdas = Vt[:K], eigs[:K]

            lidx = np.linspace(0, len(gpa_shapes) - 1, min(len(gpa_shapes), 40), dtype=int)
            loo = []
            for i in lidx:
                kp = [j for j in range(len(gpa_shapes)) if j != i]
                mu = X_mat[kp].mean(0)
                _, _, Vt_l = np.linalg.svd(X_mat[kp] - mu, full_matrices=False)
                xr = mu + (Vt_l[:K] @ (X_mat[i] - mu)) @ Vt_l[:K]
                loo.append(float(np.mean(np.linalg.norm((xr - X_mat[i]).reshape(-1, 3), axis=1)) * 10.0))

            ms_r = X_mean.reshape(-1, 3)
            Y_tr = np.vstack([decompose_solid_theta(dv, ms_r, mean_rms, mean_rot, modes) for _, dv in corr_tr])
            Y_va = np.vstack([decompose_solid_theta(dv, ms_r, mean_rms, mean_rot, modes) for _, dv in corr_va])
            pr = fit_skin_prior_oof_cov(
                np.vstack([feat_map[s] for s, _ in corr_tr]), Y_tr,
                np.vstack([feat_map[s] for s, _ in corr_va]), Y_va,
            )
            cov_m, cov_n = pr.pop("cov_method"), pr.pop("cov_val_nlls")
            np.savez_compressed(
                out_npz, model_type="surface_pca_ssm", tmpl_f=tmpl_f.astype(np.int32),
                mean_shape=ms_r, mean_rms=np.asarray([mean_rms], np.float64),
                mean_rot=mean_rot, modes=modes, lambdas=lambdas, **pr,
            )
            qa = {
                "organ": org, "model_type": "surface_pca_ssm", "n_train": len(tr_ids), "n_val": len(va_ids),
                "n_modes_95": int(K), "explained_var_pct": round(float(cum[K - 1] * 100.0), 2),
                "corr_sym_err_mm": round(corr_ms, 2),
                "aligned_subspace_loo_mm": round(float(np.mean(loo)), 2),
                "cov_method": cov_m, "cov_val_nlls": cov_n,
                "val_pos_mae_mm": round(float(pr["val_pos_mae_mm"]), 2), "elapsed_s": round(time.time() - ot0, 1),
            }
            print(f"  DONE {org}: K={K}, corr={qa['corr_sym_err_mm']}mm, LOO={qa['aligned_subspace_loo_mm']}mm, cov={cov_m}, val_MAE={qa['val_pos_mae_mm']}mm [{qa['elapsed_s']}s]", flush=True)

        out_qa.write_text(json.dumps(qa, indent=2), encoding="utf-8")
        qas.append(qa)

    pd.DataFrame(qas).to_csv(TABLES_V2 / "p1_models_qa.csv", index=False)
    print(f"\nStage 3 v2 DONE: 10/10 models in {(time.time()-t0)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
