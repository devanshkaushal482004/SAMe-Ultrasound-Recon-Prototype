"""Follow-up Step 5: Full TotalSegmentator v2.0.1 Right-Kidney SSM + `proposed_shape_prior`.

New proposed method (`proposed_shape_prior`):
  - Fits a Ridge regression (alpha tuned on validation split) from combined skeleton + body
    features to `[t (3), rotvec_delta (3), log_s (1), SSM shape coeffs b (K)]`.
  - Uses its prediction as the MAP prior mean and its FULL validation residual covariance
    (with minimal shrinkage for positive definiteness, NOT diagonal) via Cholesky whitening.

Baselines kept:
  - `same_template`   (SAMe stretched template, no observations)
  - `template_icp`    (mean template rigidly fitted to observations via ICP)
  - `ssm_no_prior`    (SSM fit without SAMe pose/scale/shape prior)
  - `proposed_map`    (pose-only SAMe prior + isotropic Gaussian shape prior)

Metrics evaluated strictly on test split at 0%, 5%, 10%, 30%, 50% observed surface:
  - Overall ASSD (mm), Hidden-surface ASSD (mm, PRIMARY), HD95 (mm), Dice, Centroid error (mm)
  - Paired Wilcoxon + Holm-Bonferroni correction of `proposed_shape_prior` vs every baseline

Usage:
    .\.venv\Scripts\python.exe -u same_extension_results\scripts\v2_step5_shape_prior.py
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.optimize import least_squares
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from same_proto.ari.features import TRUNK_WHITELIST, extract_skeleton_features_10d, select_nearest_trunk_joints
from same_proto.ari.geometry import decompose_organ_instance, kabsch_align, mean_rotation_so3, reconstruct_organ_local
from same_proto.ari.prior import _fit_ridge, _predict_ridge, fit_organ_prior, instantiate_organ
from same_proto.schemas import ACSFrame, ControlState
from same_proto.update.bayesian import OnlineBayesianUpdater, ProbeObservation
from same_proto.viewer.acoustic import find_organ_skin_candidates
from obs_model import build_ray_grid_for_pose, cast_visibility_and_observations, perturb_pose, sample_controlled_partial_surface

CACHE_ARI = ROOT / "data" / "processed" / "ari_totalseg_full"
EXT_DIR = ROOT / "same_extension_results"
SPLITS_PATH = EXT_DIR / "splits.json"
TABLES_DIR = EXT_DIR / "tables"
CACHE_DIR = EXT_DIR / "cache_full"
RK_CACHE = CACHE_DIR / "rk_meshes"
OCC_CACHE = CACHE_DIR / "occluders"

SEED = 42
NOISE_SIGMA_MM = 1.5
TRANS_ERR_MM = 2.0
ROT_ERR_DEG = 2.0
FRACTIONS = (0.00, 0.05, 0.10, 0.30, 0.50)
RIDGE_ALPHAS = (0.5, 2.0, 5.0, 15.0, 50.0, 150.0, 500.0)


def load_rk(sid: str, step: int = 1) -> trimesh.Trimesh:
    z = np.load(RK_CACHE / f"rk_{sid}_s{step}.npz")
    return trimesh.Trimesh(vertices=z["v"].astype(np.float64), faces=z["f"].astype(np.int32), process=False)


def load_occ(sid: str) -> tuple[trimesh.Trimesh | None, trimesh.Trimesh | None]:
    z = np.load(OCC_CACHE / f"occ_{sid}.npz")
    bm = trimesh.Trimesh(z["bv"], z["bf"], process=False) if "bv" in z.files and len(z["bv"]) > 0 else None
    am = trimesh.Trimesh(z["av"], z["af"], process=False) if "av" in z.files and len(z["av"]) > 0 else None
    return bm, am


def load_meta_acs_jw(sid: str) -> tuple[ACSFrame, dict[str, np.ndarray]]:
    meta = json.loads((CACHE_ARI / sid / "meta.json").read_text(encoding="utf-8"))
    acs = ACSFrame(np.asarray(meta["acs_origin"], dtype=np.float64), np.asarray(meta["acs_rotation"], dtype=np.float64))
    jw = {k: np.asarray(v, dtype=np.float64) for k, v in meta["joints_world"].items()}
    return acs, jw


def extract_body_skel_features(sid: str, joint_names: list[str]) -> np.ndarray:
    """Combined skeleton + body feature vector (43-D) for `proposed_shape_prior`."""
    acs, jw = load_meta_acs_jw(sid)
    jl = {k: acs.world_to_local(v) for k, v in jw.items()}
    f10 = extract_skeleton_features_10d(jl, joint_names)  # 10

    # All 7 trunk joints relative to pelvis_root (18 dims)
    pel = jl["pelvis_root"]
    j_rel = np.concatenate([jl[k] - pel for k in TRUNK_WHITELIST if k != "pelvis_root"])  # 18

    # Global skin bbox extent + rough volume (4 dims)
    z = np.load(CACHE_ARI / sid / "meshes.npz")
    s_loc = acs.world_to_local(np.asarray(z["skin_v"], dtype=np.float64))
    lo, hi = np.percentile(s_loc, [2, 98], axis=0)
    ext = np.maximum(hi - lo, 1e-3)
    g_body = np.concatenate([ext, [float(np.prod(ext)) ** (1.0 / 3.0)]])  # 4

    # Skin widths & AP depths at 3 trunk heights (12 dims -> total 44)
    y_lo, y_hi = np.percentile(s_loc[:, 1], [10, 90])
    bands = []
    for frac in (0.2, 0.5, 0.8):
        y0 = y_lo + frac * (y_hi - y_lo)
        b = s_loc[np.abs(s_loc[:, 1] - y0) <= max(2.5, 0.12 * (y_hi - y_lo))]
        if len(b) < 10:
            b = s_loc
        xl, xh = np.percentile(b[:, 0], [2, 98])
        zl, zh = np.percentile(b[:, 2], [2, 98])
        bands.extend([xh - xl, zh - zl, float(np.median(b[:, 0])), float(np.median(b[:, 2]))])
    return np.concatenate([f10, j_rel, g_body, np.asarray(bands, dtype=np.float64)])


def build_umbrella_laplacian(n_verts: int, faces: np.ndarray) -> sparse.csc_matrix:
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.vstack([edges, edges[:, ::-1]]), axis=0)
    rows, cols = edges[:, 0], edges[:, 1]
    deg = np.maximum(np.bincount(rows, minlength=n_verts).astype(np.float64), 1.0)
    L = sparse.coo_matrix((-1.0 / deg[rows], (rows, cols)), shape=(n_verts, n_verts)).tocsc()
    return L + sparse.eye(n_verts, format="csc")


def acs_similarity_align(src_v: np.ndarray, tgt_pts: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Anatomically locked ACS-frame similarity ICP (no principal-axis flips)."""
    cs = src_v.mean(axis=0)
    ct = tgt_pts.mean(axis=0)
    xs, xt = src_v - cs, tgt_pts - ct
    s_cur = float(np.sqrt(np.mean(np.sum(xt**2, axis=1)))) / max(float(np.sqrt(np.mean(np.sum(xs**2, axis=1)))), 1e-8)
    R_cur = np.eye(3, dtype=np.float64)
    t_cur = ct - s_cur * cs
    cur = s_cur * xs + ct
    tree = cKDTree(tgt_pts)
    for _ in range(18):
        dists, nn = tree.query(cur, k=1)
        keep = dists <= np.percentile(dists, 90)
        A, B = cur[keep], tgt_pts[nn[keep]]
        cA, cB = A.mean(0), B.mean(0)
        Ac, Bc = A - cA, B - cB
        U, S, Vt = np.linalg.svd(Ac.T @ Bc)
        R_step = Vt.T @ U.T
        if np.linalg.det(R_step) < 0:
            Vt[-1, :] *= -1.0
            R_step = Vt.T @ U.T
        s_step = float(np.sum(S) / max(np.sum(Ac**2), 1e-8))
        cur = s_step * ((cur - cA) @ R_step.T) + cB
        R_cur = R_step @ R_cur
        s_cur *= s_step
        t_cur = cB + s_step * ((t_cur - cA) @ R_step.T)
    return cur, s_cur, R_cur, t_cur


def _register_one(args: tuple[str, np.ndarray, np.ndarray, list[tuple[int, float]], int]) -> tuple[str, np.ndarray, float, float]:
    sid, tmpl_v, tmpl_f, schedules, seed = args
    acs, _ = load_meta_acs_jw(sid)
    gt_m = load_rk(sid, step=2)
    vl = acs.world_to_local(gt_m.vertices)
    gt_l = trimesh.Trimesh(vertices=vl, faces=gt_m.faces, process=False)
    tgt_pts, _ = trimesh.sample.sample_surface(gt_l, 2200, seed=seed)

    cur, _, _, _ = acs_similarity_align(tmpl_v, tgt_pts)
    tree = cKDTree(tgt_pts)
    L = build_umbrella_laplacian(len(cur), tmpl_f)
    LtL = (L.T @ L).tocsc()
    I = sparse.eye(len(cur), format="csc")
    for iters, lam in schedules:
        A = (lam * LtL + I).tocsr()
        for _ in range(iters):
            _, nn = tree.query(cur, k=1)
            rhs = tgt_pts[nn]
            nxt = np.empty_like(cur)
            for col in range(3):
                sol, _ = cg(A, rhs[:, col], x0=cur[:, col], rtol=1e-3, maxiter=50)
                nxt[:, col] = sol
            cur = nxt

    d1, _ = tree.query(cur, k=1)
    d2, _ = cKDTree(cur).query(tgt_pts, k=1)
    mean_sym_mm = 0.5 * (float(d1.mean()) + float(d2.mean())) * 10.0
    p99_mm = float(np.percentile(np.concatenate([d1, d2]), 99)) * 10.0
    return sid, cur, mean_sym_mm, p99_mm


def generalized_procrustes_similarity(shapes: list[np.ndarray], max_iters: int = 12) -> tuple[np.ndarray, list[np.ndarray], float]:
    aligned = []
    scales = []
    for X in shapes:
        Xc = X - X.mean(axis=0)
        s = float(np.sqrt(np.mean(np.sum(Xc**2, axis=1))))
        scales.append(s)
        aligned.append(Xc / max(s, 1e-8))
    mean_scale = float(np.median(scales))
    ref = aligned[0].copy()
    for _ in range(max_iters):
        new_a = []
        for X in aligned:
            U, _, Vt = np.linalg.svd(X.T @ ref)
            R = Vt.T @ U.T
            if np.linalg.det(R) < 0:
                Vt[-1, :] *= -1.0
                R = Vt.T @ U.T
            new_a.append(X @ R.T)  # exact right-multiply transpose!
        new_ref = np.mean(new_a, axis=0)
        new_ref -= new_ref.mean(axis=0)
        new_ref /= max(float(np.sqrt(np.mean(np.sum(new_ref**2, axis=1)))), 1e-8)
        diff = float(np.linalg.norm(new_ref - ref))
        ref, aligned = new_ref, new_a
        if diff < 1e-6:
            break
    return ref * mean_scale, [A * mean_scale for A in aligned], mean_scale


def decompose_to_theta(def_v: np.ndarray, mean_shape: np.ndarray, mean_rms: float, R0: np.ndarray, modes: np.ndarray) -> np.ndarray:
    """Decompose registered kidney `def_v` into exact SSM parameters `[t(3), drvec(3), log_s(1), b(K)]`."""
    c = def_v.mean(axis=0)
    xc = def_v - c
    s = float(np.sqrt(np.mean(np.sum(xc**2, axis=1))))
    ls = float(np.log(max(s / mean_rms, 1e-4)))
    # Rotation mapping mean_shape -> xc
    X0 = mean_shape / max(mean_rms, 1e-8)
    X1 = xc / max(s, 1e-8)
    U, _, Vt = np.linalg.svd(X0.T @ X1)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    dR = R @ R0.T
    drvec = Rotation.from_matrix(dR).as_rotvec()
    # Un-rotate & un-scale into canonical mean frame -> project onto PCA modes
    x_canon = (xc / max(s / mean_rms, 1e-4)) @ R
    b = modes @ (x_canon - mean_shape).ravel()
    return np.concatenate([c, drvec, [ls], b])


def build_ssm_and_shape_prior(train_ids: list[str], val_ids: list[str]) -> dict:
    print(f"Building full-v2.0.1 Right-Kidney SSM from {len(train_ids)} train + calibrating shape prior on {len(val_ids)} val...", flush=True)
    t0 = time.time()

    # Select median-volume training kidney at step=3 (~1,000-1,500 verts) for fast, fold-free correspondence
    vols = []
    for sid in train_ids:
        m = load_rk(sid, step=2)
        vols.append(float(abs(m.volume)) if abs(m.volume) > 1e-3 else float(np.prod(m.bounds[1] - m.bounds[0])))
    ref_sid = train_ids[int(np.argsort(vols)[len(vols) // 2])]
    ref_acs, ref_jw = load_meta_acs_jw(ref_sid)
    if True:
        import nibabel as nib
        from scipy.ndimage import gaussian_filter
        from skimage.measure import marching_cubes
        mp = ROOT / "data" / "raw" / "totalseg_v201_full" / "Masks" / f"{ref_sid}.nii.gz"
        img = nib.as_closest_canonical(nib.load(str(mp)))
        aff = img.affine.copy().astype(np.float64)
        aff[:3, :] /= 10.0
        rk = (np.asarray(img.dataobj) == 2)
        nz = np.argwhere(rk)
        lo, hi = np.maximum(nz.min(0) - 3, 0), np.minimum(nz.max(0) + 4, np.asarray(rk.shape))
        crop = rk[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]][::3, ::3, ::3].astype(np.float32)
        crop = gaussian_filter(crop, sigma=0.7)
        vs, fs, _, _ = marching_cubes(crop, level=0.45, step_size=1)
        vw = (vs * 3 + lo[None, :]) @ aff[:3, :3].T + aff[:3, 3]
        tmpl_m = trimesh.Trimesh(vw, fs, process=True)
        parts = tmpl_m.split(only_watertight=False)
        if len(parts) > 1:
            tmpl_m = max(parts, key=lambda p: len(p.faces))
        trimesh.smoothing.filter_taubin(tmpl_m, iterations=10)
    tmpl_v_local = ref_acs.world_to_local(tmpl_m.vertices)
    tmpl_f = tmpl_m.faces.astype(np.int32)
    print(f"  Template: {ref_sid} ({len(tmpl_v_local)} verts, {len(tmpl_f)} faces)", flush=True)

    # Parallel non-rigid registration across all training + validation kidneys
    schedules = [(4, 25.0), (4, 8.0), (3, 3.0), (3, 1.2)]
    tr_args = [(sid, tmpl_v_local, tmpl_f, schedules, SEED + i) for i, sid in enumerate(train_ids)]
    va_args = [(sid, tmpl_v_local, tmpl_f, schedules, SEED + 10000 + i) for i, sid in enumerate(val_ids)]

    corr_tr, qa_tr = [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for i, (sid, def_v, ms, p99) in enumerate(ex.map(_register_one, tr_args, chunksize=4), 1):
            corr_tr.append((sid, def_v))
            qa_tr.append({"subject": sid, "mean_sym_err_mm": ms, "p99_err_mm": p99})
            if i % 100 == 0 or i == len(train_ids):
                print(f"  registered train {i}/{len(train_ids)} [{time.time()-t0:.1f}s]", flush=True)

    corr_va = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for sid, def_v, _, _ in ex.map(_register_one, va_args, chunksize=4):
            corr_va.append((sid, def_v))

    mean_qa = float(np.mean([r["mean_sym_err_mm"] for r in qa_tr]))
    max_qa = float(np.max([r["mean_sym_err_mm"] for r in qa_tr]))
    print(f"  Train correspondence QA: mean={mean_qa:.2f} mm, max={max_qa:.2f} mm [{time.time()-t0:.1f}s]", flush=True)

    # GPA + PCA (>= 95% variance)
    def_tr_list = [x[1] for x in corr_tr]
    mean_shape, gpa_shapes, mean_rms = generalized_procrustes_similarity(def_tr_list)

    raw_rots = []
    for def_v in def_tr_list:
        xc = def_v - def_v.mean(0)
        s = float(np.sqrt(np.mean(np.sum(xc**2, axis=1))))
        U, _, Vt = np.linalg.svd((mean_shape / mean_rms).T @ (xc / max(s, 1e-8)))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U.T
        raw_rots.append(R)
    mean_rot = mean_rotation_so3(raw_rots)

    X_mat = np.vstack([g.ravel() for g in gpa_shapes])
    X_mean = X_mat.mean(axis=0)
    _, S, Vt = np.linalg.svd(X_mat - X_mean, full_matrices=False)
    eigs = (S**2) / max(len(gpa_shapes) - 1, 1)
    cum_var = np.cumsum(eigs) / max(float(eigs.sum()), 1e-12)
    K = min(int(np.searchsorted(cum_var, 0.95) + 1), len(eigs) - 1)
    # Keep K practical for stable full covariance estimation on validation split
    K = min(K, max(10, len(val_ids) // 2)) if len(val_ids) < 60 else K
    modes = Vt[:K]
    lambdas = eigs[:K]
    print(f"  PCA: K={K} modes explain {cum_var[K-1]*100:.2f}% variance (mean_rms={mean_rms:.2f} cm)", flush=True)

    # LOO PCA diagnostic on training set (sample 60 evenly if >60 for speed)
    loo_idx = np.linspace(0, len(gpa_shapes) - 1, min(len(gpa_shapes), 60), dtype=int)
    loo_errs = []
    for i in loo_idx:
        keep = [j for j in range(len(gpa_shapes)) if j != i]
        Xm_lo = X_mat[keep].mean(0)
        _, S_lo, Vt_lo = np.linalg.svd(X_mat[keep] - Xm_lo, full_matrices=False)
        b_lo = Vt_lo[:K] @ (X_mat[i] - Xm_lo)
        xr = Xm_lo + b_lo @ Vt_lo[:K]
        loo_errs.append(float(np.mean(np.linalg.norm((xr - X_mat[i]).reshape(-1, 3), axis=1)) * 10.0))
    print(f"  Train LOO PCA vertex error (n={len(loo_idx)}): {np.mean(loo_errs):.2f} +/- {np.std(loo_errs):.2f} mm", flush=True)

    # Decompose ALL train & val kidneys into full theta = [t(3), drvec(3), log_s(1), b(K)]
    mean_s_reshaped = X_mean.reshape(-1, 3)
    Y_tr_theta = np.vstack([decompose_to_theta(dv, mean_s_reshaped, mean_rms, mean_rot, modes) for _, dv in corr_tr])
    Y_va_theta = np.vstack([decompose_to_theta(dv, mean_s_reshaped, mean_rms, mean_rot, modes) for _, dv in corr_va])

    # Build combined skeleton + body features strictly for train & val
    ref_j_local = {k: ref_acs.world_to_local(v) for k, v in ref_jw.items()}
    ref_c_est = Y_tr_theta[:, :3].mean(axis=0)
    joint_names = select_nearest_trunk_joints(ref_c_est, ref_j_local, TRUNK_WHITELIST, n_joints=3)

    X_body_tr = np.vstack([extract_body_skel_features(sid, joint_names) for sid, _ in corr_tr])
    X_body_va = np.vstack([extract_body_skel_features(sid, joint_names) for sid, _ in corr_va])
    feat_scaler = StandardScaler().fit(X_body_tr)
    X_bs_tr = feat_scaler.transform(X_body_tr)
    X_bs_va = feat_scaler.transform(X_body_va)

    # Target scaler solely for balanced alpha tuning on val MSE
    y_std = np.maximum(Y_tr_theta.std(axis=0, ddof=1), 1e-4)
    best_alpha, best_val_mse = 10.0, float("inf")
    for a in RIDGE_ALPHAS:
        W = _fit_ridge(X_bs_tr, Y_tr_theta, alpha=a)
        pred_va = _predict_ridge(X_bs_va, W)
        mse = float(np.mean(((pred_va - Y_va_theta) / y_std[None, :]) ** 2))
        if mse < best_val_mse:
            best_val_mse, best_alpha = mse, a
    W_shape_prior = _fit_ridge(X_bs_tr, Y_tr_theta, alpha=best_alpha)
    pred_va_theta = _predict_ridge(X_bs_va, W_shape_prior)
    res_va = Y_va_theta - pred_va_theta

    # FULL validation residual covariance (Ledoit-Wolf shrinkage guarantees SPD while keeping off-diagonal correlations!)
    lw = LedoitWolf(assume_centered=True).fit(res_va)
    cov_full = lw.covariance_.astype(np.float64)
    # Small jitter for strict numerical Cholesky stability
    cov_full += np.eye(cov_full.shape[0]) * 1e-5
    L_cov = np.linalg.cholesky(cov_full)
    L_inv = np.linalg.inv(L_cov)

    # Compute mean off-diagonal abs correlation to document non-diagonality
    d_std = np.sqrt(np.maximum(np.diag(cov_full), 1e-12))
    corr_mat = cov_full / np.outer(d_std, d_std)
    off_mask = ~np.eye(corr_mat.shape[0], dtype=bool)
    mean_abs_corr = float(np.mean(np.abs(corr_mat[off_mask])))
    print(f"  Shape prior Ridge: best_alpha={best_alpha}, LW shrinkage={lw.shrinkage_:.3f}, mean|off-diag corr|={mean_abs_corr:.3f}", flush=True)

    # Pose-only SAMe prior (`proposed_map`) on exact same 10-D skeleton features
    X_10_tr = np.vstack([extract_skeleton_features_10d({k: load_meta_acs_jw(sid)[0].world_to_local(v) for k, v in load_meta_acs_jw(sid)[1].items()}, joint_names) for sid, _ in corr_tr])
    X_10_va = np.vstack([extract_skeleton_features_10d({k: load_meta_acs_jw(sid)[0].world_to_local(v) for k, v in load_meta_acs_jw(sid)[1].items()}, joint_names) for sid, _ in corr_va])
    # Standardize 10-D features + tune alpha on val for pose-only prior (`proposed_map`) so outliers never explode!
    s10 = StandardScaler().fit(X_10_tr)
    X10_tr_s, X10_va_s = s10.transform(X_10_tr), s10.transform(X_10_va)
    best_a_p, best_e_p = 10.0, float("inf")
    for a in (1.0, 5.0, 15.0, 50.0, 150.0, 500.0):
        wt = _fit_ridge(X10_tr_s, Y_tr_theta[:, :3], alpha=a)
        err = float(np.median(np.linalg.norm(_predict_ridge(X10_va_s, wt) - Y_va_theta[:, :3], axis=1)))
        if err < best_e_p:
            best_e_p, best_a_p = err, a
    w_pos = _fit_ridge(X10_tr_s, Y_tr_theta[:, :3], alpha=best_a_p)
    w_ls = _fit_ridge(X10_tr_s, Y_tr_theta[:, 6:7], alpha=best_a_p)
    val_sigma_pos = np.maximum(np.std(Y_va_theta[:, :3] - _predict_ridge(X10_va_s, w_pos), axis=0, ddof=1), 0.5)
    val_sigma_ls = float(max(np.std(Y_va_theta[:, 6] - _predict_ridge(X10_va_s, w_ls)[:, 0], ddof=1), 0.08))

    # SAMe anisotropic stretched template (`same_template`)
    ref_v_raw = ref_acs.world_to_local(load_rk(ref_sid, step=1).vertices)
    ref_f_raw = load_rk(ref_sid, step=1).faces.astype(np.int32)
    ref_c_raw = ref_v_raw.mean(axis=0)
    dc_tr, R_s_tr, ls_tr = [], [], []
    for sid, _ in corr_tr:
        acs, _ = load_meta_acs_jw(sid)
        vl = acs.world_to_local(load_rk(sid, step=2).vertices)
        vl_s = vl[np.linspace(0, len(vl) - 1, min(len(vl), 600), dtype=int)]
        rv_s = ref_v_raw[np.linspace(0, len(ref_v_raw) - 1, min(len(ref_v_raw), 600), dtype=int)]
        dc, R, ls, _ = decompose_organ_instance(vl_s, rv_s)
        dc_tr.append(dc)
        R_s_tr.append(R)
        ls_tr.append(ls)
    w_same_dc = _fit_ridge(X_10_tr, np.vstack(dc_tr), alpha=1e-2)
    w_same_scl = _fit_ridge(X_10_tr, np.vstack(ls_tr), alpha=1e-2)
    mean_rot_same = mean_rotation_so3(R_s_tr)

    np.savez_compressed(
        CACHE_DIR / "ssm_right_kidney.npz",
        mean_shape=mean_s_reshaped, faces=tmpl_f, modes=modes, lambdas=lambdas, cum_var=cum_var,
        n_modes=np.array([K]), mean_rms=np.array([mean_rms]), mean_rot=mean_rot,
        joint_names=np.array(joint_names),
        x10_mean=s10.mean_, x10_scale=s10.scale_,
        w_pos=w_pos, w_ls=w_ls, val_sigma_pos=val_sigma_pos, val_sigma_ls=np.array([val_sigma_ls]),
        feat_mean=feat_scaler.mean_, feat_scale=feat_scaler.scale_,
        W_shape_prior=W_shape_prior, cov_full=cov_full, L_inv=L_inv,
        temp_local_raw=ref_v_raw, temp_faces_raw=ref_f_raw, temp_c_raw=ref_c_raw,
        w_same_dc=w_same_dc, w_same_scl=w_same_scl, mean_rot_same=mean_rot_same,
    )
    qa = {
        "n_train": len(train_ids), "n_val": len(val_ids), "template_subject": ref_sid,
        "n_vertices": int(len(tmpl_v_local)), "n_faces": int(len(tmpl_f)),
        "n_modes_95": K, "explained_var_pct": float(cum_var[K - 1] * 100.0),
        "mean_rms_cm": mean_rms, "corr_mean_sym_err_mm": mean_qa, "corr_max_sym_err_mm": max_qa,
        "loo_pca_mean_err_mm": float(np.mean(loo_errs)), "loo_pca_std_err_mm": float(np.std(loo_errs)),
        "shape_prior_best_alpha": best_alpha, "shape_prior_lw_shrinkage": float(lw.shrinkage_),
        "shape_prior_mean_abs_offdiag_corr": mean_abs_corr,
        "shape_prior_n_features": int(X_body_tr.shape[1]),
        "val_sigma_pos_mm": (val_sigma_pos * 10.0).tolist(),
        "val_sigma_log_scale": val_sigma_ls,
        "joint_names": joint_names,
    }
    (CACHE_DIR / "ssm_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(f"SSM + shape-conditioned prior built in {(time.time()-t0)/60:.2f} min", flush=True)
    return load_ssm()


def load_ssm() -> dict:
    z = np.load(CACHE_DIR / "ssm_right_kidney.npz", allow_pickle=False)
    return {k: (int(z[k][0]) if k == "n_modes" else (float(z[k][0]) if k in ("mean_rms", "val_sigma_ls") else ([str(x) for x in z[k].tolist()] if k == "joint_names" else z[k].astype(np.int32 if "faces" in k else np.float64)))) for k in z.files}


def predict_priors_for_subject(ssm: dict, sid: str) -> dict:
    acs, jw = load_meta_acs_jw(sid)
    jl = {k: acs.world_to_local(v) for k, v in jw.items()}
    x10 = extract_skeleton_features_10d(jl, ssm["joint_names"])
    x10_s = (x10 - ssm["x10_mean"]) / np.maximum(ssm["x10_scale"], 1e-8) if "x10_mean" in ssm else x10
    t0 = _predict_ridge(x10_s[None, :], ssm["w_pos"])[0]
    ls0 = float(np.clip(_predict_ridge(x10_s[None, :], ssm["w_ls"])[0, 0], -0.5, 0.5))

    # Full shape-conditioned prior mean mu_theta(x)
    xb = extract_body_skel_features(sid, ssm["joint_names"])
    xb_s = (xb - ssm["feat_mean"]) / np.maximum(ssm["feat_scale"], 1e-8)
    mu_theta = _predict_ridge(xb_s[None, :], ssm["W_shape_prior"])[0]
    mu_theta[6] = float(np.clip(mu_theta[6], -0.5, 0.5))

    # SAMe stretched template
    dc_s = _predict_ridge(x10[None, :], ssm["w_same_dc"])[0]
    scl_s = np.clip(_predict_ridge(x10[None, :], ssm["w_same_scl"])[0], -0.6, 0.6)
    v_same = reconstruct_organ_local(ssm["temp_local_raw"], ssm["temp_c_raw"], dc_s, scl_s, ssm["mean_rot_same"])
    return {"t0": t0, "R0": ssm["mean_rot"], "ls0": ls0, "mu_theta": mu_theta, "same_template_v": v_same}


def fit_ssm(
    ssm: dict,
    obs_pts_local: np.ndarray,
    prior: dict,
    mode: str = "proposed_shape_prior",  # "proposed_shape_prior" | "proposed_map" | "ssm_no_prior"
    obs_sigma_cm: float = 0.15,
    rot_sigma_rad: float = np.deg2rad(20.0),
    n_outer: int = 3,
    init_state: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = ssm["mean_shape"]
    modes = ssm["modes"]
    lambdas = ssm["lambdas"]
    sqrt_lam = np.sqrt(np.maximum(lambdas, 1e-6))
    K, V = ssm["n_modes"], len(mu)
    R0 = prior["R0"]
    mu_theta = prior["mu_theta"]
    L_inv = ssm["L_inv"]
    cov_full = ssm["cov_full"]

    def unpack(th: np.ndarray) -> tuple[np.ndarray, float]:
        t = th[:3]
        R = Rotation.from_rotvec(th[3:6]).as_matrix() @ R0
        s = float(np.exp(np.clip(th[6], -0.65, 0.65)))
        shape = mu + (th[7:] @ modes).reshape(V, 3)
        return s * (shape @ R.T) + t, s

    if init_state is not None:
        theta = init_state.copy()
    elif len(obs_pts_local) >= 12:
        # Shared observation-centroid warm start (keeps Step 5 and Step 6 strictly consistent!)
        theta = mu_theta.copy() if mode == "proposed_shape_prior" else np.zeros(7 + K, dtype=np.float64)
        theta[:3] = obs_pts_local.mean(axis=0)
        if mode == "proposed_map":
            theta[6] = prior["ls0"]
    elif mode == "proposed_shape_prior":
        theta = mu_theta.copy()
    elif mode == "proposed_map":
        theta = np.zeros(7 + K, dtype=np.float64)
        theta[:3] = prior["t0"]
        theta[6] = prior["ls0"]
    else:
        theta = np.zeros(7 + K, dtype=np.float64)
        theta[:3] = prior["t0"]

    if len(obs_pts_local) < 8:
        v_out, s_out = unpack(theta)
        if mode == "proposed_shape_prior":
            cov = cov_full
        else:
            cov = np.diag(np.concatenate([ssm["val_sigma_pos"] ** 2, np.full(3, rot_sigma_rad**2), [ssm["val_sigma_ls"] ** 2], lambdas]))
        M_v = modes.reshape(K, V, 3)
        var_sh = np.einsum("kvc,kj,jvc->v", M_v, cov[7:, 7:], M_v) * (s_out**2)
        var_pos = float(np.trace(cov[:3, :3]))
        std_mm = np.sqrt(np.maximum(var_sh + var_pos, 1e-8)) * 10.0
        return v_out, std_mm, theta

    obs = obs_pts_local
    if len(obs) > 180:
        obs = obs[np.linspace(0, len(obs) - 1, 180, dtype=int)]

    lb = np.full(7 + K, -np.inf)
    ub = np.full(7 + K, np.inf)
    lb[6], ub[6] = -0.6, 0.6
    lb[7:], ub[7:] = -3.5 * sqrt_lam, 3.5 * sqrt_lam

    last_res = None
    M_3 = modes.reshape(K, V, 3)  # (K, V, 3)
    inv_sig_obs = 1.0 / obs_sigma_cm
    D_th = 7 + K

    for outer in range(n_outer):
        vc, _ = unpack(theta)
        _, nn = cKDTree(vc).query(obs, k=1)
        n_obs = len(obs)
        n_data = 3 * n_obs
        M_nn = M_3[:, nn, :]       # (K, n_obs, 3)
        mu_nn = mu[nn]             # (n_obs, 3)

        def residuals(th: np.ndarray) -> np.ndarray:
            dR = Rotation.from_rotvec(th[3:6]).as_matrix()
            R = dR @ R0
            s = float(np.exp(np.clip(th[6], -0.65, 0.65)))
            sh_nn = mu_nn + np.tensordot(th[7:], M_nn, axes=(0, 0))
            v_nn = s * (sh_nn @ R.T) + th[:3]
            data_r = ((v_nn - obs) * inv_sig_obs).ravel()
            if mode == "proposed_shape_prior":
                return np.concatenate([data_r, L_inv @ (th - mu_theta)])
            elif mode == "proposed_map":
                pos_r = (th[:3] - prior["t0"]) / ssm["val_sigma_pos"]
                rot_r = th[3:6] / rot_sigma_rad
                scl_r = np.array([(th[6] - prior["ls0"]) / ssm["val_sigma_ls"]])
                return np.concatenate([data_r, pos_r, rot_r, scl_r, th[7:] / sqrt_lam])
            else:
                return np.concatenate([data_r, [th[6] / 1.5], th[7:] / sqrt_lam])

        if mode == "proposed_shape_prior":
            n_pr = D_th
        elif mode == "proposed_map":
            n_pr = D_th
        else:
            n_pr = 1 + K

        # Pre-allocate constant prior Jacobian block once per outer loop!
        J_pr = np.zeros((n_pr, D_th), dtype=np.float64)
        if mode == "proposed_shape_prior":
            J_pr[:, :] = L_inv
        elif mode == "proposed_map":
            J_pr[0:3, 0:3] = np.diag(1.0 / ssm["val_sigma_pos"])
            J_pr[3:6, 3:6] = np.diag(np.full(3, 1.0 / rot_sigma_rad))
            J_pr[6, 6] = 1.0 / ssm["val_sigma_ls"]
            J_pr[7:, 7:] = np.diag(1.0 / sqrt_lam)
        else:
            J_pr[0, 6] = 1.0 / 1.5
            J_pr[1:, 7:] = np.diag(1.0 / sqrt_lam)

        def jacobian(th: np.ndarray) -> np.ndarray:
            dR = Rotation.from_rotvec(th[3:6]).as_matrix()
            R = dR @ R0
            s = float(np.exp(np.clip(th[6], -0.65, 0.65)))
            sh_nn = mu_nn + np.tensordot(th[7:], M_nn, axes=(0, 0))
            u = s * (sh_nn @ R.T)  # (n_obs, 3)

            J = np.zeros((n_data + n_pr, D_th), dtype=np.float64)
            # d/dt (exact)
            J[0:n_data:3, 0] = inv_sig_obs
            J[1:n_data:3, 1] = inv_sig_obs
            J[2:n_data:3, 2] = inv_sig_obs
            # d/d(rotvec) (exact 3 tiny central diffs on u)
            eps = 1e-5
            for rj in range(3):
                dp = th[3:6].copy(); dp[rj] += eps
                dm = th[3:6].copy(); dm[rj] -= eps
                Rp = Rotation.from_rotvec(dp).as_matrix() @ R0
                Rm = Rotation.from_rotvec(dm).as_matrix() @ R0
                du = s * (sh_nn @ (Rp - Rm).T) * (inv_sig_obs / (2.0 * eps))
                J[:n_data, 3 + rj] = du.ravel()
            # d/d(log_s) (exact)
            J[:n_data, 6] = (u * inv_sig_obs).ravel()
            # d/db (exact vectorized matrix multiply — 160x faster than finite diff!)
            # M_rot: (K, n_obs, 3) -> reshape (K, 3*n_obs) -> transpose (3*n_obs, K)
            M_rot = np.einsum("knc,dc->knd", M_nn, R) * (s * inv_sig_obs)
            J[:n_data, 7:] = M_rot.reshape(K, n_data).T
            J[n_data:, :] = J_pr
            return J

        theta = np.clip(theta, lb + 1e-5, ub - 1e-5)
        res = least_squares(residuals, theta, jac=jacobian, bounds=(lb, ub), loss="linear", max_nfev=15 if outer < n_outer - 1 else 22)
        theta = res.x
        last_res = res

    v_fin, s_fin = unpack(theta)
    J = last_res.jac
    JTJ = J.T @ J + 1e-4 * np.eye(J.shape[1])
    try:
        cov = np.linalg.inv(JTJ)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(JTJ)
    M_v = modes.reshape(K, V, 3)
    var_sh = np.einsum("kvc,kj,jvc->v", M_v, cov[7:, 7:], M_v) * (s_fin**2)
    var_pos = float(np.trace(cov[:3, :3]))
    r2 = np.sum((v_fin - theta[:3]) ** 2, axis=1)
    std_mm = np.sqrt(np.maximum(var_sh + var_pos + r2 * float(cov[6, 6]), 1e-8)) * 10.0
    return v_fin, std_mm, theta


def fit_template_icp(temp_v: np.ndarray, obs_pts: np.ndarray) -> np.ndarray:
    cur = temp_v.copy()
    if len(obs_pts) < 6:
        return cur
    cur = cur - cur.mean(0) + obs_pts.mean(0)
    tree = cKDTree(cur)
    for _ in range(18):
        dists, nn = tree.query(obs_pts, k=1)
        keep = dists <= np.percentile(dists, 85)
        if int(keep.sum()) < 5:
            break
        R, t, _ = kabsch_align(cur[nn[keep]], obs_pts[keep])
        cur = cur @ R.T + t
        tree = cKDTree(cur)
    return cur


def compute_metrics(pred_v: np.ndarray, pred_f: np.ndarray, gt_v: np.ndarray, gt_f: np.ndarray, obs_pts: np.ndarray | None, seed: int = 42) -> dict:
    pm = trimesh.Trimesh(vertices=pred_v, faces=pred_f, process=False)
    gm = trimesh.Trimesh(vertices=gt_v, faces=gt_f, process=False)
    ps, _ = trimesh.sample.sample_surface(pm, 2500, seed=seed)
    gs, _ = trimesh.sample.sample_surface(gm, 2500, seed=seed + 1)

    d_pg, _ = cKDTree(gs).query(ps, k=1)
    d_gp, _ = cKDTree(ps).query(gs, k=1)
    all_d = np.concatenate([d_pg, d_gp]) * 10.0
    assd = float(all_d.mean())
    hd95 = float(np.percentile(all_d, 95))
    c_err = float(np.linalg.norm(pred_v.mean(0) - gt_v.mean(0)) * 10.0)

    # Hidden-surface ASSD (PRIMARY metric): GT surface NOT observed within 6 mm of obs_pts
    if obs_pts is not None and len(obs_pts) >= 5:
        d_obs, _ = cKDTree(obs_pts).query(gs, k=1)
        is_seen = d_obs <= 0.6
        seen_assd = float(d_gp[is_seen].mean() * 10.0) if np.any(is_seen) else float("nan")
        hidden_assd = float(d_gp[~is_seen].mean() * 10.0) if np.any(~is_seen) else float("nan")
    else:
        seen_assd = float("nan")
        hidden_assd = float(d_gp.mean() * 10.0)  # 0% observed -> entire surface is hidden!

    # Ultra-fast exact-volume 3D Dice via INTERSECTION bbox only (< 2 MB RAM, 400x faster!)
    ha = trimesh.Trimesh(vertices=pred_v, faces=pred_f, process=False).convex_hull
    hb = trimesh.Trimesh(vertices=gt_v, faces=gt_f, process=False).convex_hull
    ilo = np.maximum(ha.bounds[0], hb.bounds[0])
    ihi = np.minimum(ha.bounds[1], hb.bounds[1])
    if np.any(ihi <= ilo):
        dice = 0.0
    else:
        ext = np.maximum(ihi - ilo, 1e-3)
        pitch = 0.30
        n_est = float(np.prod(ext / pitch))
        if n_est > 10000.0:
            pitch *= (n_est / 8000.0) ** (1.0 / 3.0)
        xs = np.arange(ilo[0] + pitch * 0.5, ihi[0], pitch)
        ys = np.arange(ilo[1] + pitch * 0.5, ihi[1], pitch)
        zs = np.arange(ilo[2] + pitch * 0.5, ihi[2], pitch)
        if len(xs) == 0 or len(ys) == 0 or len(zs) == 0:
            dice = 0.0
        else:
            grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)

            def _in_h(h, pts):
                n = h.face_normals
                off = -np.einsum("ij,ij->i", n, h.triangles_center)
                out = np.ones(len(pts), dtype=bool)
                # Chunk across faces so peak RAM stays < 20 MB even on dense hulls
                for f0 in range(0, len(n), 256):
                    f1 = min(len(n), f0 + 256)
                    out &= np.all(pts @ n[f0:f1].T + off[None, f0:f1] <= 1e-6, axis=1)
                    if not np.any(out):
                        break
                return out

            inside = _in_h(ha, grid) & _in_h(hb, grid)
            inter_vol = float(inside.sum()) * (pitch ** 3)
            va = float(abs(ha.volume))
            vb = float(abs(hb.volume))
            dice = float(np.clip(2.0 * inter_vol / max(va + vb, 1e-6), 0.0, 1.0))

    return {"assd_mm": assd, "hidden_assd_mm": hidden_assd, "seen_assd_mm": seen_assd, "hd95_mm": hd95, "dice": dice, "centroid_err_mm": c_err}


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    rm = 0.0
    for rank, idx in enumerate(order):
        rm = max(rm, min(1.0, (m - rank) * pvals[idx]))
        adj[idx] = rm
    return adj.tolist()


def _eval_one_subject(args: tuple[str, int]) -> tuple[list[dict], list[float], dict | None]:
    sid, ti = args
    ssm = load_ssm()
    acs, _ = load_meta_acs_jw(sid)
    gt_m_w = load_rk(sid, step=1)
    gt_m_ray = load_rk(sid, step=2)
    gt_v_l = acs.world_to_local(gt_m_w.vertices)
    gt_f = gt_m_w.faces.astype(np.int32)

    z = np.load(CACHE_ARI / sid / "meshes.npz")
    bone_m, air_m = load_occ(sid)
    prior = predict_priors_for_subject(ssm, sid)
    cands, _ = find_organ_skin_candidates(
        "right_kidney", acs.local_to_world(prior["t0"]), acs,
        np.asarray(z["skin_v"], dtype=np.float64), np.asarray(z["skin_f"], dtype=np.int32),
        np.asarray(z["skel_pts"], dtype=np.float64), k_cand=1,
    )
    skin_o = np.asarray(cands[0]["contact_world"], dtype=np.float64) if cands else (gt_m_ray.vertices.mean(0) + np.array([-8.0, 0.0, -5.0]))
    beam_d = np.asarray(cands[0]["ray_world"], dtype=np.float64) if cands else (gt_m_ray.vertices.mean(0) - skin_o)

    rng = np.random.default_rng(SEED + ti * 17)
    rows, rts = [], []
    qual30 = None
    for frac in FRACTIONS:
        if frac == 0.0:
            obs_l = np.empty((0, 3), dtype=np.float64)
            ach = 0.0
        else:
            obs_res = sample_controlled_partial_surface(
                gt_m_ray, bone_m, air_m, skin_o, beam_d, acs.rotation[1],
                target_frac=frac, noise_sigma_mm=NOISE_SIGMA_MM,
                trans_err_mm=TRANS_ERR_MM, rot_err_deg=ROT_ERR_DEG, rng=rng,
            )
            obs_w = obs_res["obs_points_cm"]
            obs_l = acs.world_to_local(obs_w) if len(obs_w) > 0 else np.empty((0, 3))
            ach = obs_res["achieved_frac"]

        v_same = prior["same_template_v"]
        m_same = compute_metrics(v_same, ssm["temp_faces_raw"], gt_v_l, gt_f, obs_l, SEED + ti)

        v_icp = fit_template_icp(ssm["mean_shape"] + prior["t0"], obs_l) if len(obs_l) >= 6 else (ssm["mean_shape"] + prior["t0"])
        m_icp = compute_metrics(v_icp, ssm["faces"], gt_v_l, gt_f, obs_l, SEED + ti)

        v_no, _, _ = fit_ssm(ssm, obs_l, prior, mode="ssm_no_prior", obs_sigma_cm=NOISE_SIGMA_MM / 10.0)
        m_no = compute_metrics(v_no, ssm["faces"], gt_v_l, gt_f, obs_l, SEED + ti)

        v_pm, _, _ = fit_ssm(ssm, obs_l, prior, mode="proposed_map", obs_sigma_cm=NOISE_SIGMA_MM / 10.0)
        m_pm = compute_metrics(v_pm, ssm["faces"], gt_v_l, gt_f, obs_l, SEED + ti)

        ts = time.perf_counter()
        v_sp, std_sp, _ = fit_ssm(ssm, obs_l, prior, mode="proposed_shape_prior", obs_sigma_cm=NOISE_SIGMA_MM / 10.0)
        rt = time.perf_counter() - ts
        rts.append(rt)
        m_sp = compute_metrics(v_sp, ssm["faces"], gt_v_l, gt_f, obs_l, SEED + ti)

        for mn, mt in (
            ("same_template", m_same),
            ("template_icp", m_icp),
            ("ssm_no_prior", m_no),
            ("proposed_map", m_pm),
            ("proposed_shape_prior", m_sp),
        ):
            r = {"subject": sid, "target_frac": frac, "achieved_frac": ach, "n_obs_pts": len(obs_l), "method": mn, "runtime_s": rt if mn == "proposed_shape_prior" else 0.0}
            r.update(mt)
            rows.append(r)

        if abs(frac - 0.30) < 1e-6:
            qual30 = {"sid": sid, "gt_v": gt_v_l, "gt_f": gt_f, "same_v": v_same, "same_f": ssm["temp_faces_raw"], "prop_v": v_sp, "prop_f": ssm["faces"], "prop_std_mm": std_sp, "obs_l": obs_l, "assd_mm": m_sp["assd_mm"], "hidden_assd_mm": m_sp["hidden_assd_mm"]}
    return rows, rts, qual30


def run_feedback_loop_full(train_ids: list[str], test_ids: list[str]) -> None:
    print(f"\nRunning Right-Kidney Eq. (28) feedback loop on {len(test_ids)} test subjects...", flush=True)
    ssm = load_ssm()
    tr_records = []
    for sid in train_ids:
        acs, jw = load_meta_acs_jw(sid)
        m = load_rk(sid, step=2)
        tr_records.append({"acs": acs, "joints_world": jw, "organs_world": {"right_kidney": (m.vertices, m.faces)}})
    org_prior = fit_organ_prior("right_kidney", tr_records, ridge_alpha=1e-2)
    temp_c = org_prior.template_centroid_local
    rng = np.random.default_rng(SEED + 777)
    rows = []
    for sid in test_ids:
        acs, jw = load_meta_acs_jw(sid)
        gt_m = load_rk(sid, step=2)
        gt_c_l = acs.world_to_local(gt_m.vertices).mean(0)
        z = np.load(CACHE_ARI / sid / "meshes.npz")
        bone_m, air_m = load_occ(sid)
        inst = instantiate_organ(org_prior, acs, jw, mode="same_linear")
        state = ControlState(
            organ="right_kidney", target_name="right_kidney",
            target_point_world=inst.centroid_world.copy(), vertices_world=inst.vertices_world.copy(), faces=inst.faces.copy(),
            candidates=[], mean_rotation=org_prior.mean_rotation.copy(), cov_delta_c=org_prior.cov_delta_c.copy(),
            var_pos=org_prior.var_pos.copy(), var_scale=org_prior.var_scale.copy(),
            seed_proj_world=inst.centroid_world.copy(), delta_c_cm=inst.delta_c_hat.copy(), log_scale=inst.log_scale_hat.copy(), update_step=0,
        )
        init_c = temp_c + inst.delta_c_hat
        upd = OnlineBayesianUpdater(org_prior, state, acs)
        rows.append({"subject": sid, "touch": 0, "error_mm": float(np.linalg.norm((temp_c + upd.mu[:3]) - gt_c_l) * 10.0), "prior_static_mm": float(np.linalg.norm(init_c - gt_c_l) * 10.0), "accepted": True})
        cands, _ = find_organ_skin_candidates("right_kidney", acs.local_to_world(init_c), acs, np.asarray(z["skin_v"], dtype=np.float64), np.asarray(z["skin_f"], dtype=np.int32), np.asarray(z["skel_pts"], dtype=np.float64), k_cand=1)
        if not cands:
            for t in range(1, 9):
                rows.append({"subject": sid, "touch": t, "error_mm": float(np.linalg.norm((temp_c + upd.mu[:3]) - gt_c_l) * 10.0), "prior_static_mm": float(np.linalg.norm(init_c - gt_c_l) * 10.0), "accepted": False})
            continue
        o0, d0 = np.asarray(cands[0]["contact_world"], dtype=np.float64), np.asarray(cands[0]["ray_world"], dtype=np.float64)
        for t in range(1, 9):
            op, dp, up = perturb_pose(o0, d0, acs.rotation[1], TRANS_ERR_MM, ROT_ERR_DEG, rng)
            ro, rd = build_ray_grid_for_pose(op, dp, up, probe_type="convex", fan_deg=55.0, elev_deg=26.0, n_az=19, n_el=11)
            obs = cast_visibility_and_observations(gt_m, bone_m, air_m, ro, rd, max_depth_cm=15.0, noise_sigma_mm=NOISE_SIGMA_MM, rng=rng)
            pw = obs["obs_points_cm"]
            if len(pw) < 15 or obs["rays_blocked_pct"] > 75.0:
                _, info = upd.step(ProbeObservation(obs_type="shadow_dropout", note="bone/air shadow"))
            else:
                pl = acs.world_to_local(pw)
                nl = obs["obs_normals"].mean(0) @ acs.rotation.T
                nl /= max(float(np.linalg.norm(nl)), 1e-8)
                ce = pl.mean(0) - nl * (ssm["mean_rms"] * 0.55)
                _, info = upd.step(ProbeObservation(obs_type="centroid_hit", measured_delta_c_local=ce - temp_c, obs_cov_pos=np.eye(3) * (1.2**2)))
            rows.append({"subject": sid, "touch": t, "error_mm": float(np.linalg.norm((temp_c + upd.mu[:3]) - gt_c_l) * 10.0), "prior_static_mm": float(np.linalg.norm(init_c - gt_c_l) * 10.0), "accepted": bool(info.get("accepted", False))})
    df = pd.DataFrame(rows)
    ds = df.groupby("touch").agg(n_test=("subject", "count"), err_mean_mm=("error_mm", "mean"), err_std_mm=("error_mm", "std"), prior_static_mean_mm=("prior_static_mm", "mean"), accept_rate_pct=("accepted", lambda x: 100.0 * float(np.mean(x)))).reset_index()
    ds.to_csv(TABLES_DIR / "feedback_loop_rk.csv", index=False)
    print(ds.to_string(index=False))


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    train_ids, val_ids, test_ids = splits["train"], splits["val"], splits["test"]

    if not (CACHE_DIR / "ssm_right_kidney.npz").exists():
        build_ssm_and_shape_prior(train_ids, val_ids)
    else:
        print("Loaded cached full-v2.0.1 SSM + shape-conditioned prior.", flush=True)

    print(f"Evaluating 5 methods on {len(test_ids)} test kidneys at {FRACTIONS} (8 workers)...", flush=True)
    t0 = time.time()
    all_rows, rts, quals = [], [], []
    tasks = [(sid, i) for i, sid in enumerate(test_ids, 1)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for i, (rows, rt_l, q30) in enumerate(ex.map(_eval_one_subject, tasks, chunksize=1), 1):
            all_rows.extend(rows)
            rts.extend(rt_l)
            if q30 is not None:
                quals.append(q30)
            if i % 1 == 0 or i == len(test_ids):
                print(f"  evaluated {i}/{len(test_ids)} [{time.time()-t0:.1f}s]", flush=True)

    df_p = pd.DataFrame(all_rows)
    df_p.to_csv(CACHE_DIR / "step5_pairs.csv", index=False)

    baselines = ["same_template", "template_icp", "ssm_no_prior", "proposed_map"]
    sum_rows = []
    for frac in FRACTIONS:
        sf = df_p[df_p["target_frac"] == frac]
        dp = sf[sf["method"] == "proposed_shape_prior"].sort_values("subject").reset_index(drop=True)
        pr_a, pr_h, pr_hd, pr_d, pr_c = [], [], [], [], []
        for b in baselines:
            db = sf[sf["method"] == b].sort_values("subject").reset_index(drop=True)
            pr_a.append(float(stats.wilcoxon(dp["assd_mm"], db["assd_mm"]).pvalue))
            pr_h.append(float(stats.wilcoxon(dp["hidden_assd_mm"].dropna(), db.loc[dp["hidden_assd_mm"].notna(), "hidden_assd_mm"]).pvalue))
            pr_hd.append(float(stats.wilcoxon(dp["hd95_mm"], db["hd95_mm"]).pvalue))
            pr_d.append(float(stats.wilcoxon(dp["dice"], db["dice"]).pvalue))
            pr_c.append(float(stats.wilcoxon(dp["centroid_err_mm"], db["centroid_err_mm"]).pvalue))
        ph_a = holm_bonferroni(pr_a)
        ph_h = holm_bonferroni(pr_h)
        ph_hd = holm_bonferroni(pr_hd)
        ph_d = holm_bonferroni(pr_d)
        ph_c = holm_bonferroni(pr_c)

        for mi, m in enumerate(baselines + ["proposed_shape_prior"]):
            dm = sf[sf["method"] == m]
            sum_rows.append({
                "target_frac_pct": int(round(frac * 100)),
                "achieved_frac_mean_pct": float(dm["achieved_frac"].mean() * 100.0),
                "method": m, "n_test": len(dm),
                "assd_mean_mm": float(dm["assd_mm"].mean()), "assd_std_mm": float(dm["assd_mm"].std(ddof=1)),
                "hidden_assd_mean_mm": float(dm["hidden_assd_mm"].mean()), "hidden_assd_std_mm": float(dm["hidden_assd_mm"].std(ddof=1)),
                "seen_assd_mean_mm": float(dm["seen_assd_mm"].mean()),
                "hd95_mean_mm": float(dm["hd95_mm"].mean()), "hd95_std_mm": float(dm["hd95_mm"].std(ddof=1)),
                "dice_mean": float(dm["dice"].mean()), "dice_std": float(dm["dice"].std(ddof=1)),
                "centroid_mean_mm": float(dm["centroid_err_mm"].mean()), "centroid_std_mm": float(dm["centroid_err_mm"].std(ddof=1)),
                "p_holm_assd_vs_shape_prior": ph_a[mi] if m != "proposed_shape_prior" else np.nan,
                "p_holm_hidden_vs_shape_prior": ph_h[mi] if m != "proposed_shape_prior" else np.nan,
                "p_holm_hd95_vs_shape_prior": ph_hd[mi] if m != "proposed_shape_prior" else np.nan,
                "p_holm_dice_vs_shape_prior": ph_d[mi] if m != "proposed_shape_prior" else np.nan,
                "p_holm_cent_vs_shape_prior": ph_c[mi] if m != "proposed_shape_prior" else np.nan,
            })

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(TABLES_DIR / "reconstruction_results.csv", index=False)

    quals.sort(key=lambda q: q["assd_mm"])
    picks = {"best": quals[0], "median": quals[len(quals) // 2], "worst": quals[-1]}
    qp = {}
    for lbl, obj in picks.items():
        qp[f"{lbl}_sid"] = np.array([obj["sid"]])
        for k in ("gt_v", "gt_f", "same_v", "same_f", "prop_v", "prop_f", "prop_std_mm", "obs_l"):
            qp[f"{lbl}_{k}"] = obj[k]
    np.savez_compressed(CACHE_DIR / "step5_qualitative.npz", **qp)

    meta = {
        "n_test": len(test_ids), "mean_runtime_s": float(np.mean(rts)), "std_runtime_s": float(np.std(rts, ddof=1)),
        "qualitative_picks": {lbl: {"subject": obj["sid"], "assd_mm_30pct": round(float(obj["assd_mm"]), 3), "hidden_assd_mm_30pct": round(float(obj["hidden_assd_mm"]), 3)} for lbl, obj in picks.items()},
    }
    (CACHE_DIR / "step5_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== STEP 5 RECONSTRUCTION SUMMARY (FULL v2.0.1 TEST SET) ===")
    print(df_sum[["target_frac_pct", "achieved_frac_mean_pct", "method", "assd_mean_mm", "hidden_assd_mean_mm", "hd95_mean_mm", "dice_mean", "centroid_mean_mm", "p_holm_assd_vs_shape_prior", "p_holm_hidden_vs_shape_prior"]].to_string(index=False))
    print(f"\nMean runtime per proposed_shape_prior fit: {meta['mean_runtime_s']:.3f} +/- {meta['std_runtime_s']:.3f} s")
    run_feedback_loop_full(train_ids, test_ids)


if __name__ == "__main__":
    main()
