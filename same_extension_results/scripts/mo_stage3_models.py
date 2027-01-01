"""Stage 3 — Build All 10 Per-Organ Shape / Vessel Models + External-Only Priors (Fixed Covariance).

Models built strictly from each organ's training split (>= 95% variance):
  - 8 solid/hollow organs: right_kidney, left_kidney, liver, spleen, gallbladder, bladder, pancreas, thyroid
    -> Taubin-smoothed, non-rigidly registered PCA SSM (warm-started CG solver).
  - 2 tubular vessels: aorta, ivc
    -> Arc-length resampled 3D centreline c(s) + per-point radius r(s) PCA model (40 pts x 4 = 160-D),
       meshed into a closed triangulated tube for unified ASSD/hidden-ASSD/HD95/Dice evaluation.

External-only prior (ZERO test-time CT inputs!):
  - Uses ONLY the 65-D external skin features (`external_features.npz`).
  - PENDING COVARIANCE FIX: instead of raw Ledoit-Wolf shrinkage (which under-regularized tail modes),
    tunes a diagonal-to-full shrinkage factor `gamma in [0.0, 1.0]` on the VALIDATION split maximizing
    Gaussian log-likelihood: `Sigma(gamma) = (1-gamma)*diag(var_val) + gamma*cov_val`, guaranteeing
    strictly positive-definite covariance without overfitting unobserved tail modes!

Saves:
  same_extension_results/cache_mo/models/{organ}.npz
  same_extension_results/cache_mo/models/{organ}_qa.json
  same_extension_results/tables/mo_models_qa.csv
"""

from __future__ import annotations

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
from sklearn.preprocessing import StandardScaler
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from same_proto.ari.geometry import mean_rotation_so3
from same_proto.ari.prior import _fit_ridge, _predict_ridge
from same_proto.schemas import ACSFrame

PROC = ROOT / "data" / "processed" / "ari_totalseg_full"
EXT = ROOT / "same_extension_results"
CACHE_MO = EXT / "cache_mo"
ORG_CACHE = CACHE_MO / "org_meshes"
MOD_DIR = CACHE_MO / "models"
TABLES = EXT / "tables"

SOLID_ORGANS = ["right_kidney", "left_kidney", "liver", "spleen", "gallbladder", "bladder", "pancreas", "thyroid"]
VESSEL_ORGANS = ["aorta", "ivc"]
ALL_ORGANS = SOLID_ORGANS + VESSEL_ORGANS

# Target vertex cap per solid template so non-rigid registration + analytical Jacobian stay fast
TMPL_TARGET_VERTS = {
    "right_kidney": 900,
    "left_kidney": 900,
    "liver": 950,
    "spleen": 850,
    "gallbladder": 650,
    "bladder": 800,
    "pancreas": 800,
    "thyroid": 750,
}

SEED = 42
RIDGE_ALPHAS = (1.0, 10.0, 50.0, 150.0, 500.0, 1500.0, 5000.0)
COV_GAMMAS = (0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.85, 1.0)


def load_acs(sid: str) -> ACSFrame:
    m = json.loads((PROC / sid / "meta.json").read_text(encoding="utf-8"))
    return ACSFrame(np.asarray(m["acs_origin"], np.float64), np.asarray(m["acs_rotation"], np.float64))


def load_ext_map() -> dict[str, np.ndarray]:
    z = np.load(CACHE_MO / "external_features.npz", allow_pickle=False)
    sids = [str(s) for s in z["sids"]]
    feats = np.asarray(z["feats"], dtype=np.float64)
    avail = np.asarray(z["avail"], dtype=np.float64)
    return {s: np.concatenate([feats[i], avail[i]]) for i, s in enumerate(sids)}


def decimate_mesh_fast(v: np.ndarray, f: np.ndarray, target_v: int) -> tuple[np.ndarray, np.ndarray]:
    """Robust voxel-cluster decimation + cleanup to hit ~target_v without extra dependencies."""
    m = trimesh.Trimesh(v, f, process=True)
    if len(m.vertices) <= target_v * 1.15:
        if len(m.faces) > 20:
            trimesh.smoothing.filter_taubin(m, iterations=8)
        return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int32)
    ext = np.maximum(m.bounds[1] - m.bounds[0], 1e-3)
    # Binary-search pitch for clean manifold cluster size
    lo_p, hi_p = float(np.min(ext) / 80.0), float(np.max(ext) / 6.0)
    best_v, best_f = m.vertices, m.faces
    for _ in range(10):
        mid = 0.5 * (lo_p + hi_p)
        coords = np.floor((m.vertices - m.bounds[0]) / max(mid, 1e-5)).astype(np.int64)
        uniq, inv = np.unique(coords, axis=0, return_inverse=True)
        if len(uniq) > target_v:
            lo_p = mid
        else:
            hi_p = mid
        # Keep valid triangles with 3 distinct vertices
        nf = inv[m.faces]
        ok = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
        if ok.sum() < 50:
            continue
        nv = np.zeros((len(uniq), 3), dtype=np.float64)
        cnt = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
        for k in range(3):
            nv[:, k] = np.bincount(inv, weights=m.vertices[:, k], minlength=len(uniq)) / np.maximum(cnt, 1.0)
        best_v, best_f = nv, nf[ok]
        if 0.75 * target_v <= len(uniq) <= 1.15 * target_v:
            break
    mc = trimesh.Trimesh(best_v, best_f, process=True)
    parts = mc.split(only_watertight=False)
    if len(parts) > 1:
        mc = max(parts, key=lambda p: len(p.faces))
    if len(mc.faces) > 20:
        trimesh.smoothing.filter_taubin(mc, iterations=8)
    if mc.volume < -1e-3:
        mc.invert()
    return np.asarray(mc.vertices, np.float64), np.asarray(mc.faces, np.int32)


def build_umbrella_laplacian(n_verts: int, faces: np.ndarray) -> sparse.csc_matrix:
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.vstack([edges, edges[:, ::-1]]), axis=0)
    rows, cols = edges[:, 0], edges[:, 1]
    deg = np.maximum(np.bincount(rows, minlength=n_verts).astype(np.float64), 1.0)
    L = sparse.coo_matrix((-1.0 / deg[rows], (rows, cols)), shape=(n_verts, n_verts)).tocsc()
    return L + sparse.eye(n_verts, format="csc")


def acs_similarity_align(src_v: np.ndarray, tgt_pts: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    cs, ct = src_v.mean(0), tgt_pts.mean(0)
    xs, xt = src_v - cs, tgt_pts - ct
    s_cur = float(np.sqrt(np.mean(np.sum(xt**2, 1)))) / max(float(np.sqrt(np.mean(np.sum(xs**2, 1)))), 1e-8)
    R_cur = np.eye(3)
    t_cur = ct - s_cur * cs
    cur = s_cur * xs + ct
    tree = cKDTree(tgt_pts)
    for _ in range(16):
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


def _reg_solid_worker(args: tuple[str, str, np.ndarray, np.ndarray, int]) -> tuple[str, np.ndarray, float, float]:
    sid, org, tmpl_v, tmpl_f, seed = args
    acs = load_acs(sid)
    z = np.load(ORG_CACHE / f"{sid}.npz")
    vl = acs.world_to_local(np.asarray(z[f"{org}_v"], np.float64))
    fl = np.asarray(z[f"{org}_f"], np.int32)
    m = trimesh.Trimesh(vl, fl, process=False)
    tgt_pts, _ = trimesh.sample.sample_surface(m, 1600, seed=seed)

    cur, _, _, _ = acs_similarity_align(tmpl_v, tgt_pts)
    tree = cKDTree(tgt_pts)
    L = build_umbrella_laplacian(len(cur), tmpl_f)
    LtL = (L.T @ L).tocsc()
    I = sparse.eye(len(cur), format="csc")
    for iters, lam in [(4, 22.0), (4, 7.5), (3, 2.5), (3, 1.0)]:
        A = (lam * LtL + I).tocsr()
        for _ in range(iters):
            _, nn = tree.query(cur, k=1)
            rhs = tgt_pts[nn]
            nxt = np.empty_like(cur)
            for col in range(3):
                sol, _ = cg(A, rhs[:, col], x0=cur[:, col], rtol=1e-3, maxiter=45)
                nxt[:, col] = sol
            cur = nxt

    d1, _ = tree.query(cur, k=1)
    d2, _ = cKDTree(cur).query(tgt_pts, k=1)
    ms_mm = 0.5 * (float(d1.mean()) + float(d2.mean())) * 10.0
    p99_mm = float(np.percentile(np.concatenate([d1, d2]), 99)) * 10.0
    return sid, cur, ms_mm, p99_mm


def gpa_similarity(shapes: list[np.ndarray], max_iters: int = 12) -> tuple[np.ndarray, list[np.ndarray], float]:
    aligned, scales = [], []
    for X in shapes:
        Xc = X - X.mean(0)
        s = float(np.sqrt(np.mean(np.sum(Xc**2, 1))))
        scales.append(s)
        aligned.append(Xc / max(s, 1e-8))
    mean_s = float(np.median(scales))
    ref = aligned[0].copy()
    for _ in range(max_iters):
        new_a = []
        for X in aligned:
            U, _, Vt = np.linalg.svd(X.T @ ref)
            R = Vt.T @ U.T
            if np.linalg.det(R) < 0:
                Vt[-1, :] *= -1.0
                R = Vt.T @ U.T
            new_a.append(X @ R.T)
        new_ref = np.mean(new_a, 0)
        new_ref -= new_ref.mean(0)
        new_ref /= max(float(np.sqrt(np.mean(np.sum(new_ref**2, 1)))), 1e-8)
        diff = float(np.linalg.norm(new_ref - ref))
        ref, aligned = new_ref, new_a
        if diff < 1e-6:
            break
    return ref * mean_s, [a * mean_s for a in aligned], mean_s


def decompose_solid_theta(def_v: np.ndarray, mean_shape: np.ndarray, mean_rms: float, R0: np.ndarray, modes: np.ndarray) -> np.ndarray:
    c = def_v.mean(0)
    xc = def_v - c
    s = float(np.sqrt(np.mean(np.sum(xc**2, 1))))
    ls = float(np.log(max(s / mean_rms, 1e-4)))
    U, _, Vt = np.linalg.svd((mean_shape / mean_rms).T @ (xc / max(s, 1e-8)))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    drvec = Rotation.from_matrix(R @ R0.T).as_rotvec()
    x_canon = (xc / max(s / mean_rms, 1e-4)) @ R
    b = modes @ (x_canon - mean_shape).ravel()
    return np.concatenate([c, drvec, [ls], b])


def fit_external_priors_with_val_cov(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
) -> dict:
    """Fit external-only Ridge prior + validation-tuned diagonal-blended FULL covariance!

    Tunes gamma in [0..1] maximizing validation Gaussian log-likelihood via 2-fold split of val
    residuals (so covariance shrinkage cannot overfit in-sample residuals!).
    """
    sc = StandardScaler().fit(X_tr)
    Xt, Xv = sc.transform(X_tr), sc.transform(X_va)
    y_std = np.maximum(Y_tr.std(0, ddof=1), 1e-4)

    best_a, best_mse = 100.0, float("inf")
    for a in RIDGE_ALPHAS:
        W = _fit_ridge(Xt, Y_tr, alpha=a)
        mse = float(np.mean(((_predict_ridge(Xv, W) - Y_va) / y_std[None, :]) ** 2))
        if mse < best_mse:
            best_mse, best_a = mse, a
    W_full = _fit_ridge(Xt, Y_tr, alpha=best_a)
    res_va = Y_va - _predict_ridge(Xv, W_full)

    # Pose-only (first 7 dims for solid, first 3 translation dims for vessel)
    res_pos_std = np.maximum(res_va[:, :3].std(0, ddof=1), 0.1)
    res_ls_std = float(np.maximum(res_va[:, 6].std(ddof=1), 0.05)) if Y_tr.shape[1] > 6 else 0.25

    # Tune gamma via 2-fold cross-validated Gaussian NLL on val residuals
    n_v, D = res_va.shape
    perm = np.random.default_rng(SEED).permutation(n_v)
    folds = [(perm[: n_v // 2], perm[n_v // 2 :]), (perm[n_v // 2 :], perm[: n_v // 2])]
    best_g, best_nll = 0.0, float("inf")
    for g in COV_GAMMAS:
        nll_sum = 0.0
        for fi_tr, fi_ev in folds:
            R_tr = res_va[fi_tr]
            R_ev = res_va[fi_ev]
            S_emp = (R_tr.T @ R_tr) / max(len(R_tr), 1)
            diag_t = np.diag(np.maximum(np.diag(S_emp), 1e-5))
            cov = (1.0 - g) * diag_t + g * S_emp + np.eye(D) * 1e-5
            try:
                L = np.linalg.cholesky(cov)
            except np.linalg.LinAlgError:
                nll_sum += 1e12
                continue
            logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
            sol = np.linalg.solve(L, R_ev.T)
            quad = float(np.mean(np.sum(sol**2, axis=0)))
            nll_sum += logdet + quad
        if nll_sum < best_nll:
            best_nll, best_g = nll_sum, g

    S_all = (res_va.T @ res_va) / max(n_v, 1)
    diag_all = np.diag(np.maximum(np.diag(S_all), 1e-5))
    cov_best = (1.0 - best_g) * diag_all + best_g * S_all + np.eye(D) * 1e-5
    L_cov = np.linalg.cholesky(cov_best)
    L_inv = np.linalg.inv(L_cov)

    d_std = np.sqrt(np.maximum(np.diag(cov_best), 1e-12))
    corr_m = cov_best / np.outer(d_std, d_std)
    off = ~np.eye(D, dtype=bool)
    mean_abs_corr = float(np.mean(np.abs(corr_m[off]))) if D > 1 else 0.0

    # Pose-only mean/std fallback for proposed_map
    return {
        "scaler_mean": sc.mean_,
        "scaler_scale": sc.scale_,
        "W_full": W_full,
        "best_alpha": float(best_a),
        "cov_full": cov_best,
        "L_inv": L_inv,
        "cov_gamma": float(best_g),
        "mean_abs_offdiag_corr": mean_abs_corr,
        "val_sigma_pos_cm": res_pos_std,
        "val_sigma_ls": float(res_ls_std),
        "val_pos_mae_mm": float(np.mean(np.linalg.norm(res_va[:, :3], axis=1)) * 10.0),
    }


def tube_mesh_from_cl_rad(cl: np.ndarray, rad: np.ndarray, n_circ: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Convert centerline (N, 3) + radius (N,) into a closed triangulated tube mesh."""
    n = len(cl)
    tang = np.zeros_like(cl)
    tang[0] = cl[1] - cl[0]
    tang[-1] = cl[-1] - cl[-2]
    tang[1:-1] = cl[2:] - cl[:-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-8)

    angs = np.linspace(0.0, 2.0 * np.pi, n_circ, endpoint=False)
    verts = []
    # Parallel transport frame to avoid twisting
    ref = np.array([1.0, 0.0, 0.0]) if abs(tang[0, 0]) < 0.8 else np.array([0.0, 0.0, 1.0])
    u = np.cross(tang[0], ref)
    u /= max(np.linalg.norm(u), 1e-8)
    for i in range(n):
        t = tang[i]
        u = u - np.dot(u, t) * t
        if np.linalg.norm(u) < 1e-6:
            ref = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
            u = np.cross(t, ref)
        u /= max(np.linalg.norm(u), 1e-8)
        w = np.cross(t, u)
        r = max(float(rad[i]), 0.15)
        ring = cl[i][None, :] + r * (np.cos(angs)[:, None] * u[None, :] + np.sin(angs)[:, None] * w[None, :])
        verts.append(ring)
    verts = np.vstack(verts)
    # Add bottom & top cap centers
    i_bot = len(verts)
    i_top = len(verts) + 1
    verts = np.vstack([verts, cl[0:1], cl[-1:]])
    faces = []
    for i in range(n - 1):
        b0, b1 = i * n_circ, (i + 1) * n_circ
        for j in range(n_circ):
            jn = (j + 1) % n_circ
            faces.append([b0 + j, b0 + jn, b1 + jn])
            faces.append([b0 + j, b1 + jn, b1 + j])
    for j in range(n_circ):
        jn = (j + 1) % n_circ
        faces.append([i_bot, jn, j])
        b = (n - 1) * n_circ
        faces.append([i_top, b + j, b + jn])
    m = trimesh.Trimesh(verts, np.asarray(faces, dtype=np.int32), process=False)
    if m.volume < -1e-3:
        m.invert()
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int32)


def build_solid_organ(org: str, tr_ids: list[str], va_ids: list[str], ext_map: dict[str, np.ndarray]) -> dict:
    t0 = time.time()
    print(f"[SSM] {org}: train={len(tr_ids)}, val={len(va_ids)} ...", flush=True)

    vols = []
    for s in tr_ids:
        z = np.load(ORG_CACHE / f"{s}.npz")
        v = np.asarray(z[f"{org}_v"], np.float64)
        vols.append(float(np.prod(v.max(0) - v.min(0))))
    ref_sid = tr_ids[int(np.argsort(vols)[len(vols) // 2])]
    ref_acs = load_acs(ref_sid)
    zr = np.load(ORG_CACHE / f"{ref_sid}.npz")
    tv_raw = ref_acs.world_to_local(np.asarray(zr[f"{org}_v"], np.float64))
    tf_raw = np.asarray(zr[f"{org}_f"], np.int32)
    tmpl_v, tmpl_f = decimate_mesh_fast(tv_raw, tf_raw, TMPL_TARGET_VERTS[org])
    print(f"  template={ref_sid} ({len(tmpl_v)} verts, {len(tmpl_f)} faces)", flush=True)

    tr_args = [(s, org, tmpl_v, tmpl_f, SEED + i) for i, s in enumerate(tr_ids)]
    va_args = [(s, org, tmpl_v, tmpl_f, SEED + 20000 + i) for i, s in enumerate(va_ids)]

    corr_tr, qa_ms = [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        for sid, dv, ms, _ in ex.map(_reg_solid_worker, tr_args, chunksize=4):
            corr_tr.append((sid, dv))
            qa_ms.append(ms)
    corr_va = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        for sid, dv, _, _ in ex.map(_reg_solid_worker, va_args, chunksize=4):
            corr_va.append((sid, dv))

    def_list = [x[1] for x in corr_tr]
    mean_shape, gpa_shapes, mean_rms = gpa_similarity(def_list)
    raw_rots = []
    for dv in def_list:
        xc = dv - dv.mean(0)
        s = float(np.sqrt(np.mean(np.sum(xc**2, 1))))
        U, _, Vt = np.linalg.svd((mean_shape / mean_rms).T @ (xc / max(s, 1e-8)))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U.T
        raw_rots.append(R)
    mean_rot = mean_rotation_so3(raw_rots)

    X_mat = np.vstack([g.ravel() for g in gpa_shapes])
    X_mean = X_mat.mean(0)
    _, S, Vt = np.linalg.svd(X_mat - X_mean, full_matrices=False)
    eigs = (S**2) / max(len(gpa_shapes) - 1, 1)
    cum = np.cumsum(eigs) / max(float(eigs.sum()), 1e-12)
    K = min(int(np.searchsorted(cum, 0.95) + 1), max(6, len(eigs) - 1))
    modes, lambdas = Vt[:K], eigs[:K]

    # LOO PCA error diagnostic (up to 40 samples evenly)
    lidx = np.linspace(0, len(gpa_shapes) - 1, min(len(gpa_shapes), 40), dtype=int)
    loo_errs = []
    for i in lidx:
        keep = [j for j in range(len(gpa_shapes)) if j != i]
        Xm_lo = X_mat[keep].mean(0)
        _, _, Vt_lo = np.linalg.svd(X_mat[keep] - Xm_lo, full_matrices=False)
        b_lo = Vt_lo[:K] @ (X_mat[i] - Xm_lo)
        xr = Xm_lo + b_lo @ Vt_lo[:K]
        loo_errs.append(float(np.mean(np.linalg.norm((xr - X_mat[i]).reshape(-1, 3), axis=1)) * 10.0))

    ms_r = X_mean.reshape(-1, 3)
    Y_tr = np.vstack([decompose_solid_theta(dv, ms_r, mean_rms, mean_rot, modes) for _, dv in corr_tr])
    Y_va = np.vstack([decompose_solid_theta(dv, ms_r, mean_rms, mean_rot, modes) for _, dv in corr_va])
    X_tr = np.vstack([ext_map[s] for s, _ in corr_tr])
    X_va = np.vstack([ext_map[s] for s, _ in corr_va])

    pr = fit_external_priors_with_val_cov(X_tr, Y_tr, X_va, Y_va)

    np.savez_compressed(
        MOD_DIR / f"{org}.npz",
        model_type="surface_pca_ssm",
        tmpl_f=tmpl_f.astype(np.int32),
        mean_shape=ms_r.astype(np.float64),
        mean_rms=np.asarray([mean_rms], np.float64),
        mean_rot=mean_rot.astype(np.float64),
        modes=modes.astype(np.float64),
        lambdas=lambdas.astype(np.float64),
        **pr,
    )
    qa = {
        "organ": org,
        "model_type": "surface_pca_ssm",
        "template_subject": ref_sid,
        "n_train": len(tr_ids),
        "n_val": len(va_ids),
        "n_vertices": int(len(tmpl_v)),
        "n_faces": int(len(tmpl_f)),
        "n_modes_95": int(K),
        "explained_var_pct": float(cum[K - 1] * 100.0),
        "mean_rms_cm": float(mean_rms),
        "corr_mean_sym_err_mm": float(np.mean(qa_ms)),
        "corr_max_sym_err_mm": float(np.max(qa_ms)),
        "loo_pca_mean_err_mm": float(np.mean(loo_errs)),
        "loo_pca_std_err_mm": float(np.std(loo_errs)),
        "ext_prior_best_alpha": float(pr["best_alpha"]),
        "ext_prior_cov_gamma": float(pr["cov_gamma"]),
        "ext_prior_mean_abs_corr": float(pr["mean_abs_offdiag_corr"]),
        "val_pos_mae_mm": float(pr["val_pos_mae_mm"]),
        "elapsed_s": float(time.time() - t0),
    }
    (MOD_DIR / f"{org}_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(f"  DONE {org}: K={K} ({qa['explained_var_pct']:.1f}%), corr={qa['corr_mean_sym_err_mm']:.2f}mm, LOO={qa['loo_pca_mean_err_mm']:.2f}mm, gamma={qa['cov_gamma'] if 'cov_gamma' in qa else qa['ext_prior_cov_gamma']:.2f} [{qa['elapsed_s']:.1f}s]", flush=True)
    return qa


def build_vessel_model(org: str, tr_ids: list[str], va_ids: list[str], ext_map: dict[str, np.ndarray]) -> dict:
    """Centreline c(s) (40x3) + radius r(s) (40) parametric PCA model (160-D)."""
    t0 = time.time()
    print(f"[VESSEL] {org}: train={len(tr_ids)}, val={len(va_ids)} ...", flush=True)

    def _load_cl_r(sid: str):
        acs = load_acs(sid)
        z = np.load(ORG_CACHE / f"{sid}.npz")
        cl = acs.world_to_local(np.asarray(z[f"{org}_cl"], np.float64))
        rad = np.asarray(z[f"{org}_rad"], np.float64)
        return cl, rad

    tr_data = [_load_cl_r(s) for s in tr_ids]
    va_data = [_load_cl_r(s) for s in va_ids]

    # Stack centered [cl - cl_mean(3), rad] (160-D) + separate 3-D global translation t
    Y_tr_t = np.vstack([cl.mean(0) for cl, _ in tr_data])
    Y_va_t = np.vstack([cl.mean(0) for cl, _ in va_data])
    V_tr = np.vstack([np.concatenate([(cl - cl.mean(0)).ravel(), rad]) for cl, rad in tr_data])
    V_va = np.vstack([np.concatenate([(cl - cl.mean(0)).ravel(), rad]) for cl, rad in va_data])

    V_mean = V_tr.mean(0)
    _, S, Vt = np.linalg.svd(V_tr - V_mean, full_matrices=False)
    eigs = (S**2) / max(len(V_tr) - 1, 1)
    cum = np.cumsum(eigs) / max(float(eigs.sum()), 1e-12)
    K = min(int(np.searchsorted(cum, 0.95) + 1), max(6, len(eigs) - 1))
    modes, lambdas = Vt[:K], eigs[:K]

    # LOO centerline+radius reconstruction error (mm)
    lidx = np.linspace(0, len(V_tr) - 1, min(len(V_tr), 40), dtype=int)
    loo_errs = []
    for i in lidx:
        keep = [j for j in range(len(V_tr)) if j != i]
        Vm_lo = V_tr[keep].mean(0)
        _, _, Vt_lo = np.linalg.svd(V_tr[keep] - Vm_lo, full_matrices=False)
        b_lo = Vt_lo[:K] @ (V_tr[i] - Vm_lo)
        vr = Vm_lo + b_lo @ Vt_lo[:K]
        cl_err = float(np.mean(np.linalg.norm((vr[:120] - V_tr[i, :120]).reshape(-1, 3), axis=1)) * 10.0)
        loo_errs.append(cl_err)

    b_tr = (V_tr - V_mean) @ modes.T
    b_va = (V_va - V_mean) @ modes.T
    Y_tr_full = np.hstack([Y_tr_t, b_tr])  # [t(3), b(K)]
    Y_va_full = np.hstack([Y_va_t, b_va])
    X_tr = np.vstack([ext_map[s] for s in tr_ids])
    X_va = np.vstack([ext_map[s] for s in va_ids])

    pr = fit_external_priors_with_val_cov(X_tr, Y_tr_full, X_va, Y_va_full)
    # Also save mean tube faces topology
    m_cl0 = V_mean[:120].reshape(40, 3)
    m_r0 = np.maximum(V_mean[120:], 0.2)
    tv0, tf0 = tube_mesh_from_cl_rad(m_cl0, m_r0, n_circ=12)

    np.savez_compressed(
        MOD_DIR / f"{org}.npz",
        model_type="vessel_centerline_radius",
        n_cl=np.asarray([40], np.int32),
        n_circ=np.asarray([12], np.int32),
        tmpl_f=tf0.astype(np.int32),
        v_mean=V_mean.astype(np.float64),
        modes=modes.astype(np.float64),
        lambdas=lambdas.astype(np.float64),
        **pr,
    )
    qa = {
        "organ": org,
        "model_type": "vessel_centerline_radius",
        "template_subject": "mean_tube",
        "n_train": len(tr_ids),
        "n_val": len(va_ids),
        "n_vertices": int(len(tv0)),
        "n_faces": int(len(tf0)),
        "n_modes_95": int(K),
        "explained_var_pct": float(cum[K - 1] * 100.0),
        "mean_rms_cm": float(np.sqrt(np.mean(m_cl0**2))),
        "corr_mean_sym_err_mm": 0.0,
        "corr_max_sym_err_mm": 0.0,
        "loo_pca_mean_err_mm": float(np.mean(loo_errs)),
        "loo_pca_std_err_mm": float(np.std(loo_errs)),
        "ext_prior_best_alpha": float(pr["best_alpha"]),
        "ext_prior_cov_gamma": float(pr["cov_gamma"]),
        "ext_prior_mean_abs_corr": float(pr["mean_abs_offdiag_corr"]),
        "val_pos_mae_mm": float(pr["val_pos_mae_mm"]),
        "elapsed_s": float(time.time() - t0),
    }
    (MOD_DIR / f"{org}_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(f"  DONE {org} (vessel): K={K} ({qa['explained_var_pct']:.1f}%), LOO_cl={qa['loo_pca_mean_err_mm']:.2f}mm, gamma={qa['ext_prior_cov_gamma']:.2f} [{qa['elapsed_s']:.1f}s]", flush=True)
    return qa


def main() -> None:
    t0 = time.time()
    MOD_DIR.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    org_splits = json.loads((CACHE_MO / "mo_organ_splits.json").read_text(encoding="utf-8"))
    ext_map = load_ext_map()
    qas = []
    for org in ALL_ORGANS:
        qa_p = MOD_DIR / f"{org}_qa.json"
        mod_p = MOD_DIR / f"{org}.npz"
        if qa_p.exists() and mod_p.exists():
            print(f"[SKIP] {org} model already cached.", flush=True)
            qas.append(json.loads(qa_p.read_text(encoding="utf-8")))
            continue
        tr_ids, va_ids = org_splits[org]["train"], org_splits[org]["val"]
        if org in VESSEL_ORGANS:
            qas.append(build_vessel_model(org, tr_ids, va_ids, ext_map))
        else:
            qas.append(build_solid_organ(org, tr_ids, va_ids, ext_map))
    pd.DataFrame(qas).to_csv(TABLES / "mo_models_qa.csv", index=False)
    print(f"\nStage 3 DONE: 10/10 models built in {(time.time()-t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
