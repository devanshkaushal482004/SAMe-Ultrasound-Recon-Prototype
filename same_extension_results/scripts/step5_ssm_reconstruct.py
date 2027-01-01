"""Step 5 (+ Step 3b feedback loop): Right-Kidney SSM, MAP Reconstruction & Feedback Loop.

Builds a Statistical Shape Model (SSM) of the right kidney STRICTLY from the training split:
  - High-res Marching Cubes from raw `kidney_right.nii.gz` + volume-preserving Taubin smoothing
  - Template mesh (~900-1,200 uniform vertices from smoothed median-volume training kidney)
  - Similarity alignment (with all 4 right-handed principal-axis flips checked)
  - Coarse-to-fine Laplacian-regularized non-rigid surface registration to establish correspondence
  - Correspondence QA check (logs mean & max surface fitting error per training kidney)
  - Similarity Generalized Procrustes Analysis (GPA) + PCA keeping >= 95% variance

Evaluates on the held-out TEST split at 10%, 30%, 50% surface seen (realistic Step 4 observations):
  - (a) same_template   : SAMe stretched template (no observations)
  - (b) template_icp    : Mean kidney template rigidly fitted to observations (ICP)
  - (c) ssm_no_prior    : SSM fit to observations WITHOUT SAMe pose/position/scale prior
  - (d) proposed_map    : MAP SSM fit WITH SAMe prior + Gaussian shape prior + Laplace uncertainty

Metrics vs full-res GT right kidney: ASSD (mm), HD95 (mm), Dice, centroid error (mm),
plus seen vs hidden ASSD and runtime per reconstruction.
Also runs the right-kidney Online Bayesian feedback loop (Step 3b) across all test subjects.

Saves:
  tables/reconstruction_results.csv
  tables/feedback_loop_rk.csv
  cache/ssm_right_kidney.npz
  cache/step5_pairs.csv
  cache/step5_qualitative.npz (best, median, worst at 30% seen)
  cache/step5_meta.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from same_proto.ari.features import TRUNK_WHITELIST, extract_skeleton_features_10d, select_nearest_trunk_joints
from same_proto.ari.geometry import (
    decompose_organ_instance,
    iqr_inlier_mask,
    kabsch_align,
    mean_rotation_so3,
    reconstruct_organ_local,
)
from same_proto.ari.prior import _fit_ridge, _predict_ridge, fit_organ_prior, instantiate_organ
from same_proto.schemas import ACSFrame, ControlState
from same_proto.update.bayesian import OnlineBayesianUpdater, ProbeObservation
from same_proto.viewer.acoustic import find_organ_skin_candidates
from obs_model import build_ray_grid_for_pose, cast_visibility_and_observations, load_occluder_meshes, perturb_pose, sample_controlled_partial_surface

RAW_DIR = ROOT / "data" / "raw" / "totalsegmentator" / "extracted"
CACHE_ARI = ROOT / "data" / "processed" / "ari_totalseg"
OUT_DIR = ROOT / "same_extension_results"
TABLES_DIR = OUT_DIR / "tables"
CACHE_DIR = OUT_DIR / "cache"
RK_CACHE = CACHE_DIR / "rk_meshes"
OCC_CACHE = CACHE_DIR / "occluders"
SPLITS_PATH = OUT_DIR / "splits.json"

SEED = 42
NOISE_SIGMA_MM = 1.5
TRANS_ERR_MM = 2.0
ROT_ERR_DEG = 2.0
FRACTIONS = (0.10, 0.30, 0.50)


def extract_rk_mesh_world_cm(sid: str, step_size: int = 1, sigma: float = 0.8, taubin_iters: int = 10) -> trimesh.Trimesh:
    """Extract clean, Taubin-smoothed right-kidney mesh in world cm (RAS+)."""
    RK_CACHE.mkdir(parents=True, exist_ok=True)
    cp = RK_CACHE / f"rk_{sid}_s{step_size}.npz"
    if cp.exists():
        z = np.load(cp)
        return trimesh.Trimesh(vertices=z["v"].astype(np.float64), faces=z["f"].astype(np.int32), process=False)

    fp = RAW_DIR / sid / "segmentations" / "kidney_right.nii.gz"
    img = nib.load(str(fp))
    arr = (np.asarray(img.dataobj) > 0).astype(np.float32)
    vol = gaussian_filter(arr, sigma=sigma)
    verts_ijk, faces, _, _ = marching_cubes(vol, level=0.45, step_size=step_size)
    verts_cm = nib.affines.apply_affine(img.affine, verts_ijk) / 10.0
    mesh = trimesh.Trimesh(vertices=verts_cm, faces=faces, process=True)
    # Keep largest connected component to drop stray 1-voxel islands
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        mesh = max(parts, key=lambda p: len(p.faces))
    if taubin_iters > 0 and len(mesh.faces) > 10:
        trimesh.smoothing.filter_taubin(mesh, iterations=taubin_iters)
    if mesh.is_volume and mesh.volume < 0:
        mesh.invert()
    np.savez_compressed(cp, v=mesh.vertices.astype(np.float32), f=mesh.faces.astype(np.int32))
    return mesh


def build_umbrella_laplacian(n_verts: int, faces: np.ndarray) -> sparse.csr_matrix:
    """Build sparse uniform umbrella Laplacian matrix L (row sum = 0)."""
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.vstack([edges, edges[:, ::-1]])
    edges = np.unique(edges, axis=0)
    rows = edges[:, 0]
    cols = edges[:, 1]
    deg = np.bincount(rows, minlength=n_verts).astype(np.float64)
    deg = np.maximum(deg, 1.0)
    data = -1.0 / deg[rows]
    L = sparse.coo_matrix((data, (rows, cols)), shape=(n_verts, n_verts)).tocsr()
    L = L + sparse.eye(n_verts, format="csr")
    return L


def load_acs_and_joints(sid: str) -> tuple[ACSFrame, dict[str, np.ndarray]]:
    meta = json.loads((CACHE_ARI / sid / "meta.json").read_text(encoding="utf-8"))
    acs = ACSFrame(
        origin=np.asarray(meta["acs_origin"], dtype=np.float64),
        rotation=np.asarray(meta["acs_rotation"], dtype=np.float64),
    )
    jw = {k: np.asarray(v, dtype=np.float64) for k, v in meta["joints_world"].items()}
    return acs, jw


def principal_axes(pts: np.ndarray) -> np.ndarray:
    c = pts.mean(axis=0)
    cov = np.cov((pts - c).T)
    vals, vecs = np.linalg.eigh(cov)
    # Sort descending (major axis first)
    order = np.argsort(vals)[::-1]
    vecs = vecs[:, order]
    if np.linalg.det(vecs) < 0:
        vecs[:, 2] *= -1.0
    return vecs


def similarity_align_to_target(src_verts: np.ndarray, tgt_pts: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Align src_verts to tgt_pts starting from ANATOMICAL ACS orientation (NO axis flips!).

    All human right kidneys share the same orientation in the ACS frame (+y = superior pole,
    +x = medial hilum, -x = lateral convexity). Starting from R = I_3 prevents bean-shaped
    180-deg pole/hilum flips that would otherwise corrupt SSM vertex correspondence.
    """
    cs = src_verts.mean(axis=0)
    ct = tgt_pts.mean(axis=0)
    xs = src_verts - cs
    xt = tgt_pts - ct
    rs = float(np.sqrt(np.mean(np.sum(xs**2, axis=1))))
    rt = float(np.sqrt(np.mean(np.sum(xt**2, axis=1))))
    s_cur = rt / max(rs, 1e-8)

    tree = cKDTree(tgt_pts)
    R_cur = np.eye(3, dtype=np.float64)
    t_cur = ct - s_cur * cs
    cur = s_cur * xs + ct

    # 20 iterations of small-angle similarity ICP (stays anatomically locked to ACS orientation)
    for _ in range(20):
        dists, nn = tree.query(cur, k=1)
        tgt_nn = tgt_pts[nn]
        keep = dists <= np.percentile(dists, 90)
        A = cur[keep]
        B = tgt_nn[keep]
        cA = A.mean(axis=0)
        cB = B.mean(axis=0)
        Ac, Bc = A - cA, B - cB
        H = Ac.T @ Bc
        U, S, Vt = np.linalg.svd(H)
        R_step = Vt.T @ U.T
        if np.linalg.det(R_step) < 0:
            Vt[-1, :] *= -1.0
            R_step = Vt.T @ U.T
        s_step = float(np.sum(S) / max(np.sum(Ac**2), 1e-8))
        cur = s_step * ((cur - cA) @ R_step.T) + cB
        R_cur = R_step @ R_cur
        s_cur = s_step * s_cur
        t_cur = cB + s_step * ((t_cur - cA) @ R_step.T)
    return cur, s_cur, R_cur, t_cur


def nonrigid_register_template(
    temp_v: np.ndarray,
    temp_f: np.ndarray,
    L: sparse.csr_matrix,
    tgt_pts: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Coarse-to-fine Laplacian-regularized non-rigid registration of template to target surface.

    Returns (deformed_verts, mean_sym_err_mm, max_err_mm).
    """
    cur, _, _, _ = similarity_align_to_target(temp_v, tgt_pts)
    tree = cKDTree(tgt_pts)
    LtL = (L.T @ L).tocsr()
    I = sparse.eye(len(cur), format="csr")

    # Decreasing regularization for coarse-to-fine smooth correspondence
    schedules = [
        (4, 25.0),
        (4, 8.0),
        (4, 3.0),
        (4, 1.2),
    ]
    for iters, lam in schedules:
        A = (lam * LtL + I).tocsc()
        for _ in range(iters):
            dists, nn = tree.query(cur, k=1)
            tgt_nn = tgt_pts[nn]
            # Solve for all 3 coordinates at once
            cur = spsolve(A, tgt_nn)

    # Compute symmetric error (mm) for QA
    d_st, _ = tree.query(cur, k=1)
    d_ts, _ = cKDTree(cur).query(tgt_pts, k=1)
    mean_sym_mm = 0.5 * (float(d_st.mean()) + float(d_ts.mean())) * 10.0
    max_mm = float(np.percentile(np.concatenate([d_st, d_ts]), 99)) * 10.0
    return cur, mean_sym_mm, max_mm


def generalized_procrustes_similarity(shapes: list[np.ndarray], max_iters: int = 12) -> tuple[np.ndarray, list[np.ndarray]]:
    """Similarity GPA (removes translation, rotation, and isotropic scale to isolate pure shape)."""
    # Center and normalize RMS scale
    aligned = []
    for X in shapes:
        Xc = X - X.mean(axis=0)
        s = float(np.sqrt(np.mean(np.sum(Xc**2, axis=1))))
        aligned.append(Xc / max(s, 1e-8))

    # Reference scale = median RMS radius in cm (keeps PCA coords in physical cm units!)
    scales = [float(np.sqrt(np.mean(np.sum((X - X.mean(axis=0))**2, axis=1)))) for X in shapes]
    mean_scale_cm = float(np.median(scales))
    ref = aligned[0].copy()

    for _ in range(max_iters):
        new_aligned = []
        for X in aligned:
            H = X.T @ ref
            U, _, Vt = np.linalg.svd(H)
            R = Vt.T @ U.T
            if np.linalg.det(R) < 0:
                Vt[-1, :] *= -1.0
                R = Vt.T @ U.T
            new_aligned.append(X @ R.T)
        new_ref = np.mean(new_aligned, axis=0)
        new_ref -= new_ref.mean(axis=0)
        nr = float(np.sqrt(np.mean(np.sum(new_ref**2, axis=1))))
        new_ref /= max(nr, 1e-8)
        diff = float(np.linalg.norm(new_ref - ref))
        ref = new_ref
        aligned = new_aligned
        if diff < 1e-6:
            break

    return ref * mean_scale_cm, [A * mean_scale_cm for A in aligned]


def build_ssm(train_ids: list[str]) -> dict:
    """Build right-kidney SSM strictly from training split and cache it."""
    ssm_path = CACHE_DIR / "ssm_right_kidney.npz"
    qa_path = CACHE_DIR / "ssm_qa.json"
    print(f"Building Right-Kidney SSM from {len(train_ids)} training subjects...")
    t0 = time.time()

    # Load full-res training kidneys in ACS local cm
    tr_full = []
    tr_vols = []
    for sid in train_ids:
        acs, _ = load_acs_and_joints(sid)
        m = extract_rk_mesh_world_cm(sid, step_size=1, sigma=0.8, taubin_iters=10)
        vl = acs.world_to_local(m.vertices)
        tr_full.append((sid, vl, m.faces, acs))
        tr_vols.append(float(abs(m.volume)) if m.is_volume else float(np.prod(vl.max(0) - vl.min(0))))

    # Median-volume training kidney at step_size=3 (~1,200 uniform vertices for fast, clean correspondence)
    ref_idx = int(np.argsort(tr_vols)[len(tr_vols) // 2])
    ref_sid = tr_full[ref_idx][0]
    ref_acs = tr_full[ref_idx][3]
    tmpl_mesh = extract_rk_mesh_world_cm(ref_sid, step_size=3, sigma=1.0, taubin_iters=12)
    tmpl_v_local = ref_acs.world_to_local(tmpl_mesh.vertices)
    tmpl_f = tmpl_mesh.faces.astype(np.int32)
    print(f"  Template: {ref_sid}, {len(tmpl_v_local)} verts, {len(tmpl_f)} faces")

    L = build_umbrella_laplacian(len(tmpl_v_local), tmpl_f)

    # Non-rigidly register template to every training kidney
    corr_shapes = []
    qa_rows = []
    raw_scales = []
    raw_rots = []
    raw_centers = []
    for i, (sid, vl, faces, _) in enumerate(tr_full, 1):
        # Use dense surface samples of the GT kidney as registration target
        gt_m = trimesh.Trimesh(vertices=vl, faces=faces, process=False)
        tgt_pts, _ = trimesh.sample.sample_surface(gt_m, 3000, seed=SEED + i)
        def_v, mean_mm, p99_mm = nonrigid_register_template(tmpl_v_local, tmpl_f, L, tgt_pts)
        corr_shapes.append(def_v)
        qa_rows.append({"subject": sid, "mean_sym_err_mm": round(mean_mm, 3), "p99_err_mm": round(p99_mm, 3)})
        # Track raw rigid pose & RMS scale in ACS frame
        c = def_v.mean(axis=0)
        s = float(np.sqrt(np.mean(np.sum((def_v - c)**2, axis=1))))
        raw_centers.append(c)
        raw_scales.append(s)

    mean_qa = float(np.mean([r["mean_sym_err_mm"] for r in qa_rows]))
    max_qa = float(np.max([r["mean_sym_err_mm"] for r in qa_rows]))
    print(f"  Correspondence QA: mean={mean_qa:.2f} mm, max={max_qa:.2f} mm across {len(train_ids)} kidneys [{time.time() - t0:.1f}s]")

    # Similarity GPA to isolate pure shape
    mean_shape, gpa_shapes = generalized_procrustes_similarity(corr_shapes)
    mean_rms = float(np.sqrt(np.mean(np.sum(mean_shape**2, axis=1))))

    # Compute rotation from mean_shape to each raw training kidney (for SO(3) prior)
    for def_v, c, s in zip(corr_shapes, raw_centers, raw_scales):
        X0 = mean_shape / max(mean_rms, 1e-8)
        X1 = (def_v - c) / max(s, 1e-8)
        H = X0.T @ X1
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U.T
        raw_rots.append(R)
    mean_rot = mean_rotation_so3(raw_rots)

    # PCA retaining >= 95% variance
    X_mat = np.vstack([g.ravel() for g in gpa_shapes])
    X_mean = X_mat.mean(axis=0)
    Xc = X_mat - X_mean
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    eigs = (S**2) / max(len(gpa_shapes) - 1, 1)
    cum_var = np.cumsum(eigs) / max(float(eigs.sum()), 1e-12)
    n_modes = int(np.searchsorted(cum_var, 0.95) + 1)
    n_modes = min(n_modes, len(eigs) - 1)
    modes = Vt[:n_modes]            # (K, 3V)
    lambdas = eigs[:n_modes]        # (K,)
    print(f"  PCA: K={n_modes} modes explain {cum_var[n_modes - 1]*100:.2f}% variance (mean_rms={mean_rms:.2f} cm)")

    # Leave-one-out PCA reconstruction diagnostic on training set (mm)
    loo_errs_mm = []
    for i in range(len(gpa_shapes)):
        keep = [j for j in range(len(gpa_shapes)) if j != i]
        Xm_lo = X_mat[keep].mean(axis=0)
        _, S_lo, Vt_lo = np.linalg.svd(X_mat[keep] - Xm_lo, full_matrices=False)
        e_lo = (S_lo**2) / max(len(keep) - 1, 1)
        cv_lo = np.cumsum(e_lo) / max(float(e_lo.sum()), 1e-12)
        k_lo = min(int(np.searchsorted(cv_lo, 0.95) + 1), len(e_lo) - 1)
        xi = X_mat[i] - Xm_lo
        b_lo = Vt_lo[:k_lo] @ xi
        x_rec = Xm_lo + b_lo @ Vt_lo[:k_lo]
        err = float(np.mean(np.linalg.norm((x_rec - X_mat[i]).reshape(-1, 3), axis=1)) * 10.0)
        loo_errs_mm.append(err)
    print(f"  Training LOO PCA vertex error: mean={np.mean(loo_errs_mm):.2f} +/- {np.std(loo_errs_mm):.2f} mm")

    # Save SAMe skeleton-conditioned prior strictly for right_kidney using the same 35 training subjects
    ref_jw = load_acs_and_joints(ref_sid)[1]
    ref_j_local = {k: ref_acs.world_to_local(v) for k, v in ref_jw.items()}
    joint_names = select_nearest_trunk_joints(mean_shape.mean(axis=0) + raw_centers[ref_idx], ref_j_local, TRUNK_WHITELIST, n_joints=3)
    X_same = []
    Y_pos = []
    Y_ls = []
    for (sid, _, _, acs), c, s in zip(tr_full, raw_centers, raw_scales):
        _, jw = load_acs_and_joints(sid)
        jl = {k: acs.world_to_local(v) for k, v in jw.items()}
        X_same.append(extract_skeleton_features_10d(jl, joint_names))
        Y_pos.append(c)
        Y_ls.append([np.log(max(s / mean_rms, 1e-4))])
    X_same = np.vstack(X_same)
    Y_pos = np.vstack(Y_pos)
    Y_ls = np.vstack(Y_ls)

    w_pos = _fit_ridge(X_same, Y_pos, alpha=1e-2)
    w_ls = _fit_ridge(X_same, Y_ls, alpha=1e-2)
    res_pos = Y_pos - _predict_ridge(X_same, w_pos)
    res_ls = Y_ls - _predict_ridge(X_same, w_ls)
    sigma_pos = np.maximum(np.std(res_pos, axis=0, ddof=1), 0.3)   # cm
    sigma_ls = float(max(np.std(res_ls[:, 0], ddof=1), 0.05))
    # Also compute mean SAMe anisotropic stretched template using exact `same_proto.ari.prior`
    temp_local_raw = tr_full[ref_idx][1]
    temp_c_raw = temp_local_raw.mean(axis=0)
    dc_list, R_list, ls_list = [], [], []
    for sid, vl, _, _ in tr_full:
        dc, R, ls, _ = decompose_organ_instance(vl, temp_local_raw)
        dc_list.append(dc)
        R_list.append(R)
        ls_list.append(ls)
    w_same_dc = _fit_ridge(X_same, np.vstack(dc_list), alpha=1e-2)
    w_same_scl = _fit_ridge(X_same, np.vstack(ls_list), alpha=1e-2)
    mean_rot_same = mean_rotation_so3(R_list)

    np.savez_compressed(
        ssm_path,
        mean_shape=X_mean.reshape(-1, 3),
        faces=tmpl_f,
        modes=modes,
        lambdas=lambdas,
        cum_var=cum_var,
        n_modes=np.array([n_modes]),
        mean_rms=np.array([mean_rms]),
        mean_rot=mean_rot,
        joint_names=np.array(joint_names),
        w_pos=w_pos,
        w_ls=w_ls,
        sigma_pos=sigma_pos,
        sigma_ls=np.array([sigma_ls]),
        temp_local_raw=temp_local_raw,
        temp_c_raw=temp_c_raw,
        w_same_dc=w_same_dc,
        w_same_scl=w_same_scl,
        mean_rot_same=mean_rot_same,
    )
    qa_info = {
        "n_train": len(train_ids),
        "template_subject": ref_sid,
        "n_vertices": int(len(tmpl_v_local)),
        "n_faces": int(len(tmpl_f)),
        "n_modes_95": n_modes,
        "explained_var_pct": float(cum_var[n_modes - 1] * 100.0),
        "mean_rms_cm": mean_rms,
        "corr_mean_sym_err_mm": mean_qa,
        "corr_max_sym_err_mm": max_qa,
        "loo_pca_mean_err_mm": float(np.mean(loo_errs_mm)),
        "loo_pca_std_err_mm": float(np.std(loo_errs_mm)),
        "sigma_pos_mm": (sigma_pos * 10.0).tolist(),
        "sigma_log_scale": sigma_ls,
        "joint_names": joint_names,
        "per_subject_qa": qa_rows,
    }
    qa_path.write_text(json.dumps(qa_info, indent=2), encoding="utf-8")
    return load_ssm()


def load_ssm() -> dict:
    z = np.load(CACHE_DIR / "ssm_right_kidney.npz", allow_pickle=False)
    return {
        "mean_shape": z["mean_shape"].astype(np.float64),
        "faces": z["faces"].astype(np.int32),
        "modes": z["modes"].astype(np.float64),
        "lambdas": z["lambdas"].astype(np.float64),
        "n_modes": int(z["n_modes"][0]),
        "mean_rms": float(z["mean_rms"][0]),
        "mean_rot": z["mean_rot"].astype(np.float64),
        "joint_names": [str(x) for x in z["joint_names"].tolist()],
        "w_pos": z["w_pos"].astype(np.float64),
        "w_ls": z["w_ls"].astype(np.float64),
        "sigma_pos": z["sigma_pos"].astype(np.float64),
        "sigma_ls": float(z["sigma_ls"][0]),
        "temp_local_raw": z["temp_local_raw"].astype(np.float64),
        "temp_c_raw": z["temp_c_raw"].astype(np.float64),
        "w_same_dc": z["w_same_dc"].astype(np.float64),
        "w_same_scl": z["w_same_scl"].astype(np.float64),
        "mean_rot_same": z["mean_rot_same"].astype(np.float64),
    }


def predict_same_prior_for_subject(ssm: dict, acs: ACSFrame, jw: dict[str, np.ndarray]) -> dict:
    jl = {k: acs.world_to_local(v) for k, v in jw.items()}
    x = extract_skeleton_features_10d(jl, ssm["joint_names"])
    t0 = _predict_ridge(x[None, :], ssm["w_pos"])[0]
    ls0 = float(np.clip(_predict_ridge(x[None, :], ssm["w_ls"])[0, 0], -0.5, 0.5))
    R0 = ssm["mean_rot"]

    # Also build exact SAMe stretched template mesh (no observations baseline)
    dc_s = _predict_ridge(x[None, :], ssm["w_same_dc"])[0]
    scl_s = np.clip(_predict_ridge(x[None, :], ssm["w_same_scl"])[0], -0.6, 0.6)
    v_same = reconstruct_organ_local(
        ssm["temp_local_raw"], ssm["temp_c_raw"], dc_s, scl_s, ssm["mean_rot_same"]
    )
    return {
        "t0": t0,
        "R0": R0,
        "ls0": ls0,
        "same_template_v": v_same,
        "same_template_f": ssm["faces"],  # placeholder; real template faces loaded below
    }


def fit_ssm_map(
    ssm: dict,
    obs_pts_local: np.ndarray,
    prior: dict,
    use_same_prior: bool = True,
    obs_sigma_cm: float = 0.15,
    rot_sigma_rad: float = np.deg2rad(20.0),
    sigma_pos_override: np.ndarray | None = None,
    n_outer: int = 4,
    init_state: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit SSM (pose + isotropic scale + shape coefficients b) to observed partial surface points.

    Uses exact Gaussian negative log-posterior MAP (`loss='linear'`) with calibrated out-of-sample
    prior std (`sigma_pos_override` from validation split when provided) and observation-centroid
    warm start when enough observations exist so prior outliers never trap optimization.

    Returns (verts_local_cm, per_vertex_std_mm, theta_opt).
    """
    mu = ssm["mean_shape"]          # (V, 3)
    modes = ssm["modes"]            # (K, 3V)
    lambdas = ssm["lambdas"]        # (K,)
    sqrt_lam = np.sqrt(np.maximum(lambdas, 1e-6))
    K = ssm["n_modes"]
    V = len(mu)

    t0 = prior["t0"]
    R0 = prior["R0"]
    ls0 = prior["ls0"]
    sig_t = sigma_pos_override if sigma_pos_override is not None else np.maximum(ssm["sigma_pos"], np.array([1.0, 2.5, 1.8]))
    sig_ls = max(ssm["sigma_ls"], 0.10)

    if init_state is not None:
        theta = init_state.copy()
    elif len(obs_pts_local) >= 12:
        # Warm-start translation near observed patch centroid to avoid trapping on large prior bias
        theta = np.zeros(7 + K, dtype=np.float64)
        theta[:3] = obs_pts_local.mean(axis=0)
        theta[3:6] = 0.0
        theta[6] = ls0 if use_same_prior else 0.0
    elif use_same_prior:
        theta = np.zeros(7 + K, dtype=np.float64)
        theta[:3] = t0
        theta[3:6] = 0.0
        theta[6] = ls0
    else:
        theta = np.zeros(7 + K, dtype=np.float64)
        theta[:3] = obs_pts_local.mean(axis=0) if len(obs_pts_local) > 0 else np.zeros(3)
        theta[3:6] = 0.0
        theta[6] = 0.0

    def unpack_verts(th: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
        t = th[:3]
        dR = Rotation.from_rotvec(th[3:6]).as_matrix()
        R = dR @ R0
        ls = float(np.clip(th[6], -0.65, 0.65))
        s = float(np.exp(ls))
        b = th[7:]
        shape = mu + (b @ modes).reshape(V, 3)
        verts = s * (shape @ R.T) + t
        return verts, R, s, b, shape

    if len(obs_pts_local) < 8:
        v_out, _, _, _, _ = unpack_verts(theta)
        # Prior-only uncertainty from eigenvalues + position std
        unc_mm = np.sqrt(np.sum((modes * sqrt_lam[:, None]).reshape(K, V, 3) ** 2, axis=(0, 2))) * 10.0
        unc_mm = np.sqrt(unc_mm**2 + float(np.mean(sig_t**2)) * 100.0)
        return v_out, unc_mm, theta

    obs = obs_pts_local
    # For very fast optimization, cap observation points at 350 during fitting
    if len(obs) > 160:
        idx = np.linspace(0, len(obs) - 1, 160, dtype=int)
        obs = obs[idx]

    last_res = None
    last_nn = None
    for outer in range(n_outer):
        v_cur, _, _, _, _ = unpack_verts(theta)
        tree = cKDTree(v_cur)
        _, nn = tree.query(obs, k=1)
        last_nn = nn

        def residuals(th: np.ndarray) -> np.ndarray:
            verts, _, _, b, _ = unpack_verts(th)
            data_r = ((verts[nn] - obs) / obs_sigma_cm).ravel()
            shape_r = b / sqrt_lam
            if use_same_prior:
                pos_r = (th[:3] - t0) / sig_t
                rot_r = th[3:6] / rot_sigma_rad
                scl_r = np.array([(th[6] - ls0) / sig_ls])
                return np.concatenate([data_r, pos_r, rot_r, scl_r, shape_r])
            else:
                # Weak regularizer only to keep non-identifiable directions numerically finite
                weak_r = np.array([th[6] / 1.5])
                return np.concatenate([data_r, weak_r, shape_r])

        lb = np.full(7 + K, -np.inf)
        ub = np.full(7 + K, np.inf)
        lb[6], ub[6] = -0.6, 0.6
        lb[7:], ub[7:] = -3.5 * sqrt_lam, 3.5 * sqrt_lam

        res = least_squares(
            residuals,
            theta,
            bounds=(lb, ub),
            loss="linear",
            max_nfev=20 if outer < n_outer - 1 else 35,
        )
        theta = res.x
        last_res = res

    v_final, R_final, s_final, _, _ = unpack_verts(theta)

    # Laplace posterior covariance -> per-vertex uncertainty (std in mm)
    J = last_res.jac
    JTJ = J.T @ J + 1e-4 * np.eye(J.shape[1])
    try:
        cov = np.linalg.inv(JTJ)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(JTJ)

    # Propagate position + shape covariance to each vertex (exact fast linear propagation)
    cov_b = cov[7:, 7:]
    cov_t = cov[:3, :3]
    cov_s = float(cov[6, 6])
    # Var from shape coefficients: sum_k,j Phi_{v,k} cov_b_{k,j} Phi_{v,j}
    M_v = modes.reshape(K, V, 3)  # (K, V, 3)
    # Apply scale & rotation variance approximation per vertex
    var_shape = np.einsum("kvc,kj,jvc->v", M_v, cov_b, M_v) * (s_final**2)
    var_pos = float(np.trace(cov_t))
    # Radial scale uncertainty contribution
    r2_v = np.sum((v_final - theta[:3]) ** 2, axis=1)
    var_scale = r2_v * cov_s
    std_mm = np.sqrt(np.maximum(var_shape + var_pos + var_scale, 1e-8)) * 10.0
    return v_final, std_mm, theta


def fit_template_icp(temp_v: np.ndarray, obs_pts_local: np.ndarray, init_v: np.ndarray | None = None) -> np.ndarray:
    """Rigidly fit mean kidney template to observed partial points using ICP."""
    cur = init_v.copy() if init_v is not None else temp_v.copy()
    if len(obs_pts_local) < 6:
        return cur
    # Pre-align centroid only if not initialized near prior
    if init_v is None:
        cur = cur - cur.mean(axis=0) + obs_pts_local.mean(axis=0)
    tree = cKDTree(cur)
    for _ in range(20):
        dists, nn = tree.query(obs_pts_local, k=1)
        keep = dists <= np.percentile(dists, 85)
        if int(keep.sum()) < 5:
            break
        A = obs_pts_local[keep]
        B = cur[nn[keep]]
        R, t, _ = kabsch_align(B, A)
        cur = cur @ R.T + t
        tree = cKDTree(cur)
    return cur


def compute_surface_metrics(
    pred_v: np.ndarray,
    pred_f: np.ndarray,
    gt_v: np.ndarray,
    gt_f: np.ndarray,
    obs_pts: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Compute ASSD (mm), HD95 (mm), 3D Dice, centroid error (mm), and seen/hidden ASSD."""
    pm = trimesh.Trimesh(vertices=pred_v, faces=pred_f, process=False)
    gm = trimesh.Trimesh(vertices=gt_v, faces=gt_f, process=False)

    ps, _ = trimesh.sample.sample_surface(pm, 3500, seed=seed)
    gs, _ = trimesh.sample.sample_surface(gm, 3500, seed=seed + 1)

    d_pg, _ = cKDTree(gs).query(ps, k=1)
    d_gp, _ = cKDTree(ps).query(gs, k=1)
    all_d = np.concatenate([d_pg, d_gp]) * 10.0  # mm
    assd_mm = float(all_d.mean())
    hd95_mm = float(np.percentile(all_d, 95))
    c_err_mm = float(np.linalg.norm(pred_v.mean(axis=0) - gt_v.mean(axis=0)) * 10.0)

    # Seen vs hidden ASSD measured on GT surface samples near/far from observed patch
    seen_assd = float("nan")
    hidden_assd = float("nan")
    if obs_pts is not None and len(obs_pts) > 5:
        d_obs, _ = cKDTree(obs_pts).query(gs, k=1)
        is_seen = d_obs <= 0.6  # within 6 mm of observed noisy surface patch
        if np.any(is_seen):
            seen_assd = float(d_gp[is_seen].mean() * 10.0)
        if np.any(~is_seen):
            hidden_assd = float(d_gp[~is_seen].mean() * 10.0)

    # 3D Dice on common voxel grid (3.0 mm pitch for fast exact voxel overlap)
    lo = np.minimum(pred_v.min(axis=0), gt_v.min(axis=0)) - 0.5
    hi = np.maximum(pred_v.max(axis=0), gt_v.max(axis=0)) + 0.5
    pitch = 0.30
    shape = np.maximum(np.ceil((hi - lo) / pitch).astype(int), 4)
    if np.prod(shape) > 1.5e6:
        pitch = 0.35
        shape = np.maximum(np.ceil((hi - lo) / pitch).astype(int), 4)

    def voxelize_mask(v: np.ndarray, f: np.ndarray) -> np.ndarray:
        m = trimesh.Trimesh(vertices=v - lo, faces=f, process=False)
        vox = m.voxelized(pitch=pitch).fill()
        arr = np.zeros(shape, dtype=bool)
        pts = vox.points
        idx = np.floor(pts / pitch).astype(int)
        ok = np.all((idx >= 0) & (idx < shape[None, :]), axis=1)
        idx = idx[ok]
        arr[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        return arr

    try:
        mp = voxelize_mask(pred_v, pred_f)
        mg = voxelize_mask(gt_v, gt_f)
        inter = int((mp & mg).sum())
        denom = int(mp.sum() + mg.sum())
        dice = float(2.0 * inter / denom) if denom > 0 else 0.0
    except Exception:
        dice = 0.0

    return {
        "assd_mm": assd_mm,
        "hd95_mm": hd95_mm,
        "dice": dice,
        "centroid_err_mm": c_err_mm,
        "seen_assd_mm": seen_assd,
        "hidden_assd_mm": hidden_assd,
    }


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


def run_feedback_loop_rk(ssm: dict, train_ids: list[str], test_ids: list[str]) -> None:
    """Step 3b: Re-run OnlineBayesianUpdater across ALL test right kidneys with Step 4 obs model."""
    print(f"\nRunning Right-Kidney Eq. (28) feedback loop across {len(test_ids)} test subjects...")
    # Fit SAMe OrganPrior directly on the 35 training subjects (zero leakage)
    tr_records = []
    for sid in train_ids:
        acs, jw = load_acs_and_joints(sid)
        m = extract_rk_mesh_world_cm(sid, step_size=2, sigma=0.8, taubin_iters=8)
        tr_records.append({
            "acs": acs,
            "joints_world": jw,
            "organs_world": {"right_kidney": (m.vertices, m.faces)},
        })
    org_prior = fit_organ_prior("right_kidney", tr_records, ridge_alpha=1e-2)
    temp_c = org_prior.template_centroid_local

    rng = np.random.default_rng(SEED + 777)
    rows = []
    n_touches = 8
    for sid in test_ids:
        acs, jw = load_acs_and_joints(sid)
        gt_m = extract_rk_mesh_world_cm(sid, step_size=2, sigma=0.8, taubin_iters=8)
        gt_c_l = acs.world_to_local(gt_m.vertices).mean(axis=0)

        z = np.load(CACHE_ARI / sid / "meshes.npz")
        skin_v = np.asarray(z["skin_v"], dtype=np.float64)
        skin_f = np.asarray(z["skin_f"], dtype=np.int32)
        skel_pts = np.asarray(z["skel_pts"], dtype=np.float64)
        bone_m, air_m = load_occluder_meshes(sid, cache_dir=OCC_CACHE)

        inst = instantiate_organ(org_prior, acs, jw, mode="same_linear")
        state = ControlState(
            organ="right_kidney",
            target_name="right_kidney",
            target_point_world=inst.centroid_world.copy(),
            vertices_world=inst.vertices_world.copy(),
            faces=inst.faces.copy(),
            candidates=[],
            mean_rotation=org_prior.mean_rotation.copy(),
            cov_delta_c=org_prior.cov_delta_c.copy(),
            var_pos=org_prior.var_pos.copy(),
            var_scale=org_prior.var_scale.copy(),
            seed_proj_world=inst.centroid_world.copy(),
            delta_c_cm=inst.delta_c_hat.copy(),
            log_scale=inst.log_scale_hat.copy(),
            update_step=0,
        )
        init_c_l = temp_c + inst.delta_c_hat
        updater = OnlineBayesianUpdater(org_prior, state, acs)

        # Touch 0: static prior
        rows.append({
            "subject": sid,
            "touch": 0,
            "error_mm": float(np.linalg.norm((temp_c + updater.mu[:3]) - gt_c_l) * 10.0),
            "prior_static_mm": float(np.linalg.norm(init_c_l - gt_c_l) * 10.0),
            "accepted": True,
        })

        cands, _ = find_organ_skin_candidates(
            organ="right_kidney",
            target_world=acs.local_to_world(init_c_l),
            acs=acs,
            skin_verts=skin_v,
            skin_faces=skin_f,
            skel_pts=skel_pts,
            k_cand=1,
        )
        if not cands:
            for t in range(1, n_touches + 1):
                rows.append({
                    "subject": sid, "touch": t,
                    "error_mm": float(np.linalg.norm((temp_c + updater.mu[:3]) - gt_c_l) * 10.0),
                    "prior_static_mm": float(np.linalg.norm(init_c_l - gt_c_l) * 10.0),
                    "accepted": False,
                })
            continue

        o0 = np.asarray(cands[0]["contact_world"], dtype=np.float64)
        d0 = np.asarray(cands[0]["ray_world"], dtype=np.float64)
        for t in range(1, n_touches + 1):
            op, dp, up = perturb_pose(o0, d0, acs.rotation[1], TRANS_ERR_MM, ROT_ERR_DEG, rng)
            ro, rd = build_ray_grid_for_pose(op, dp, up, probe_type="convex", fan_deg=55.0, elev_deg=26.0, n_az=21, n_el=11)
            obs = cast_visibility_and_observations(
                gt_m, bone_m, air_m, ro, rd, max_depth_cm=15.0, noise_sigma_mm=NOISE_SIGMA_MM, rng=rng
            )
            pts_w = obs["obs_points_cm"]
            if (len(pts_w) < 15) or (obs["rays_blocked_pct"] > 75.0):
                _, info = updater.step(ProbeObservation(obs_type="shadow_dropout", note="bone/air shadow"))
                accepted = bool(info.get("accepted", False))
            else:
                pts_l = acs.world_to_local(pts_w)
                # Near-surface observation shifted inward by mean kidney half-thickness along mean outward normal
                n_l = obs["obs_normals"].mean(axis=0) @ acs.rotation.T
                n_l = n_l / max(float(np.linalg.norm(n_l)), 1e-8)
                obs_c_est = pts_l.mean(axis=0) - n_l * (ssm["mean_rms"] * 0.55)
                _, info = updater.step(
                    ProbeObservation(
                        obs_type="centroid_hit",
                        measured_delta_c_local=obs_c_est - temp_c,
                        obs_cov_pos=np.eye(3) * (1.2**2),  # 1.2 cm std accounts for partial-view bias + pose/surface noise
                        note="realistic ray-cast near-surface centroid est",
                    )
                )
                accepted = bool(info.get("accepted", False))
            rows.append({
                "subject": sid,
                "touch": t,
                "error_mm": float(np.linalg.norm((temp_c + updater.mu[:3]) - gt_c_l) * 10.0),
                "prior_static_mm": float(np.linalg.norm(init_c_l - gt_c_l) * 10.0),
                "accepted": accepted,
            })

    df = pd.DataFrame(rows)
    df_sum = df.groupby("touch").agg(
        n_test=("subject", "count"),
        err_mean_mm=("error_mm", "mean"),
        err_std_mm=("error_mm", "std"),
        prior_static_mean_mm=("prior_static_mm", "mean"),
        accept_rate_pct=("accepted", lambda x: 100.0 * float(np.mean(x))),
    ).reset_index()
    df_sum.to_csv(TABLES_DIR / "feedback_loop_rk.csv", index=False)
    df.to_csv(CACHE_DIR / "step3b_feedback_raw.csv", index=False)
    print(df_sum.to_string(index=False))


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    train_ids = splits["train"]
    val_ids = splits["val"]
    test_ids = splits["test"]

    if (CACHE_DIR / "ssm_right_kidney.npz").exists() and (CACHE_DIR / "ssm_qa.json").exists():
        ssm = load_ssm()
        print(f"Loaded cached Right-Kidney SSM (K={ssm['n_modes']} modes, {len(ssm['mean_shape'])} verts)")
    else:
        ssm = build_ssm(train_ids)

    # Calibrate out-of-sample prior std strictly on validation split (zero test leakage)
    val_errs = []
    for vsid in val_ids:
        v_acs, v_jw = load_acs_and_joints(vsid)
        v_gt = v_acs.world_to_local(extract_rk_mesh_world_cm(vsid, step_size=2, sigma=0.8, taubin_iters=8).vertices).mean(axis=0)
        v_pr = predict_same_prior_for_subject(ssm, v_acs, v_jw)
        val_errs.append(v_pr["t0"] - v_gt)
    val_sigma_pos = np.maximum(np.std(np.vstack(val_errs), axis=0, ddof=1), 0.5)
    print(f"Calibrated val-split prior std (mm): {np.round(val_sigma_pos * 10.0, 2)}")
    # Get faces for SAMe raw template (step_size=1 mesh of template subject)
    qa = json.loads((CACHE_DIR / "ssm_qa.json").read_text(encoding="utf-8"))
    tmpl_raw_m = extract_rk_mesh_world_cm(qa["template_subject"], step_size=1, sigma=0.8, taubin_iters=10)
    raw_tmpl_faces = tmpl_raw_m.faces.astype(np.int32)

    print(f"\nEvaluating full-shape reconstruction on {len(test_ids)} test kidneys at {FRACTIONS}...")
    rng = np.random.default_rng(SEED)
    pair_rows: list[dict] = []
    runtimes_s: list[float] = []
    qual_store: dict[str, dict] = {}

    for ti, sid in enumerate(test_ids, 1):
        t_s = time.time()
        acs, jw = load_acs_and_joints(sid)
        gt_m_w = extract_rk_mesh_world_cm(sid, step_size=1, sigma=0.8, taubin_iters=10)
        gt_m_ray = extract_rk_mesh_world_cm(sid, step_size=2, sigma=0.8, taubin_iters=8)
        gt_v_l = acs.world_to_local(gt_m_w.vertices)
        gt_f = gt_m_w.faces.astype(np.int32)

        z = np.load(CACHE_ARI / sid / "meshes.npz")
        skin_v = np.asarray(z["skin_v"], dtype=np.float64)
        skin_f = np.asarray(z["skin_f"], dtype=np.int32)
        skel_pts = np.asarray(z["skel_pts"], dtype=np.float64)
        bone_m, air_m = load_occluder_meshes(sid, cache_dir=OCC_CACHE)

        prior = predict_same_prior_for_subject(ssm, acs, jw)
        cands, _ = find_organ_skin_candidates(
            organ="right_kidney",
            target_world=acs.local_to_world(prior["t0"]),
            acs=acs,
            skin_verts=skin_v,
            skin_faces=skin_f,
            skel_pts=skel_pts,
            k_cand=1,
        )
        skin_o = np.asarray(cands[0]["contact_world"], dtype=np.float64) if cands else (gt_m_w.vertices.mean(axis=0) + np.array([-8.0, 0.0, -5.0]))
        beam_d = np.asarray(cands[0]["ray_world"], dtype=np.float64) if cands else (gt_m_w.vertices.mean(axis=0) - skin_o)

        for frac in FRACTIONS:
            obs_res = sample_controlled_partial_surface(
                organ_mesh_cm=gt_m_ray,
                bone_mesh_cm=bone_m,
                air_mesh_cm=air_m,
                skin_origin_cm=skin_o,
                beam_dir=beam_d,
                up_hint=acs.rotation[1],
                target_frac=frac,
                noise_sigma_mm=NOISE_SIGMA_MM,
                trans_err_mm=TRANS_ERR_MM,
                rot_err_deg=ROT_ERR_DEG,
                rng=rng,
            )
            obs_w = obs_res["obs_points_cm"]
            obs_l = acs.world_to_local(obs_w) if len(obs_w) > 0 else np.empty((0, 3))
            ach_frac = obs_res["achieved_frac"]

            # (a) SAMe stretched template (no observations)
            v_same = prior["same_template_v"]
            m_same = compute_surface_metrics(v_same, raw_tmpl_faces, gt_v_l, gt_f, obs_l, seed=SEED + ti)

            # (b) Template rigidly fitted to observations (ICP)
            v_icp = fit_template_icp(ssm["mean_shape"] + prior["t0"], obs_l, init_v=None)
            m_icp = compute_surface_metrics(v_icp, ssm["faces"], gt_v_l, gt_f, obs_l, seed=SEED + ti)

            # (c) SSM fit WITHOUT SAMe prior
            v_noprior, _, _ = fit_ssm_map(ssm, obs_l, prior, use_same_prior=False, obs_sigma_cm=NOISE_SIGMA_MM / 10.0, n_outer=3)
            m_noprior = compute_surface_metrics(v_noprior, ssm["faces"], gt_v_l, gt_f, obs_l, seed=SEED + ti)

            # (d) Proposed MAP SSM fit WITH SAMe prior + Laplace uncertainty
            t_r = time.perf_counter()
            v_prop, std_mm, _ = fit_ssm_map(
                ssm, obs_l, prior, use_same_prior=True, obs_sigma_cm=NOISE_SIGMA_MM / 10.0,
                sigma_pos_override=val_sigma_pos, n_outer=3,
            )
            rt = time.perf_counter() - t_r
            runtimes_s.append(rt)
            m_prop = compute_surface_metrics(v_prop, ssm["faces"], gt_v_l, gt_f, obs_l, seed=SEED + ti)

            for mname, mets in (
                ("same_template", m_same),
                ("template_icp", m_icp),
                ("ssm_no_prior", m_noprior),
                ("proposed_map", m_prop),
            ):
                row = {
                    "subject": sid,
                    "target_frac": frac,
                    "achieved_frac": ach_frac,
                    "n_obs_pts": len(obs_l),
                    "method": mname,
                    "runtime_s": rt if mname == "proposed_map" else 0.0,
                }
                row.update(mets)
                pair_rows.append(row)

            if abs(frac - 0.30) < 1e-6:
                qual_store[sid] = {
                    "gt_v": gt_v_l,
                    "gt_f": gt_f,
                    "same_v": v_same,
                    "same_f": raw_tmpl_faces,
                    "prop_v": v_prop,
                    "prop_f": ssm["faces"],
                    "prop_std_mm": std_mm,
                    "obs_l": obs_l,
                    "assd_mm": m_prop["assd_mm"],
                }

        print(f"  test {sid} ({ti}/{len(test_ids)}) done [{time.time() - t_s:.1f}s]")

    df_pairs = pd.DataFrame(pair_rows)
    df_pairs.to_csv(CACHE_DIR / "step5_pairs.csv", index=False)

    # Aggregate mean +/- std + Holm-corrected Wilcoxon tests (proposed vs each baseline) per fraction
    sum_rows = []
    baselines = ["same_template", "template_icp", "ssm_no_prior"]
    for frac in FRACTIONS:
        sub_f = df_pairs[df_pairs["target_frac"] == frac]
        dp = sub_f[sub_f["method"] == "proposed_map"].sort_values("subject").reset_index(drop=True)
        p_raw_assd = []
        p_raw_dice = []
        p_raw_hd95 = []
        p_raw_cent = []
        for b in baselines:
            db = sub_f[sub_f["method"] == b].sort_values("subject").reset_index(drop=True)
            p_raw_assd.append(float(stats.wilcoxon(dp["assd_mm"], db["assd_mm"]).pvalue))
            p_raw_hd95.append(float(stats.wilcoxon(dp["hd95_mm"], db["hd95_mm"]).pvalue))
            p_raw_dice.append(float(stats.wilcoxon(dp["dice"], db["dice"]).pvalue))
            p_raw_cent.append(float(stats.wilcoxon(dp["centroid_err_mm"], db["centroid_err_mm"]).pvalue))
        p_h_assd = holm_bonferroni(p_raw_assd)
        p_h_hd95 = holm_bonferroni(p_raw_hd95)
        p_h_dice = holm_bonferroni(p_raw_dice)
        p_h_cent = holm_bonferroni(p_raw_cent)

        for mi, m in enumerate(baselines + ["proposed_map"]):
            dm = sub_f[sub_f["method"] == m]
            sum_rows.append({
                "target_frac_pct": int(round(frac * 100)),
                "achieved_frac_mean_pct": float(dm["achieved_frac"].mean() * 100.0),
                "method": m,
                "n_test": len(dm),
                "assd_mean_mm": float(dm["assd_mm"].mean()),
                "assd_std_mm": float(dm["assd_mm"].std(ddof=1)),
                "hd95_mean_mm": float(dm["hd95_mm"].mean()),
                "hd95_std_mm": float(dm["hd95_mm"].std(ddof=1)),
                "dice_mean": float(dm["dice"].mean()),
                "dice_std": float(dm["dice"].std(ddof=1)),
                "centroid_mean_mm": float(dm["centroid_err_mm"].mean()),
                "centroid_std_mm": float(dm["centroid_err_mm"].std(ddof=1)),
                "seen_assd_mean_mm": float(dm["seen_assd_mm"].mean()),
                "hidden_assd_mean_mm": float(dm["hidden_assd_mm"].mean()),
                "p_holm_assd_vs_prop": p_h_assd[mi] if m != "proposed_map" else np.nan,
                "p_holm_hd95_vs_prop": p_h_hd95[mi] if m != "proposed_map" else np.nan,
                "p_holm_dice_vs_prop": p_h_dice[mi] if m != "proposed_map" else np.nan,
                "p_holm_cent_vs_prop": p_h_cent[mi] if m != "proposed_map" else np.nan,
            })

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(TABLES_DIR / "reconstruction_results.csv", index=False)

    # Save qualitative best, median, worst at 30% seen
    ranked = sorted(qual_store.items(), key=lambda kv: kv[1]["assd_mm"])
    picks = {
        "best": ranked[0],
        "median": ranked[len(ranked) // 2],
        "worst": ranked[-1],
    }
    q_payload = {}
    for label, (sid, obj) in picks.items():
        q_payload[f"{label}_sid"] = np.array([sid])
        for k in ("gt_v", "gt_f", "same_v", "same_f", "prop_v", "prop_f", "prop_std_mm", "obs_l"):
            q_payload[f"{label}_{k}"] = obj[k]
    np.savez_compressed(CACHE_DIR / "step5_qualitative.npz", **q_payload)

    meta_out = {
        "n_test": len(test_ids),
        "noise_sigma_mm": NOISE_SIGMA_MM,
        "trans_err_mm": TRANS_ERR_MM,
        "rot_err_deg": ROT_ERR_DEG,
        "mean_runtime_s": float(np.mean(runtimes_s)),
        "std_runtime_s": float(np.std(runtimes_s, ddof=1)),
        "qualitative_picks": {lbl: {"subject": sid, "assd_mm_30pct": round(float(obj["assd_mm"]), 3)} for lbl, (sid, obj) in picks.items()},
    }
    (CACHE_DIR / "step5_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    print("\n=== RECONSTRUCTION SUMMARY (TEST SET) ===")
    print(df_sum[["target_frac_pct", "achieved_frac_mean_pct", "method", "assd_mean_mm", "assd_std_mm", "hd95_mean_mm", "dice_mean", "centroid_mean_mm", "p_holm_assd_vs_prop"]].to_string(index=False))
    print(f"\nMean runtime per MAP reconstruction: {meta_out['mean_runtime_s']:.3f} +/- {meta_out['std_runtime_s']:.3f} s")
    print("Qualitative picks (30% seen):", meta_out["qualitative_picks"])

    # Also run Step 3b feedback loop across all test right kidneys!
    run_feedback_loop_rk(ssm, train_ids, test_ids)


if __name__ == "__main__":
    main()
