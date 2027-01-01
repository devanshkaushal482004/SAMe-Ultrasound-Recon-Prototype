"""Organ-wise skeleton-conditioned linear prior learning & inference (Eqs. 19-23)."""

from __future__ import annotations

import numpy as np

from same_proto.ari.features import extract_skeleton_features_10d, select_nearest_trunk_joints
from same_proto.ari.geometry import (
    decompose_organ_instance,
    iqr_inlier_mask,
    mean_rotation_so3,
    reconstruct_organ_local,
)
from same_proto.schemas import ACSFrame, OrganInstance, OrganPrior


def _fit_ridge(X: np.ndarray, Y: np.ndarray, alpha: float = 1e-3) -> np.ndarray:
    """Fit augmented linear model f(x) = [x, 1] @ W with L2 penalty on weights only."""
    n, d = X.shape
    Xa = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
    reg = alpha * np.eye(d + 1, dtype=np.float64)
    reg[-1, -1] = 0.0  # never regularize intercept
    return np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Y)


def _predict_ridge(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    Xa = np.hstack([X, np.ones((X.shape[0], 1), dtype=np.float64)])
    return Xa @ W


def fit_organ_prior(
    organ: str,
    subjects: list[dict],
    ref_subject_idx: int = 0,
    ridge_alpha: float = 1e-2,
    iqr_multiplier: float = 1.5,
    use_beta: bool = False,
) -> OrganPrior:
    """Fit offline organ prior from canonicalized subject records (Section 4.4.2-4.4.3).

    Each item in `subjects` has keys:
      - `acs`: ACSFrame
      - `joints_world`: dict[str, np.ndarray]
      - `organs_world`: dict[str, tuple[np.ndarray, np.ndarray]]  # (verts, faces)
      - `landmarks_world`: dict[str, dict[str, np.ndarray]] (optional)
      - `beta`: np.ndarray (optional)
    """
    valid_subjects = [s for s in subjects if organ in s.get("organs_world", {})]
    if len(valid_subjects) < 4:
        raise ValueError(f"Organ '{organ}' needs >= 4 valid CT subjects, found {len(valid_subjects)}.")
    subjects = valid_subjects
    ref_subject_idx = min(ref_subject_idx, len(subjects) - 1)
    ref = subjects[ref_subject_idx]
    ref_acs: ACSFrame = ref["acs"]
    ref_verts_w, ref_faces = ref["organs_world"][organ]
    temp_local = ref_acs.world_to_local(ref_verts_w)
    temp_centroid = temp_local.mean(axis=0)
    ref_joints_local = {k: ref_acs.world_to_local(v) for k, v in ref["joints_world"].items()}
    joint_names = select_nearest_trunk_joints(temp_centroid, ref_joints_local, n_joints=3)

    landmarks_local: dict[str, np.ndarray] = {}
    ref_lms = ref.get("landmarks_world", {}).get(organ, {})
    for lm_name, lm_pt in ref_lms.items():
        landmarks_local[lm_name] = ref_acs.world_to_local(lm_pt)

    X_list, dc_list, ls_list, R_list, rmse_list, vol_list = [], [], [], [], [], []
    for subj in subjects:
        acs: ACSFrame = subj["acs"]
        verts_w, _ = subj["organs_world"][organ]
        v_local = acs.world_to_local(verts_w)
        j_local = {k: acs.world_to_local(v) for k, v in subj["joints_world"].items()}

        dc, R, ls, rmse = decompose_organ_instance(v_local, temp_local)
        feat = extract_skeleton_features_10d(j_local, joint_names, subj.get("beta"), use_beta=use_beta)
        vol_ratio = float(np.exp(np.sum(ls)))

        X_list.append(feat)
        dc_list.append(dc)
        ls_list.append(ls)
        R_list.append(R)
        rmse_list.append(rmse)
        vol_list.append(vol_ratio)

    keep = iqr_inlier_mask(np.array(rmse_list), iqr_multiplier) & iqr_inlier_mask(
        np.array(vol_list), iqr_multiplier
    )
    if int(keep.sum()) < 4:
        keep = np.ones(len(subjects), dtype=bool)

    X = np.vstack([x for x, k in zip(X_list, keep) if k])
    Y_pos = np.vstack([y for y, k in zip(dc_list, keep) if k])
    Y_scl = np.vstack([y for y, k in zip(ls_list, keep) if k])
    R_kept = [r for r, k in zip(R_list, keep) if k]

    w_pos = _fit_ridge(X, Y_pos, alpha=ridge_alpha)
    w_scale = _fit_ridge(X, Y_scl, alpha=ridge_alpha)
    mean_rot = mean_rotation_so3(R_kept)

    res_pos = Y_pos - _predict_ridge(X, w_pos)
    res_scl = Y_scl - _predict_ridge(X, w_scale)
    var_pos = np.maximum(np.var(res_pos, axis=0, ddof=1), 1e-4)
    var_scale = np.maximum(np.var(res_scl, axis=0, ddof=1), 1e-4)
    cov_dc = np.cov(Y_pos, rowvar=False)
    if cov_dc.ndim == 0:
        cov_dc = np.eye(3) * float(cov_dc)

    return OrganPrior(
        organ=organ,
        template_vertices_local=temp_local,
        template_faces=np.asarray(ref_faces, dtype=np.int32),
        template_centroid_local=temp_centroid,
        ref_joint_names=joint_names,
        w_pos=w_pos,
        w_scale=w_scale,
        mean_rotation=mean_rot,
        var_pos=var_pos,
        var_scale=var_scale,
        cov_delta_c=cov_dc,
        n_train_raw=len(subjects),
        n_train_kept=int(keep.sum()),
        ridge_alpha=ridge_alpha,
        landmarks_local=landmarks_local,
    )


def instantiate_organ(
    prior: OrganPrior,
    acs: ACSFrame,
    joints_world: dict[str, np.ndarray],
    beta_shape: np.ndarray | None = None,
    use_beta: bool = False,
    mode: str = "same_linear",
) -> OrganInstance:
    """Instantiate patient-specific organ hypothesis z_a (Eqs. 22-23).

    `mode`:
      - "same_linear": skeleton-conditioned OLS/Ridge (SAMe default)
      - "template_mean": non-conditioned population mean baseline (Table 1b comparison)
    """
    j_local = {k: acs.world_to_local(v) for k, v in joints_world.items()}
    if mode == "same_linear":
        x = extract_skeleton_features_10d(j_local, prior.ref_joint_names, beta_shape, use_beta=use_beta)
        dc_hat = _predict_ridge(x[None, :], prior.w_pos)[0]
        ls_hat = _predict_ridge(x[None, :], prior.w_scale)[0]
    elif mode == "template_mean":
        dc_hat = np.zeros(3, dtype=np.float64)
        ls_hat = np.zeros(3, dtype=np.float64)
    else:
        raise ValueError(f"Unknown ARI mode: {mode}")

    # Guard against wild extrapolation on extreme body shapes
    ls_hat = np.clip(ls_hat, -0.6, 0.6)
    v_local = reconstruct_organ_local(
        prior.template_vertices_local,
        prior.template_centroid_local,
        dc_hat,
        ls_hat,
        prior.mean_rotation,
    )
    v_world = acs.local_to_world(v_local)

    # Map anatomical landmarks through the same affine transform
    lms_world: dict[str, np.ndarray] = {}
    s_hat = np.exp(ls_hat)
    for lm_name, lm_loc in prior.landmarks_local.items():
        p_loc = ((lm_loc - prior.template_centroid_local) * s_hat) @ prior.mean_rotation.T + prior.template_centroid_local + dc_hat
        lms_world[lm_name] = acs.local_to_world(p_loc)

    return OrganInstance(
        organ=prior.organ,
        vertices_local=v_local,
        vertices_world=v_world,
        faces=prior.template_faces,
        delta_c_hat=dc_hat,
        log_scale_hat=ls_hat,
        scale_hat=s_hat,
        mean_rotation=prior.mean_rotation,
        var_pos=prior.var_pos.copy(),
        var_scale=prior.var_scale.copy(),
        cov_delta_c=prior.cov_delta_c.copy(),
        centroid_world=v_world.mean(axis=0),
        landmarks_world=lms_world,
        acs=acs,
        joint_names_used=list(prior.ref_joint_names),
    )
