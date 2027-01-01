"""Explicit 10-D skeleton-conditioned geometric feature extractor (Eq. 18, Supp. pp. 36-37)."""

from __future__ import annotations

import numpy as np

# Trunk-related skeletal whitelist matching SAMe Supplementary p. 34 & 36
TRUNK_WHITELIST: tuple[str, ...] = (
    "pelvis_root",
    "spine_1",
    "spine_2",
    "spine_3",
    "neck",
    "left_hip",
    "right_hip",
)


def select_nearest_trunk_joints(
    organ_centroid_local: np.ndarray,
    joints_local: dict[str, np.ndarray],
    whitelist: tuple[str, ...] = TRUNK_WHITELIST,
    n_joints: int = 3,
) -> list[str]:
    """Select the fixed nearest N=3 trunk-whitelist joints to the reference organ centroid."""
    dists = []
    for name in whitelist:
        if name in joints_local:
            d = float(np.linalg.norm(joints_local[name] - organ_centroid_local))
            dists.append((d, name))
    dists.sort(key=lambda x: x[0])
    if len(dists) < n_joints:
        raise ValueError(f"Expected >= {n_joints} trunk joints, found {len(dists)}.")
    return [name for _, name in dists[:n_joints]]


def extract_skeleton_features_10d(
    joints_local: dict[str, np.ndarray],
    joint_names: list[str],
    beta_shape: np.ndarray | None = None,
    use_beta: bool = False,
) -> np.ndarray:
    """Build SAMe's default 10-D explicit geometric vector phi(J_local) (Supp. p. 36).

    For the 3 selected joints (j0, j1, j2):
      - 2 x 3D relative offsets: (j1 - j0), (j2 - j0)        [6 dims]
      - 3 pairwise Euclidean distances: d01, d02, d12        [3 dims]
      - 1 angle cosine: cos∠(j1 - j0, j2 - j0)               [1 dim]
    Total default: 10 dims. Optional shape coeffs `beta` disabled by default.
    """
    if len(joint_names) != 3:
        raise ValueError(f"Default 10-D feature recipe requires exactly 3 joints, got {len(joint_names)}.")
    j0 = np.asarray(joints_local[joint_names[0]], dtype=np.float64)
    j1 = np.asarray(joints_local[joint_names[1]], dtype=np.float64)
    j2 = np.asarray(joints_local[joint_names[2]], dtype=np.float64)

    v01 = j1 - j0
    v02 = j2 - j0
    v12 = j2 - j1
    d01 = float(np.linalg.norm(v01))
    d02 = float(np.linalg.norm(v02))
    d12 = float(np.linalg.norm(v12))
    cos_ang = float(np.dot(v01, v02) / max(d01 * d02, 1e-8))

    feat = np.concatenate([v01, v02, np.array([d01, d02, d12, cos_ang], dtype=np.float64)])
    assert feat.shape == (10,)
    if use_beta and beta_shape is not None:
        feat = np.concatenate([feat, np.asarray(beta_shape, dtype=np.float64).ravel()])
    return feat
