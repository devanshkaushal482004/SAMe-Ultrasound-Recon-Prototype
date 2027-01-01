"""Core geometric primitives matching SAMe Eqs. (11)-(16) and IQR filtering."""

from __future__ import annotations

import numpy as np

from same_proto.schemas import ACSFrame


def build_acs_from_joints(joints_world: dict[str, np.ndarray]) -> ACSFrame:
    """Construct a consistent body-centric ACS frame from trunk skeletal cues (cm).

    Axes (row-vector convention: rows of `rotation` are unit basis vectors in world):
      +x: subject left (from right_hip -> left_hip)
      +y: superior (from pelvis_root -> spine_3, orthogonalized)
      +z: anterior (x cross y, right-handed)
    """
    pelvis = np.asarray(joints_world["pelvis_root"], dtype=np.float64)
    l_hip = np.asarray(joints_world["left_hip"], dtype=np.float64)
    r_hip = np.asarray(joints_world["right_hip"], dtype=np.float64)
    spine_top = np.asarray(joints_world.get("spine_3", joints_world["neck"]), dtype=np.float64)

    x_axis = l_hip - r_hip
    x_axis = x_axis / max(np.linalg.norm(x_axis), 1e-8)

    y_raw = spine_top - pelvis
    y_axis = y_raw - np.dot(y_raw, x_axis) * x_axis
    y_axis = y_axis / max(np.linalg.norm(y_axis), 1e-8)

    z_axis = np.cross(x_axis, y_axis)
    z_axis = z_axis / max(np.linalg.norm(z_axis), 1e-8)

    # Re-orthogonalize y to guarantee orthonormal SO(3)
    y_axis = np.cross(z_axis, x_axis)
    R = np.vstack([x_axis, y_axis, z_axis])
    return ACSFrame(origin=pelvis.copy(), rotation=R)


def kabsch_align(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve Eq. (13): min_{R in SO(3), t} ||src @ R.T + t - dst||_F^2.

    Returns (R, t, rmse).
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    A = src - c_src
    B = dst - c_dst
    H = B.T @ A
    U, _, Vt = np.linalg.svd(H)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    t = c_dst - c_src @ R.T
    aligned = src @ R.T + t
    rmse = float(np.sqrt(np.mean(np.sum((aligned - dst) ** 2, axis=1))))
    return R, t, rmse


def mean_rotation_so3(rotations: list[np.ndarray]) -> np.ndarray:
    """Chordal L2 mean rotation R_bar_k on SO(3) via SVD projection."""
    if not rotations:
        return np.eye(3, dtype=np.float64)
    M = np.sum(np.stack(rotations, axis=0), axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def icp_rigid_align(src: np.ndarray, dst: np.ndarray, max_iters: int = 10, max_pts: int = 500) -> tuple[np.ndarray, np.ndarray, float]:
    """Lightweight centroid-initialized ICP rigid alignment for uncorrespondent real CT meshes."""
    from scipy.spatial import cKDTree

    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    if len(src) > max_pts:
        src_sub = src[np.linspace(0, len(src) - 1, max_pts, dtype=int)]
    else:
        src_sub = src
    tree = cKDTree(dst - c_dst)
    cur = src_sub - c_src
    R_total = np.eye(3, dtype=np.float64)
    for _ in range(max_iters):
        dists, nn_idx = tree.query(cur, k=1)
        matched = (dst - c_dst)[nn_idx]
        H = matched.T @ cur
        U, _, Vt = np.linalg.svd(H)
        dR = U @ Vt
        if np.linalg.det(dR) < 0:
            U[:, -1] *= -1.0
            dR = U @ Vt
        R_total = dR @ R_total
        cur = cur @ dR.T
        if np.linalg.norm(dR - np.eye(3)) < 1e-4:
            break
    t_total = c_dst - c_src @ R_total.T
    rmse = float(np.sqrt(np.mean(dists ** 2)))
    return R_total, t_total, rmse


def decompose_organ_instance(
    verts_local: np.ndarray,
    template_verts_local: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Decompose a local organ mesh relative to fixed reference-local template (Eqs. 13-16).

    Uses exact Kabsch (Eq. 13) when vertex-correspondent, and centroid-initialized ICP
    when comparing uncorrespondent real CT organ meshes (e.g., TotalSegmentator).
    Note: `delta_c` is centroid displacement (Eq. 14), NOT Kabsch translation `t_rigid`.
    """
    if verts_local.shape == template_verts_local.shape:
        R, t_rigid, rmse = kabsch_align(template_verts_local, verts_local)
    else:
        R, t_rigid, rmse = icp_rigid_align(template_verts_local, verts_local)
    c_inst = verts_local.mean(axis=0)
    c_temp = template_verts_local.mean(axis=0)
    delta_c = c_inst - c_temp

    # Eq. (15): remove rigid alignment to bring instance into template orientation
    v_unrot = (verts_local - t_rigid) @ R
    std_inst = np.std(v_unrot - v_unrot.mean(axis=0), axis=0)
    std_temp = np.std(template_verts_local - c_temp, axis=0)
    scale = std_inst / (std_temp + eps)
    scale = np.maximum(scale, eps)
    log_scale = np.log(scale)
    return delta_c, R, log_scale, rmse


def reconstruct_organ_local(
    template_verts_local: np.ndarray,
    template_centroid_local: np.ndarray,
    delta_c: np.ndarray,
    log_scale: np.ndarray,
    mean_rotation: np.ndarray,
) -> np.ndarray:
    """Reconstruct organ vertices in local ACS (Eq. 22)."""
    s_hat = np.exp(log_scale)
    return ((template_verts_local - template_centroid_local) * s_hat) @ mean_rotation.T + template_centroid_local + delta_c


def iqr_inlier_mask(values: np.ndarray, multiplier: float = 1.5) -> np.ndarray:
    """IQR outlier filter matching SAMe Supplementary p. 36 (multiplier=1.5)."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.size < 4:
        return np.ones(vals.shape[0], dtype=bool)
    q1, q3 = np.percentile(vals, [25.0, 75.0])
    iqr = q3 - q1
    if iqr <= 1e-12:
        return np.ones(vals.shape[0], dtype=bool)
    lo = q1 - multiplier * iqr
    hi = q3 + multiplier * iqr
    return (vals >= lo) & (vals <= hi)


def voxel_support_iou(verts_a: np.ndarray, faces_a: np.ndarray, verts_b: np.ndarray, faces_b: np.ndarray, pitch: float = 0.8) -> float:
    """Compute approximate 3D volumetric Support IoU between two closed organ meshes (cm)."""
    import trimesh

    ma = trimesh.Trimesh(vertices=verts_a, faces=faces_a, process=False)
    mb = trimesh.Trimesh(vertices=verts_b, faces=faces_b, process=False)
    bmin = np.minimum(ma.bounds[0], mb.bounds[0]) - pitch
    bmax = np.maximum(ma.bounds[1], mb.bounds[1]) + pitch
    xs = np.arange(bmin[0], bmax[0], pitch)
    ys = np.arange(bmin[1], bmax[1], pitch)
    zs = np.arange(bmin[2], bmax[2], pitch)
    if len(xs) * len(ys) * len(zs) > 250000:
        # Adapt pitch upward to keep CPU evaluation crisp
        scale = ((len(xs) * len(ys) * len(zs)) / 120000.0) ** (1.0 / 3.0)
        pitch *= scale
        xs = np.arange(bmin[0], bmax[0], pitch)
        ys = np.arange(bmin[1], bmax[1], pitch)
        zs = np.arange(bmin[2], bmax[2], pitch)

    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    in_a = _fast_ellipsoid_or_contains(ma, grid)
    in_b = _fast_ellipsoid_or_contains(mb, grid)
    inter = int(np.sum(in_a & in_b))
    union = int(np.sum(in_a | in_b))
    return float(inter / union) if union > 0 else 0.0


def _fast_ellipsoid_or_contains(mesh, pts: np.ndarray) -> np.ndarray:
    """Fast containment test using convex-hull half-spaces (accurate & fast for smooth organs)."""
    hull = mesh.convex_hull
    # Half-space equations: n.x + d <= 0 inside convex hull
    eq = hull.facets_normal if hasattr(hull, "facets_normal") and False else None
    normals = hull.face_normals
    offsets = -np.einsum("ij,ij->i", normals, hull.triangles_center)
    # Chunk to bound peak RAM
    out = np.zeros(pts.shape[0], dtype=bool)
    step = 20000
    for i in range(0, pts.shape[0], step):
        chunk = pts[i : i + step]
        out[i : i + step] = np.all(chunk @ normals.T + offsets <= 1e-6, axis=1)
    return out
