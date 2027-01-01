"""Control-facing contact optimization matching SAMe Eqs. (24)-(29) & (44)-(51)."""

from __future__ import annotations

import numpy as np
import trimesh

from same_proto.schemas import ContactCandidate, ControlState, OrganInstance


def _resolve_target_point(organ_inst: OrganInstance, roi_locations: list[str]) -> tuple[str, np.ndarray]:
    """Resolve CSG prioritized ROI `r` -> internal 3D target point `p_tar`."""
    lms = organ_inst.landmarks_world
    for roi in roi_locations:
        rl = roi.lower().strip()
        if rl in lms:
            return rl, lms[rl].copy()
        for lm_name, lm_pt in lms.items():
            if rl in lm_name or lm_name in rl:
                return lm_name, lm_pt.copy()
    if "centroid" in lms:
        return "centroid", lms["centroid"].copy()
    return "centroid", organ_inst.centroid_world.copy()


def _min_segment_to_points_distance(p0: np.ndarray, p1: np.ndarray, bone_pts: np.ndarray) -> float:
    """Minimum Euclidean distance between line segment [p0, p1] and bone point cloud."""
    seg = p1 - p0
    seg_len2 = float(np.dot(seg, seg))
    if seg_len2 < 1e-12:
        return float(np.min(np.linalg.norm(bone_pts - p0[None, :], axis=1)))
    t = np.clip(((bone_pts - p0[None, :]) @ seg) / seg_len2, 0.0, 1.0)
    closest = p0[None, :] + t[:, None] * seg[None, :]
    return float(np.min(np.linalg.norm(bone_pts - closest, axis=1)))


def _build_probe_pose_4x4(contact_pt: np.ndarray, target_ray: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """Construct right-handed 6-DoF probe pose (4x4 homogeneous matrix).

    Tool +Z points along `target_ray` (inward into tissue toward p_tar).
    """
    z_axis = target_ray / max(np.linalg.norm(target_ray), 1e-8)
    x_raw = np.cross(up_hint, z_axis)
    if np.linalg.norm(x_raw) < 1e-5:
        x_raw = np.cross(np.array([1.0, 0.0, 0.0]), z_axis)
    x_axis = x_raw / max(np.linalg.norm(x_raw), 1e-8)
    y_axis = np.cross(z_axis, x_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = contact_pt
    return T


def _ray_mesh_first_hit(
    origin: np.ndarray,
    direction: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray | None:
    """Vectorized Moller-Trumbore ray-triangle intersection (zero extra deps).

    Finds the closest positive-distance hit `origin + t * direction` (t > 1e-6).
    """
    d = np.asarray(direction, dtype=np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(np.broadcast_to(d, e2.shape), e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1e-9
    if not np.any(valid):
        return None
    f = np.zeros_like(a)
    f[valid] = 1.0 / a[valid]
    s = origin[None, :] - v0
    u = f * np.einsum("ij,ij->i", s, h)
    valid &= (u >= 0.0) & (u <= 1.0)
    if not np.any(valid):
        return None
    q = np.cross(s, e1)
    v = f * (q @ d)
    valid &= (v >= 0.0) & (u + v <= 1.0)
    if not np.any(valid):
        return None
    t = f * np.einsum("ij,ij->i", e2, q)
    valid &= t > 1e-6
    if not np.any(valid):
        return None
    t_min = float(np.min(t[valid]))
    return origin + t_min * d


def compute_control_state(
    organ_inst: OrganInstance,
    roi_locations: list[str],
    skin_verts_world: np.ndarray,
    skin_faces: np.ndarray,
    skeleton_points_world: np.ndarray | None = None,
    delta_skel_cm: float = 1.5,
    hemisphere_radius_cm: float = 9.0,
    k_cand: int = 3,
    target_override_name: str | None = None,
) -> ControlState:
    """Map instantiated organ `z_a` + skin cues `x_s` -> control-facing state `ζ_k` (Eq. 27)."""
    if target_override_name and target_override_name in organ_inst.landmarks_world:
        target_name, p_tar = target_override_name, organ_inst.landmarks_world[target_override_name].copy()
    else:
        target_name, p_tar = _resolve_target_point(organ_inst, roi_locations)

    skin_mesh = trimesh.Trimesh(vertices=skin_verts_world, faces=skin_faces, process=False)
    v_normals = np.asarray(skin_mesh.vertex_normals, dtype=np.float64).copy()
    # Ensure normals always point OUTWARD from the body (Marching Cubes can emit inward-wound faces!)
    skin_center = skin_verts_world.mean(axis=0)
    radial = skin_verts_world - skin_center[None, :]
    if float(np.mean(np.einsum("ij,ij->i", radial, v_normals))) < 0.0:
        v_normals = -v_normals
    acs = organ_inst.acs
    # Anterior direction +e_z in world frame (row 2 of ACS rotation)
    e_z_world = acs.rotation[2] if acs is not None else np.array([0.0, 0.0, 1.0])
    e_y_world = acs.rotation[1] if acs is not None else np.array([0.0, 1.0, 0.0])

    # Eq. (24): forward projection ray r_proj(λ) = p_tar + λ e_z
    hit = _ray_mesh_first_hit(p_tar, e_z_world, skin_verts_world, skin_faces)
    if hit is not None:
        p_proj = hit.astype(np.float64)
    else:
        # Fallback: nearest anterior-facing skin vertex
        fwd_mask = (v_normals @ e_z_world) > 0.1
        cand_idx = np.where(fwd_mask)[0]
        if cand_idx.size == 0:
            cand_idx = np.arange(len(skin_verts_world))
        dists = np.linalg.norm(skin_verts_world[cand_idx] - p_tar[None, :], axis=1)
        p_proj = skin_verts_world[cand_idx[int(np.argmin(dists))]].copy()

    # Local forward-facing hemisphere Q around p_proj
    dists_to_proj = np.linalg.norm(skin_verts_world - p_proj[None, :], axis=1)
    q_mask = (dists_to_proj <= hemisphere_radius_cm) & ((v_normals @ e_z_world) > 0.05)
    q_indices = np.where(q_mask)[0]
    if q_indices.size == 0:
        q_indices = np.argsort(dists_to_proj)[:12]

    scored: list[ContactCandidate] = []
    for idx in q_indices:
        q = skin_verts_world[idx]
        n_q = v_normals[idx]
        n_q = n_q / max(np.linalg.norm(n_q), 1e-8)

        # Eq. (25): target-directed unit ray r(q) and alignment score s_align(q)
        vec = p_tar - q
        dist = float(np.linalg.norm(vec))
        if dist < 1e-6:
            continue
        r_q = vec / dist
        s_align = float(-np.dot(n_q, r_q))
        if s_align <= 0.0:
            continue

        # Eq. (29): skeletal clearance s_skel(q) (reduces to 1.0 when bone model unavailable)
        if skeleton_points_world is not None and len(skeleton_points_world) > 0:
            d_skel = _min_segment_to_points_distance(q, p_tar, skeleton_points_world)
            s_skel = float(min(1.0, d_skel / max(delta_skel_cm, 1e-6)))
        else:
            d_skel = float("inf")
            s_skel = 1.0

        # Eq. (26): composite score s(q) = s_align(q) * s_skel(q)
        score = s_align * s_skel
        pose_4x4 = _build_probe_pose_4x4(q, r_q, e_y_world)
        scored.append(
            ContactCandidate(
                rank=0,
                contact_point_world=q.copy(),
                surface_normal_world=n_q.copy(),
                target_ray_world=r_q.copy(),
                s_align=s_align,
                d_skel_cm=d_skel,
                s_skel=s_skel,
                score=score,
                probe_pose_4x4=pose_4x4,
            )
        )

    scored.sort(key=lambda c: c.score, reverse=True)
    top_k = scored[:k_cand]
    for rank, c in enumerate(top_k, start=1):
        c.rank = rank

    return ControlState(
        organ=organ_inst.organ,
        target_name=target_name,
        target_point_world=p_tar,
        vertices_world=organ_inst.vertices_world.copy(),
        faces=organ_inst.faces.copy(),
        candidates=top_k,
        mean_rotation=organ_inst.mean_rotation.copy(),
        cov_delta_c=organ_inst.cov_delta_c.copy(),
        var_pos=organ_inst.var_pos.copy(),
        var_scale=organ_inst.var_scale.copy(),
        seed_proj_world=p_proj,
        delta_c_cm=organ_inst.delta_c_hat.copy(),
        log_scale=organ_inst.log_scale_hat.copy(),
        update_step=0,
    )
