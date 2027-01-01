"""Organ-specific multi-window ATI + real-CT acoustic fan ray/shadow simulator.

Uses ONLY real TotalSegmentator v2.0.1 human CT surfaces (skin mesh, real rib cage /
sternum / spine bone cloud, and real organ mesh) — zero fake cartoon anatomy.
"""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from same_proto.schemas import ACSFrame

# Organ-specific acoustic approach windows expressed in SAMe ACS frame:
#   +x = patient left, +y = superior, +z = anterior
# Replaces SAMe's anterior-only (+e_z) seed so kidneys, spleen, heart, and lungs
# approach from clinically realistic skin windows!
ORGAN_WINDOWS_ACS: dict[str, list[dict[str, Any]]] = {
    "liver": [
        {"name": "Right Subcostal Anterior", "dir_acs": (-0.28, -0.18, 0.94), "fan_deg": 58.0, "depth_cm": 17.0, "probe": "convex"},
        {"name": "Right Intercostal Lateral", "dir_acs": (-0.90, -0.08, 0.42), "fan_deg": 56.0, "depth_cm": 16.0, "probe": "convex"},
    ],
    "right_kidney": [
        {"name": "Right Posterolateral Flank", "dir_acs": (-0.84, 0.0, -0.54), "fan_deg": 56.0, "depth_cm": 15.0, "probe": "convex"},
        {"name": "Right Subcostal Lateral", "dir_acs": (-0.96, -0.05, 0.25), "fan_deg": 54.0, "depth_cm": 15.0, "probe": "convex"},
    ],
    "left_kidney": [
        {"name": "Left Posterolateral Flank", "dir_acs": (0.84, 0.0, -0.54), "fan_deg": 56.0, "depth_cm": 15.0, "probe": "convex"},
        {"name": "Left Lateral Intercostal", "dir_acs": (0.96, -0.05, 0.25), "fan_deg": 54.0, "depth_cm": 15.0, "probe": "convex"},
    ],
    "spleen": [
        {"name": "Left Lateral Intercostal", "dir_acs": (0.92, -0.05, 0.38), "fan_deg": 54.0, "depth_cm": 15.0, "probe": "convex"},
        {"name": "Left Posterolateral", "dir_acs": (0.82, 0.0, -0.57), "fan_deg": 52.0, "depth_cm": 15.0, "probe": "convex"},
    ],
    "pancreas": [
        {"name": "Epigastric Anterior", "dir_acs": (0.0, -0.05, 1.0), "fan_deg": 56.0, "depth_cm": 15.0, "probe": "convex"},
    ],
    "bladder": [
        {"name": "Suprapubic Anterior", "dir_acs": (0.0, -0.15, 0.99), "fan_deg": 58.0, "depth_cm": 15.0, "probe": "convex"},
    ],
    "heart": [
        {"name": "Left Parasternal Oblique", "dir_acs": (0.42, -0.08, 0.90), "fan_deg": 62.0, "depth_cm": 16.0, "probe": "phased"},
        {"name": "Apical Left Intercostal", "dir_acs": (0.72, -0.22, 0.66), "fan_deg": 60.0, "depth_cm": 17.0, "probe": "phased"},
    ],
    "lung": [
        {"name": "Anterior Intercostal", "dir_acs": (0.0, 0.0, 1.0), "fan_deg": 56.0, "depth_cm": 14.0, "probe": "convex"},
        {"name": "Right Lateral Intercostal", "dir_acs": (-0.95, 0.0, 0.31), "fan_deg": 56.0, "depth_cm": 14.0, "probe": "convex"},
    ],
    "aorta": [
        {"name": "Midline Anterior", "dir_acs": (0.05, 0.0, 1.0), "fan_deg": 52.0, "depth_cm": 17.0, "probe": "convex"},
    ],
    "ivc": [
        {"name": "Right Paramedian Anterior", "dir_acs": (-0.22, 0.0, 0.97), "fan_deg": 52.0, "depth_cm": 17.0, "probe": "convex"},
    ],
    "thyroid": [
        {"name": "Anterior Cervical", "dir_acs": (0.0, 0.0, 1.0), "fan_deg": 38.0, "depth_cm": 7.5, "probe": "linear"},
    ],
}


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-8)


def _outward_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    vn = np.asarray(mesh.vertex_normals, dtype=np.float64).copy()
    c = verts.mean(axis=0)
    if float(np.mean(np.einsum("ij,ij->i", verts - c[None, :], vn))) < 0.0:
        vn = -vn
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(norms, 1e-8)


def _ray_mesh_all_ts(origin: np.ndarray, direction: np.ndarray, v0: np.ndarray, e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
    """Vectorized Moller-Trumbore returning sorted positive hit distances `t`."""
    d = _normalize(direction)
    h = np.cross(np.broadcast_to(d, e2.shape), e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1e-9
    if not np.any(valid):
        return np.empty(0, dtype=np.float64)
    f = np.zeros_like(a)
    f[valid] = 1.0 / a[valid]
    s = origin[None, :] - v0
    u = f * np.einsum("ij,ij->i", s, h)
    valid &= (u >= 0.0) & (u <= 1.0)
    if not np.any(valid):
        return np.empty(0, dtype=np.float64)
    q = np.cross(s, e1)
    v = f * (q @ d)
    valid &= (v >= 0.0) & (u + v <= 1.0)
    if not np.any(valid):
        return np.empty(0, dtype=np.float64)
    t = f * np.einsum("ij,ij->i", e2, q)
    valid &= t > 1e-4
    if not np.any(valid):
        return np.empty(0, dtype=np.float64)
    return np.sort(t[valid])


def _precompute_tris(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v0 = verts[faces[:, 0]]
    e1 = verts[faces[:, 1]] - v0
    e2 = verts[faces[:, 2]] - v0
    return v0, e1, e2


def find_organ_skin_candidates(
    organ: str,
    target_world: np.ndarray,
    acs: ACSFrame,
    skin_verts: np.ndarray,
    skin_faces: np.ndarray,
    skel_pts: np.ndarray | None,
    hemisphere_radius_cm: float = 8.5,
    delta_skel_cm: float = 1.5,
    k_cand: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select anatomically valid, rib-cleared skin contact candidates for ANY core organ."""
    v_normals = _outward_normals(skin_verts, skin_faces)
    sv0, se1, se2 = _precompute_tris(skin_verts, skin_faces)
    bone_tree = cKDTree(skel_pts) if (skel_pts is not None and len(skel_pts) > 0) else None

    windows = ORGAN_WINDOWS_ACS.get(organ, ORGAN_WINDOWS_ACS["pancreas"])
    primary_win = windows[0]

    # For thyroid/bladder/pancreas/liver, evaluate all allowed organ windows and pick best
    all_cands: list[dict[str, Any]] = []
    for win in windows:
        dir_acs = _normalize(np.asarray(win["dir_acs"], dtype=np.float64))
        dir_world = _normalize(dir_acs @ acs.rotation)

        # Cast outward ray along window direction to find skin seed `p_proj`
        ts = _ray_mesh_all_ts(target_world, dir_world, sv0, se1, se2)
        if len(ts) > 0:
            # Prefer outermost exit on the patient skin along `dir_world` (avoids internal holes)
            p_proj = target_world + float(ts[-1]) * dir_world
        else:
            # Fallback: skin vertex farthest along window direction near target
            proj_vals = (skin_verts - target_world[None, :]) @ dir_world
            lat_dists = np.linalg.norm(
                (skin_verts - target_world[None, :]) - proj_vals[:, None] * dir_world[None, :], axis=1
            )
            score_seed = proj_vals - 1.5 * lat_dists
            p_proj = skin_verts[int(np.argmax(score_seed))]

        # Restrict candidate patch Q to skin vertices near `p_proj` facing along `dir_world`
        dists_p = np.linalg.norm(skin_verts - p_proj[None, :], axis=1)
        facing = v_normals @ dir_world
        q_idx = np.where((dists_p <= hemisphere_radius_cm) & (facing > 0.15))[0]
        if q_idx.size == 0:
            q_idx = np.argsort(dists_p)[:16]

        # Subsample evenly if patch is dense for snappy real-time API response
        if q_idx.size > 90:
            q_idx = q_idx[np.linspace(0, q_idx.size - 1, 90, dtype=int)]

        for idx in q_idx:
            q = skin_verts[idx]
            n_q = v_normals[idx]
            vec = target_world - q
            dist = float(np.linalg.norm(vec))
            if dist < 0.8 or dist > 26.0:
                continue
            r_q = vec / dist
            s_align = float(-np.dot(n_q, r_q))
            if s_align <= 0.1:
                continue

            if bone_tree is not None:
                # Sample points along ray [q, target] to measure closest rib/spine distance
                t_samp = np.linspace(0.08, 0.92, 16)[:, None]
                seg_pts = q[None, :] + t_samp * vec[None, :]
                d_b, _ = bone_tree.query(seg_pts, k=1)
                d_skel = float(np.min(d_b))
                s_skel = float(min(1.0, d_skel / max(delta_skel_cm, 1e-6)))
            else:
                d_skel = 9.99
                s_skel = 1.0

            # Gentle depth penalty prefers practical shorter acoustic paths (especially for high-BMI!)
            depth_factor = float(np.exp(-max(0.0, dist - 7.0) / 28.0))
            score = s_align * (0.15 + 0.85 * s_skel) * depth_factor
            all_cands.append({
                "window_name": win["name"],
                "probe_type": win["probe"],
                "fan_deg": float(win["fan_deg"]),
                "depth_cm": float(win["depth_cm"]),
                "contact_world": q,
                "normal_world": n_q,
                "ray_world": r_q,
                "target_dist_cm": dist,
                "s_align": s_align,
                "d_skel_cm": d_skel,
                "s_skel": s_skel,
                "score": score,
            })

    all_cands.sort(key=lambda c: c["score"], reverse=True)

    # Enforce slight spatial diversity so top-3 candidates aren't 3 adjacent triangles 1 mm apart
    picked: list[dict[str, Any]] = []
    for c in all_cands:
        if all(float(np.linalg.norm(c["contact_world"] - p["contact_world"])) >= 2.0 for p in picked):
            picked.append(c)
        if len(picked) >= k_cand:
            break
    if not picked and all_cands:
        picked = all_cands[:k_cand]

    for i, p in enumerate(picked, start=1):
        p["rank"] = i
    return picked, primary_win


def build_probe_animation_frames(
    organ_verts_world: np.ndarray,
    organ_faces: np.ndarray,
    target_world: np.ndarray,
    skin_verts_world: np.ndarray,
    skin_faces: np.ndarray,
    skel_pts_world: np.ndarray | None,
    candidate: dict[str, Any],
    acs: ACSFrame,
    origin_shift: np.ndarray,
    n_sweep_frames: int = 24,
    n_fan_rays: int = 33,
    bone_hit_radius_cm: float = 0.72,
) -> dict[str, Any]:
    """Generate a smooth outside-skin fan/tilt sweep trajectory + real ray-shadow & 2D slice data!

    All returned coordinates are shifted by `-origin_shift` (torso-centered cm for clean WebGL OrbitControls).
    """
    q0 = candidate["contact_world"]
    n0 = _normalize(candidate["normal_world"])
    r0 = _normalize(candidate["ray_world"])
    fan_rad = np.deg2rad(candidate["fan_deg"])
    max_depth = float(candidate["depth_cm"])
    probe_type = candidate["probe_type"]

    # Build orthonormal probe basis: z_axis = beam inward, x_axis = fan plane lateral, y_axis = rock/elevation axis
    up_hint = acs.rotation[1]  # superior (+y in ACS)
    x_raw = np.cross(up_hint, r0)
    if np.linalg.norm(x_raw) < 1e-4:
        x_raw = np.cross(acs.rotation[0], r0)
    x0 = _normalize(x_raw)
    y0 = _normalize(np.cross(r0, x0))

    # Precompute target organ triangles & vertex KD-tree for marking seen vs predicted vertices!
    ov0, oe1, oe2 = _precompute_tris(organ_verts_world, organ_faces)
    organ_tree = cKDTree(organ_verts_world)
    bone_tree = cKDTree(skel_pts_world) if (skel_pts_world is not None and len(skel_pts_world) > 0) else None
    sv0, se1, se2 = _precompute_tris(skin_verts_world, skin_faces)

    # Precompute slight fan/rocking sweep angles (in degrees) across the acoustic window
    # Sweeps smoothly back-and-forth while keeping probe tip anchored ON the real skin surface!
    angles_fan_deg = np.linspace(-fan_rad * 0.5, fan_rad * 0.5, n_fan_rays)
    sweep_rock_deg = 22.0 * np.sin(np.linspace(-np.pi * 0.48, np.pi * 0.48, n_sweep_frames))
    # Subtle lateral skin slide (<= 1.6 cm) projected back onto actual skin mesh
    slide_cm = 1.6 * np.sin(np.linspace(-np.pi * 0.45, np.pi * 0.45, n_sweep_frames))

    frames: list[dict[str, Any]] = []
    seen_vertex_mask = np.zeros(len(organ_verts_world), dtype=bool)
    cumulative_seen_pts = 0
    total_rays_hit = 0
    total_rays_blocked = 0

    for f_idx in range(n_sweep_frames):
        # Slide slightly along x0/y0 and re-project onto actual skin surface so probe stays FLUSH!
        raw_q = q0 + slide_cm[f_idx] * y0
        skin_ts = _ray_mesh_all_ts(raw_q - 4.0 * n0, n0, sv0, se1, se2)
        if len(skin_ts) > 0:
            q_f = (raw_q - 4.0 * n0) + float(skin_ts[-1]) * n0
        else:
            q_f = q0.copy()

        # Rock probe axis around x0 (elevation fanning) so the 2D sector sweeps through 3D organ volume!
        theta = np.deg2rad(sweep_rock_deg[f_idx])
        ct, st = float(np.cos(theta)), float(np.sin(theta))
        r_f = _normalize(ct * r0 + st * y0)
        y_f = _normalize(-st * r0 + ct * y0)
        x_f = _normalize(np.cross(y_f, r_f))

        # Cast `n_fan_rays` inside the 2D fan sector spanned by (r_f, x_f)
        rays_out: list[list[float]] = []
        slice_near: list[list[float]] = []  # [lat_cm, depth_cm] for 2D B-mode contour
        slice_far: list[list[float]] = []
        blocked_angles: list[float] = []
        frame_seen_pts: list[np.ndarray] = []
        frame_hits = 0
        frame_blocked = 0

        for a_rad in angles_fan_deg:
            ca, sa = float(np.cos(a_rad)), float(np.sin(a_rad))
            if probe_type == "linear":
                # Parallel rays across a ~4.5 cm linear transducer face
                lat_off = (a_rad / max(fan_rad * 0.5, 1e-4)) * 2.25
                ray_origin = q_f + lat_off * x_f
                ray_dir = r_f
            else:
                ray_origin = q_f
                ray_dir = _normalize(ca * r_f + sa * x_f)

            # 1) Check real bone occlusion along ray (rib / sternum / spine!)
            bone_t = None
            if bone_tree is not None:
                samp_ts = np.linspace(0.6, max_depth * 0.92, 22)
                samp_pts = ray_origin[None, :] + samp_ts[:, None] * ray_dir[None, :]
                d_b, _ = bone_tree.query(samp_pts, k=1)
                hits_b = np.where(d_b <= bone_hit_radius_cm)[0]
                if hits_b.size > 0:
                    bone_t = float(samp_ts[int(hits_b[0])])

            # 2) Check real target organ mesh intersection
            org_ts = _ray_mesh_all_ts(ray_origin, ray_dir, ov0, oe1, oe2)
            org_near = float(org_ts[0]) if len(org_ts) > 0 and org_ts[0] <= max_depth else None
            org_far = float(org_ts[-1]) if len(org_ts) > 1 and org_ts[-1] <= max_depth else None

            if bone_t is not None and (org_near is None or bone_t < org_near):
                # Acoustically blocked by REAL rib/sternum/spine!
                end_t = bone_t
                status = 2  # blocked/shadow
                frame_blocked += 1
                total_rays_blocked += 1
                blocked_angles.append(round(float(np.rad2deg(a_rad)), 2))
            elif org_near is not None:
                end_t = org_far if org_far is not None else org_near
                status = 1  # organ hit!
                frame_hits += 1
                total_rays_hit += 1
                hit_pt = ray_origin + org_near * ray_dir
                frame_seen_pts.append(hit_pt)
                # Convert to 2D fan coordinates (lateral, depth)
                rel_n = hit_pt - q_f
                slice_near.append([round(float(np.dot(rel_n, x_f)), 2), round(float(np.dot(rel_n, r_f)), 2)])
                if org_far is not None and org_far > org_near + 0.3:
                    far_pt = ray_origin + org_far * ray_dir
                    rel_f = far_pt - q_f
                    slice_far.append([round(float(np.dot(rel_f, x_f)), 2), round(float(np.dot(rel_f, r_f)), 2)])
                    frame_seen_pts.append(far_pt)
            else:
                end_t = max_depth
                status = 0  # clear tissue miss

            o_sh = ray_origin - origin_shift
            e_sh = (ray_origin + end_t * ray_dir) - origin_shift
            rays_out.append([
                round(float(o_sh[0]), 2), round(float(o_sh[1]), 2), round(float(o_sh[2]), 2),
                round(float(e_sh[0]), 2), round(float(e_sh[1]), 2), round(float(e_sh[2]), 2),
                status,
            ])

        # Mark organ vertices within 1.0 cm of unoccluded ray hits as "seen" (honest surface patch!)
        newly_seen: list[int] = []
        if frame_seen_pts:
            pts_arr = np.vstack(frame_seen_pts)
            idxs = organ_tree.query_ball_point(pts_arr, r=1.0)
            for lst in idxs:
                for vi in lst:
                    if not seen_vertex_mask[vi]:
                        seen_vertex_mask[vi] = True
                        newly_seen.append(int(vi))
            cumulative_seen_pts += len(frame_seen_pts)

        # Build probe 3D basis vectors for Three.js matrix/orientation
        q_sh = q_f - origin_shift
        frames.append({
            "idx": f_idx,
            "rock_deg": round(float(sweep_rock_deg[f_idx]), 2),
            "pos": [round(float(v), 3) for v in q_sh],
            "x_axis": [round(float(v), 4) for v in x_f],
            "y_axis": [round(float(v), 4) for v in y_f],
            "z_axis": [round(float(v), 4) for v in r_f],  # +Z inward into body!
            "rays": rays_out,
            "slice_near": slice_near,
            "slice_far": slice_far,
            "blocked_angles_deg": blocked_angles,
            "newly_seen_verts": newly_seen,
            "seen_pct": round(100.0 * float(seen_vertex_mask.sum()) / max(1, len(organ_verts_world)), 1),
            "rays_hit": frame_hits,
            "rays_blocked": frame_blocked,
        })

    return {
        "window_name": candidate["window_name"],
        "probe_type": probe_type,
        "fan_deg": candidate["fan_deg"],
        "depth_cm": max_depth,
        "s_align": round(candidate["s_align"], 3),
        "d_skel_cm": round(candidate["d_skel_cm"], 2),
        "s_skel": round(candidate["s_skel"], 3),
        "target_dist_cm": round(candidate["target_dist_cm"], 2),
        "score": round(candidate["score"], 3),
        "total_rays_hit": total_rays_hit,
        "total_rays_blocked": total_rays_blocked,
        "final_seen_pct": round(100.0 * float(seen_vertex_mask.sum()) / max(1, len(organ_verts_world)), 1),
        "frames": frames,
    }
