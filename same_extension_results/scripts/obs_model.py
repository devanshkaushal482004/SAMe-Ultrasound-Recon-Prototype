"""Step 3 & 4: Corrected first-hit, bone+air-occluded visibility & US observation model.

Fixes the three bugs in the original demo visibility helper (`same_proto/viewer/acoustic.py`):
  1. Only FIRST-HIT (`argmin t`) front-facing mesh triangles are marked visible (no exit wall).
  2. NO 3D sphere expansion (`r = 1.0 cm`) around hit points (eliminates thyroid 100% artifact).
  3. Checks occlusion against REAL bone (ribs, sternum, costal cartilages, vertebrae)
     AND air-containing structures (lungs, trachea, colon gas proxy) from raw NIfTI masks.

Also implements the realistic ultrasound observation model (fallback since SonoGymLite is
not available locally):
  - probe footprint (55 deg convex sector or 4.5 cm linear array, max depth 15.0 cm)
  - real bone + air occlusion dropout
  - Gaussian surface noise along ray (sigma = 1.5 mm, configurable 1-2 mm)
  - random probe-pose error (2.0 mm translation, 2.0 deg rotation)
  - controlled partial-surface fraction extraction (10%, 30%, 50% of organ surface area)
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes
import trimesh

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "totalsegmentator" / "extracted"

BONE_PATTERNS = ("rib_right_*.nii.gz", "rib_left_*.nii.gz", "sternum.nii.gz", "costal_cartilages.nii.gz", "vertebrae_*.nii.gz")
AIR_PATTERNS = ("lung_*.nii.gz", "trachea.nii.gz", "colon.nii.gz")


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def _outward_mesh(verts_cm: np.ndarray, faces: np.ndarray) -> trimesh.Trimesh:
    mesh = trimesh.Trimesh(vertices=verts_cm, faces=faces, process=False)
    # Signed volume works even when marching-cubes meshes have minor non-manifold flags
    if mesh.volume < -1e-3:
        mesh.invert()
    elif abs(mesh.volume) <= 1e-3:
        fn = mesh.face_normals
        fc = mesh.triangles_center
        c = verts_cm.mean(axis=0)
        if float(np.mean(np.einsum("ij,ij->i", fc - c[None, :], fn))) < 0:
            mesh.invert()
    return mesh


def _load_union_mask_mesh_cm(seg_dir: Path, patterns: tuple[str, ...], step_size: int = 3, sigma: float = 0.7) -> trimesh.Trimesh | None:
    """Build a combined surface mesh in world cm (RAS+) from raw NIfTI segmentation files."""
    files: list[str] = []
    for pat in patterns:
        files.extend(glob.glob(str(seg_dir / pat)))
    if not files:
        return None
    ref = nib.load(files[0])
    union = np.zeros(ref.shape, dtype=bool)
    any_nonempty = False
    for fp in files:
        arr = np.asarray(nib.load(fp).dataobj) > 0
        if np.any(arr):
            union |= arr
            any_nonempty = True
    if not any_nonempty:
        return None

    # Crop tightly to active bbox + pad so smoothing + marching cubes runs in ~1s!
    nz = np.argwhere(union)
    lo = np.maximum(nz.min(axis=0) - 3, 0)
    hi = np.minimum(nz.max(axis=0) + 4, np.asarray(union.shape))
    crop = union[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    # Downsample BEFORE Gaussian smoothing for 8x faster build with ~2-3 mm rib fidelity
    if step_size >= 2:
        crop = crop[::step_size, ::step_size, ::step_size]
        eff_step = step_size
    else:
        eff_step = 1
    if sigma > 0:
        crop = gaussian_filter(crop, sigma=max(0.5, sigma / eff_step))
    if crop.max() < 0.4:
        return None
    verts_sub, faces, _, _ = marching_cubes(crop, level=0.4, step_size=1)
    verts_ijk = verts_sub * eff_step + lo[None, :]
    verts_cm = nib.affines.apply_affine(ref.affine, verts_ijk) / 10.0
    return trimesh.Trimesh(vertices=verts_cm, faces=faces, process=False)


def load_occluder_meshes(sid: str, cache_dir: Path | None = None) -> tuple[trimesh.Trimesh | None, trimesh.Trimesh | None]:
    """Load (bone_mesh, air_mesh) in world cm, caching compressed .npz if cache_dir given."""
    if cache_dir is not None:
        cp = cache_dir / f"occ_{sid}.npz"
        if cp.exists():
            z = np.load(cp)
            bm = trimesh.Trimesh(z["bv"], z["bf"], process=False) if "bv" in z.files and len(z["bv"]) > 0 else None
            am = trimesh.Trimesh(z["av"], z["af"], process=False) if "av" in z.files and len(z["av"]) > 0 else None
            return bm, am

    seg_dir = RAW_DIR / sid / "segmentations"
    bm = _load_union_mask_mesh_cm(seg_dir, BONE_PATTERNS, step_size=3, sigma=0.8)
    am = _load_union_mask_mesh_cm(seg_dir, AIR_PATTERNS, step_size=4, sigma=0.8)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        payload = {}
        if bm is not None:
            payload["bv"] = bm.vertices.astype(np.float32)
            payload["bf"] = bm.faces.astype(np.int32)
        if am is not None:
            payload["av"] = am.vertices.astype(np.float32)
            payload["af"] = am.faces.astype(np.int32)
        np.savez_compressed(cache_dir / f"occ_{sid}.npz", **payload)
    return bm, am


def build_ray_grid_for_pose(
    origin_cm: np.ndarray,
    beam_dir: np.ndarray,
    up_hint: np.ndarray,
    probe_type: str = "convex",
    fan_deg: float = 55.0,
    elev_deg: float = 28.0,
    n_az: int = 35,
    n_el: int = 19,
    linear_width_cm: float = 4.5,
    linear_sweep_cm: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a dense 3D bundle of rays representing a probe footprint + clinical tilt sweep."""
    r0 = _normalize(beam_dir)
    x_raw = np.cross(up_hint, r0)
    if np.linalg.norm(x_raw) < 1e-4:
        x_raw = np.cross(np.array([1.0, 0.0, 0.0]), r0)
    x0 = _normalize(x_raw)
    y0 = _normalize(np.cross(r0, x0))

    origins = []
    dirs = []
    if probe_type == "linear":
        lats = np.linspace(-linear_width_cm * 0.5, linear_width_cm * 0.5, n_az)
        elvs = np.linspace(-linear_sweep_cm * 0.5, linear_sweep_cm * 0.5, n_el)
        for dy in elvs:
            for dx in lats:
                origins.append(origin_cm + dx * x0 + dy * y0)
                dirs.append(r0)
    else:
        azs = np.deg2rad(np.linspace(-fan_deg * 0.5, fan_deg * 0.5, n_az))
        els = np.deg2rad(np.linspace(-elev_deg * 0.5, elev_deg * 0.5, n_el))
        for el in els:
            ce, se = np.cos(el), np.sin(el)
            r_el = _normalize(ce * r0 + se * y0)
            for az in azs:
                ca, sa = np.cos(az), np.sin(az)
                origins.append(origin_cm)
                dirs.append(_normalize(ca * r_el + sa * x0))
    return np.asarray(origins, dtype=np.float64), np.asarray(dirs, dtype=np.float64)


def _ray_mesh_first_hit(
    origins: np.ndarray,
    dirs: np.ndarray,
    mesh: trimesh.Trimesh | None,
    max_depth_cm: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (hit_t, hit_face_idx, hit_point) for each ray using BVH-free vectorized culling
    via trimesh's built-in `ray.intersects_id` when fast, or numpy Moller-Trumbore fallback."""
    n = len(origins)
    hit_t = np.full(n, np.inf, dtype=np.float64)
    hit_f = np.full(n, -1, dtype=np.int32)
    hit_p = np.zeros((n, 3), dtype=np.float64)
    if mesh is None or len(mesh.faces) == 0 or n == 0:
        return hit_t, hit_f, hit_p

    # Fast ray-triangle via numpy chunking with AABB prefilter (no rtree required)
    v0 = mesh.vertices[mesh.faces[:, 0]]
    v1 = mesh.vertices[mesh.faces[:, 1]]
    v2 = mesh.vertices[mesh.faces[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    # Broad-phase bounding box around all rays clipped to max_depth
    ray_ends = origins + dirs * max_depth_cm
    lo = np.minimum(origins.min(axis=0), ray_ends.min(axis=0)) - 0.2
    hi = np.maximum(origins.max(axis=0), ray_ends.max(axis=0)) + 0.2
    t_lo = np.minimum(np.minimum(v0, v1), v2)
    t_hi = np.maximum(np.maximum(v0, v1), v2)
    tri_mask = np.all((t_hi >= lo[None, :]) & (t_lo <= hi[None, :]), axis=1)
    tri_idx = np.where(tri_mask)[0]
    if tri_idx.size == 0:
        return hit_t, hit_f, hit_p

    v0_c, e1_c, e2_c = v0[tri_idx], e1[tri_idx], e2[tri_idx]

    # Process in modest ray batches for low memory & high cache speed
    chunk = 16
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        o = origins[i0:i1]  # (B, 3)
        d = dirs[i0:i1]     # (B, 3)
        # (B, T, 3)
        h = np.cross(d[:, None, :], e2_c[None, :, :])
        a = np.einsum("tj,btj->bt", e1_c, h)
        valid = np.abs(a) > 1e-8
        f = np.zeros_like(a)
        f[valid] = 1.0 / a[valid]
        s = o[:, None, :] - v0_c[None, :, :]
        u = f * np.einsum("btj,btj->bt", s, h)
        valid &= (u >= 0.0) & (u <= 1.0)
        q = np.cross(s, e1_c[None, :, :])
        v = f * np.einsum("bj,btj->bt", d, q)
        valid &= (v >= 0.0) & (u + v <= 1.0)
        t = f * np.einsum("tj,btj->bt", e2_c, q)
        valid &= (t > 1e-3) & (t <= max_depth_cm)
        t_masked = np.where(valid, t, np.inf)
        best_local = np.argmin(t_masked, axis=1)
        best_t = t_masked[np.arange(i1 - i0), best_local]
        has_hit = np.isfinite(best_t)
        if np.any(has_hit):
            for bi in np.where(has_hit)[0]:
                ri = i0 + int(bi)
                ti = float(best_t[bi])
                hit_t[ri] = ti
                hit_f[ri] = int(tri_idx[int(best_local[bi])])
                hit_p[ri] = o[bi] + ti * d[bi]
    return hit_t, hit_f, hit_p


def cast_visibility_and_observations(
    organ_mesh_cm: trimesh.Trimesh,
    bone_mesh_cm: trimesh.Trimesh | None,
    air_mesh_cm: trimesh.Trimesh | None,
    origins_cm: np.ndarray,
    dirs: np.ndarray,
    max_depth_cm: float = 15.0,
    noise_sigma_mm: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Cast rays with strict FIRST-HIT, FRONT-FACING, BONE+AIR-OCCLUDED rules.

    Returns exact visible face mask, area fraction, blocked-ray fraction among organ-aimed rays,
    and observed surface points (optionally perturbed by Gaussian noise along ray).
    """
    organ_mesh = _outward_mesh(organ_mesh_cm.vertices.copy(), organ_mesh_cm.faces.copy())
    t_org, f_org, p_org = _ray_mesh_first_hit(origins_cm, dirs, organ_mesh, max_depth_cm)
    t_bone, _, _ = _ray_mesh_first_hit(origins_cm, dirs, bone_mesh_cm, max_depth_cm)
    t_air, _, _ = _ray_mesh_first_hit(origins_cm, dirs, air_mesh_cm, max_depth_cm)

    t_occ = np.minimum(t_bone, t_air)
    aimed_at_organ = np.isfinite(t_org)
    blocked_bone = aimed_at_organ & (t_bone < t_org - 1e-3)
    blocked_air = aimed_at_organ & (t_air < t_org - 1e-3) & ~blocked_bone
    blocked = aimed_at_organ & (t_occ < t_org - 1e-3)

    # First-hit from outside skin probe is geometrically front-facing; reject near-grazing hits only
    face_normals = organ_mesh.face_normals
    unoccluded = aimed_at_organ & ~blocked
    front_ok = np.zeros_like(unoccluded)
    if np.any(unoccluded):
        idxs = np.where(unoccluded)[0]
        dots = np.einsum("ij,ij->i", face_normals[f_org[idxs]], dirs[idxs])
        front_ok[idxs] = np.abs(dots) > 0.08

    vis_face_mask = np.zeros(len(organ_mesh.faces), dtype=bool)
    if np.any(front_ok):
        vis_face_mask[np.unique(f_org[front_ok])] = True

    areas = organ_mesh.area_faces
    total_area = max(float(areas.sum()), 1e-8)
    seen_area = float(areas[vis_face_mask].sum())

    # Observed surface points (with optional Gaussian noise along beam direction)
    obs_pts = p_org[front_ok].copy()
    obs_normals = face_normals[f_org[front_ok]].copy()
    if len(obs_normals) > 0:
        # Ensure reported normal always opposes incoming beam (points outward toward probe)
        d_hits = dirs[front_ok]
        flip = np.einsum("ij,ij->i", obs_normals, d_hits) > 0
        obs_normals[flip] = -obs_normals[flip]
    obs_faces = f_org[front_ok].copy()
    if noise_sigma_mm > 0.0 and len(obs_pts) > 0:
        if rng is None:
            rng = np.random.default_rng(0)
        sigma_cm = noise_sigma_mm / 10.0
        noise_d = rng.normal(0.0, sigma_cm, size=(len(obs_pts), 1))
        obs_pts = obs_pts + noise_d * dirs[front_ok]

    n_aimed = int(aimed_at_organ.sum())
    n_blocked = int(blocked.sum())
    return {
        "visible_face_mask": vis_face_mask,
        "surface_seen_pct": 100.0 * seen_area / total_area,
        "rays_total": int(len(origins_cm)),
        "rays_aimed_at_organ": n_aimed,
        "rays_hit_visible": int(front_ok.sum()),
        "rays_blocked": n_blocked,
        "rays_blocked_bone": int(blocked_bone.sum()),
        "rays_blocked_air": int(blocked_air.sum()),
        "rays_blocked_pct": (100.0 * n_blocked / n_aimed) if n_aimed > 0 else 0.0,
        "obs_points_cm": obs_pts,
        "obs_normals": obs_normals,
        "obs_faces": obs_faces,
    }


def perturb_pose(
    origin_cm: np.ndarray,
    beam_dir: np.ndarray,
    up_hint: np.ndarray,
    trans_err_mm: float = 2.0,
    rot_err_deg: float = 2.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply realistic random probe-pose error (translation + small rotation)."""
    if rng is None:
        rng = np.random.default_rng(0)
    # Isotropic Gaussian scaled so RMS ~ trans_err_mm / 10 cm
    t_dir = _normalize(rng.normal(size=3))
    t_mag = abs(float(rng.normal(0.0, trans_err_mm / 10.0)))
    o_p = origin_cm + min(t_mag, 2.5 * trans_err_mm / 10.0) * t_dir
    rot_axis = _normalize(rng.normal(size=3))
    rot_ang = np.deg2rad(float(rng.normal(0.0, rot_err_deg)))
    R = Rotation.from_rotvec(rot_ang * rot_axis).as_matrix()
    return o_p, _normalize(R @ beam_dir), _normalize(R @ up_hint)


def sample_controlled_partial_surface(
    organ_mesh_cm: trimesh.Trimesh,
    bone_mesh_cm: trimesh.Trimesh | None,
    air_mesh_cm: trimesh.Trimesh | None,
    skin_origin_cm: np.ndarray,
    beam_dir: np.ndarray,
    up_hint: np.ndarray,
    target_frac: float,
    noise_sigma_mm: float = 1.5,
    trans_err_mm: float = 2.0,
    rot_err_deg: float = 2.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Generate realistic noisy ultrasound observations covering `target_frac` (0.1/0.3/0.5)
    of the TRUE right-kidney surface area using continuous bone+air-occluded face visibility.

    For each clinical view (with realistic pose perturbation), tests every front-facing kidney
    face center for unoccluded line-of-sight (<= 15 cm) against real bone + air meshes.
    Expands across adjacent clinical windows (subcostal/intercostal/flank/oblique) until
    total visible unoccluded surface area >= target_frac, then trims cleanly to the contiguous
    patch around the primary view's hit centroid matching target_frac.
    Adds Gaussian surface noise (sigma = 1.5 mm) along each viewing ray.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    organ_mesh = _outward_mesh(organ_mesh_cm.vertices.copy(), organ_mesh_cm.faces.copy())
    areas = organ_mesh.area_faces
    total_area = max(float(areas.sum()), 1e-8)
    face_centers = organ_mesh.triangles_center
    face_normals = organ_mesh.face_normals
    organ_c = organ_mesh.vertices.mean(axis=0)

    o0, d0, u0 = perturb_pose(skin_origin_cm, beam_dir, up_hint, trans_err_mm, rot_err_deg, rng)
    dist_cm = max(float(np.linalg.norm(organ_c - o0)), 6.0)
    x0 = _normalize(np.cross(u0, d0))
    y0 = _normalize(np.cross(d0, x0))

    # Ordered clinical view sweep starting from primary skin window
    view_specs = [(o0, d0)]
    extra_dirs = [
        _normalize(d0 + 0.50 * x0),
        _normalize(d0 - 0.50 * x0),
        _normalize(d0 + 0.45 * y0),
        _normalize(d0 - 0.45 * y0),
        _normalize(0.35 * d0 + 0.93 * x0),
        _normalize(0.35 * d0 - 0.93 * x0),
        _normalize(-0.55 * d0 + 0.83 * x0),
        _normalize(-0.55 * d0 - 0.83 * x0),
        _normalize(-d0),
    ]
    for ed in extra_dirs:
        eo = organ_c - ed * dist_cm
        eo, ed_p, _ = perturb_pose(eo, ed, u0, trans_err_mm, rot_err_deg, rng)
        view_specs.append((eo, ed_p))

    vis_mask = np.zeros(len(areas), dtype=bool)
    face_obs_pt = np.zeros((len(areas), 3), dtype=np.float64)
    primary_seed = None

    for vi, (vo, vd) in enumerate(view_specs):
        if float(areas[vis_mask].sum()) / total_area >= target_frac:
            break
        # Candidate faces: facing probe, within 15 cm max depth, and not yet marked visible
        vecs = face_centers - vo[None, :]
        dists = np.linalg.norm(vecs, axis=1)
        dirs_f = vecs / np.maximum(dists[:, None], 1e-8)
        front = np.einsum("ij,ij->i", face_normals, dirs_f) < -0.10
        in_fov = np.einsum("ij,j->i", dirs_f, vd) > np.cos(np.deg2rad(38.0))
        cand_idx = np.where((~vis_mask) & front & in_fov & (dists <= 15.0))[0]
        if cand_idx.size == 0:
            continue

        # Subsample evenly if thousands of faces exist on huge mesh, checking bone+air occlusion
        orig_arr = np.broadcast_to(vo, (cand_idx.size, 3)).copy()
        dir_arr = dirs_f[cand_idx]
        t_bone, _, _ = _ray_mesh_first_hit(orig_arr, dir_arr, bone_mesh_cm, max_depth_cm=15.0)
        t_air, _, _ = _ray_mesh_first_hit(orig_arr, dir_arr, air_mesh_cm, max_depth_cm=15.0)
        t_occ = np.minimum(t_bone, t_air)
        clear = t_occ >= (dists[cand_idx] - 0.15)
        ok_idx = cand_idx[clear]
        if ok_idx.size == 0:
            continue

        vis_mask[ok_idx] = True
        sigma_cm = noise_sigma_mm / 10.0
        noise_d = rng.normal(0.0, sigma_cm, size=(ok_idx.size, 1))
        face_obs_pt[ok_idx] = face_centers[ok_idx] + noise_d * dirs_f[ok_idx]
        if primary_seed is None:
            primary_seed = face_centers[ok_idx].mean(axis=0)

    if not np.any(vis_mask):
        return {
            "obs_points_cm": np.empty((0, 3), dtype=np.float64),
            "achieved_frac": 0.0,
            "target_frac": target_frac,
            "n_points": 0,
        }

    # Trim smoothly to a contiguous patch around primary_seed to match target_frac
    cur_frac = float(areas[vis_mask].sum()) / total_area
    if cur_frac > target_frac * 1.02:
        vis_idx = np.where(vis_mask)[0]
        seed = primary_seed if primary_seed is not None else face_centers[vis_idx].mean(axis=0)
        d_seed = np.linalg.norm(face_centers[vis_idx] - seed[None, :], axis=1)
        order = vis_idx[np.argsort(d_seed)]
        cum_area = np.cumsum(areas[order])
        cutoff = int(np.searchsorted(cum_area, target_frac * total_area)) + 1
        keep_mask = np.zeros(len(areas), dtype=bool)
        keep_mask[order[: min(cutoff, len(order))]] = True
        vis_mask = keep_mask

    achieved_frac = float(areas[vis_mask].sum()) / total_area
    obs_pts = face_obs_pt[vis_mask]
    # Subsample evenly to max 300 points for balanced, fast MAP optimization
    if len(obs_pts) > 300:
        idx = np.linspace(0, len(obs_pts) - 1, 300, dtype=int)
        obs_pts = obs_pts[idx]

    return {
        "obs_points_cm": obs_pts,
        "achieved_frac": achieved_frac,
        "target_frac": target_frac,
        "n_points": int(len(obs_pts)),
    }
