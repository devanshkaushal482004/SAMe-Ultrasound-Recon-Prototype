"""Canonical Phase 1–2 Metrics Module (obeys CANONICAL_PROTOCOL.md).

Fixes Flaws 2.1, 4.2, 4.3:
  - True voxelized closed-mesh 3D Dice & 3D IoU (NO convex hulls! Preserves kidney hilum,
    liver/pancreas concavities, C-shaped thyroid, and curved aorta/IVC!).
  - True SYMMETRIC hidden-surface ASSD (penalizes BOTH missed GT hidden walls AND bloated/
    misplaced predicted hidden walls sticking out into empty space!).
  - Single unified metric dict used identically by Stage 2, Step 5, Step 6, and Option B.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_fill_holes
from scipy.spatial import cKDTree
import trimesh


def rasterize_mesh_to_grid(
    verts: np.ndarray,
    faces: np.ndarray,
    bmin: np.ndarray,
    shape: tuple[int, int, int],
    pitch: float,
) -> np.ndarray:
    """Fast, exact-ish voxel occupancy grid of a closed mesh on a shared bbox grid.

    Uses dense triangle-surface sampling mapped onto voxels + per-axis 3D hole filling
    (`binary_fill_holes` across X/Y/Z slices takes majority vote) so concavities such as
    the kidney hilum, liver notch, and curved aorta stay genuinely hollow/concave!
    """
    nx, ny, nz = shape
    occ_s = np.zeros(shape, dtype=bool)
    m = trimesh.Trimesh(verts, faces, process=False)
    # Sample surface densely relative to pitch so shell is watertight at voxel scale
    area = float(max(m.area, 1e-3))
    n_pts = int(np.clip(area / max(pitch * pitch * 0.22, 1e-3), 800, 14000))
    pts, _ = trimesh.sample.sample_surface(m, n_pts, seed=42)
    pts_all = np.vstack([verts, pts])
    ijk = np.floor((pts_all - bmin[None, :]) / pitch).astype(np.int32)
    ok = (
        (ijk[:, 0] >= 0) & (ijk[:, 0] < nx)
        & (ijk[:, 1] >= 0) & (ijk[:, 1] < ny)
        & (ijk[:, 2] >= 0) & (ijk[:, 2] < nz)
    )
    ijk = ijk[ok]
    if len(ijk) == 0:
        return occ_s
    occ_s[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

    # Fill 2D interior loops along all 3 orthogonal slice directions and require >= 2/3 agreement!
    # Requiring >= 2/3 prevents filling open exterior concavities (like a C-shaped curve or hilum)!
    fx = np.zeros_like(occ_s)
    for i in range(nx):
        if occ_s[i].any():
            fx[i] = binary_fill_holes(occ_s[i])
    fy = np.zeros_like(occ_s)
    for j in range(ny):
        if occ_s[:, j].any():
            fy[:, j] = binary_fill_holes(occ_s[:, j])
    fz = np.zeros_like(occ_s)
    for k in range(nz):
        if occ_s[:, :, k].any():
            fz[:, :, k] = binary_fill_holes(occ_s[:, :, k])
    votes = fx.astype(np.uint8) + fy.astype(np.uint8) + fz.astype(np.uint8)
    return occ_s | (votes >= 2)


def true_voxel_iou_and_dice(
    va: np.ndarray,
    fa: np.ndarray,
    vb: np.ndarray,
    fb: np.ndarray,
    target_max_voxels: int = 120000,
) -> tuple[float, float]:
    """Compute true voxelized volumetric 3D IoU and 3D Dice between two closed meshes."""
    ba0, ba1 = va.min(0), va.max(0)
    bb0, bb1 = vb.min(0), vb.max(0)
    # Disjoint bounding boxes -> exact 0
    if np.any(ba1 < bb0) or np.any(bb1 < ba0):
        return 0.0, 0.0
    bmin = np.minimum(ba0, bb0)
    bmax = np.maximum(ba1, bb1)
    ext = np.maximum(bmax - bmin, 0.5)
    # Choose pitch so total grid fits cleanly under target_max_voxels (typically 0.35 - 0.65 cm)
    pitch = float(max(0.32, np.cbrt(np.prod(ext) / target_max_voxels)))
    bmin = bmin - pitch
    bmax = bmax + pitch
    shape_a = np.ceil((bmax - bmin) / pitch).astype(int) + 1
    shape = (int(shape_a[0]), int(shape_a[1]), int(shape_a[2]))
    if shape[0] * shape[1] * shape[2] > 350000:
        pitch *= float(np.cbrt((shape[0] * shape[1] * shape[2]) / 200000.0))
        shape_a = np.ceil((bmax - bmin) / pitch).astype(int) + 1
        shape = (int(shape_a[0]), int(shape_a[1]), int(shape_a[2]))

    oa = rasterize_mesh_to_grid(va, fa, bmin, shape, pitch)
    ob = rasterize_mesh_to_grid(vb, fb, bmin, shape, pitch)
    inter = int(np.sum(oa & ob))
    union = int(np.sum(oa | ob))
    sa = int(np.sum(oa))
    sb = int(np.sum(ob))
    iou = float(inter / union) if union > 0 else 0.0
    dice = float(2.0 * inter / (sa + sb)) if (sa + sb) > 0 else 0.0
    return iou, dice


def compute_canonical_metrics(
    pred_v: np.ndarray,
    pred_f: np.ndarray,
    gt_m: trimesh.Trimesh,
    seen_mask_gt: np.ndarray | None = None,
    obs_pts_cm: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Canonical metrics per CANONICAL_PROTOCOL.md (symmetric ASSD, symmetric hidden ASSD, TRUE voxel Dice/IoU)."""
    pm = trimesh.Trimesh(pred_v, pred_f, process=False)
    p_pts, _ = trimesh.sample.sample_surface(pm, 1200, seed=seed)
    g_pts, g_fid = trimesh.sample.sample_surface(gt_m, 1200, seed=seed + 7)
    tp = cKDTree(p_pts)
    tg = cKDTree(g_pts)
    d_p2g, _ = tg.query(p_pts, k=1)
    d_g2p, _ = tp.query(g_pts, k=1)

    assd = 0.5 * (float(d_p2g.mean()) + float(d_g2p.mean())) * 10.0
    hd95 = float(np.percentile(np.concatenate([d_p2g, d_g2p]), 95)) * 10.0
    cent = float(np.linalg.norm(pred_v.mean(0) - gt_m.vertices.mean(0)) * 10.0)

    # Symmetric hidden-surface ASSD (Flaw 4.2 fix!):
    #   GT hidden points: triangles NOT in `seen_mask_gt`
    #   Pred hidden points: sampled points > 0.65 cm from any observed contour/ray point
    seen_assd = float("nan")
    hid_assd = assd
    if seen_mask_gt is not None and len(seen_mask_gt) == len(gt_m.faces):
        sm_g = seen_mask_gt[g_fid]
        if sm_g.any():
            # Symmetric seen distance using pred points near observed region if available
            if obs_pts_cm is not None and len(obs_pts_cm) >= 6:
                d_po, _ = cKDTree(obs_pts_cm).query(p_pts, k=1)
                sm_p = d_po <= 0.65
                if sm_p.any():
                    seen_assd = 0.5 * (float(d_g2p[sm_g].mean()) + float(d_p2g[sm_p].mean())) * 10.0
                else:
                    seen_assd = float(d_g2p[sm_g].mean()) * 10.0
                if (~sm_g).any() and (~sm_p).any():
                    hid_assd = 0.5 * (float(d_g2p[~sm_g].mean()) + float(d_p2g[~sm_p].mean())) * 10.0
                elif (~sm_g).any():
                    hid_assd = float(d_g2p[~sm_g].mean()) * 10.0
                elif (~sm_p).any():
                    hid_assd = float(d_p2g[~sm_p].mean()) * 10.0
            else:
                # Fallback: infer pred hidden points by proximity to GT seen points
                g_seen_pts = g_pts[sm_g]
                d_ps, _ = cKDTree(g_seen_pts).query(p_pts, k=1)
                sm_p = d_ps <= 0.85
                seen_assd = float(d_g2p[sm_g].mean()) * 10.0
                if (~sm_g).any() and (~sm_p).any():
                    hid_assd = 0.5 * (float(d_g2p[~sm_g].mean()) + float(d_p2g[~sm_p].mean())) * 10.0
                elif (~sm_g).any():
                    hid_assd = float(d_g2p[~sm_g].mean()) * 10.0

    iou_v, dice_v = true_voxel_iou_and_dice(pred_v, pred_f, np.asarray(gt_m.vertices, np.float64), np.asarray(gt_m.faces, np.int32))
    return {
        "assd_mm": assd,
        "hidden_assd_mm": hid_assd,
        "seen_assd_mm": seen_assd,
        "hd95_mm": hd95,
        "dice": dice_v,
        "iou_3d": iou_v,
        "centroid_err_mm": cent,
    }
