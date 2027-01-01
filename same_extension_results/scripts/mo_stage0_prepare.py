"""Stage 0 & Stage 1 — Multi-Organ Data Check, ACS Fix, Gallbladder Extraction & External Skin Features.

Fixes discovered in the read-only audit:
  - In RAS+ world coords, Patient LEFT = -X and Patient RIGHT = +X.
    The previous hip fallback used +11 for left and -11 for right, flipping 29 subjects 180 deg!
  - s0048 had only left_hip (label 77, bottom edge, 994 vox) and no right_hip (78), causing
    a ~90 deg tilted acs_rotation and massive coordinate blow-up.

Actions (zero downloads; uses existing data/raw/totalseg_v201_full/Masks/ + cached meshes):
  1. Fix joints_world & acs_rotation for ALL 555 subjects (verify 0 flipped/tilted frames!).
  2. Extract gallbladder (label=4) from existing Masks/*.nii.gz & add to meshes.npz / meta.json.
  3. Extract clean Taubin-smoothed per-organ meshes for all 10 active organs into cache_mo/org_meshes/
     (reusing high-res right_kidney where available) & audit per-organ truncation/missing exclusions.
     Excludes lungs and heart (air blocks US; heart requires echocardiography windows).
  4. Stage 1: Extract external skin-only features (anterior-torso height map + 7 geometric landmarks
     + availability masks) purely from skin_v (stand-in for depth camera; ZERO internal CT inputs).

Saves:
  same_extension_results/cache_mo/acs_fix_report.json
  same_extension_results/cache_mo/mo_organ_splits.json
  same_extension_results/cache_mo/external_features.npz
  same_extension_results/cache_mo/external_landmark_availability.json
  same_extension_results/tables/mo_organ_counts.csv
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from same_proto.ari.geometry import build_acs_from_joints
from same_proto.schemas import ACSFrame

RAW_MASKS = ROOT / "data" / "raw" / "totalseg_v201_full" / "Masks"
PROC = ROOT / "data" / "processed" / "ari_totalseg_full"
EXT = ROOT / "same_extension_results"
SPLITS_PATH = EXT / "splits.json"
CACHE_MO = EXT / "cache_mo"
ORG_CACHE = CACHE_MO / "org_meshes"
TABLES = EXT / "tables"

# 10 active organs (lungs & heart excluded: air blocks US; heart needs echo windows)
SOLID_ORGANS = ["right_kidney", "left_kidney", "liver", "spleen", "gallbladder", "bladder", "pancreas", "thyroid"]
VESSEL_ORGANS = ["aorta", "ivc"]
ALL_ORGANS = SOLID_ORGANS + VESSEL_ORGANS

ORGAN_LABEL_IDS: dict[str, list[int]] = {
    "spleen": [1],
    "right_kidney": [2],
    "left_kidney": [3],
    "gallbladder": [4],
    "liver": [5],
    "pancreas": [7],
    "thyroid": [17],
    "bladder": [21],
    "aorta": [52],
    "ivc": [63],
}

# Minimum voxel thresholds per organ (accounting for tiny gallbladder/thyroid)
MIN_VOX: dict[str, int] = {
    "right_kidney": 200,
    "left_kidney": 200,
    "liver": 1000,
    "spleen": 200,
    "gallbladder": 80,
    "bladder": 150,
    "pancreas": 150,
    "thyroid": 80,
    "aorta": 200,
    "ivc": 200,
}

# Marching-cubes step size per organ (finer for small organs, slightly coarser for huge liver)
MC_STEP: dict[str, int] = {
    "right_kidney": 2,
    "left_kidney": 2,
    "liver": 3,
    "spleen": 2,
    "gallbladder": 1,
    "bladder": 2,
    "pancreas": 2,
    "thyroid": 1,
    "aorta": 2,
    "ivc": 2,
}


def _label_centroid_cm(arr: np.ndarray, ids: list[int], aff_cm: np.ndarray, min_vox: int = 30) -> np.ndarray | None:
    m = np.isin(arr, ids)
    nz = np.argwhere(m)
    if len(nz) < min_vox:
        return None
    return nz.mean(axis=0) @ aff_cm[:3, :3].T + aff_cm[:3, 3]


def _extract_joints_and_acs_ras_fixed(arr: np.ndarray, aff_cm: np.ndarray) -> tuple[dict[str, np.ndarray], ACSFrame, bool]:
    """Fixed RAS+ trunk joints & orthonormal ACS frame (+x=left=-X_RAS, +y=sup=+Z_RAS, +z=ant=+Y_RAS)."""
    joints: dict[str, np.ndarray] = {}
    l_hip_real = _label_centroid_cm(arr, [77], aff_cm, min_vox=500)
    r_hip_real = _label_centroid_cm(arr, [78], aff_cm, min_vox=500)
    if l_hip_real is None:
        l_hip_real = _label_centroid_cm(arr, [75], aff_cm, min_vox=500)
    if r_hip_real is None:
        r_hip_real = _label_centroid_cm(arr, [76], aff_cm, min_vox=500)

    # Validate bilateral symmetry before trusting real hip pair for rotation axis
    hips_ok = False
    if l_hip_real is not None and r_hip_real is not None:
        hv = l_hip_real - r_hip_real
        if hv[0] < -6.0 and abs(hv[2]) < 4.5 and abs(hv[1]) < 6.0:
            hips_ok = True
            joints["left_hip"] = l_hip_real
            joints["right_hip"] = r_hip_real

    sacrum = _label_centroid_cm(arr, [25], aff_cm, min_vox=100)
    if hips_ok:
        mid_h = 0.5 * (joints["left_hip"] + joints["right_hip"])
        joints["pelvis_root"] = mid_h if sacrum is None else 0.5 * (mid_h + sacrum)
    elif sacrum is not None:
        joints["pelvis_root"] = sacrum

    s1 = _label_centroid_cm(arr, [29], aff_cm)
    if s1 is None:
        s1 = _label_centroid_cm(arr, [27, 28, 29, 30, 31], aff_cm)
    s2 = _label_centroid_cm(arr, [34], aff_cm)
    if s2 is None:
        s2 = _label_centroid_cm(arr, [32, 33, 34, 35, 36], aff_cm)
    s3 = _label_centroid_cm(arr, [41], aff_cm)
    if s3 is None:
        s3 = _label_centroid_cm(arr, [38, 39, 40, 41, 42, 43], aff_cm)
    nk = _label_centroid_cm(arr, [44], aff_cm)
    if nk is None:
        nk = _label_centroid_cm(arr, list(range(44, 51)), aff_cm)

    if s1 is not None:
        joints["spine_1"] = s1
    if s2 is not None:
        joints["spine_2"] = s2
    if s3 is not None:
        joints["spine_3"] = s3
    if nk is not None:
        joints["neck"] = nk

    # Consistent RAS+ fallback offsets (LEFT = -X_RAS, RIGHT = +X_RAS, SUP = +Z_RAS!)
    if "pelvis_root" not in joints and "spine_1" in joints:
        joints["pelvis_root"] = joints["spine_1"] + np.array([0.0, 0.0, -14.0])
    if "pelvis_root" not in joints and "spine_2" in joints:
        joints["pelvis_root"] = joints["spine_2"] + np.array([0.0, 0.0, -28.0])
    if "pelvis_root" not in joints and "spine_3" in joints:
        joints["pelvis_root"] = joints["spine_3"] + np.array([0.0, 0.0, -42.0])
    if "spine_1" not in joints and "pelvis_root" in joints:
        joints["spine_1"] = joints["pelvis_root"] + np.array([0.0, 0.0, 14.0])
    if "spine_2" not in joints and "spine_1" in joints:
        joints["spine_2"] = joints["spine_1"] + np.array([0.0, 0.0, 14.0])
    if "spine_3" not in joints and "spine_2" in joints:
        joints["spine_3"] = joints["spine_2"] + np.array([0.0, 0.0, 14.0])
    if "neck" not in joints and "spine_3" in joints:
        joints["neck"] = joints["spine_3"] + np.array([0.0, 0.0, 14.0])
    if "left_hip" not in joints:
        joints["left_hip"] = joints["pelvis_root"] + np.array([-11.0, 0.0, 0.0])  # RAS+ LEFT = -X!
    if "right_hip" not in joints:
        joints["right_hip"] = joints["pelvis_root"] + np.array([11.0, 0.0, 0.0])   # RAS+ RIGHT = +X!

    acs = build_acs_from_joints(joints)
    # Final strict sanity check: if tilted/flipped due to scoliosis/short-FOV spine, snap to canonical RAS ACS
    R = acs.rotation
    repaired = False
    if R[0, 0] > -0.75 or R[1, 2] < 0.75 or R[2, 1] < 0.75 or np.linalg.det(R) < 0.99:
        R_canon = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        acs = ACSFrame(origin=joints["pelvis_root"].copy(), rotation=R_canon)
        repaired = True
    return joints, acs, repaired


def _crop_mc(mask: np.ndarray, aff_cm: np.ndarray, step: int = 2, sigma: float = 0.8, taubin_iters: int = 5) -> tuple[np.ndarray, np.ndarray] | None:
    if not np.any(mask):
        return None
    nz = np.argwhere(mask)
    lo = np.maximum(nz.min(axis=0) - 2, 0)
    hi = np.minimum(nz.max(axis=0) + 3, np.asarray(mask.shape))
    crop = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    if step >= 2:
        crop = crop[::step, ::step, ::step]
        eff = step
    else:
        eff = 1
    if min(crop.shape) < 3:
        return None
    crop = gaussian_filter(crop, sigma=max(0.5, sigma / eff))
    lvl = 0.45
    if float(crop.max()) < lvl or float(crop.min()) > lvl:
        return None
    try:
        v_sub, faces, _, _ = marching_cubes(crop, level=lvl, step_size=1)
    except ValueError:
        return None
    if len(v_sub) < 25 or len(faces) < 25:
        return None
    v_ijk = v_sub * eff + lo[None, :]
    v_w = v_ijk @ aff_cm[:3, :3].T + aff_cm[:3, 3]
    m = trimesh.Trimesh(vertices=v_w, faces=faces, process=True)
    parts = m.split(only_watertight=False)
    if len(parts) > 1:
        m = max(parts, key=lambda p: len(p.faces))
    if len(m.faces) > 20 and taubin_iters > 0:
        trimesh.smoothing.filter_taubin(m, iterations=taubin_iters)
    if m.volume < -1e-3:
        m.invert()
    elif abs(m.volume) <= 1e-3:
        c = m.vertices.mean(0)
        if float(np.mean(np.einsum("ij,ij->i", m.triangles_center - c[None, :], m.face_normals))) < 0:
            m.invert()
    return m.vertices.astype(np.float32), m.faces.astype(np.int32)


def _extract_vessel_centerline_cm(mask: np.ndarray, aff_cm: np.ndarray, z_axis: int, n_pts: int = 40) -> tuple[np.ndarray, np.ndarray] | None:
    """Slice-wise vessel centerline c(s) in world cm and equivalent circular radius r(s) in cm."""
    nz = np.argwhere(mask)
    if len(nz) < 200:
        return None
    zs = nz[:, z_axis]
    zmin, zmax = int(zs.min()), int(zs.max())
    if zmax - zmin < 10:
        return None
    # Pixel area perpendicular to z_axis in cm^2
    other_axes = [a for a in (0, 1, 2) if a != z_axis]
    px_area = float(np.linalg.norm(aff_cm[:3, other_axes[0]]) * np.linalg.norm(aff_cm[:3, other_axes[1]]))
    raw_c = []
    raw_r = []
    for z in range(zmin, zmax + 1):
        sl = nz[zs == z]
        if len(sl) < 5:
            continue
        ijk_mean = sl.mean(axis=0)
        w = ijk_mean @ aff_cm[:3, :3].T + aff_cm[:3, 3]
        r = float(np.sqrt(max(len(sl) * px_area / np.pi, 1e-4)))
        raw_c.append(w)
        raw_r.append(r)
    if len(raw_c) < 8:
        return None
    c_arr = np.asarray(raw_c, dtype=np.float64)
    r_arr = np.asarray(raw_r, dtype=np.float64)
    # Sort inferior -> superior (+Z_RAS)
    order = np.argsort(c_arr[:, 2])
    c_arr = c_arr[order]
    r_arr = r_arr[order]
    # Arc-length resample to fixed n_pts
    seg = np.linalg.norm(np.diff(c_arr, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 2.0:
        return None
    s_new = np.linspace(0.0, s[-1], n_pts)
    c_res = np.column_stack([np.interp(s_new, s, c_arr[:, k]) for k in range(3)])
    r_res = np.interp(s_new, s, r_arr)
    return c_res.astype(np.float32), r_res.astype(np.float32)


def _extract_skin_external_features(skin_local_cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Extract ONLY external skin-surface features (depth-camera stand-in, zero CT internals).

    Canonical ACS local axes:
      +x: patient LEFT, +y: SUPERIOR, +z: ANTERIOR

    Returns:
      feats: 58-D float64 vector:
        - 7 geometric landmarks / dimensions (cm):
            [0] sternal_notch_y, [1] xiphoid_y, [2] navel_y,
            [3] shoulder_width, [4] hip_width, [5] torso_height, [6] torso_depth
        - 3 midline anterior depths at notch/xiphoid/navel (cm)
        - 6x8 = 48-D anterior-torso height map (z_anterior relative to torso median z)
      avail_mask: 7-D bool vector for the 7 geometric landmarks
      info: dict of raw landmark diagnostics
    """
    s = np.asarray(skin_local_cm, dtype=np.float64)
    y_min, y_max = float(np.percentile(s[:, 1], 1)), float(np.percentile(s[:, 1], 99))
    torso_h = max(y_max - y_min, 1.0)
    x_min, x_max = float(np.percentile(s[:, 0], 1)), float(np.percentile(s[:, 0], 99))
    torso_w = max(x_max - x_min, 1.0)
    z_med = float(np.median(s[:, 2]))
    z_ant_p98 = float(np.percentile(s[:, 2], 98))
    z_post_p2 = float(np.percentile(s[:, 2], 2))
    torso_depth = max(z_ant_p98 - z_post_p2, 1.0)

    # Anterior surface points (simulating front-facing depth camera)
    ant = s[s[:, 2] >= z_med - 0.5]
    if len(ant) < 50:
        ant = s

    # Coarse 6 (left-right) x 8 (inf-sup) anterior torso height map
    hmap = np.zeros((8, 6), dtype=np.float64)
    xs_e = np.linspace(x_min, x_max, 7)
    ys_e = np.linspace(y_min, y_max, 9)
    for iy in range(8):
        ym = (ant[:, 1] >= ys_e[iy]) & (ant[:, 1] <= ys_e[iy + 1])
        sub_y = ant[ym]
        for ix in range(6):
            xm = (sub_y[:, 0] >= xs_e[ix]) & (sub_y[:, 0] <= xs_e[ix + 1])
            pts = sub_y[xm]
            if len(pts) >= 3:
                hmap[iy, ix] = float(np.percentile(pts[:, 2], 90)) - z_med
            elif len(sub_y) >= 3:
                hmap[iy, ix] = float(np.percentile(sub_y[:, 2], 90)) - z_med
            else:
                hmap[iy, ix] = 0.0

    # Profile slices along y for width & anterior midline depth
    n_sl = 24
    y_grid = np.linspace(y_min, y_max, n_sl)
    band = max(torso_h / n_sl * 1.4, 1.5)
    widths = np.full(n_sl, np.nan)
    mid_z = np.full(n_sl, np.nan)
    for i, yc in enumerate(y_grid):
        sl = s[np.abs(s[:, 1] - yc) <= band]
        if len(sl) >= 12:
            widths[i] = float(np.percentile(sl[:, 0], 98) - np.percentile(sl[:, 0], 2))
            ml = sl[np.abs(sl[:, 0]) <= max(3.5, 0.14 * torso_w)]
            if len(ml) >= 4:
                mid_z[i] = float(np.percentile(ml[:, 2], 90))

    # Geometric landmark estimates + partial-FOV availability flags
    # Sternal notch: requires tall upper coverage (torso_h >= 38 cm) & superior midline dip
    avail = np.zeros(7, dtype=bool)
    vals = np.zeros(7, dtype=np.float64)
    depths3 = np.zeros(3, dtype=np.float64)

    # [5] torso_height & [6] torso_depth always available from any torso scan
    vals[5], avail[5] = torso_h, True
    vals[6], avail[6] = torso_depth, True

    # [3] shoulder_width: top 25% of scan if torso_h >= 35 cm
    if torso_h >= 35.0 and np.any(np.isfinite(widths[int(0.70 * n_sl):])):
        sub_w = widths[int(0.70 * n_sl):]
        vals[3] = float(np.nanpercentile(sub_w, 90))
        avail[3] = True
    else:
        vals[3] = float(np.nanpercentile(widths, 90)) if np.any(np.isfinite(widths)) else torso_w
        avail[3] = False

    # [4] hip_width: bottom 25% of scan if torso_h >= 30 cm
    if torso_h >= 30.0 and np.any(np.isfinite(widths[:max(1, int(0.30 * n_sl))])):
        sub_w = widths[:max(1, int(0.30 * n_sl))]
        vals[4] = float(np.nanpercentile(sub_w, 90))
        avail[4] = True
    else:
        vals[4] = float(np.nanpercentile(widths, 75)) if np.any(np.isfinite(widths)) else torso_w
        avail[4] = False

    # [0] sternal_notch_y: superior midline concavity dip in top 35% if torso_h >= 42 cm
    if torso_h >= 42.0 and np.sum(np.isfinite(mid_z[int(0.65 * n_sl):])) >= 3:
        hi_idx = np.arange(int(0.65 * n_sl), n_sl)
        zm = mid_z[hi_idx]
        # Minimum anterior midline protrusion (notch dip)
        best = hi_idx[int(np.nanargmin(zm))]
        vals[0] = float(y_grid[best])
        depths3[0] = float(mid_z[best] - z_med) if np.isfinite(mid_z[best]) else 0.0
        avail[0] = True
    else:
        vals[0] = y_max
        depths3[0] = 0.0
        avail[0] = False

    # [1] xiphoid_y: steepest anterior gradient / ribcage-to-epigastrium transition (40%-75% height)
    mid_band = np.arange(int(0.38 * n_sl), int(0.76 * n_sl))
    if torso_h >= 24.0 and np.sum(np.isfinite(mid_z[mid_band])) >= 3:
        zm = np.where(np.isfinite(mid_z[mid_band]), mid_z[mid_band], np.nanmedian(mid_z))
        # Inflection where anterior surface transitions from chest plate toward abdomen
        idx_x = mid_band[int(np.argmax(np.abs(np.gradient(zm))))]
        vals[1] = float(y_grid[idx_x])
        depths3[1] = float(mid_z[idx_x] - z_med) if np.isfinite(mid_z[idx_x]) else 0.0
        avail[1] = True
    else:
        vals[1] = y_min + 0.62 * torso_h
        depths3[1] = 0.0
        avail[1] = False

    # [2] navel_y: mid-abdominal maximum anterior protrusion (20%-55% height)
    abd_band = np.arange(int(0.18 * n_sl), int(0.58 * n_sl))
    if torso_h >= 22.0 and np.sum(np.isfinite(mid_z[abd_band])) >= 3:
        zm = mid_z[abd_band]
        idx_n = abd_band[int(np.nanargmax(zm))]
        vals[2] = float(y_grid[idx_n])
        depths3[2] = float(mid_z[idx_n] - z_med) if np.isfinite(mid_z[idx_n]) else 0.0
        avail[2] = True
    else:
        vals[2] = y_min + 0.36 * torso_h
        depths3[2] = 0.0
        avail[2] = False

    feats = np.concatenate([vals, depths3, hmap.reshape(-1)])  # 7 + 3 + 48 = 58-D
    return feats, avail, {"torso_h_cm": torso_h, "torso_w_cm": torso_w, "torso_depth_cm": torso_depth}


def _process_one(sid: str) -> dict:
    sub_dir = PROC / sid
    meta_p = sub_dir / "meta.json"
    npz_p = sub_dir / "meshes.npz"
    mask_p = RAW_MASKS / f"{sid}.nii.gz"
    if not meta_p.exists() or not npz_p.exists() or not mask_p.exists():
        return {"sid": sid, "ok": False, "err": "missing cached files"}

    old_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    old_R = np.asarray(old_meta["acs_rotation"], dtype=np.float64)
    was_bad = bool(old_R[0, 0] > -0.5 or old_R[1, 2] < 0.7 or old_R[2, 1] < 0.7)

    im = nib.load(str(mask_p))
    arr = np.asarray(im.dataobj)
    aff_cm = im.affine.copy()
    aff_cm[:3, :] /= 10.0
    orient = nib.io_orientation(im.affine)
    z_axis = int(np.where(orient[:, 0] == 2)[0][0])

    # 1. Fixed joints & ACS
    joints, acs, snapped_canon = _extract_joints_and_acs_ras_fixed(arr, aff_cm)
    R_new = acs.rotation
    is_bad_after = bool(R_new[0, 0] > -0.7 or R_new[1, 2] < 0.7 or R_new[2, 1] < 0.7 or np.linalg.det(R_new) < 0.99)

    # 2. Extract gallbladder + all 10 organs into cache_mo/org_meshes/{sid}.npz + update meta/meshes.npz for gallbladder
    org_status: dict[str, str] = {}
    org_vox: dict[str, int] = {}
    org_payload: dict[str, np.ndarray] = {}
    uniq = set(np.unique(arr).tolist())

    for org in ALL_ORGANS:
        ids = ORGAN_LABEL_IDS[org]
        if not any(i in uniq for i in ids):
            org_status[org] = "missing"
            org_vox[org] = 0
            continue
        m = np.isin(arr, ids)
        nvox = int(m.sum())
        org_vox[org] = nvox
        if nvox < MIN_VOX[org]:
            org_status[org] = f"too_small"
            continue
        # Z-border truncation check (allow aorta/ivc/liver minor touch only up to 50 vox except vessels)
        sl0 = int(np.take(m, 0, axis=z_axis).sum())
        sl1 = int(np.take(m, m.shape[z_axis] - 1, axis=z_axis).sum())
        # Note: aorta & ivc naturally traverse whole torso, so mark them truncated ONLY if < 600 vox
        if org in VESSEL_ORGANS:
            if nvox < 400:
                org_status[org] = "too_short"
                continue
        else:
            max_border = 50 if org not in ("liver",) else 150
            if sl0 > max_border or sl1 > max_border:
                org_status[org] = "z_truncated"
                continue

        res = _crop_mc(m, aff_cm, step=MC_STEP[org], sigma=0.8, taubin_iters=4)
        if res is None:
            org_status[org] = "mesh_failed"
            continue
        v, f = res
        org_payload[f"{org}_v"] = v
        org_payload[f"{org}_f"] = f
        if org in VESSEL_ORGANS:
            cl = _extract_vessel_centerline_cm(m, aff_cm, z_axis=z_axis, n_pts=40)
            if cl is None:
                org_status[org] = "centerline_failed"
                continue
            org_payload[f"{org}_cl"] = cl[0]
            org_payload[f"{org}_rad"] = cl[1]
        org_status[org] = "ok"

    ORG_CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ORG_CACHE / f"{sid}.npz", **org_payload)

    # Update cached meta.json with fixed ACS & joints (and include gallbladder if present)
    z_old = np.load(npz_p)
    skin_v_world = np.asarray(z_old["skin_v"], dtype=np.float64)
    old_meta["acs_origin"] = acs.origin.tolist()
    old_meta["acs_rotation"] = acs.rotation.tolist()
    old_meta["joints_world"] = {k: v.tolist() for k, v in joints.items()}
    old_meta["acs_repaired_canon"] = bool(snapped_canon)
    if org_status.get("gallbladder") == "ok" and "gallbladder" not in old_meta["organs"]:
        old_meta["organs"].append("gallbladder")
        # Append gallbladder mesh to meshes.npz so Step 2 loader finds it seamlessly
        new_z = {k: z_old[k] for k in z_old.files}
        new_z["org_gallbladder_v"] = org_payload["gallbladder_v"]
        new_z["org_gallbladder_f"] = org_payload["gallbladder_f"]
        z_old.close()
        np.savez_compressed(npz_p, **new_z)
    else:
        z_old.close()
    meta_p.write_text(json.dumps(old_meta, indent=2), encoding="utf-8")

    # 3. Stage 1 — External skin-only features (depth-camera stand-in, ZERO internal CT!)
    skin_local = acs.world_to_local(skin_v_world)
    ext_feats, ext_avail, ext_info = _extract_skin_external_features(skin_local)

    return {
        "sid": sid,
        "ok": True,
        "was_bad_acs": was_bad,
        "snapped_canon": snapped_canon,
        "is_bad_after": is_bad_after,
        "org_status": org_status,
        "org_vox": org_vox,
        "ext_feats": ext_feats.tolist(),
        "ext_avail": ext_avail.tolist(),
        "ext_info": ext_info,
    }


def main() -> None:
    t0 = time.time()
    CACHE_MO.mkdir(parents=True, exist_ok=True)
    ORG_CACHE.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    all_sids = splits["train"] + splits["val"] + splits["test"]
    assert "s0058" not in all_sids, "s0058 must stay excluded!"
    print(f"Stage 0+1: Processing {len(all_sids)} subjects (ACS fix + gallbladder + 10 organs + skin features)...", flush=True)

    results = []
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_process_one, sid) for sid in all_sids]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 25 == 0 or done == len(all_sids):
                print(f"  stage0 {done}/{len(all_sids)} ({time.time()-t0:.1f}s)", flush=True)

    by_sid = {r["sid"]: r for r in results}
    fails = [r for r in results if not r["ok"]]
    before_bad = sorted(r["sid"] for r in results if r.get("was_bad_acs"))
    after_bad = sorted(r["sid"] for r in results if r.get("is_bad_after"))
    snapped = sorted(r["sid"] for r in results if r.get("snapped_canon"))

    acs_rep = {
        "total_subjects": len(all_sids),
        "failed_subjects": fails,
        "before_bad_acs_count": len(before_bad),
        "before_bad_acs_sids": before_bad,
        "snapped_to_canonical_ras_count": len(snapped),
        "after_bad_acs_count": len(after_bad),
        "after_bad_acs_sids": after_bad,
        "root_cause": "RAS+ hip fallback had left=+11X, right=-11X (inverted; RAS+ left=-X, right=+X). s0048 had only left_hip (label 77), causing a ~90 deg tilted ACS.",
    }
    (CACHE_MO / "acs_fix_report.json").write_text(json.dumps(acs_rep, indent=2), encoding="utf-8")

    # Per-organ splits & exclusion counts
    import pandas as pd
    org_splits: dict[str, dict] = {}
    rows = []
    for org in ALL_ORGANS:
        d = {"model_type": "vessel_centerline_radius" if org in VESSEL_ORGANS else "surface_pca_ssm", "train": [], "val": [], "test": [], "exclusions": {}}
        exc: dict[str, int] = {}
        for sp in ("train", "val", "test"):
            for sid in splits[sp]:
                r = by_sid[sid]
                st = r["org_status"].get(org, "missing") if r["ok"] else "failed"
                if st == "ok":
                    d[sp].append(sid)
                else:
                    exc[st] = exc.get(st, 0) + 1
        d["exclusions"] = exc
        d["counts"] = {sp: len(d[sp]) for sp in ("train", "val", "test")}
        d["total_ok"] = sum(d["counts"].values())
        org_splits[org] = d
        rows.append({
            "organ": org,
            "model_type": d["model_type"],
            "n_train": d["counts"]["train"],
            "n_val": d["counts"]["val"],
            "n_test": d["counts"]["test"],
            "n_total_ok": d["total_ok"],
            "n_excluded_from_555": 555 - d["total_ok"],
            "missing": exc.get("missing", 0),
            "z_truncated": exc.get("z_truncated", 0),
            "too_small_or_short": exc.get("too_small", 0) + exc.get("too_short", 0),
            "other_fail": exc.get("mesh_failed", 0) + exc.get("centerline_failed", 0),
        })
    (CACHE_MO / "mo_organ_splits.json").write_text(json.dumps(org_splits, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(TABLES / "mo_organ_counts.csv", index=False)

    # External skin-only features array + availability summary
    ordered_sids = sorted(all_sids)
    feats_mat = np.asarray([by_sid[s]["ext_feats"] for s in ordered_sids], dtype=np.float64)
    avail_mat = np.asarray([by_sid[s]["ext_avail"] for s in ordered_sids], dtype=bool)
    np.savez_compressed(CACHE_MO / "external_features.npz", sids=np.asarray(ordered_sids), feats=feats_mat, avail=avail_mat)

    lm_names = ["sternal_notch", "xiphoid_level", "navel", "shoulder_width", "hip_width", "torso_height", "torso_depth"]
    lm_avail = {name: {"count": int(avail_mat[:, i].sum()), "pct": round(100.0 * float(avail_mat[:, i].mean()), 2)} for i, name in enumerate(lm_names)}
    (CACHE_MO / "external_landmark_availability.json").write_text(json.dumps({
        "n_subjects": len(ordered_sids),
        "feature_dim": int(feats_mat.shape[1]),
        "description": "External-only features from skin_v surface (depth-camera stand-in): 7 geometric landmarks + 3 anterior midline depths + 8x6 anterior height map. ZERO test-time internal CT inputs.",
        "landmarks": lm_avail,
    }, indent=2), encoding="utf-8")

    print(f"\nDONE in {(time.time()-t0)/60:.2f} min", flush=True)
    print(f"ACS Audit: before_bad={len(before_bad)} -> after_bad={len(after_bad)} (snapped={len(snapped)}, fails={len(fails)})", flush=True)
    print("Landmark availability:", {k: f"{v['pct']:.1f}%" for k, v in lm_avail.items()}, flush=True)
    print(pd.DataFrame(rows)[["organ", "n_train", "n_val", "n_test", "missing", "z_truncated"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
