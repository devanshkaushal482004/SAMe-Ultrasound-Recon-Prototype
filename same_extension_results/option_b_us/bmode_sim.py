"""Option B — Physics-based 2D B-Mode Ultrasound Simulator from Real TotalSegmentator CT HU Volumes.

Zero fake ellipsoids: samples REAL patient Hounsfield Units (HU) directly along each 2D probe plane,
computes acoustic impedance Z(HU), attenuation alpha(HU), Beer-Lambert depth transmission + strong
bone/air shadowing, specular interface reflection R = ((Z2-Z1)/(Z2+Z1))^2, PSF-convolved Rayleigh
multiplicative speckle, TGC, and log-compressed uint8 [0, 255] B-mode grayscale output.

Also maps any 2D mask contour (predicted OR ground-truth oracle) back into 3D ACS space using the
(optionally perturbed) probe pose for downstream SSM fitting.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "same_extension_results" / "scripts"))

from same_proto.schemas import ACSFrame
from obs_model import _normalize, perturb_pose

RAW_IMGS = ROOT / "data" / "raw" / "totalseg_v201_full" / "Images"
RAW_MASKS = ROOT / "data" / "raw" / "totalseg_v201_full" / "Masks"
PROC = ROOT / "data" / "processed" / "ari_totalseg_full"

# Label IDs matching TotalSegmentator v2.0.1
ORGAN_LABELS = {
    "right_kidney": [2],
    "left_kidney": [3],
    "bladder": [21],
    "thyroid": [17],
}

# Realistic probe specs per organ
PROBE_SPECS: dict[str, dict[str, Any]] = {
    "right_kidney": {"type": "convex", "n_lines": 128, "n_depth": 160, "max_depth_cm": 15.0, "fan_deg": 58.0, "freq_mhz": 3.5},
    "left_kidney":  {"type": "convex", "n_lines": 128, "n_depth": 160, "max_depth_cm": 15.0, "fan_deg": 58.0, "freq_mhz": 3.5},
    "bladder":      {"type": "convex", "n_lines": 128, "n_depth": 160, "max_depth_cm": 14.0, "fan_deg": 58.0, "freq_mhz": 3.5},
    "thyroid":      {"type": "linear", "n_lines": 128, "n_depth": 140, "max_depth_cm": 6.5,  "width_cm": 4.8,  "freq_mhz": 7.5},
}


def load_ct_and_mask(
    sid: str,
    ct_path: Path | str | None = None,
    mask_path: Path | str | None = None,
    acs_override: ACSFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ACSFrame]:
    """Load real CT HU volume, multi-label mask, world-cm->voxel inverse affine, and ACS.

    Optional `ct_path`, `mask_path`, and `acs_override` allow loading excluded phantom subject
    `s0058` directly without placing it inside `totalseg_v201_full/Images/`.
    """
    im_ct = nib.load(str(ct_path) if ct_path is not None else str(RAW_IMGS / f"{sid}.nii.gz"))
    im_mk = nib.load(str(mask_path) if mask_path is not None else str(RAW_MASKS / f"{sid}.nii.gz"))
    ct = np.asarray(im_ct.dataobj, dtype=np.float32)
    mk = np.asarray(im_mk.dataobj, dtype=np.uint8)
    aff_cm = im_ct.affine.copy().astype(np.float64)
    aff_cm[:3, :] /= 10.0
    world_to_ijk = np.linalg.inv(aff_cm)
    if acs_override is not None:
        acs = acs_override
    else:
        meta_p = PROC / sid / "meta.json"
        if not meta_p.exists():
            # Fallback to canonical RAS+ frame centered at volume midpoint when loading raw phantom s0058
            mid_ijk = np.array(ct.shape, dtype=np.float64) * 0.5
            mid_w = mid_ijk @ aff_cm[:3, :3].T + aff_cm[:3, 3]
            R_canon = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
            acs = ACSFrame(mid_w, R_canon)
        else:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            acs = ACSFrame(np.asarray(meta["acs_origin"], np.float64), np.asarray(meta["acs_rotation"], np.float64))
    return ct, mk, world_to_ijk, acs


def hu_to_acoustic(hu: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map real CT Hounsfield Units to (impedance Z [MRayl], attenuation alpha [1/cm], backscatter)."""
    hu_c = np.clip(hu, -1000.0, 1500.0)
    # Soft tissue baseline ~1.63 MRayl; air ~0.0004; fat ~1.38; bone ~7.0+
    Z = np.empty_like(hu_c, dtype=np.float32)
    alpha = np.empty_like(hu_c, dtype=np.float32)
    scat = np.empty_like(hu_c, dtype=np.float32)

    air = hu_c < -350.0
    fat = (hu_c >= -350.0) & (hu_c < -25.0)
    fluid = (hu_c >= -25.0) & (hu_c < 22.0)     # urine / cyst / bile (anechoic!)
    soft = (hu_c >= 22.0) & (hu_c < 220.0)      # parenchyma / muscle / kidney / thyroid
    bone = hu_c >= 220.0                        # ribs / spine / pelvis

    # Air: extreme impedance drop + huge attenuation (acoustic shadow!)
    Z[air] = 0.002
    alpha[air] = 3.5
    scat[air] = 0.03

    # Fat: moderately echogenic, slightly lower Z
    Z[fat] = 1.38 + 0.0008 * (hu_c[fat] + 100.0)
    alpha[fat] = 0.14
    scat[fat] = 0.42

    # Fluid (urine in bladder, vessels): low attenuation + anechoic interior (posterior enhancement!)
    Z[fluid] = 1.48
    alpha[fluid] = 0.02
    scat[fluid] = 0.06

    # Soft tissue: subtle HU-dependent echogenicity (kidney cortex ~0.38, liver/thyroid ~0.55)
    Z[soft] = 1.60 + 0.0014 * (hu_c[soft] - 40.0)
    alpha[soft] = 0.13 + 0.0003 * np.maximum(hu_c[soft] - 40.0, 0.0)
    scat[soft] = np.clip(0.28 + 0.0022 * (hu_c[soft] - 20.0), 0.18, 0.68)

    # Bone: huge Z jump (bright cortex reflection + total distal shadow!)
    Z[bone] = 4.5 + 0.003 * np.minimum(hu_c[bone] - 220.0, 1000.0)
    alpha[bone] = 4.5
    scat[bone] = 0.15
    return Z, alpha, scat


def build_2d_scan_grid_local(
    origin_local_cm: np.ndarray,
    beam_dir_local: np.ndarray,
    up_hint_local: np.ndarray,
    probe_spec: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (pts_local (n_depth, n_lines, 3), ds_cm float, (x_axis, y_axis, r0))."""
    n_l = int(probe_spec["n_lines"])
    n_d = int(probe_spec["n_depth"])
    d_max = float(probe_spec["max_depth_cm"])
    depths = np.linspace(0.25, d_max, n_d)
    ds = float(depths[1] - depths[0])

    r0 = _normalize(np.asarray(beam_dir_local, np.float64))
    xr = np.cross(up_hint_local, r0)
    if np.linalg.norm(xr) < 1e-4:
        xr = np.cross(np.array([1.0, 0.0, 0.0]), r0)
    x0 = _normalize(xr)
    y0 = _normalize(np.cross(r0, x0))

    pts = np.empty((n_d, n_l, 3), dtype=np.float64)
    if probe_spec["type"] == "linear":
        w = float(probe_spec["width_cm"])
        xs = np.linspace(-0.5 * w, 0.5 * w, n_l)
        pts = origin_local_cm[None, None, :] + depths[:, None, None] * r0[None, None, :] + xs[None, :, None] * x0[None, None, :]
    else:
        az = np.deg2rad(np.linspace(-0.5 * float(probe_spec["fan_deg"]), 0.5 * float(probe_spec["fan_deg"]), n_l))
        dirs = np.cos(az)[:, None] * r0[None, :] + np.sin(az)[:, None] * x0[None, :]
        pts = origin_local_cm[None, None, :] + depths[:, None, None] * dirs[None, :, :]
    return pts, ds, (x0, y0, r0)


def simulate_bmode_frame(
    ct_hu: np.ndarray,
    mask_u8: np.ndarray,
    world_to_ijk: np.ndarray,
    acs: ACSFrame,
    org: str,
    origin_local_cm: np.ndarray,
    beam_dir_local: np.ndarray,
    up_hint_local: np.ndarray,
    seed: int = 42,
    apply_pose_err: bool = False,
) -> dict[str, Any]:
    """Generate a realistic polar/linear 2D B-mode uint8 image [0,255] + GT 2D mask + 3D coords."""
    rng = np.random.default_rng(seed)
    spec = PROBE_SPECS[org]

    if apply_pose_err:
        # True probe hits anatomy at true_origin/dir; robot thinks it is at recorded_origin/dir!
        rec_o, rec_b, rec_u = perturb_pose(origin_local_cm, beam_dir_local, up_hint_local, trans_err_mm=2.0, rot_err_deg=2.0, rng=rng)
    else:
        rec_o, rec_b, rec_u = origin_local_cm, beam_dir_local, up_hint_local

    # Sample REAL CT HU at the TRUE physical probe plane
    pts_true_local, ds, axes = build_2d_scan_grid_local(origin_local_cm, beam_dir_local, up_hint_local, spec)
    pts_true_world = acs.local_to_world(pts_true_local.reshape(-1, 3))
    ijk = pts_true_world @ world_to_ijk[:3, :3].T + world_to_ijk[:3, 3]
    coords = [ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    n_d, n_l = int(spec["n_depth"]), int(spec["n_lines"])

    hu_2d = map_coordinates(ct_hu, coords, order=1, mode="constant", cval=-1000.0).reshape(n_d, n_l)
    mk_2d = map_coordinates(mask_u8, coords, order=0, mode="constant", cval=0).reshape(n_d, n_l)
    gt_mask = np.isin(mk_2d, ORGAN_LABELS[org])

    # Acoustic physics
    Z, alpha, scat = hu_to_acoustic(hu_2d)

    # Specular reflection R = ((Z_{i+1}-Z_i)/(Z_{i+1}+Z_i))^2 + bright capsule boost
    dZ = np.zeros_like(Z)
    dZ[1:] = Z[1:] - Z[:-1]
    R_spec = (dZ / np.maximum(Z + np.roll(Z, 1, axis=0), 1e-4)) ** 2
    R_spec[0] = 0.0
    R_spec = np.clip(R_spec, 0.0, 1.0)
    # Lateral gradient highlights organ side capsules slightly (angle-dependent)
    grad_lat = np.abs(np.gradient(Z, axis=1)) / np.maximum(Z + 0.5, 0.5)
    R_edge = np.clip(2.2 * np.sqrt(R_spec) + 0.25 * grad_lat, 0.0, 1.4)

    # Beer-Lambert depth transmission (one-way + return -> factor 2, with shadow clamp)
    # Smoothly detect bone/air to model crisp shadow dropout
    cum_att = np.cumsum(alpha * ds, axis=0)
    T_two_way = np.exp(-1.15 * cum_att)  # realistic shadow + soft tissue attenuation
    # TGC compensates soft-tissue depth loss ONLY (cannot rescue behind rib/air shadows!)
    depth_cm = np.linspace(0.25, float(spec["max_depth_cm"]), n_d)[:, None]
    tgc = np.exp(0.20 * depth_cm)
    T_eff = np.clip(T_two_way * tgc, 0.0, 1.55)

    # PSF-convolved Rayleigh/complex-Gaussian speckle field (authentic ultrasound texture!)
    re_n = rng.normal(0.0, 1.0, size=(n_d, n_l)).astype(np.float32)
    im_n = rng.normal(0.0, 1.0, size=(n_d, n_l)).astype(np.float32)
    sig_ax = 0.9 if spec["freq_mhz"] > 5 else 1.25
    sig_lat = 1.15 if spec["freq_mhz"] > 5 else 1.65
    re_s = gaussian_filter(re_n, sigma=(sig_ax, sig_lat))
    im_s = gaussian_filter(im_n, sigma=(sig_ax, sig_lat))
    speckle = np.sqrt(re_s**2 + im_s**2)
    speckle /= max(float(np.mean(speckle)), 1e-6)

    # Compose RF envelope & log-compress to B-mode uint8 [0, 255]
    env = T_eff * (scat * speckle + 0.85 * R_edge * (0.65 + 0.35 * speckle))
    # Add low electronic receiver noise floor
    env += 0.015 * rng.uniform(0.0, 1.0, size=env.shape).astype(np.float32)
    # Dynamic range ~52 dB log compression
    log_img = np.log1p(18.0 * np.clip(env, 0.0, 4.0)) / np.log1p(18.0 * 2.2)
    bmode_u8 = np.clip(log_img * 255.0, 0.0, 255.0).astype(np.uint8)

    # Shadow visibility mask (for diagnostics ONLY — NOT passed to segmenter!)
    unshadowed = T_two_way * np.exp(0.28 * depth_cm) > 0.35

    # Back-projection coordinates use RECORDED (noisy!) robot pose — zero cheating!
    pts_rec_local, _, _ = build_2d_scan_grid_local(rec_o, rec_b, rec_u, spec)
    return {
        "bmode_u8": bmode_u8,
        "gt_mask": gt_mask,
        "unshadowed": unshadowed,
        "pts_rec_local": pts_rec_local,
        "pts_true_local": pts_true_local,
        "spec": spec,
        "hu_2d": hu_2d,
    }


def scan_convert_to_cartesian(img_2d: np.ndarray, spec: dict[str, Any], out_size: int = 240, cval: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Scan-convert polar (n_depth, n_lines) B-mode array into fan-shaped display image + valid mask."""
    n_d, n_l = img_2d.shape
    if spec["type"] == "linear":
        # Resize cleanly keeping aspect
        ys = np.linspace(0, n_d - 1, out_size)
        xs = np.linspace(0, n_l - 1, out_size)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        out = map_coordinates(img_2d.astype(np.float32), [yy, xx], order=1, mode="constant", cval=cval)
        return out, np.ones((out_size, out_size), dtype=bool)

    d_max = float(spec["max_depth_cm"])
    d_min = 0.25
    half_az = np.deg2rad(0.5 * float(spec["fan_deg"]))
    x_span = d_max * np.sin(half_az) * 1.06
    xs = np.linspace(-x_span, x_span, out_size)
    ys = np.linspace(0.0, d_max * 1.03, out_size)
    xx, yy = np.meshgrid(xs, ys)
    rr = np.sqrt(xx**2 + yy**2)
    ang = np.arctan2(xx, np.maximum(yy, 1e-6))
    valid = (rr >= d_min) & (rr <= d_max) & (np.abs(ang) <= half_az)

    idx_d = (rr - d_min) / max(d_max - d_min, 1e-6) * (n_d - 1)
    idx_l = (ang + half_az) / max(2.0 * half_az, 1e-6) * (n_l - 1)
    out = np.full((out_size, out_size), cval, dtype=np.float32)
    out[valid] = map_coordinates(img_2d.astype(np.float32), [idx_d[valid], idx_l[valid]], order=1, mode="nearest")
    return out, valid


def mask_contour_to_3d(mask_2d: np.ndarray, pts_rec_local: np.ndarray, max_pts: int = 120) -> np.ndarray:
    """Extract 2D binary mask boundary pixels and map to 3D via recorded probe pose."""
    if not np.any(mask_2d):
        return np.zeros((0, 3), dtype=np.float64)
    from scipy.ndimage import binary_erosion
    edge = mask_2d & (~binary_erosion(mask_2d, iterations=1, border_value=0))
    pts = pts_rec_local[edge]
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if len(pts) > max_pts:
        pts = pts[np.linspace(0, len(pts) - 1, max_pts, dtype=int)]
    return pts
