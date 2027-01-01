"""Phase 3 — Physics-Matched Multi-Organ 2D B-Mode Ultrasound Simulator (v2) with Domain Randomization.

Fixes Flaw 5.4 & supports ALL 10 ultrasound-accessible organs simultaneously (11 classes: 0=bg, 1..10):
  - True TWO-WAY Beer-Lambert attenuation (`exp(-2.0 * cum_att)`) matched with soft-tissue TGC
    (`exp(2.0 * alpha_soft_base * depth)`) so healthy tissue stays balanced instead of brightening!
  - Domain randomization (when `domain_rand=True` during training) breaks CT-HU contrast shortcuts:
      randomizes echogenicity offset, HU-slope jitter, attenuation scale, speckle PSF scale,
      log-compression dynamic range, receiver noise, and subtle near-field reverberation bands!
  - Returns FULL 11-class multi-organ 2D mask (`uint8`, `0..10`) on every frame so neighboring
    organs (e.g., liver + gallbladder + right_kidney in one subcostal view!) are all properly labeled!
  - Standardized output shape `(160, 128)` for both convex (abdominal/pelvic) and linear (thyroid) probes.
  - Backwards-compatible `ct_path`/`mask_path`/`acs_override` for reserved phantom `s0058`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "same_extension_results" / "scripts"))

from same_proto.schemas import ACSFrame
from obs_model import _normalize, perturb_pose

RAW_IMGS = ROOT / "data" / "raw" / "totalseg_v201_full" / "Images"
RAW_MASKS = ROOT / "data" / "raw" / "totalseg_v201_full" / "Masks"
CACHE_V2 = ROOT / "same_extension_results" / "cache_v2"

# Canonical 10 ultrasound-accessible organs -> contiguous class IDs 1..10 (0 = background)
ORGAN_ORDER = [
    "right_kidney", "left_kidney", "liver", "spleen", "gallbladder",
    "bladder", "pancreas", "thyroid", "aorta", "ivc",
]
ORG_TO_CLASS = {o: i + 1 for i, o in enumerate(ORGAN_ORDER)}
NUM_CLASSES = 11

# TotalSegmentator v2.0.1 raw label IDs -> class ID 1..10
TS_LABEL_TO_CLASS = {
    2: 1,   # right_kidney
    3: 2,   # left_kidney
    5: 3,   # liver
    1: 4,   # spleen
    4: 5,   # gallbladder
    21: 6,  # bladder
    7: 7,   # pancreas
    17: 8,  # thyroid
    52: 9,  # aorta
    63: 10, # ivc
}
TS_LUT = np.zeros(256, dtype=np.uint8)
for _ts_id, _cls in TS_LABEL_TO_CLASS.items():
    TS_LUT[_ts_id] = _cls

# Fixed 160x128 scan grid across all organs (divisible by 32 for ResNet U-Net!)
OUT_H, OUT_W = 160, 128

PROBE_SPECS_V2: dict[str, dict[str, Any]] = {
    "right_kidney": {"type": "convex", "n_lines": OUT_W, "n_depth": OUT_H, "max_depth_cm": 15.0, "fan_deg": 58.0, "freq_mhz": 3.5},
    "left_kidney":  {"type": "convex", "n_lines": OUT_W, "n_depth": OUT_H, "max_depth_cm": 15.0, "fan_deg": 58.0, "freq_mhz": 3.5},
    "liver":        {"type": "convex", "n_lines": OUT_W, "n_depth": OUT_H, "max_depth_cm": 16.5, "fan_deg": 62.0, "freq_mhz": 3.5},
    "spleen":       {"type": "convex", "n_lines": OUT_W, "n_depth": OUT_H, "max_depth_cm": 15.0, "fan_deg": 56.0, "freq_mhz": 3.5},
    "gallbladder":  {"type": "convex", "n_lines": OUT_W, "n_depth": OUT_H, "max_depth_cm": 14.5, "fan_deg": 56.0, "freq_mhz": 3.5},
    "bladder":      {"type": "convex", "n_lines": OUT_W, "n_depth": OUT_H, "max_depth_cm": 14.0, "fan_deg": 58.0, "freq_mhz": 3.5},
    "pancreas":     {"type": "convex", "n_lines": OUT_W, "n_depth": OUT_H, "max_depth_cm": 15.0, "fan_deg": 56.0, "freq_mhz": 3.5},
    "thyroid":      {"type": "linear", "n_lines": OUT_W, "n_depth": OUT_H, "max_depth_cm": 6.5,  "width_cm": 4.8,  "freq_mhz": 7.5},
    "aorta":        {"type": "convex", "n_lines": OUT_W, "n_depth": OUT_H, "max_depth_cm": 16.0, "fan_deg": 58.0, "freq_mhz": 3.5},
    "ivc":          {"type": "convex", "n_lines": OUT_W, "n_depth": OUT_H, "max_depth_cm": 16.0, "fan_deg": 58.0, "freq_mhz": 3.5},
}


def load_ct_and_mask_v2(
    sid: str,
    skin_frame: ACSFrame | None = None,
    ct_path: Path | str | None = None,
    mask_path: Path | str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ACSFrame]:
    im_ct = nib.load(str(ct_path) if ct_path is not None else str(RAW_IMGS / f"{sid}.nii.gz"))
    im_mk = nib.load(str(mask_path) if mask_path is not None else str(RAW_MASKS / f"{sid}.nii.gz"))
    ct = np.asarray(im_ct.dataobj, dtype=np.float32)
    mk = np.asarray(im_mk.dataobj, dtype=np.uint8)
    aff_cm = im_ct.affine.copy().astype(np.float64)
    aff_cm[:3, :] /= 10.0
    w2i = np.linalg.inv(aff_cm)
    if skin_frame is None:
        mid_w = (np.array(ct.shape, np.float64) * 0.5) @ aff_cm[:3, :3].T + aff_cm[:3, 3]
        R_cam = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        skin_frame = ACSFrame(mid_w, R_cam)
    return ct, mk, w2i, skin_frame


def hu_to_acoustic_v2(hu: np.ndarray, rng: np.random.Generator, domain_rand: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Map CT HU to acoustic properties (Z, alpha [Np/cm one-way], scat) + matched soft-tissue alpha."""
    hu_c = np.clip(hu, -1000.0, 1500.0)
    Z = np.empty_like(hu_c, dtype=np.float32)
    alpha = np.empty_like(hu_c, dtype=np.float32)
    scat = np.empty_like(hu_c, dtype=np.float32)

    # Mild domain randomization breaks CT-HU contrast shortcut so model learns shape/capsule/shadow!
    if domain_rand:
        att_s = float(rng.uniform(0.75, 1.30))
        soft_base = float(rng.uniform(0.28, 0.44))
        soft_slope = float(rng.uniform(0.0005, 0.0022))  # randomized HU->echogenicity slope!
        fat_scat = float(rng.uniform(0.32, 0.56))
    else:
        att_s, soft_base, soft_slope, fat_scat = 1.0, 0.36, 0.0014, 0.44

    air = hu_c < -350.0
    fat = (hu_c >= -350.0) & (hu_c < -25.0)
    fluid = (hu_c >= -25.0) & (hu_c < 22.0)
    soft = (hu_c >= 22.0) & (hu_c < 220.0)
    bone = hu_c >= 220.0

    # One-way soft-tissue attenuation (~0.065 Np/cm -> 2-way = 0.13 Np/cm, realistic ~0.55 dB/cm/MHz @ 2-3.5MHz effective!)
    a_soft = 0.065 * att_s
    Z[air] = 0.002; alpha[air] = 2.6 * att_s; scat[air] = 0.03
    Z[fat] = 1.38 + 0.0008 * (hu_c[fat] + 100.0); alpha[fat] = 0.072 * att_s; scat[fat] = fat_scat
    Z[fluid] = 1.48; alpha[fluid] = 0.008 * att_s; scat[fluid] = 0.05 if not domain_rand else float(rng.uniform(0.03, 0.11))
    Z[soft] = 1.60 + 0.0012 * (hu_c[soft] - 40.0)
    alpha[soft] = a_soft + 0.00018 * att_s * np.maximum(hu_c[soft] - 40.0, 0.0)
    scat[soft] = np.clip(soft_base + soft_slope * (hu_c[soft] - 40.0), 0.16, 0.72)
    Z[bone] = 4.5 + 0.003 * np.minimum(hu_c[bone] - 220.0, 1000.0); alpha[bone] = 3.2 * att_s; scat[bone] = 0.15
    return Z, alpha, scat, float(a_soft)


def build_scan_grid_v2(origin_sf: np.ndarray, beam_sf: np.ndarray, up_sf: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    n_l, n_d, d_max = int(spec["n_lines"]), int(spec["n_depth"]), float(spec["max_depth_cm"])
    depths = np.linspace(0.25, d_max, n_d)
    r0 = _normalize(np.asarray(beam_sf, np.float64))
    xr = np.cross(up_sf, r0)
    if np.linalg.norm(xr) < 1e-4:
        xr = np.cross(np.array([1.0, 0.0, 0.0]), r0)
    x0 = _normalize(xr)
    if spec["type"] == "linear":
        xs = np.linspace(-0.5 * float(spec["width_cm"]), 0.5 * float(spec["width_cm"]), n_l)
        return origin_sf[None, None, :] + depths[:, None, None] * r0[None, None, :] + xs[None, :, None] * x0[None, None, :]
    az = np.deg2rad(np.linspace(-0.5 * float(spec["fan_deg"]), 0.5 * float(spec["fan_deg"]), n_l))
    dirs = np.cos(az)[:, None] * r0[None, :] + np.sin(az)[:, None] * x0[None, :]
    return origin_sf[None, None, :] + depths[:, None, None] * dirs[None, :, :]


def simulate_bmode_multiorgan(
    ct_hu: np.ndarray,
    mask_u8: np.ndarray,
    w2i: np.ndarray,
    sf: ACSFrame,
    org_probe: str,
    origin_sf: np.ndarray,
    beam_sf: np.ndarray,
    up_sf: np.ndarray,
    seed: int = 42,
    apply_pose_err: bool = False,
    domain_rand: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    spec = PROBE_SPECS_V2[org_probe]
    if apply_pose_err:
        rec_o, rec_b, rec_u = perturb_pose(origin_sf, beam_sf, up_sf, trans_err_mm=2.0, rot_err_deg=2.0, rng=rng)
    else:
        rec_o, rec_b, rec_u = origin_sf, beam_sf, up_sf

    pts_true = build_scan_grid_v2(origin_sf, beam_sf, up_sf, spec)
    pts_w = sf.local_to_world(pts_true.reshape(-1, 3))
    ijk = pts_w @ w2i[:3, :3].T + w2i[:3, 3]
    coords = [ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    n_d, n_l = int(spec["n_depth"]), int(spec["n_lines"])
    ds = (float(spec["max_depth_cm"]) - 0.25) / max(n_d - 1, 1)

    hu_2d = map_coordinates(ct_hu, coords, order=1, mode="constant", cval=-1000.0).reshape(n_d, n_l)
    mk_raw = map_coordinates(mask_u8, coords, order=0, mode="constant", cval=0).reshape(n_d, n_l)
    mc_mask = TS_LUT[mk_raw]  # FULL 11-class multi-organ mask (0..10)!

    Z, alpha, scat, a_soft = hu_to_acoustic_v2(hu_2d, rng, domain_rand=domain_rand)

    # Specular reflection + angle-dependent capsule highlight
    dZ = np.zeros_like(Z); dZ[1:] = Z[1:] - Z[:-1]
    R_spec = np.clip((dZ / np.maximum(Z + np.roll(Z, 1, axis=0), 1e-4)) ** 2, 0.0, 1.0)
    R_spec[0] = 0.0
    grad_lat = np.abs(np.gradient(Z, axis=1)) / np.maximum(Z + 0.5, 0.5)
    cap_gain = float(rng.uniform(1.5, 2.5)) if domain_rand else 2.0
    R_edge = np.clip(cap_gain * np.sqrt(R_spec) + 0.22 * grad_lat, 0.0, 1.4)

    # TRUE TWO-WAY Beer-Lambert attenuation MATCHED by soft-tissue TGC! (Flaw 5.4 fix!)
    depth_cm = np.linspace(0.25, float(spec["max_depth_cm"]), n_d)[:, None]
    cum_att = np.cumsum(alpha * ds, axis=0)
    T_two_way = np.exp(-2.0 * cum_att)
    tgc_rate = 2.0 * a_soft * (float(rng.uniform(0.90, 1.10)) if domain_rand else 1.0)
    T_eff = np.clip(T_two_way * np.exp(tgc_rate * depth_cm), 0.0, 1.5)

    # PSF-convolved Rayleigh speckle (randomized slightly during training)
    sig_ax = (0.9 if spec["freq_mhz"] > 5 else 1.25) * (float(rng.uniform(0.85, 1.20)) if domain_rand else 1.0)
    sig_lat = (1.15 if spec["freq_mhz"] > 5 else 1.65) * (float(rng.uniform(0.85, 1.20)) if domain_rand else 1.0)
    re_s = gaussian_filter(rng.normal(0, 1, (n_d, n_l)).astype(np.float32), sigma=(sig_ax, sig_lat))
    im_s = gaussian_filter(rng.normal(0, 1, (n_d, n_l)).astype(np.float32), sigma=(sig_ax, sig_lat))
    speckle = np.sqrt(re_s ** 2 + im_s ** 2)
    speckle /= max(float(np.mean(speckle)), 1e-6)

    env = T_eff * (scat * speckle + 0.78 * R_edge * (0.65 + 0.35 * speckle))
    # Subtle near-field reverberation clutter (realistic abdominal/neck artifact)
    if domain_rand and rng.random() < 0.45:
        reverb = np.exp(-depth_cm / float(rng.uniform(1.0, 2.8))) * float(rng.uniform(0.05, 0.16))
        env += reverb * (0.5 + 0.5 * np.sin(depth_cm * float(rng.uniform(6.0, 14.0))) ** 2)
    env += (float(rng.uniform(0.01, 0.035)) if domain_rand else 0.018) * rng.uniform(0, 1, env.shape).astype(np.float32)

    dr = float(rng.uniform(12.0, 26.0)) if domain_rand else 18.0
    log_img = np.log1p(dr * np.clip(env, 0.0, 4.0)) / np.log1p(dr * 2.1)
    if domain_rand:
        log_img = np.clip(log_img * float(rng.uniform(0.82, 1.18)) + float(rng.uniform(-0.05, 0.05)), 0.0, 1.0)
    bmode_u8 = np.clip(log_img * 255.0, 0.0, 255.0).astype(np.uint8)

    pts_rec = build_scan_grid_v2(rec_o, rec_b, rec_u, spec)
    return {
        "bmode_u8": bmode_u8,
        "mc_mask": mc_mask,       # uint8 (160, 128), values 0..10
        "pts_rec_sf": pts_rec,    # recorded noisy pose in skin_frame
        "spec": spec,
        "probe_is_linear": int(spec["type"] == "linear"),
    }
