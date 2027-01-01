"""Shared Multi-Organ Fitting Engine, Clinically Realistic Probe Windows & Unified Metrics.

Strict test-time firewall:
  `predict_ext_prior(model, ext_feat_65d)` accepts ONLY the 65-D external skin features.
  No CT ribs, vertebrae, joints, or organ masks are passed to any prior or fitting method!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from same_proto.schemas import ACSFrame
from obs_model import _normalize, _ray_mesh_first_hit, perturb_pose

PROC = ROOT / "data" / "processed" / "ari_totalseg_full"
EXT = ROOT / "same_extension_results"
TABLES = EXT / "tables"
CACHE_MO = EXT / "cache_mo"
ORG_CACHE = CACHE_MO / "org_meshes"
MOD_DIR = CACHE_MO / "models"
OCC_CACHE = EXT / "cache_full" / "occluders"

SOLID_ORGANS = ["right_kidney", "left_kidney", "liver", "spleen", "gallbladder", "bladder", "pancreas", "thyroid"]
VESSEL_ORGANS = ["aorta", "ivc"]
ALL_ORGANS = SOLID_ORGANS + VESSEL_ORGANS

# Clinical probe windows in canonical ACS (+x = patient LEFT, +y = SUPERIOR, +z = ANTERIOR)
# Directions point FROM organ outward TO skin surface (where probe sits!)
CLINICAL_WINDOWS: dict[str, dict[str, Any]] = {
    "right_kidney": {
        "probe": "convex", "max_depth": 15.0, "fan_deg": 55.0, "elev_deg": 28.0,
        "dirs": [
            ("Subcostal Ant-Lat 1",  (-0.55, -0.22,  0.81)),
            ("Subcostal Ant-Lat 2",  (-0.74, -0.10,  0.66)),
            ("Subcostal Lateral",    (-0.88, -0.18,  0.44)),
            ("Intercostal Lat Low",  (-0.96, -0.10,  0.26)),
            ("Intercostal Lat Mid",  (-0.99,  0.05,  0.13)),
            ("Intercostal Lat High", (-0.94,  0.22,  0.26)),
            ("Intercostal PL Low",   (-0.95, -0.15, -0.27)),
            ("Intercostal PL Mid",   (-0.96,  0.06, -0.27)),
            ("Flank Posterior 1",    (-0.86, -0.16, -0.49)),
            ("Flank Posterior 2",    (-0.82,  0.12, -0.56)),
            ("Flank Posterior 3",    (-0.66, -0.05, -0.75)),
            ("Flank High Posterior", (-0.68,  0.22, -0.70)),
        ],
    },
    "left_kidney": {
        "probe": "convex", "max_depth": 15.0, "fan_deg": 55.0, "elev_deg": 28.0,
        "dirs": [
            ("Subcostal Ant-Lat 1",  ( 0.55, -0.22,  0.81)),
            ("Subcostal Ant-Lat 2",  ( 0.74, -0.10,  0.66)),
            ("Subcostal Lateral",    ( 0.88, -0.18,  0.44)),
            ("Intercostal Lat Low",  ( 0.96, -0.10,  0.26)),
            ("Intercostal Lat Mid",  ( 0.99,  0.05,  0.13)),
            ("Intercostal Lat High", ( 0.94,  0.22,  0.26)),
            ("Intercostal PL Low",   ( 0.95, -0.15, -0.27)),
            ("Intercostal PL Mid",   ( 0.96,  0.06, -0.27)),
            ("Flank Posterior 1",    ( 0.86, -0.16, -0.49)),
            ("Flank Posterior 2",    ( 0.82,  0.12, -0.56)),
            ("Flank Posterior 3",    ( 0.66, -0.05, -0.75)),
            ("Flank High Posterior", ( 0.68,  0.22, -0.70)),
        ],
    },
    "liver": {
        "probe": "convex", "max_depth": 16.0, "fan_deg": 62.0, "elev_deg": 30.0,
        "dirs": [
            ("Subcostal Mid",        (-0.15, -0.35,  0.92)),
            ("Subcostal Ant-Right",  (-0.42, -0.30,  0.86)),
            ("Subcostal Lat-Right",  (-0.68, -0.25,  0.69)),
            ("Subcostal High-Ant",   (-0.25,  0.08,  0.96)),
            ("Subcostal Epigastric", ( 0.18, -0.28,  0.94)),
            ("Intercostal Ant 1",    (-0.52,  0.10,  0.85)),
            ("Intercostal Ant 2",    (-0.74,  0.06,  0.67)),
            ("Intercostal Mid-Lat",  (-0.92,  0.04,  0.39)),
            ("Intercostal Low-Lat",  (-0.96, -0.14,  0.24)),
            ("Intercostal High-Lat", (-0.90,  0.24,  0.36)),
            ("Intercostal Post-Lat", (-0.94,  0.00, -0.34)),
            ("Flank Post-Right",     (-0.78, -0.12, -0.61)),
            ("Flank High-Post",      (-0.72,  0.22, -0.66)),
            ("Epigastric Superior",  ( 0.05, -0.05,  0.99)),
        ],
    },
    "gallbladder": {
        "probe": "convex", "max_depth": 15.0, "fan_deg": 55.0, "elev_deg": 28.0,
        "dirs": [
            ("Subcostal Ant 1",      (-0.15, -0.28,  0.95)),
            ("Subcostal Ant 2",      (-0.38, -0.22,  0.90)),
            ("Subcostal Ant-Lat",    (-0.60, -0.16,  0.78)),
            ("Subcostal High",       (-0.28,  0.10,  0.95)),
            ("Intercostal Low",      (-0.80, -0.12,  0.59)),
            ("Intercostal Mid",      (-0.90,  0.05,  0.43)),
            ("Intercostal High",     (-0.82,  0.22,  0.53)),
            ("Right Flank Ant",      (-0.95, -0.05,  0.31)),
            ("Right Oblique Sup",    (-0.48,  0.18,  0.86)),
            ("Midline Subcostal",    ( 0.10, -0.22,  0.97)),
        ],
    },
    "spleen": {
        "probe": "convex", "max_depth": 15.0, "fan_deg": 55.0, "elev_deg": 28.0,
        "dirs": [
            ("Subcostal Ant-Lat 1",  ( 0.50, -0.22,  0.84)),
            ("Subcostal Ant-Lat 2",  ( 0.72, -0.12,  0.68)),
            ("Intercostal Ant-Lat",  ( 0.88,  0.06,  0.47)),
            ("Intercostal Mid-Lat",  ( 0.97,  0.04,  0.24)),
            ("Intercostal Low-Lat",  ( 0.96, -0.14,  0.24)),
            ("Intercostal High-Lat", ( 0.91,  0.22,  0.35)),
            ("Intercostal PL 1",     ( 0.95, -0.12, -0.29)),
            ("Intercostal PL 2",     ( 0.94,  0.10, -0.33)),
            ("Flank Posterior 1",    ( 0.82, -0.15, -0.55)),
            ("Flank Posterior 2",    ( 0.78,  0.12, -0.61)),
            ("Flank Posterior 3",    ( 0.62, -0.05, -0.78)),
            ("Flank High Posterior", ( 0.64,  0.22, -0.74)),
        ],
    },
    "bladder": {
        "probe": "convex", "max_depth": 15.0, "fan_deg": 58.0, "elev_deg": 30.0,
        "dirs": [
            ("Suprapubic Mid",       ( 0.00,  0.00,  1.00)),
            ("Suprapubic Sup-Tilt",  ( 0.00,  0.28,  0.96)),
            ("Suprapubic Inf-Tilt",  ( 0.00, -0.28,  0.96)),
            ("Suprapubic Right 1",   (-0.28,  0.00,  0.96)),
            ("Suprapubic Left 1",    ( 0.28,  0.00,  0.96)),
            ("Suprapubic Right Sup", (-0.30,  0.24,  0.92)),
            ("Suprapubic Left Sup",  ( 0.30,  0.24,  0.92)),
            ("Suprapubic Right Inf", (-0.28, -0.24,  0.93)),
            ("Suprapubic Left Inf",  ( 0.28, -0.24,  0.93)),
            ("Suprapubic Obl R",     (-0.52,  0.08,  0.85)),
            ("Suprapubic Obl L",     ( 0.52,  0.08,  0.85)),
        ],
    },
    "pancreas": {
        "probe": "convex", "max_depth": 15.0, "fan_deg": 55.0, "elev_deg": 28.0,
        "dirs": [
            ("Epigastric Mid",       ( 0.00,  0.00,  1.00)),
            ("Epigastric Sup",       ( 0.00,  0.22,  0.98)),
            ("Epigastric Inf",       ( 0.00, -0.24,  0.97)),
            ("Epigastric Right 1",   (-0.25,  0.04,  0.97)),
            ("Epigastric Left 1",    ( 0.25,  0.04,  0.97)),
            ("Epigastric Right 2",   (-0.46,  0.00,  0.89)),
            ("Epigastric Left 2",    ( 0.46,  0.00,  0.89)),
            ("Epigastric Right Inf", (-0.30, -0.22,  0.93)),
            ("Epigastric Left Inf",  ( 0.30, -0.22,  0.93)),
            ("Epigastric Obl R",     (-0.62, -0.05,  0.78)),
            ("Epigastric Obl L",     ( 0.62, -0.05,  0.78)),
        ],
    },
    "aorta": {
        "probe": "convex", "max_depth": 16.0, "fan_deg": 58.0, "elev_deg": 32.0,
        "dirs": [
            ("Epigastric Mid",       ( 0.00,  0.00,  1.00)),
            ("Epigastric Sup",       ( 0.00,  0.30,  0.95)),
            ("Epigastric Inf",       ( 0.00, -0.32,  0.95)),
            ("Epigastric Right 1",   (-0.24,  0.08,  0.97)),
            ("Epigastric Left 1",    ( 0.24,  0.08,  0.97)),
            ("Epigastric Right Inf", (-0.24, -0.26,  0.94)),
            ("Epigastric Left Inf",  ( 0.24, -0.26,  0.94)),
            ("Mid-Abd Obl Right",    (-0.44, -0.10,  0.89)),
            ("Mid-Abd Obl Left",     ( 0.44, -0.10,  0.89)),
            ("Epigastric High R",    (-0.34,  0.26,  0.90)),
            ("Epigastric High L",    ( 0.34,  0.26,  0.90)),
        ],
    },
    "ivc": {
        "probe": "convex", "max_depth": 16.0, "fan_deg": 58.0, "elev_deg": 32.0,
        "dirs": [
            ("Epigastric Mid-R",     (-0.14,  0.00,  0.99)),
            ("Epigastric Sup",       (-0.10,  0.30,  0.95)),
            ("Epigastric Inf",       (-0.10, -0.32,  0.94)),
            ("Subcostal Right 1",    (-0.38,  0.06,  0.92)),
            ("Subcostal Right 2",    (-0.56, -0.05,  0.83)),
            ("Subcostal Right Sup",  (-0.36,  0.26,  0.90)),
            ("Subcostal Right Inf",  (-0.36, -0.26,  0.90)),
            ("Epigastric Mid",       ( 0.06,  0.00,  1.00)),
            ("Epigastric Left Obl",  ( 0.22,  0.04,  0.97)),
            ("Intercostal Right",    (-0.74,  0.05,  0.67)),
            ("Flank Ant-Right",      (-0.72, -0.18,  0.67)),
        ],
    },
    "thyroid": {
        "probe": "linear", "max_depth": 7.0, "fan_deg": 0.0, "elev_deg": 0.0,
        "dirs": [
            ("Anterior Neck Mid",    ( 0.00,  0.00,  1.00)),
            ("Ant Neck Right 1",     (-0.30,  0.00,  0.95)),
            ("Ant Neck Left 1",      ( 0.30,  0.00,  0.95)),
            ("Ant Neck Right 2",     (-0.56,  0.00,  0.83)),
            ("Ant Neck Left 2",      ( 0.56,  0.00,  0.83)),
            ("Ant Neck Sup-Mid",     ( 0.00,  0.24,  0.97)),
            ("Ant Neck Inf-Mid",     ( 0.00, -0.24,  0.97)),
            ("Ant Neck R-Sup",       (-0.38,  0.20,  0.90)),
            ("Ant Neck L-Sup",       ( 0.38,  0.20,  0.90)),
            ("Ant Neck R-Inf",       (-0.38, -0.20,  0.90)),
            ("Ant Neck L-Inf",       ( 0.38, -0.20,  0.90)),
        ],
    },
}


def load_model(org: str) -> dict[str, Any]:
    z = np.load(MOD_DIR / f"{org}.npz", allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["model_type"] = str(d["model_type"])
    return d


def load_ext_map() -> dict[str, np.ndarray]:
    z = np.load(CACHE_MO / "external_features.npz", allow_pickle=False)
    sids = [str(s) for s in z["sids"]]
    feats = np.asarray(z["feats"], dtype=np.float64)
    avail = np.asarray(z["avail"], dtype=np.float64)
    return {s: np.concatenate([feats[i], avail[i]]) for i, s in enumerate(sids)}


def load_acs(sid: str) -> ACSFrame:
    m = json.loads((PROC / sid / "meta.json").read_text(encoding="utf-8"))
    return ACSFrame(np.asarray(m["acs_origin"], np.float64), np.asarray(m["acs_rotation"], np.float64))


def load_org_local_mesh(sid: str, org: str, acs: ACSFrame) -> trimesh.Trimesh:
    z = np.load(ORG_CACHE / f"{sid}.npz")
    vl = acs.world_to_local(np.asarray(z[f"{org}_v"], np.float64))
    fl = np.asarray(z[f"{org}_f"], np.int32)
    m = trimesh.Trimesh(vl, fl, process=False)
    if m.volume < -1e-3:
        m.invert()
    return m


def load_occ_local(sid: str, acs: ACSFrame) -> tuple[trimesh.Trimesh | None, trimesh.Trimesh | None]:
    p = OCC_CACHE / f"occ_{sid}.npz"
    if not p.exists():
        return None, None
    z = np.load(p)
    bm = trimesh.Trimesh(acs.world_to_local(np.asarray(z["bv"], np.float64)), np.asarray(z["bf"], np.int32), process=False) if "bv" in z.files and len(z["bv"]) > 0 else None
    am = trimesh.Trimesh(acs.world_to_local(np.asarray(z["av"], np.float64)), np.asarray(z["af"], np.int32), process=False) if "av" in z.files and len(z["av"]) > 0 else None
    return bm, am


def predict_ext_prior(model: dict[str, Any], ext_feat_65d: np.ndarray) -> np.ndarray:
    """STRICT TEST-TIME FIREWALL: takes ONLY external 65-D skin features (zero CT internals)."""
    x = (np.asarray(ext_feat_65d, np.float64) - model["scaler_mean"]) / np.maximum(model["scaler_scale"], 1e-8)
    xb = np.concatenate([x, [1.0]])  # matches _fit_ridge: [x, 1] @ W
    return xb @ model["W_full"]


def solid_verts_from_theta(model: dict[str, Any], theta: np.ndarray) -> np.ndarray:
    t = theta[:3]
    dR = Rotation.from_rotvec(theta[3:6]).as_matrix()
    R = dR @ model["mean_rot"]
    s = float(np.exp(theta[6]))
    b = theta[7:]
    xc = model["mean_shape"] + (b @ model["modes"]).reshape(-1, 3)
    return s * (xc @ R.T) + t[None, :]


def vessel_cl_rad_from_theta(model: dict[str, Any], theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = theta[:3]
    b = theta[3:]
    n_cl = int(model["n_cl"][0])
    v = model["v_mean"] + b @ model["modes"]
    cl = v[: n_cl * 3].reshape(n_cl, 3) + t[None, :]
    rad = np.clip(v[n_cl * 3 :], 0.15, 4.5)
    return cl, rad


def tube_verts_from_cl_rad(cl: np.ndarray, rad: np.ndarray, n_circ: int = 12) -> np.ndarray:
    n = len(cl)
    tang = np.zeros_like(cl)
    tang[0] = cl[1] - cl[0]
    tang[-1] = cl[-1] - cl[-2]
    tang[1:-1] = cl[2:] - cl[:-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-8)
    angs = np.linspace(0.0, 2.0 * np.pi, n_circ, endpoint=False)
    ref = np.array([1.0, 0.0, 0.0]) if abs(tang[0, 0]) < 0.8 else np.array([0.0, 0.0, 1.0])
    u = np.cross(tang[0], ref)
    u /= max(np.linalg.norm(u), 1e-8)
    verts = []
    for i in range(n):
        ti = tang[i]
        u = u - np.dot(u, ti) * ti
        if np.linalg.norm(u) < 1e-6:
            ref = np.array([1.0, 0.0, 0.0]) if abs(ti[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
            u = np.cross(ti, ref)
        u /= max(np.linalg.norm(u), 1e-8)
        w = np.cross(ti, u)
        ring = cl[i][None, :] + float(rad[i]) * (np.cos(angs)[:, None] * u[None, :] + np.sin(angs)[:, None] * w[None, :])
        verts.append(ring)
    return np.vstack(verts + [cl[0:1], cl[-1:]])


def mesh_from_theta(model: dict[str, Any], theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if model["model_type"] == "vessel_centerline_radius":
        cl, rad = vessel_cl_rad_from_theta(model, theta)
        return tube_verts_from_cl_rad(cl, rad, int(model["n_circ"][0])), model["tmpl_f"]
    return solid_verts_from_theta(model, theta), model["tmpl_f"]


def fit_solid_ssm(
    model: dict[str, Any],
    obs_pts: np.ndarray,
    theta_prior: np.ndarray,
    method: str,
    max_nfev: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit solid PCA SSM with analytical Jacobian + robust Huber loss (`soft_l1`).

    Returns (theta_hat, per_vert_std_mm).
    """
    K = int(len(model["lambdas"]))
    n_v = int(len(model["mean_shape"]))
    modes = model["modes"]
    lambdas = np.maximum(model["lambdas"], 1e-6)
    ms = model["mean_shape"]
    R0 = model["mean_rot"]

    if method == "same_template":
        th = theta_prior.copy()
        th[7:] = 0.0
        th[3:6] = 0.0
        return th, np.full(n_v, float(np.mean(model["val_sigma_pos_cm"]) * 10.0))

    if len(obs_pts) < 6:
        return theta_prior.copy(), np.full(n_v, float(np.mean(model["val_sigma_pos_cm"]) * 10.0))

    # Subsample dense obs clouds for fast solver convergence
    if len(obs_pts) > 320:
        obs_sub = obs_pts[np.linspace(0, len(obs_pts) - 1, 320, dtype=int)]
    else:
        obs_sub = obs_pts

    # Warm-start translation at obs centroid shifted modestly toward prior
    th0 = theta_prior.copy()
    if method == "template_icp":
        th0[7:] = 0.0
        th0[3:6] = 0.0
        th0[6] = 0.0
        th0[:3] = obs_sub.mean(0)
        # Lightweight rigid ICP (translation + rotation)
        cur_v = solid_verts_from_theta(model, th0)
        t_cur = th0[:3].copy()
        R_cur = R0.copy()
        obs_c = obs_sub.mean(0)
        for _ in range(14):
            tree_v = cKDTree(cur_v)
            d, nn = tree_v.query(obs_sub, k=1)
            keep = d <= np.percentile(d, 88)
            A, B = cur_v[nn[keep]], obs_sub[keep]
            cA, cB = A.mean(0), B.mean(0)
            U, _, Vt = np.linalg.svd((A - cA).T @ (B - cB))
            dR = Vt.T @ U.T
            if np.linalg.det(dR) < 0:
                Vt[-1, :] *= -1.0
                dR = Vt.T @ U.T
            cur_v = (cur_v - cA) @ dR.T + cB
            R_cur = dR @ R_cur
            t_cur = cur_v.mean(0)
        th_out = np.zeros_like(theta_prior)
        th_out[:3] = t_cur
        th_out[3:6] = Rotation.from_matrix(R_cur @ R0.T).as_rotvec()
        return th_out, np.full(n_v, 6.0)

    # Active SSM fit with observation-centroid warm start
    if method == "ssm_no_prior":
        th0[7:] = 0.0
        th0[3:6] = 0.0
        th0[6] = 0.0
        th0[:3] = obs_sub.mean(0)
    else:
        # Blend warm start toward observation centroid (handles large external-prior misses!)
        d_miss = float(np.linalg.norm(obs_sub.mean(0) - th0[:3]))
        if d_miss > 1.5:
            th0[:3] = obs_sub.mean(0) + (th0[:3] - obs_sub.mean(0)) * min(1.0, 1.5 / d_miss)

    # Bounds
    D = 7 + K
    lb = np.full(D, -np.inf)
    ub = np.full(D, np.inf)
    lb[:3], ub[:3] = th0[:3] - 25.0, th0[:3] + 25.0
    lb[3:6], ub[3:6] = -1.2, 1.2
    lb[6], ub[6] = -0.65, 0.65
    b_lim = 3.5 * np.sqrt(lambdas)
    lb[7:], ub[7:] = -b_lim, b_lim
    th0 = np.clip(th0, lb + 1e-5, ub - 1e-5)

    # Prior whitening matrix
    sigma_obs = 0.18  # 1.8 mm effective obs std
    if method == "proposed_shape_prior":
        L_inv = model["L_inv"]
        p_weight = 1.0
    elif method == "proposed_map":
        sig_d = np.concatenate([
            np.maximum(model["val_sigma_pos_cm"], 0.5),
            np.full(3, 0.35),
            np.array([max(float(model["val_sigma_ls"]), 0.12)]),
            np.sqrt(lambdas),
        ])
        L_inv = np.diag(1.0 / sig_d)
        p_weight = 1.0
    else:  # ssm_no_prior (minimal stabilizer on b only so optimization stays bounded)
        sig_d = np.concatenate([np.full(7, 1e3), 3.0 * np.sqrt(lambdas)])
        L_inv = np.diag(1.0 / sig_d)
        p_weight = 0.5

    # Nearest-vertex correspondence updated twice (outer ICP-style)
    nn_idx = np.zeros(len(obs_sub), dtype=np.int32)
    cur_th = th0.copy()
    modes_3d = modes.reshape(K, n_v, 3)

    for outer in range(2):
        cv = solid_verts_from_theta(model, cur_th)
        _, nn_idx = cKDTree(cv).query(obs_sub, k=1)
        m_sub = modes_3d[:, nn_idx, :]  # (K, M, 3)
        ms_sub = ms[nn_idx]             # (M, 3)
        M = len(obs_sub)

        def fun(th: np.ndarray) -> np.ndarray:
            t = th[:3]
            dR = Rotation.from_rotvec(th[3:6]).as_matrix()
            R = dR @ R0
            s = float(np.exp(th[6]))
            b = th[7:]
            xc = ms_sub + np.tensordot(b, m_sub, axes=(0, 0))
            pts = s * (xc @ R.T) + t[None, :]
            r_data = ((pts - obs_sub) / sigma_obs).ravel()
            r_pri = p_weight * (L_inv @ (th - theta_prior))
            return np.concatenate([r_data, r_pri])

        def jac(th: np.ndarray) -> np.ndarray:
            dR = Rotation.from_rotvec(th[3:6]).as_matrix()
            R = dR @ R0
            s = float(np.exp(th[6]))
            b = th[7:]
            xc = ms_sub + np.tensordot(b, m_sub, axes=(0, 0))
            rx = s * (xc @ R.T)  # rotated scaled centered pts (M, 3)
            J_d = np.zeros((M * 3, D), dtype=np.float64)
            # dt
            for k in range(3):
                J_d[k::3, k] = 1.0 / sigma_obs
            # drotvec (skew approximation around current dR)
            J_d[0::3, 4] = rx[:, 2] / sigma_obs
            J_d[0::3, 5] = -rx[:, 1] / sigma_obs
            J_d[1::3, 3] = -rx[:, 2] / sigma_obs
            J_d[1::3, 5] = rx[:, 0] / sigma_obs
            J_d[2::3, 3] = rx[:, 1] / sigma_obs
            J_d[2::3, 4] = -rx[:, 0] / sigma_obs
            # dlog_s
            J_d[:, 6] = rx.ravel() / sigma_obs
            # db: s * (m_sub @ R.T) -> (M, 3, K) -> (M*3, K)
            Jm = s * np.einsum("kmj,ij->mik", m_sub, R)
            J_d[:, 7:] = Jm.reshape(M * 3, K) / sigma_obs
            J_p = p_weight * L_inv
            return np.vstack([J_d, J_p])

        res = least_squares(fun, cur_th, jac=jac, bounds=(lb, ub), loss="soft_l1", f_scale=1.5, max_nfev=max_nfev)
        cur_th = res.x

    # Posterior covariance -> per-vertex spatial std (mm) for uncertainty-driven NBV
    try:
        J_end = res.jac
        H = J_end.T @ J_end + np.eye(D) * 1e-4
        cov_post = np.linalg.inv(H)
        # Propagate shape + translation diagonal variance to vertices
        var_t = float(np.sum(np.diag(cov_post)[:3]))
        cov_b = cov_post[7:, 7:]
        # Per-vertex variance: trace(m_i^T cov_b m_i)
        vb = np.einsum("kvi,kl,lvi->v", modes_3d, cov_b, modes_3d) * (float(np.exp(cur_th[6])) ** 2)
        pv_std_mm = np.sqrt(np.maximum(var_t + vb, 1e-6)) * 10.0
    except Exception:
        pv_std_mm = np.full(n_v, 5.0)
    return cur_th, pv_std_mm


def fit_vessel_model(
    model: dict[str, Any],
    obs_pts: np.ndarray,
    theta_prior: np.ndarray,
    method: str,
    max_nfev: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit parametric centreline + radius model directly to observed vessel wall points."""
    n_cl = int(model["n_cl"][0])
    n_circ = int(model["n_circ"][0])
    K = int(len(model["lambdas"]))
    modes = model["modes"]
    lambdas = np.maximum(model["lambdas"], 1e-6)
    v_mean = model["v_mean"]
    n_v = n_cl * n_circ + 2

    if method == "same_template":
        th = theta_prior.copy()
        th[3:] = 0.0
        return th, np.full(n_v, float(np.mean(model["val_sigma_pos_cm"]) * 10.0))

    if len(obs_pts) < 6:
        return theta_prior.copy(), np.full(n_v, float(np.mean(model["val_sigma_pos_cm"]) * 10.0))

    obs_sub = obs_pts[np.linspace(0, len(obs_pts) - 1, min(len(obs_pts), 280), dtype=int)]
    th0 = theta_prior.copy()
    if method in ("template_icp", "ssm_no_prior"):
        th0[3:] = 0.0
        th0[:3] = obs_sub.mean(0)
    else:
        d_miss = float(np.linalg.norm(obs_sub.mean(0) - th0[:3]))
        if d_miss > 2.0:
            th0[:3] = obs_sub.mean(0) + (th0[:3] - obs_sub.mean(0)) * min(1.0, 2.0 / d_miss)

    if method == "template_icp":
        # Pure translation alignment of mean tube
        for _ in range(8):
            cl, rad = vessel_cl_rad_from_theta(model, th0)
            _, nn = cKDTree(cl).query(obs_sub, k=1)
            vec = obs_sub - cl[nn]
            dn = np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-6)
            target = obs_sub - vec / dn * rad[nn][:, None]
            th0[:3] += np.mean(target - cl[nn], axis=0)
        return th0, np.full(n_v, 6.0)

    D = 3 + K
    lb = np.full(D, -np.inf)
    ub = np.full(D, np.inf)
    lb[:3], ub[:3] = th0[:3] - 25.0, th0[:3] + 25.0
    bl = 3.5 * np.sqrt(lambdas)
    lb[3:], ub[3:] = -bl, bl
    th0 = np.clip(th0, lb + 1e-5, ub - 1e-5)

    sigma_obs = 0.20
    if method == "proposed_shape_prior":
        L_inv = model["L_inv"]
        pw = 1.0
    elif method == "proposed_map":
        sig_d = np.concatenate([np.maximum(model["val_sigma_pos_cm"], 0.5), np.sqrt(lambdas)])
        L_inv = np.diag(1.0 / sig_d)
        pw = 1.0
    else:
        sig_d = np.concatenate([np.full(3, 1e3), 3.0 * np.sqrt(lambdas)])
        L_inv = np.diag(1.0 / sig_d)
        pw = 0.5

    cur_th = th0.copy()
    for _ in range(2):
        cl0, _ = vessel_cl_rad_from_theta(model, cur_th)
        _, nn = cKDTree(cl0).query(obs_sub, k=1)

        def fun(th: np.ndarray) -> np.ndarray:
            cl, rad = vessel_cl_rad_from_theta(model, th)
            dist = np.linalg.norm(obs_sub - cl[nn], axis=1)
            r_data = (dist - rad[nn]) / sigma_obs
            r_pri = pw * (L_inv @ (th - theta_prior))
            return np.concatenate([r_data, r_pri])

        res = least_squares(fun, cur_th, bounds=(lb, ub), loss="soft_l1", f_scale=1.5, max_nfev=max_nfev)
        cur_th = res.x

    # Simple uncertainty proxy from residual Jacobian diagonal
    try:
        cov_post = np.linalg.inv(res.jac.T @ res.jac + np.eye(D) * 1e-3)
        base_std = float(np.sqrt(np.sum(np.diag(cov_post)[:3])) * 10.0)
        b_var = float(np.sum(np.diag(cov_post)[3:]) * 100.0 / max(K, 1))
        pv = np.full(n_v, max(2.0, np.sqrt(base_std**2 + b_var)))
    except Exception:
        pv = np.full(n_v, 5.0)
    return cur_th, pv


def fit_organ_model(model: dict[str, Any], obs_pts: np.ndarray, theta_prior: np.ndarray, method: str, max_nfev: int = 28) -> tuple[np.ndarray, np.ndarray]:
    if model["model_type"] == "vessel_centerline_radius":
        return fit_vessel_model(model, obs_pts, theta_prior, method, max_nfev=max_nfev)
    return fit_solid_ssm(model, obs_pts, theta_prior, method, max_nfev=max_nfev)


def compute_metrics(
    pred_v: np.ndarray,
    pred_f: np.ndarray,
    gt_m: trimesh.Trimesh,
    seen_mask_gt: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, float]:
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

    hid_assd = assd
    seen_assd = float("nan")
    if seen_mask_gt is not None and len(seen_mask_gt) == len(gt_m.faces):
        sm = seen_mask_gt[g_fid]
        if sm.any():
            seen_assd = float(d_g2p[sm].mean()) * 10.0
        if (~sm).any():
            hid_assd = float(d_g2p[~sm].mean()) * 10.0

    # Safe intersection-bbox chunked convex-hull volume Dice (< 20 MB RAM)
    dice = 0.0
    try:
        hp = pm.convex_hull
        hg = gt_m.convex_hull
        lo = np.maximum(hp.bounds[0], hg.bounds[0])
        hi = np.minimum(hp.bounds[1], hg.bounds[1])
        if np.all(hi > lo) and hp.volume > 1e-4 and hg.volume > 1e-4:
            ext = hi - lo
            pitch = max(0.35, float(np.cbrt(np.prod(ext) / 8000.0)))
            xs = np.arange(lo[0] + pitch * 0.5, hi[0], pitch)
            ys = np.arange(lo[1] + pitch * 0.5, hi[1], pitch)
            zs = np.arange(lo[2] + pitch * 0.5, hi[2], pitch)
            grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
            np1, op1 = hp.face_normals, -np.einsum("ij,ij->i", hp.face_normals, hp.triangles_center)
            np2, op2 = hg.face_normals, -np.einsum("ij,ij->i", hg.face_normals, hg.triangles_center)
            inter_cnt = 0
            for i0 in range(0, len(grid), 2000):
                ch = grid[i0 : i0 + 2000]
                in1 = np.all(ch @ np1.T + op1[None, :] <= 1e-6, axis=1)
                if in1.any():
                    in2 = np.all(ch[in1] @ np2.T + op2[None, :] <= 1e-6, axis=1)
                    inter_cnt += int(in2.sum())
            vol_inter = inter_cnt * (pitch**3)
            dice = float(np.clip(2.0 * vol_inter / (hp.volume + hg.volume), 0.0, 1.0))
    except Exception:
        dice = 0.0

    return {"assd_mm": assd, "hidden_assd_mm": hid_assd, "seen_assd_mm": seen_assd, "hd95_mm": hd95, "dice": dice, "centroid_err_mm": cent}


def build_candidate_poses(org: str, est_center_cm: np.ndarray, offset_cm: float = 13.0) -> list[tuple[str, np.ndarray, np.ndarray]]:
    cfg = CLINICAL_WINDOWS[org]
    dist = 5.5 if cfg["probe"] == "linear" else offset_cm
    poses = []
    for name, d_raw in cfg["dirs"]:
        d_out = _normalize(np.asarray(d_raw, np.float64))
        origin = est_center_cm + d_out * dist
        beam = -d_out
        poses.append((name, origin, beam))
    return poses


def simulate_organ_view(
    org: str,
    gt_m: trimesh.Trimesh,
    bone_m: trimesh.Trimesh | None,
    air_m: trimesh.Trimesh | None,
    origin_cm: np.ndarray,
    beam_dir: np.ndarray,
    seed: int = 42,
    n_az: int = 19,
    n_el: int = 11,
    noise_mm: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate realistic ultrasound view with bone/air shadows, noise & pose error.

    Returns (noisy_obs_pts_cm, seen_face_mask_bool).
    """
    cfg = CLINICAL_WINDOWS[org]
    rng = np.random.default_rng(seed)
    up_hint = np.array([0.0, 1.0, 0.0])
    po, pd_, up_hint = perturb_pose(origin_cm, beam_dir, up_hint, trans_err_mm=2.0, rot_err_deg=2.0, rng=rng)

    r0 = _normalize(pd_)
    xr = np.cross(up_hint, r0)
    if np.linalg.norm(xr) < 1e-4:
        xr = np.cross(np.array([1.0, 0.0, 0.0]), r0)
    x0 = _normalize(xr)
    y0 = _normalize(np.cross(r0, x0))

    origins, dirs = [], []
    if cfg["probe"] == "linear":
        for dy in np.linspace(-2.0, 2.0, n_el):
            for dx in np.linspace(-2.3, 2.3, n_az):
                origins.append(po + dx * x0 + dy * y0)
                dirs.append(r0)
    else:
        azs = np.deg2rad(np.linspace(-cfg["fan_deg"] * 0.5, cfg["fan_deg"] * 0.5, n_az))
        els = np.deg2rad(np.linspace(-cfg["elev_deg"] * 0.5, cfg["elev_deg"] * 0.5, n_el))
        for el in els:
            r_el = _normalize(np.cos(el) * r0 + np.sin(el) * y0)
            for az in azs:
                origins.append(po)
                dirs.append(_normalize(np.cos(az) * r_el + np.sin(az) * x0))
    origins_a = np.asarray(origins, np.float64)
    dirs_a = np.asarray(dirs, np.float64)

    max_d = float(cfg["max_depth"])
    t_org, f_org, p_org = _ray_mesh_first_hit(origins_a, dirs_a, gt_m, max_depth_cm=max_d)
    hit = np.isfinite(t_org) & (f_org >= 0)
    seen_mask = np.zeros(len(gt_m.faces), dtype=bool)
    if not hit.any():
        return np.zeros((0, 3), np.float64), seen_mask

    h_idx = np.where(hit)[0]
    t_bone, _, _ = _ray_mesh_first_hit(origins_a[h_idx], dirs_a[h_idx], bone_m, max_depth_cm=max_d)
    t_air, _, _ = _ray_mesh_first_hit(origins_a[h_idx], dirs_a[h_idx], air_m, max_depth_cm=max_d)
    blocked = (t_bone < t_org[h_idx] - 0.15) | (t_air < t_org[h_idx] - 0.15)
    valid_i = h_idx[~blocked]
    if len(valid_i) == 0:
        return np.zeros((0, 3), np.float64), seen_mask

    # Front-facing filter
    fn = gt_m.face_normals[f_org[valid_i]]
    ff = np.einsum("ij,ij->i", fn, dirs_a[valid_i]) < 0.0
    valid_i = valid_i[ff]
    if len(valid_i) == 0:
        return np.zeros((0, 3), np.float64), seen_mask

    seen_mask[np.unique(f_org[valid_i])] = True
    pts = p_org[valid_i]
    # Mark fine front-facing triangles inside the continuous ray-cell footprint (~0.42 cm half-cell spacing;
    # still strictly blocked by bone/air rays and front-facing only — zero exit wall or 1 cm sphere inflation!)
    cell_r = 0.25 if cfg["probe"] == "linear" else 0.42
    hit_tree = cKDTree(pts)
    fc = gt_m.triangles_center
    fn_all = gt_m.face_normals
    d_fc, _ = hit_tree.query(fc, k=1)
    near = d_fc <= cell_r
    if near.any():
        # Front-facing wrt mean beam direction of probe
        ff_all = np.einsum("ij,j->i", fn_all[near], r0) < -0.05
        idx_near = np.where(near)[0][ff_all]
        seen_mask[idx_near] = True
    # Add realistic axial Gaussian surface noise
    noise = rng.normal(0.0, noise_mm / 10.0, size=(len(pts), 1))
    pts_noisy = pts + dirs_a[valid_i] * noise
    return pts_noisy, seen_mask
