"""Anatomical torso/organ cohort generator (TEST HARNESS) + real CT mesh loader hook.

IMPORTANT HONESTY NOTE:
  This synthetic cohort exists purely so ARI, ATI, and the online Bayesian updater
  `F(ζ_k, y)` can be trained, tested, and demonstrated immediately on CPU in centimeters
  without waiting for multi-GB TCIA/Quadra-HC CT downloads.
  Replace it with real meshes (via `load_real_ct_meshes_dir`) to reproduce Table 1b/S3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import trimesh

from same_proto.ari.geometry import build_acs_from_joints
from same_proto.schemas import CORE_ORGANS

# Canonical adult organ centers (cm) & semi-axes (rx, ry, rz cm) in ACS:
# +x = subject left, +y = superior, +z = anterior
_ORGAN_SPEC_CM: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "liver": ((-7.5, 21.0, 2.0), (8.0, 6.0, 6.5)),
    "right_kidney": ((-6.0, 14.5, -4.5), (3.0, 5.2, 2.7)),
    "left_kidney": ((6.2, 16.0, -4.5), (3.0, 5.2, 2.7)),
    "spleen": ((10.5, 22.5, -3.5), (3.8, 5.2, 3.2)),
    "pancreas": ((0.5, 17.5, -0.5), (6.5, 2.2, 2.0)),
    "bladder": ((0.0, -2.5, 4.5), (4.2, 3.4, 3.6)),
    "heart": ((2.2, 33.5, 3.2), (5.0, 5.5, 4.8)),
    "lung": ((-6.5, 38.0, -1.0), (5.8, 9.5, 6.2)),
    "aorta": ((0.8, 22.0, -3.8), (1.3, 14.0, 1.3)),
    "ivc": ((-2.0, 20.0, -3.2), (1.3, 13.5, 1.3)),
    "thyroid": ((0.0, 52.0, 3.5), (2.8, 2.4, 1.6)),
}

# Canonical landmarks relative to organ semi-axes (matching Table 2 subregions)
_ORGAN_LANDMARKS_REL: dict[str, dict[str, tuple[float, float, float]]] = {
    "liver": {
        "centroid": (0.0, 0.0, 0.0),
        "porta hepatis": (0.25, -0.25, 0.20),
        "gallbladder fossa": (-0.20, -0.55, 0.55),
        "hepatic dome": (-0.35, 0.72, 0.15),
        "right hepatic lobe": (-0.50, 0.05, 0.15),
        "left hepatic lobe": (0.55, 0.05, 0.30),
    },
    "right_kidney": {
        "centroid": (0.0, 0.0, 0.0),
        "right renal hilum": (0.65, 0.0, 0.15),
        "right upper pole": (0.0, 0.78, 0.0),
        "right lower pole": (0.0, -0.78, 0.0),
        "right renal cortex": (-0.55, 0.0, 0.45),
    },
    "left_kidney": {
        "centroid": (0.0, 0.0, 0.0),
        "left renal hilum": (-0.65, 0.0, 0.15),
        "left upper pole": (0.0, 0.78, 0.0),
        "left lower pole": (0.0, -0.78, 0.0),
        "left renal cortex": (0.55, 0.0, 0.45),
    },
    "pancreas": {
        "centroid": (0.0, 0.0, 0.0),
        "pancreatic head": (-0.65, -0.15, 0.15),
        "pancreatic body": (0.0, 0.05, 0.20),
        "pancreatic tail": (0.70, 0.25, -0.15),
    },
    "spleen": {
        "centroid": (0.0, 0.0, 0.0),
        "splenic hilum": (-0.65, 0.0, 0.25),
        "upper pole of spleen": (0.0, 0.75, 0.0),
        "lower pole of spleen": (0.0, -0.75, 0.0),
    },
}


def _make_ellipsoid(center: np.ndarray, radii: np.ndarray, subdivisions: int = 2) -> tuple[np.ndarray, np.ndarray]:
    ico = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    verts = ico.vertices * radii[None, :] + center[None, :]
    return verts.astype(np.float64), ico.faces.astype(np.int32)


def _make_anterior_ribs(trunk_w: float, trunk_d: float, spine_h: float, rng: np.random.Generator) -> np.ndarray:
    """Create simplified anterior rib-cage arc points (cm) for SKEL-style bone clearance."""
    pts = []
    # Ribs roughly covering thoracic height [23 cm .. 44 cm]
    for y_cm in np.linspace(23.5, 43.5, 7):
        rx = trunk_w * (0.49 - 0.002 * max(0.0, y_cm - 32.0))
        rz = trunk_d * 0.48
        # Leave small intercostal gaps & anterior costal margin arch open on the right lower rib
        for ang in np.linspace(-np.pi * 0.55, np.pi * 0.55, 19):
            x = rx * np.sin(ang)
            z = rz * np.cos(ang)
            # Inferior costal margin opens anteriorly near midline
            if y_cm < 27.0 and abs(x) < 6.5:
                continue
            pts.append([x, y_cm + rng.normal(0.0, 0.05), z])
    return np.asarray(pts, dtype=np.float64)


def _rand_rot_small(rng: np.random.Generator, max_deg: float = 10.0) -> np.ndarray:
    ang = np.deg2rad(rng.uniform(-max_deg, max_deg, size=3))
    cx, sx = np.cos(ang[0]), np.sin(ang[0])
    cy, sy = np.cos(ang[1]), np.sin(ang[1])
    cz, sz = np.cos(ang[2]), np.sin(ang[2])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def generate_synthetic_cohort(
    n_subjects: int = 65,
    seed: int = 42,
    include_random_pose: bool = True,
) -> list[dict[str, Any]]:
    """Generate a realistic torso + 11-organ synthetic cohort (cm) for testing ARI/ATI/Updater.

    Organ centroids and scales correlate physically with skeletal torso dimensions
    (spine length, hip/pelvis width, thoracic depth) plus realistic biological residual noise.
    """
    rng = np.random.default_rng(seed)
    subjects: list[dict[str, Any]] = []

    for i in range(n_subjects):
        height_scale = float(rng.normal(1.0, 0.08))
        width_scale = float(rng.normal(1.0, 0.10))
        bmi_factor = float(np.clip(rng.normal(1.0, 0.12), 0.78, 1.40))

        hip_half_w = 11.5 * width_scale
        spine_h = 47.0 * height_scale
        trunk_w = 33.0 * width_scale * (bmi_factor ** 0.45)
        trunk_d = 23.0 * (bmi_factor ** 0.65)

        # Subject-local trunk joints (canonical ACS)
        j_local = {
            "pelvis_root": np.array([0.0, 0.0, 0.0]),
            "left_hip": np.array([hip_half_w, -1.5, 0.0]),
            "right_hip": np.array([-hip_half_w, -1.5, 0.0]),
            "spine_1": np.array([0.0, spine_h * 0.28, -2.5]),
            "spine_2": np.array([0.0, spine_h * 0.56, -3.2]),
            "spine_3": np.array([0.0, spine_h * 0.85, -2.0]),
            "neck": np.array([0.0, spine_h * 1.12, 0.5]),
        }

        # Apply arbitrary world pose so ACS transforms are actually exercised!
        world_R = _rand_rot_small(rng, max_deg=12.0) if include_random_pose else np.eye(3)
        world_t = rng.uniform(-15.0, 15.0, size=3) if include_random_pose else np.zeros(3)

        def to_world(p: np.ndarray) -> np.ndarray:
            return p @ world_R + world_t

        joints_world = {k: to_world(v) for k, v in j_local.items()}
        acs = build_acs_from_joints(joints_world)

        # Skin mesh (smooth anterior-flattened torso ellipsoid shell)
        skin_verts_l, skin_faces = _make_ellipsoid(
            center=np.array([0.0, spine_h * 0.48, 0.0]),
            radii=np.array([trunk_w * 0.52, spine_h * 0.62, trunk_d * 0.55]),
            subdivisions=3,
        )
        skin_verts_w = to_world(skin_verts_l)

        # Simplified rib-cage skeleton points (for SKEL clearance Eq. 29)
        rib_pts_w = to_world(_make_anterior_ribs(trunk_w, trunk_d, spine_h, rng))

        # 11 core organs with skeleton-coupled displacement & scale + biological noise
        organs_world: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        landmarks_world: dict[str, dict[str, np.ndarray]] = {}
        for org in CORE_ORGANS:
            base_c, base_r = _ORGAN_SPEC_CM[org]
            bc = np.array(base_c, dtype=np.float64)
            br = np.array(base_r, dtype=np.float64)

            # Physical coupling: organ height tracks spine_h, lateral offset tracks hip_half_w
            c_l = np.array([
                bc[0] * width_scale + rng.normal(0.0, 0.8),
                bc[1] * height_scale + rng.normal(0.0, 1.1),
                bc[2] * (bmi_factor ** 0.35) + rng.normal(0.0, 0.9),
            ])
            s_vec = np.array([
                width_scale * (1.0 + rng.normal(0.0, 0.07)),
                height_scale * (1.0 + rng.normal(0.0, 0.07)),
                (bmi_factor ** 0.30) * (1.0 + rng.normal(0.0, 0.07)),
            ])
            r_vec = br * np.clip(s_vec, 0.72, 1.38)
            org_R = _rand_rot_small(rng, max_deg=6.0)
            v_local, faces = _make_ellipsoid(np.zeros(3), r_vec, subdivisions=2)
            v_local = v_local @ org_R.T + c_l[None, :]
            organs_world[org] = (to_world(v_local), faces)

            lm_map = {}
            for lm_name, rel in _ORGAN_LANDMARKS_REL.get(org, {"centroid": (0.0, 0.0, 0.0)}).items():
                p_l = (np.array(rel) * r_vec) @ org_R.T + c_l
                lm_map[lm_name] = to_world(p_l)
            landmarks_world[org] = lm_map

        subjects.append({
            "subject_id": f"synth_{i:03d}",
            "acs": acs,
            "joints_world": joints_world,
            "skin_world": (skin_verts_w, skin_faces),
            "skeleton_points_world": rib_pts_w,
            "organs_world": organs_world,
            "landmarks_world": landmarks_world,
            "beta": np.array([height_scale - 1.0, width_scale - 1.0, bmi_factor - 1.0], dtype=np.float64),
            "bmi_proxy": 22.5 * bmi_factor,
        })
    return subjects


def load_real_ct_meshes_dir(meshes_root: Path) -> list[dict[str, Any]]:
    """Hook for real TCIA Healthy-Total-Body-CTs / Quadra-HC Marching-Cubes meshes.

    Expected layout per subject folder `meshes_root/<subject_id>/`:
      - `joints.json` (world-frame dict of TRUNK_WHITELIST 3D coordinates in cm)
      - `skin.ply` or `skin.obj`
      - `skeleton.npy` (optional N x 3 rib/bone surface points in cm)
      - `<organ>.ply` or `<organ>.obj` for each organ in CORE_ORGANS
    """
    import json

    if not meshes_root.exists():
        raise FileNotFoundError(f"Real CT mesh directory not found: {meshes_root}")
    subjects = []
    for sdir in sorted(p for p in meshes_root.iterdir() if p.is_dir()):
        jpath = sdir / "joints.json"
        if not jpath.exists():
            continue
        jw = {k: np.asarray(v, dtype=np.float64) for k, v in json.loads(jpath.read_text()).items()}
        acs = build_acs_from_joints(jw)
        organs_world = {}
        for org in CORE_ORGANS:
            for ext in (".ply", ".obj", ".stl"):
                mp = sdir / f"{org}{ext}"
                if mp.exists():
                    m = trimesh.load(mp, process=False)
                    organs_world[org] = (np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int32))
                    break
        skin_world = None
        for ext in (".ply", ".obj", ".stl"):
            sp = sdir / f"skin{ext}"
            if sp.exists():
                sm = trimesh.load(sp, process=False)
                skin_world = (np.asarray(sm.vertices, dtype=np.float64), np.asarray(sm.faces, dtype=np.int32))
                break
        sk_path = sdir / "skeleton.npy"
        skel_pts = np.load(sk_path) if sk_path.exists() else None
        subjects.append({
            "subject_id": sdir.name,
            "acs": acs,
            "joints_world": jw,
            "skin_world": skin_world,
            "skeleton_points_world": skel_pts,
            "organs_world": organs_world,
            "landmarks_world": {},
        })
    return subjects
