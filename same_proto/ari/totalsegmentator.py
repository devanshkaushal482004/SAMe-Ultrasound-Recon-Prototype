"""Real TotalSegmentator v2.0.1 CT dataset loader -> SAMe ARI & ATI pipeline.

Replaces the synthetic ellipsoid torso generator with **real human CT scans and
expert-verified TotalSegmentator v2.0.1 masks** (Zenodo DOI: 10.5281/zenodo.10047263, CC BY 4.0).

Implements SAMe Table S1 (p. 32) Marching Cubes & Table S2 (p. 34) geometry-derived
skeletal keypoints in **centimeters** (matching MHR convention):
  - Organs: Gaussian σ=1.0, Marching Cubes step_size=2, level=0.5, min_voxels=5,000
  - Skin:   CT HU > -300 -> largest component -> Gaussian σ=1.2, step_size=2, level=0.45
  - Skeleton (ATI Eq. 29): real segmented ribs, sternum, costal cartilages, and vertebrae
  - Optional: works directly on any folder produced by running the TotalSegmentator CLI on a CT!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter, label as cc_label
from skimage.measure import marching_cubes
import trimesh

from same_proto.ari.geometry import build_acs_from_joints

# Mapping from SAMe's 11 core organs -> TotalSegmentator v2.0.1 segmentation file stem(s)
TOTALSEG_ORGAN_MAP: dict[str, list[str]] = {
    "liver": ["liver"],
    "right_kidney": ["kidney_right"],
    "left_kidney": ["kidney_left"],
    "spleen": ["spleen"],
    "pancreas": ["pancreas"],
    "bladder": ["urinary_bladder"],
    "heart": ["heart", "heart_myocardium", "heart_ventricle_left", "heart_ventricle_right", "heart_atrium_left", "heart_atrium_right"],
    "lung": [
        "lung_upper_lobe_right",
        "lung_middle_lobe_right",
        "lung_lower_lobe_right",
        "lung_upper_lobe_left",
        "lung_lower_lobe_left",
    ],
    "aorta": ["aorta"],
    "ivc": ["inferior_vena_cava"],
    "thyroid": ["thyroid_gland"],
}

# TotalSegmentator bone structures used for real SKEL-style rib/bone clearance (ATI Eq. 29)
RIB_AND_BONE_STEMS: tuple[str, ...] = (
    tuple(f"rib_left_{i}" for i in range(1, 13))
    + tuple(f"rib_right_{i}" for i in range(1, 13))
    + ("sternum", "costal_cartilages")
    + tuple(f"vertebrae_T{i}" for i in range(1, 13))
    + tuple(f"vertebrae_L{i}" for i in range(1, 6))
)


def _ras_affine_mm_to_cm(img: nib.Nifti1Image) -> tuple[nib.Nifti1Image, np.ndarray]:
    """Reorient NIfTI image to canonical RAS+ orientation and return affine in centimeters.

    In canonical RAS+:
      +X = patient Right   -> negate X when building SAMe ACS (+x = patient Left)
      +Y = patient Anterior -> maps to SAMe ACS +z
      +Z = patient Superior -> maps to SAMe ACS +y
    """
    canon = nib.as_closest_canonical(img)
    aff_cm = canon.affine.copy().astype(np.float64)
    aff_cm[:3, :] /= 10.0  # mm -> cm (MHR convention, SAMe p. 34)
    return canon, aff_cm


def _voxel_mask_to_mesh_cm(
    mask: np.ndarray,
    aff_cm: np.ndarray,
    sigma: float = 1.0,
    level: float = 0.5,
    step_size: int = 2,
    max_faces: int | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Apply Gaussian smoothing + Marching Cubes (Table S1) and transform to world RAS (cm)."""
    vol = gaussian_filter(mask.astype(np.float32), sigma=sigma)
    if float(vol.max()) < level or float(vol.min()) > level:
        return None
    try:
        verts_ijk, faces, _, _ = marching_cubes(vol, level=level, step_size=step_size)
    except ValueError:
        return None
    if len(verts_ijk) < 20 or len(faces) < 20:
        return None
    # Transform voxel indices (i, j, k) -> RAS+ physical world coords (cm)
    verts_w = verts_ijk @ aff_cm[:3, :3].T + aff_cm[:3, 3]
    faces = faces.astype(np.int32)
    # Optional lightweight vertex thinning for very large skin meshes (fast ATI ray casting)
    if max_faces is not None and len(faces) > max_faces:
        stride = max(2, int(np.ceil(len(faces) / max_faces)))
        # Keep well-spaced subset via trimesh? Even cleaner: increase step_size & rerun once
        if step_size < 5:
            return _voxel_mask_to_mesh_cm(mask, aff_cm, sigma=sigma, level=level, step_size=step_size + 1, max_faces=max_faces)
    return verts_w.astype(np.float64), faces


def _mask_centroid_cm(seg_dir: Path, stems: list[str], aff_cm: np.ndarray, min_voxels: int = 50) -> np.ndarray | None:
    """Compute physical RAS+ centroid (cm) of the union of one or more NIfTI mask stems."""
    coords_sum = np.zeros(3, dtype=np.float64)
    total = 0
    for st in stems:
        p = seg_dir / f"{st}.nii.gz"
        if not p.exists():
            continue
        img = nib.as_closest_canonical(nib.load(str(p)))
        data = img.get_fdata(dtype=np.float32) > 0.5
        nz = np.argwhere(data)
        if nz.shape[0] < min_voxels:
            continue
        coords_sum += nz.sum(axis=0)
        total += nz.shape[0]
    if total < min_voxels:
        return None
    mean_ijk = coords_sum / float(total)
    return mean_ijk @ aff_cm[:3, :3].T + aff_cm[:3, 3]


def _extract_trunk_joints_cm(seg_dir: Path, aff_cm: np.ndarray) -> dict[str, np.ndarray]:
    """Derive Table-S2-style 3D trunk skeletal keypoints (cm) from real TotalSegmentator bone masks."""
    joints: dict[str, np.ndarray] = {}

    l_hip = _mask_centroid_cm(seg_dir, ["hip_left"], aff_cm)
    r_hip = _mask_centroid_cm(seg_dir, ["hip_right"], aff_cm)
    if l_hip is None:
        l_hip = _mask_centroid_cm(seg_dir, ["femur_left"], aff_cm)
    if r_hip is None:
        r_hip = _mask_centroid_cm(seg_dir, ["femur_right"], aff_cm)

    if l_hip is not None:
        joints["left_hip"] = l_hip
    if r_hip is not None:
        joints["right_hip"] = r_hip

    sacrum = _mask_centroid_cm(seg_dir, ["sacrum"], aff_cm)
    if l_hip is not None and r_hip is not None:
        joints["pelvis_root"] = 0.5 * (l_hip + r_hip) if sacrum is None else 0.5 * (0.5 * (l_hip + r_hip) + sacrum)
    elif sacrum is not None:
        joints["pelvis_root"] = sacrum

    # Spine levels (matching trunk whitelist: spine_1, spine_2, spine_3, neck)
    s1 = _mask_centroid_cm(seg_dir, ["vertebrae_L3"], aff_cm)
    if s1 is None:
        s1 = _mask_centroid_cm(seg_dir, [f"vertebrae_L{i}" for i in range(1, 6)], aff_cm)
    s2 = _mask_centroid_cm(seg_dir, ["vertebrae_T10"], aff_cm)
    if s2 is None:
        s2 = _mask_centroid_cm(seg_dir, [f"vertebrae_T{i}" for i in range(8, 13)], aff_cm)
    s3 = _mask_centroid_cm(seg_dir, ["vertebrae_T3"], aff_cm)
    if s3 is None:
        s3 = _mask_centroid_cm(seg_dir, [f"vertebrae_T{i}" for i in range(1, 7)], aff_cm)
    nk = _mask_centroid_cm(seg_dir, ["vertebrae_C7"], aff_cm)
    if nk is None:
        nk = _mask_centroid_cm(seg_dir, [f"vertebrae_C{i}" for i in range(1, 8)], aff_cm)

    if s1 is not None:
        joints["spine_1"] = s1
    if s2 is not None:
        joints["spine_2"] = s2
    if s3 is not None:
        joints["spine_3"] = s3
    if nk is not None:
        joints["neck"] = nk

    # If pelvis_root or spine_1..3 missing (partial FOV chest/abdomen CT), synthesize anatomical fallback
    # from the lowest/highest available vertebral centroids so ACS stays well-defined.
    if "pelvis_root" not in joints and "spine_1" in joints:
        joints["pelvis_root"] = joints["spine_1"] + np.array([0.0, 0.0, -14.0])
    if "pelvis_root" not in joints and "spine_2" in joints:
        joints["pelvis_root"] = joints["spine_2"] + np.array([0.0, 0.0, -28.0])
    if "spine_1" not in joints and "pelvis_root" in joints:
        joints["spine_1"] = joints["pelvis_root"] + np.array([0.0, 0.0, 12.0])
    if "spine_2" not in joints and "spine_1" in joints:
        joints["spine_2"] = joints["spine_1"] + np.array([0.0, 0.0, 14.0])
    if "spine_3" not in joints and "spine_2" in joints:
        joints["spine_3"] = joints["spine_2"] + np.array([0.0, 0.0, 14.0])
    if "neck" not in joints and "spine_3" in joints:
        joints["neck"] = joints["spine_3"] + np.array([0.0, 0.0, 10.0])

    # In RAS+, patient Right = +X and patient Left = -X
    if "left_hip" not in joints and "pelvis_root" in joints:
        joints["left_hip"] = joints["pelvis_root"] + np.array([-11.0, 0.0, 0.0])
    if "right_hip" not in joints and "pelvis_root" in joints:
        joints["right_hip"] = joints["pelvis_root"] + np.array([11.0, 0.0, 0.0])

    return joints


def _build_acs_ras_cm(joints_world: dict[str, np.ndarray]):
    """Build SAMe ACS frame directly in RAS+ cm (reusing orthonormal row-vector helper)."""
    return build_acs_from_joints(joints_world)


def _extract_skin_mesh_cm(ct_path: Path, max_faces: int = 8000) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract real patient body/skin surface from `ct.nii.gz` using Table S1 parameters."""
    if not ct_path.exists():
        return None
    img, aff_cm = _ras_affine_mm_to_cm(nib.load(str(ct_path)))
    hu = img.get_fdata(dtype=np.float32)
    # Downsample aggressively ONLY if CT is huge, keeping exact physical affine scaled
    if hu.size > 40_000_000:
        hu = hu[::2, ::2, ::2]
        aff_cm = aff_cm.copy()
        aff_cm[:3, :3] *= 2.0
    body = hu > -300.0
    # Keep largest connected component to drop CT table / blankets / air noise
    labeled, n_cc = cc_label(body)
    if n_cc == 0:
        return None
    sizes = np.bincount(labeled.ravel())[1:]
    keep_id = int(np.argmax(sizes)) + 1
    if int(sizes[keep_id - 1]) < 10000:
        return None
    body = labeled == keep_id
    # Fill internal lung/bowel air pockets slice-wise so Marching Cubes extracts the outer skin only
    for z in range(body.shape[2]):
        if body[:, :, z].any():
            body[:, :, z] = binary_fill_holes(body[:, :, z])
    return _voxel_mask_to_mesh_cm(body, aff_cm, sigma=1.2, level=0.45, step_size=2, max_faces=max_faces)


def _extract_skeleton_points_cm(seg_dir: Path, aff_cm: np.ndarray, max_points: int = 3500) -> np.ndarray | None:
    """Collect real rib-cage, sternum, costal cartilage, and vertebra surface points (cm) for ATI Eq. (29)."""
    pts_all = []
    for st in RIB_AND_BONE_STEMS:
        p = seg_dir / f"{st}.nii.gz"
        if not p.exists():
            continue
        img = nib.as_closest_canonical(nib.load(str(p)))
        data = img.get_fdata(dtype=np.float32) > 0.5
        nz = np.argwhere(data)
        if nz.shape[0] < 20:
            continue
        # Subsample evenly across each bone
        step = max(1, nz.shape[0] // 100)
        sub = nz[::step]
        w = sub @ aff_cm[:3, :3].T + aff_cm[:3, 3]
        pts_all.append(w)
    if not pts_all:
        return None
    merged = np.vstack(pts_all)
    if merged.shape[0] > max_points:
        idx = np.linspace(0, merged.shape[0] - 1, max_points, dtype=int)
        merged = merged[idx]
    return merged.astype(np.float64)


def _extract_organ_landmarks_from_mesh(organ: str, verts_world: np.ndarray, acs) -> dict[str, np.ndarray]:
    """Derive canonical anatomical landmarks (centroid + poles/dome/fossa) from real organ mesh bounds in ACS."""
    vl = acs.world_to_local(verts_world)
    c_l = vl.mean(axis=0)
    bmin = vl.min(axis=0)
    bmax = vl.max(axis=0)
    span = bmax - bmin
    lms = {"centroid": verts_world.mean(axis=0)}
    if organ == "liver":
        lms["hepatic dome"] = acs.local_to_world(np.array([c_l[0] - 0.15 * span[0], bmax[1] - 0.10 * span[1], c_l[2]]))
        lms["gallbladder fossa"] = acs.local_to_world(np.array([c_l[0] - 0.10 * span[0], bmin[1] + 0.18 * span[1], bmax[2] - 0.20 * span[2]]))
        lms["porta hepatis"] = acs.local_to_world(np.array([c_l[0] + 0.12 * span[0], c_l[1] - 0.15 * span[1], c_l[2] + 0.10 * span[2]]))
        lms["right hepatic lobe"] = acs.local_to_world(np.array([bmin[0] + 0.25 * span[0], c_l[1], c_l[2]]))
        lms["left hepatic lobe"] = acs.local_to_world(np.array([bmax[0] - 0.22 * span[0], c_l[1], c_l[2] + 0.10 * span[2]]))
    elif organ in ("left_kidney", "right_kidney"):
        side = "left" if organ == "left_kidney" else "right"
        hilum_x = bmin[0] + 0.18 * span[0] if side == "left" else bmax[0] - 0.18 * span[0]
        lms[f"{side} upper pole"] = acs.local_to_world(np.array([c_l[0], bmax[1] - 0.12 * span[1], c_l[2]]))
        lms[f"{side} lower pole"] = acs.local_to_world(np.array([c_l[0], bmin[1] + 0.12 * span[1], c_l[2]]))
        lms[f"{side} renal hilum"] = acs.local_to_world(np.array([hilum_x, c_l[1], c_l[2]]))
    elif organ == "pancreas":
        lms["pancreatic head"] = acs.local_to_world(np.array([bmin[0] + 0.18 * span[0], c_l[1], c_l[2]]))
        lms["pancreatic body"] = acs.local_to_world(c_l)
        lms["pancreatic tail"] = acs.local_to_world(np.array([bmax[0] - 0.16 * span[0], c_l[1], c_l[2]]))
    return lms


def process_totalseg_subject(
    subject_dir: Path,
    min_organ_voxels: int = 800,
    include_skin: bool = True,
    include_skeleton: bool = True,
) -> dict[str, Any] | None:
    """Extract meshes, ACS, joints, landmarks, and bone points for one TotalSegmentator subject."""
    seg_dir = subject_dir / "segmentations"
    if not seg_dir.exists():
        return None
    # Reference affine from ct.nii.gz or first segmentation file
    ct_path = subject_dir / "ct.nii.gz"
    ref_nii = ct_path if ct_path.exists() else next(seg_dir.glob("*.nii.gz"), None)
    if ref_nii is None:
        return None
    _, aff_cm = _ras_affine_mm_to_cm(nib.load(str(ref_nii)))

    joints_world = _extract_trunk_joints_cm(seg_dir, aff_cm)
    required = ("pelvis_root", "left_hip", "right_hip", "spine_1", "spine_2", "spine_3", "neck")
    if not all(k in joints_world for k in required):
        return None

    acs = _build_acs_ras_cm(joints_world)

    organs_world: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    landmarks_world: dict[str, dict[str, np.ndarray]] = {}
    for organ, stems in TOTALSEG_ORGAN_MAP.items():
        union_mask = None
        org_aff = None
        for st in stems:
            p = seg_dir / f"{st}.nii.gz"
            if not p.exists():
                continue
            img, o_aff = _ras_affine_mm_to_cm(nib.load(str(p)))
            arr = img.get_fdata(dtype=np.float32) > 0.5
            if not arr.any():
                continue
            union_mask = arr if union_mask is None else (union_mask | arr)
            org_aff = o_aff
        if union_mask is None or int(union_mask.sum()) < min_organ_voxels:
            continue
        mesh = _voxel_mask_to_mesh_cm(union_mask, org_aff, sigma=1.0, level=0.5, step_size=2, max_faces=4500)
        if mesh is None:
            continue
        verts_w, faces = mesh
        organs_world[organ] = (verts_w, faces)
        landmarks_world[organ] = _extract_organ_landmarks_from_mesh(organ, verts_w, acs)

    if not organs_world:
        return None

    skin_world = _extract_skin_mesh_cm(ct_path, max_faces=7500) if include_skin else None
    skel_pts = _extract_skeleton_points_cm(seg_dir, aff_cm) if include_skeleton else None

    return {
        "subject_id": subject_dir.name,
        "acs": acs,
        "joints_world": joints_world,
        "skin_world": skin_world,
        "skeleton_points_world": skel_pts,
        "organs_world": organs_world,
        "landmarks_world": landmarks_world,
    }


def save_subject_cache(subj: dict[str, Any], out_dir: Path) -> None:
    """Persist processed real CT subject meshes/joints/bones as compact `.npz` + `.json`."""
    sdir = out_dir / subj["subject_id"]
    sdir.mkdir(parents=True, exist_ok=True)
    meta = {
        "subject_id": subj["subject_id"],
        "acs_origin": subj["acs"].origin.tolist(),
        "acs_rotation": subj["acs"].rotation.tolist(),
        "joints_world": {k: v.tolist() for k, v in subj["joints_world"].items()},
        "organs": sorted(subj["organs_world"].keys()),
        "has_skin": subj["skin_world"] is not None,
        "has_skeleton": subj["skeleton_points_world"] is not None,
        "landmarks_world": {
            org: {lm: pt.tolist() for lm, pt in lms.items()}
            for org, lms in subj["landmarks_world"].items()
        },
    }
    (sdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    arrays: dict[str, np.ndarray] = {}
    for org, (v, f) in subj["organs_world"].items():
        arrays[f"org_{org}_v"] = v.astype(np.float32)
        arrays[f"org_{org}_f"] = f.astype(np.int32)
    if subj["skin_world"] is not None:
        arrays["skin_v"] = subj["skin_world"][0].astype(np.float32)
        arrays["skin_f"] = subj["skin_world"][1].astype(np.int32)
    if subj["skeleton_points_world"] is not None:
        arrays["skel_pts"] = subj["skeleton_points_world"].astype(np.float32)
    np.savez_compressed(sdir / "meshes.npz", **arrays)


def load_totalseg_cache(cache_dir: Path) -> list[dict[str, Any]]:
    """Fast-load cached real TotalSegmentator subject meshes/joints/bones (<1s!)."""
    from same_proto.schemas import ACSFrame

    if not cache_dir.exists():
        raise FileNotFoundError(
            f"Real TotalSegmentator cache not found at {cache_dir}. Run `scripts/prepare_totalseg.py` first."
        )
    subjects: list[dict[str, Any]] = []
    for sdir in sorted(p for p in cache_dir.iterdir() if p.is_dir()):
        mp = sdir / "meta.json"
        zp = sdir / "meshes.npz"
        if not mp.exists() or not zp.exists():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        npz = np.load(zp)
        acs = ACSFrame(
            origin=np.asarray(meta["acs_origin"], dtype=np.float64),
            rotation=np.asarray(meta["acs_rotation"], dtype=np.float64),
        )
        joints_world = {k: np.asarray(v, dtype=np.float64) for k, v in meta["joints_world"].items()}
        organs_world = {
            org: (npz[f"org_{org}_v"].astype(np.float64), npz[f"org_{org}_f"].astype(np.int32))
            for org in meta["organs"]
        }
        skin_world = (
            (npz["skin_v"].astype(np.float64), npz["skin_f"].astype(np.int32))
            if meta.get("has_skin") and "skin_v" in npz
            else None
        )
        skel_pts = npz["skel_pts"].astype(np.float64) if meta.get("has_skeleton") and "skel_pts" in npz else None
        landmarks_world = {
            org: {lm: np.asarray(pt, dtype=np.float64) for lm, pt in lms.items()}
            for org, lms in meta.get("landmarks_world", {}).items()
        }
        subjects.append({
            "subject_id": meta["subject_id"],
            "acs": acs,
            "joints_world": joints_world,
            "skin_world": skin_world,
            "skeleton_points_world": skel_pts,
            "organs_world": organs_world,
            "landmarks_world": landmarks_world,
        })
    return subjects
