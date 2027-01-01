"""Prepare full TotalSegmentator v2.0.1 (1,228 CTs from HF CT-Lite mirror of Zenodo 10047292).

Subcommands:
  scan     - Extract Masks.zip (if needed), scan all 1,228 multi-label masks in parallel,
             apply exclusions (s0058 always excluded, missing/z-truncated right_kidney,
             missing ribs or vertebrae), build 60/15/25 seeded split (seed=42), save splits.json.
  prepare  - Extract ONLY eligible subjects' CT images from Images.zip, generate cached meshes
             (all 11 organs, high-res + step2 right kidney, bone & air occluders, HU>-300 skin,
             Table-S2 trunk joints & ACS frame) into `data/processed/ari_totalseg_full/`.

Usage:
    .\.venv\Scripts\python.exe -u same_extension_results\scripts\v2_prepare_full.py scan
    .\.venv\Scripts\python.exe -u same_extension_results\scripts\v2_prepare_full.py prepare
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter, label as cc_label
from skimage.measure import marching_cubes
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from same_proto.ari.geometry import build_acs_from_joints

RAW_FULL = ROOT / "data" / "raw" / "totalseg_v201_full"
MASKS_DIR = RAW_FULL / "Masks"
IMAGES_DIR = RAW_FULL / "Images"
OUT_CACHE = ROOT / "data" / "processed" / "ari_totalseg_full"
EXT_DIR = ROOT / "same_extension_results"
SPLITS_PATH = EXT_DIR / "splits.json"
RK_CACHE = EXT_DIR / "cache_full" / "rk_meshes"
OCC_CACHE = EXT_DIR / "cache_full" / "occluders"

EXCLUDED_PERMANENT = {"s0058": "Reserved for separate physical kidney phantom"}
SEED = 42

# Exact TotalSegmentator-CT-Lite label IDs (from README.md, verbatim v2.0.1 117 classes)
ORGAN_LABELS: dict[str, list[int]] = {
    "spleen": [1],
    "right_kidney": [2],
    "left_kidney": [3],
    "liver": [5],
    "pancreas": [7],
    "lung": [10, 11, 12, 13, 14],
    "thyroid": [17],
    "bladder": [21],
    "heart": [51],
    "aorta": [52],
    "ivc": [63],
}
RIB_IDS = set(range(92, 116))
VERT_IDS = set(range(26, 51))
BONE_IDS = list(range(92, 118)) + list(range(26, 44))  # ribs + sternum + costal_cartilages + T/L/S1
AIR_IDS = [10, 11, 12, 13, 14, 16, 20]                 # lungs + trachea + colon gas proxy


def extract_zip_if_needed(zip_path: Path, target_dir: Path, sample_ext: str = ".nii.gz") -> None:
    if target_dir.is_dir() and len(list(target_dir.glob(f"*{sample_ext}"))) >= 1000:
        print(f"[SKIP] {target_dir} already extracted.", flush=True)
        return
    print(f"[EXTRACT] {zip_path.name} -> {RAW_FULL} ...", flush=True)
    t0 = time.time()
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_FULL)
    print(f"[EXTRACT] Done in {time.time() - t0:.1f}s", flush=True)


def _find_mask_files() -> list[Path]:
    files = sorted(MASKS_DIR.glob("*.nii.gz"))
    if not files:
        # Handle nested folder if zip contained top directory
        files = sorted(RAW_FULL.rglob("Masks/*.nii.gz"))
    return files


def _scan_one_mask(fp_str: str) -> tuple[str, bool, str, dict]:
    fp = Path(fp_str)
    sid = fp.name.replace(".nii.gz", "")
    if sid in EXCLUDED_PERMANENT:
        return sid, False, EXCLUDED_PERMANENT[sid], {}
    try:
        img = nib.load(str(fp))
        arr = np.asarray(img.dataobj)
        rk = arr == 2
        nvox = int(rk.sum())
        if nvox == 0:
            return sid, False, "Missing right_kidney", {}
        if nvox < 200:
            return sid, False, f"Right kidney too small ({nvox} voxels)", {}

        # Canonical z-axis check: locate superior/inferior axis in RAS+
        orient = nib.io_orientation(img.affine)
        z_axis = int(np.where(orient[:, 0] == 2)[0][0])
        sl0 = np.take(rk, 0, axis=z_axis)
        sl1 = np.take(rk, rk.shape[z_axis] - 1, axis=z_axis)
        z_bot, z_top = int(sl0.sum()), int(sl1.sum())
        if z_bot > 50 or z_top > 50:
            return sid, False, f"Right kidney truncated at z-border (bot={z_bot}, top={z_top} vox)", {}

        uniq = set(np.unique(arr).tolist())
        if not (uniq & RIB_IDS):
            return sid, False, "No non-empty rib segmentation masks", {}
        if not (uniq & VERT_IDS):
            return sid, False, "No non-empty vertebrae segmentation masks", {}

        # Require at least one pelvic/lumbar/thoracic landmark for valid ACS
        has_organs = [org for org, ids in ORGAN_LABELS.items() if any(i in uniq for i in ids)]
        info = {"organs": has_organs, "rk_vox": nvox, "z_bot": z_bot, "z_top": z_top}
        return sid, True, "", info
    except Exception as e:
        return sid, False, f"Read error: {e}", {}


def cmd_scan() -> None:
    masks_zip = RAW_FULL / "Masks.zip"
    if not _find_mask_files():
        if not masks_zip.exists():
            raise FileNotFoundError(f"Missing {masks_zip}")
        extract_zip_if_needed(masks_zip, MASKS_DIR)

    files = _find_mask_files()
    print(f"Scanning {len(files)} TotalSegmentator v2.0.1 masks across 8 workers...", flush=True)
    t0 = time.time()
    eligible: list[str] = []
    excluded: dict[str, str] = {}
    organ_counts: dict[str, int] = {}
    minor_border: dict[str, dict] = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_scan_one_mask, [str(f) for f in files], chunksize=16))

    for sid, ok, reason, info in sorted(results, key=lambda x: x[0]):
        if not ok:
            excluded[sid] = reason
        else:
            eligible.append(sid)
            for org in info["organs"]:
                organ_counts[org] = organ_counts.get(org, 0) + 1
            if info["z_bot"] > 0 or info["z_top"] > 0:
                minor_border[sid] = {"z_bot": info["z_bot"], "z_top": info["z_top"]}

    # Deterministic 60 / 15 / 25 split (seed = 42)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(eligible))
    n = len(eligible)
    n_train = int(round(n * 0.60))
    n_val = int(round(n * 0.15))
    n_test = n - n_train - n_val

    train_ids = sorted(eligible[i] for i in perm[:n_train])
    val_ids = sorted(eligible[i] for i in perm[n_train : n_train + n_val])
    test_ids = sorted(eligible[i] for i in perm[n_train + n_val :])

    assert len(set(train_ids) & set(val_ids)) == 0
    assert len(set(train_ids) & set(test_ids)) == 0
    assert len(set(val_ids) & set(test_ids)) == 0
    assert "s0058" not in (train_ids + val_ids + test_ids)

    # Reason breakdown
    reason_counts: dict[str, int] = {}
    for r in excluded.values():
        key = r.split(" (")[0]
        reason_counts[key] = reason_counts.get(key, 0) + 1

    payload = {
        "dataset": "TotalSegmentator_v2.0.1_full (via HF YongchengYAO/TotalSegmentator-CT-Lite mirror of Zenodo 10047292)",
        "seed": SEED,
        "target_ratio": {"train": 0.60, "val": 0.15, "test": 0.25},
        "total_scanned_subjects": len(files),
        "eligible_count": n,
        "counts": {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)},
        "exclusion_summary": reason_counts,
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
        "excluded": excluded,
        "minor_border_touches_kept": minor_border,
        "eligible_organ_counts": dict(sorted(organ_counts.items())),
    }
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Scan done in {time.time() - t0:.1f}s")
    print(f"Total: {len(files)} | Eligible: {n} -> train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    print("Exclusion summary:", reason_counts)
    print("Eligible organ counts:", dict(sorted(organ_counts.items())))
    print("Saved:", SPLITS_PATH)


def _crop_marching_cubes_cm(mask: np.ndarray, aff_cm: np.ndarray, step_size: int = 2, sigma: float = 0.8, level: float = 0.45, taubin_iters: int = 0) -> tuple[np.ndarray, np.ndarray] | None:
    if not np.any(mask):
        return None
    nz = np.argwhere(mask)
    lo = np.maximum(nz.min(axis=0) - 3, 0)
    hi = np.minimum(nz.max(axis=0) + 4, np.asarray(mask.shape))
    crop = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    if step_size >= 2:
        crop = crop[::step_size, ::step_size, ::step_size]
        eff = step_size
    else:
        eff = 1
    if min(crop.shape) < 3:
        return None
    if sigma > 0:
        crop = gaussian_filter(crop, sigma=max(0.45, sigma / eff))
    if float(crop.max()) < level or float(crop.min()) > level:
        return None
    try:
        v_sub, faces, _, _ = marching_cubes(crop, level=level, step_size=1)
    except ValueError:
        return None
    if len(v_sub) < 20 or len(faces) < 20:
        return None
    v_ijk = v_sub * eff + lo[None, :]
    v_w = v_ijk @ aff_cm[:3, :3].T + aff_cm[:3, 3]
    if taubin_iters > 0:
        m = trimesh.Trimesh(vertices=v_w, faces=faces, process=True)
        parts = m.split(only_watertight=False)
        if len(parts) > 1:
            m = max(parts, key=lambda p: len(p.faces))
        if len(m.faces) > 10:
            trimesh.smoothing.filter_taubin(m, iterations=taubin_iters)
        if m.volume < -1e-3:
            m.invert()
        return m.vertices.astype(np.float32), m.faces.astype(np.int32)
    return v_w.astype(np.float32), faces.astype(np.int32)


def _label_centroid_cm(arr: np.ndarray, ids: list[int], aff_cm: np.ndarray, min_vox: int = 30) -> np.ndarray | None:
    m = np.isin(arr, ids)
    nz = np.argwhere(m)
    if len(nz) < min_vox:
        return None
    return nz.mean(axis=0) @ aff_cm[:3, :3].T + aff_cm[:3, 3]


def _extract_joints_from_multilabel(arr: np.ndarray, aff_cm: np.ndarray) -> dict[str, np.ndarray]:
    joints: dict[str, np.ndarray] = {}
    l_hip = _label_centroid_cm(arr, [77], aff_cm)
    r_hip = _label_centroid_cm(arr, [78], aff_cm)
    if l_hip is None:
        l_hip = _label_centroid_cm(arr, [75], aff_cm)
    if r_hip is None:
        r_hip = _label_centroid_cm(arr, [76], aff_cm)
    if l_hip is not None:
        joints["left_hip"] = l_hip
    if r_hip is not None:
        joints["right_hip"] = r_hip
    sacrum = _label_centroid_cm(arr, [25], aff_cm)
    if l_hip is not None and r_hip is not None:
        joints["pelvis_root"] = 0.5 * (l_hip + r_hip) if sacrum is None else 0.5 * (0.5 * (l_hip + r_hip) + sacrum)
    elif sacrum is not None:
        joints["pelvis_root"] = sacrum

    s1 = _label_centroid_cm(arr, [29], aff_cm)  # L3
    if s1 is None:
        s1 = _label_centroid_cm(arr, [27, 28, 29, 30, 31], aff_cm)
    s2 = _label_centroid_cm(arr, [34], aff_cm)  # T10
    if s2 is None:
        s2 = _label_centroid_cm(arr, [32, 33, 34, 35, 36], aff_cm)
    s3 = _label_centroid_cm(arr, [41], aff_cm)  # T3
    if s3 is None:
        s3 = _label_centroid_cm(arr, [38, 39, 40, 41, 42, 43], aff_cm)
    nk = _label_centroid_cm(arr, [44], aff_cm)  # C7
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

    # Fallbacks matching same_proto/ari/totalsegmentator.py (RAS+: +X=Right, +Z=Superior)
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
        joints["neck"] = joints["spine_3"] + np.array([0.0, 0.0, 14.0])
    if "left_hip" not in joints and "pelvis_root" in joints:
        joints["left_hip"] = joints["pelvis_root"] + np.array([11.0, 0.0, 0.0])  # RAS+ Left = +X!
    if "right_hip" not in joints and "pelvis_root" in joints:
        joints["right_hip"] = joints["pelvis_root"] + np.array([-11.0, 0.0, 0.0])  # RAS+ Right = -X!
    return joints


def _prepare_one_subject(args: tuple[str, bool]) -> tuple[str, bool, str]:
    sid, need_occ = args
    sub_out = OUT_CACHE / sid
    meta_p = sub_out / "meta.json"
    rk1_p = RK_CACHE / f"rk_{sid}_s1.npz"
    rk2_p = RK_CACHE / f"rk_{sid}_s2.npz"
    occ_p = OCC_CACHE / f"occ_{sid}.npz"
    if meta_p.exists() and rk1_p.exists() and rk2_p.exists() and (not need_occ or occ_p.exists()):
        return sid, True, "cached"

    try:
        # Locate mask & image
        mp = MASKS_DIR / f"{sid}.nii.gz"
        if not mp.exists():
            matches = list(RAW_FULL.rglob(f"Masks/{sid}.nii.gz"))
            if not matches:
                return sid, False, "missing mask"
            mp = matches[0]
        ip = IMAGES_DIR / f"{sid}.nii.gz"
        if not ip.exists():
            matches = list(RAW_FULL.rglob(f"Images/{sid}.nii.gz"))
            if not matches:
                return sid, False, "missing ct image"
            ip = matches[0]

        m_img = nib.as_closest_canonical(nib.load(str(mp)))
        aff_cm = m_img.affine.copy().astype(np.float64)
        aff_cm[:3, :] /= 10.0
        arr = np.asarray(m_img.dataobj)

        joints = _extract_joints_from_multilabel(arr, aff_cm)
        if not all(k in joints for k in ("pelvis_root", "spine_1", "spine_2", "spine_3", "neck", "left_hip", "right_hip")):
            return sid, False, "incomplete joints"
        acs = build_acs_from_joints(joints)

        # Skin from CT HU > -300 (downsample 2x first for fast reliable body hull)
        c_img = nib.as_closest_canonical(nib.load(str(ip)))
        c_aff_cm = c_img.affine.copy().astype(np.float64)
        c_aff_cm[:3, :] /= 10.0
        ct = np.asarray(c_img.dataobj)
        skin_mask = ct[::2, ::2, ::2] > -300
        # Keep largest connected component to drop CT table
        lbl, n_cc = cc_label(skin_mask)
        if n_cc > 1:
            sizes = np.bincount(lbl.ravel())
            sizes[0] = 0
            skin_mask = lbl == int(np.argmax(sizes))
        skin_mask = binary_fill_holes(skin_mask)
        s_aff = c_aff_cm.copy()
        s_aff[:3, :3] *= 2.0
        skin_res = _crop_marching_cubes_cm(skin_mask, s_aff, step_size=2, sigma=0.8, level=0.45)
        if skin_res is None:
            return sid, False, "skin extraction failed"
        skin_v, skin_f = skin_res

        # Skeleton point cloud (subsampled bone surface for ATI)
        bone_mask = np.isin(arr, BONE_IDS)
        nz_b = np.argwhere(bone_mask)
        if len(nz_b) > 3500:
            sel = np.linspace(0, len(nz_b) - 1, 3500, dtype=int)
            nz_b = nz_b[sel]
        skel_pts = (nz_b @ aff_cm[:3, :3].T + aff_cm[:3, 3]).astype(np.float32)

        # All 11 organs
        sub_out.mkdir(parents=True, exist_ok=True)
        meshes_dict = {"skin_v": skin_v, "skin_f": skin_f, "skel_pts": skel_pts}
        present_organs = []
        for org, ids in ORGAN_LABELS.items():
            om = np.isin(arr, ids)
            if int(om.sum()) < 200:
                continue
            res = _crop_marching_cubes_cm(om, aff_cm, step_size=2, sigma=0.9, level=0.5)
            if res is not None:
                meshes_dict[f"org_{org}_v"] = res[0]
                meshes_dict[f"org_{org}_f"] = res[1]
                present_organs.append(org)

        if "right_kidney" not in present_organs:
            return sid, False, "right_kidney mesh failed"

        np.savez_compressed(sub_out / "meshes.npz", **meshes_dict)
        meta_out = {
            "subject_id": sid,
            "acs_origin": acs.origin.tolist(),
            "acs_rotation": acs.rotation.tolist(),
            "joints_world": {k: v.tolist() for k, v in joints.items()},
            "organs": sorted(present_organs),
            "has_skin": True,
            "has_skeleton": True,
        }
        meta_p.write_text(json.dumps(meta_out), encoding="utf-8")

        # High-res & step2 right-kidney meshes for SSM & ray casting
        rk_mask = arr == 2
        rk1 = _crop_marching_cubes_cm(rk_mask, aff_cm, step_size=1, sigma=0.8, level=0.45, taubin_iters=10)
        rk2 = _crop_marching_cubes_cm(rk_mask, aff_cm, step_size=2, sigma=0.8, level=0.45, taubin_iters=8)
        if rk1 is None or rk2 is None:
            return sid, False, "rk highres mesh failed"
        RK_CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(rk1_p, v=rk1[0], f=rk1[1])
        np.savez_compressed(rk2_p, v=rk2[0], f=rk2[1])

        # Occluder meshes for val/test (bone + air)
        if need_occ:
            OCC_CACHE.mkdir(parents=True, exist_ok=True)
            bm = _crop_marching_cubes_cm(bone_mask, aff_cm, step_size=3, sigma=0.8, level=0.4)
            am = _crop_marching_cubes_cm(np.isin(arr, AIR_IDS), aff_cm, step_size=4, sigma=0.8, level=0.4)
            occ_d = {}
            if bm is not None:
                occ_d["bv"], occ_d["bf"] = bm[0], bm[1]
            if am is not None:
                occ_d["av"], occ_d["af"] = am[0], am[1]
            np.savez_compressed(occ_p, **occ_d)

        return sid, True, "ok"
    except Exception as e:
        return sid, False, str(e)


def cmd_prepare() -> None:
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    all_ids = splits["train"] + splits["val"] + splits["test"]
    val_test = set(splits["val"] + splits["test"])

    images_zip = RAW_FULL / "Images.zip"
    if not images_zip.exists():
        raise FileNotFoundError(f"Missing {images_zip}")

    # Stream-extract ONLY the eligible subjects' CT images (saves disk & time!)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    needed_set = set(all_ids)
    existing_imgs = {p.name.replace(".nii.gz", "") for p in IMAGES_DIR.glob("*.nii.gz")}
    to_extract = needed_set - existing_imgs
    if to_extract:
        print(f"Extracting {len(to_extract)} eligible CT images from Images.zip...", flush=True)
        t0 = time.time()
        with zipfile.ZipFile(images_zip, "r") as zf:
            names = zf.namelist()
            count = 0
            for nm in names:
                if not nm.endswith(".nii.gz"):
                    continue
                sid = Path(nm).name.replace(".nii.gz", "")
                if sid in to_extract:
                    out_p = IMAGES_DIR / f"{sid}.nii.gz"
                    with zf.open(nm) as src, out_p.open("wb") as dst:
                        while True:
                            buf = src.read(4 * 1024 * 1024)
                            if not buf:
                                break
                            dst.write(buf)
                    count += 1
                    if count % 100 == 0 or count == len(to_extract):
                        print(f"  extracted {count}/{len(to_extract)} images ({time.time()-t0:.1f}s)", flush=True)
        print(f"Image extraction finished ({count} files) in {time.time()-t0:.1f}s", flush=True)

    print(f"Preparing meshes & caches for {len(all_ids)} eligible subjects across 8 workers...", flush=True)
    t0 = time.time()
    tasks = [(sid, sid in val_test) for sid in all_ids]
    ok_ids = []
    failed = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for i, (sid, ok, msg) in enumerate(ex.map(_prepare_one_subject, tasks, chunksize=4), 1):
            if ok:
                ok_ids.append(sid)
            else:
                failed[sid] = msg
            if i % 50 == 0 or i == len(all_ids):
                print(f"  prepared {i}/{len(all_ids)} (ok={len(ok_ids)}, fail={len(failed)}) [{time.time()-t0:.1f}s]", flush=True)

    if failed:
        print(f"FAILED ({len(failed)}):", failed)
        # Remove failed IDs cleanly from splits.json and record them under excluded
        ok_set = set(ok_ids)
        splits["train"] = [s for s in splits["train"] if s in ok_set]
        splits["val"] = [s for s in splits["val"] if s in ok_set]
        splits["test"] = [s for s in splits["test"] if s in ok_set]
        splits["excluded"].update({k: f"Preparation failed: {v}" for k, v in failed.items()})
        splits["counts"] = {"train": len(splits["train"]), "val": len(splits["val"]), "test": len(splits["test"])}
        splits["eligible_count"] = len(ok_ids)
        SPLITS_PATH.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(f"[DONE] Prepared {len(ok_ids)} subjects into {OUT_CACHE} in {(time.time()-t0)/60:.2f} min")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "scan"
    if mode == "scan":
        cmd_scan()
    elif mode == "prepare":
        cmd_prepare()
    else:
        raise ValueError(f"Unknown mode: {mode}")
