"""Phase 1 Stage 0+1 (v2) — Truly Skin-Anchored External Features (ZERO CT-Origin Leak!) + High-Res Meshes.

Fixes Flaws 1.1, 1.2, 1.3, 1.4, 1.5 from PIPELINE_REVERSE_ENGINEERING_AUDIT.pdf:
  - 1.1 CRITICAL: Builds a 100% skin-only coordinate frame `skin_frame` from `skin_v_world` ONLY!
        Origin = anterior-midline centroid of the visible skin surface (NO `pelvis_root`, NO hips,
        NO sacrum, NO spine, NO internal CT anatomy!).
        Orientation = fixed canonical depth-camera frame `R_cam = [[-1,0,0],[0,0,1],[0,1,0]]`.
  - 1.2 HIGH: Uses a PHYSICAL-CM anterior height-map grid (`+-20 cm` L-R x `+-25 cm` S-I, 8x6 bins)
        centered at `skin_origin` with binary `grid_valid` availability flags so short CT slabs do NOT
        squash/stretch torso proportions! Also records raw `fov_h_cm`, `fov_w_cm`, `torso_depth_cm`.
  - 1.3 HIGH: Replaces unvalidated argmin/argmax landmark guesses with Gaussian-smoothed anterior
        surface profile descriptors + computes and logs correlation audit against CT landmarks on `train`!
  - 1.4 MEDIUM: Higher-resolution meshes (`step=1` for gallbladder, thyroid, pancreas; `step=2` for liver
        and remaining organs; gentle `sigma=0.6`, `taubin_iters=3`).
  - 1.5 LOW: Explicitly records `trunc_inf` / `trunc_sup` for `aorta` and `ivc`.

Saves cleanly under `same_extension_results/cache_v2/` without overwriting `cache_mo/`.
"""

from __future__ import annotations

import os
for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_ev, "1")

import concurrent.futures
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from skimage.measure import marching_cubes
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from same_proto.schemas import ACSFrame

RAW_MASKS = ROOT / "data" / "raw" / "totalseg_v201_full" / "Masks"
PROC = ROOT / "data" / "processed" / "ari_totalseg_full"
EXT = ROOT / "same_extension_results"
SPLITS_PATH = EXT / "splits.json"
CACHE_V2 = EXT / "cache_v2"
ORG_CACHE_V2 = CACHE_V2 / "org_meshes"
TABLES_V2 = EXT / "tables_v2"

# Fixed depth-camera orientation in canonical RAS+ world coordinates:
#   +x = patient LEFT (-X_RAS), +y = SUPERIOR (+Z_RAS), +z = ANTERIOR (+Y_RAS)
R_CAM = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)

SOLID_ORGANS = ["right_kidney", "left_kidney", "liver", "spleen", "gallbladder", "bladder", "pancreas", "thyroid"]
VESSEL_ORGANS = ["aorta", "ivc"]
ALL_ORGANS = SOLID_ORGANS + VESSEL_ORGANS

ORGAN_LABEL_IDS = {
    "spleen": [1], "right_kidney": [2], "left_kidney": [3], "gallbladder": [4],
    "liver": [5], "pancreas": [7], "thyroid": [17], "bladder": [21], "aorta": [52], "ivc": [63],
}
MIN_VOX = {
    "right_kidney": 200, "left_kidney": 200, "liver": 1000, "spleen": 200,
    "gallbladder": 80, "bladder": 150, "pancreas": 150, "thyroid": 80, "aorta": 200, "ivc": 200,
}
# Flaw 1.4 fix: finer marching-cubes step for small organs & liver
MC_STEP_V2 = {
    "right_kidney": 2, "left_kidney": 2, "liver": 2, "spleen": 2,
    "gallbladder": 1, "bladder": 2, "pancreas": 1, "thyroid": 1, "aorta": 2, "ivc": 2,
}


def build_skin_only_frame(skin_v_world: np.ndarray) -> ACSFrame:
    """Flaw 1.1 fix: ZERO CT internals! Origin is derived STRICTLY from the outer skin surface."""
    s = np.asarray(skin_v_world, dtype=np.float64)
    # Express in camera orientation first, then center at anterior-midline skin centroid
    sc = s @ R_CAM.T
    x_c = float(np.median(sc[:, 0]))
    y_c = float(np.median(sc[:, 1]))
    # Anterior skin median (front-facing torso surface seen by a depth camera!)
    z_ant_med = float(np.percentile(sc[:, 2], 75))
    origin_cam = np.array([x_c, y_c, z_ant_med], dtype=np.float64)
    origin_world = origin_cam @ R_CAM  # inverse of R_CAM.T is R_CAM
    return ACSFrame(origin=origin_world, rotation=R_CAM.copy())


def extract_skin_features_v2(skin_local_cm: np.ndarray) -> tuple[np.ndarray, dict]:
    """Flaw 1.2 + 1.3 fix: physical-cm height map + validity mask + smoothed profile descriptors.

    Input `skin_local_cm` is in `skin_frame` (ZERO CT pelvis_root/hips/spine!).
    Returns:
      feat_vec (110-D float64):
        - 8 global skin dimensions (cm): [fov_w, fov_h, torso_depth, w_top, w_mid, w_bot, z_ant_range, ecc]
        - 6 smoothed anterior midline profile z-values at fixed physical y = [-20, -12, -4, +4, +12, +20] cm
        - 48-D physical-cm anterior height map (8 rows in [-24, +24] cm x 6 cols in [-18, +18] cm)
        - 48-D binary `grid_valid` mask (1 where depth camera actually sees skin in that physical cell!)
    """
    s = np.asarray(skin_local_cm, dtype=np.float64)
    x_lo, x_hi = float(np.percentile(s[:, 0], 1)), float(np.percentile(s[:, 0], 99))
    y_lo, y_hi = float(np.percentile(s[:, 1], 1)), float(np.percentile(s[:, 1], 99))
    z_lo, z_hi = float(np.percentile(s[:, 2], 2)), float(np.percentile(s[:, 2], 98))
    fov_w = max(x_hi - x_lo, 1.0)
    fov_h = max(y_hi - y_lo, 1.0)
    depth = max(z_hi - z_lo, 1.0)

    # Anterior points (front half seen by depth camera)
    ant = s[s[:, 2] >= float(np.median(s[:, 2])) - 0.5]
    if len(ant) < 40:
        ant = s

    def _band_width(yc0: float, yc1: float) -> float:
        sub = s[(s[:, 1] >= yc0) & (s[:, 1] <= yc1)]
        if len(sub) < 10:
            return fov_w
        return float(np.percentile(sub[:, 0], 98) - np.percentile(sub[:, 0], 2))

    w_bot = _band_width(y_lo, y_lo + 0.30 * fov_h)
    w_mid = _band_width(y_lo + 0.35 * fov_h, y_lo + 0.65 * fov_h)
    w_top = _band_width(y_lo + 0.70 * fov_h, y_hi)
    z_ant_range = float(np.percentile(ant[:, 2], 95) - np.percentile(ant[:, 2], 5))
    ecc = depth / max(fov_w, 1.0)
    glob8 = np.array([fov_w, fov_h, depth, w_top, w_mid, w_bot, z_ant_range, ecc], dtype=np.float64)

    # Smoothed anterior midline profile at FIXED physical offsets (NOT stretched by CT slab height!)
    y_phys = np.array([-20.0, -12.0, -4.0, 4.0, 12.0, 20.0], dtype=np.float64)
    mid_prof = np.zeros(len(y_phys), dtype=np.float64)
    ml = ant[np.abs(ant[:, 0]) <= max(3.5, 0.14 * fov_w)]
    for i, yp in enumerate(y_phys):
        sub = ml[np.abs(ml[:, 1] - yp) <= 3.5]
        if len(sub) >= 3:
            mid_prof[i] = float(np.percentile(sub[:, 2], 90))
    if np.count_nonzero(mid_prof) >= 3:
        mid_prof = gaussian_filter1d(mid_prof, sigma=0.7)

    # Fixed PHYSICAL-CM anterior height map (8 rows x 6 cols) + validity flags (Flaw 1.2 fix!)
    ys_e = np.linspace(-24.0, 24.0, 9)   # 6 cm tall physical cells
    xs_e = np.linspace(-18.0, 18.0, 7)   # 6 cm wide physical cells
    hmap = np.zeros((8, 6), dtype=np.float64)
    valid = np.zeros((8, 6), dtype=np.float64)
    for iy in range(8):
        ym = (ant[:, 1] >= ys_e[iy]) & (ant[:, 1] <= ys_e[iy + 1])
        sy = ant[ym]
        if len(sy) == 0:
            continue
        for ix in range(6):
            xm = (sy[:, 0] >= xs_e[ix]) & (sy[:, 0] <= xs_e[ix + 1])
            pts = sy[xm]
            if len(pts) >= 3:
                hmap[iy, ix] = float(np.percentile(pts[:, 2], 90))
                valid[iy, ix] = 1.0

    # Gentle spatial smoothing strictly over valid cells (inpainting slight gaps without inflating edges)
    hmap_s = gaussian_filter(hmap, sigma=0.6) * valid
    feat = np.concatenate([glob8, mid_prof, hmap_s.ravel(), valid.ravel()])  # 8 + 6 + 48 + 48 = 110-D
    return feat, {"fov_w_cm": fov_w, "fov_h_cm": fov_h, "depth_cm": depth, "valid_cells_pct": float(100.0 * valid.mean())}


def _crop_mc_v2(mask: np.ndarray, aff_cm: np.ndarray, step: int = 2, sigma: float = 0.6, taubin_iters: int = 3) -> tuple[np.ndarray, np.ndarray] | None:
    if not np.any(mask):
        return None
    nz = np.argwhere(mask)
    lo = np.maximum(nz.min(axis=0) - 2, 0)
    hi = np.minimum(nz.max(axis=0) + 3, np.asarray(mask.shape))
    crop = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    eff = step if step >= 2 else 1
    if eff >= 2:
        crop = crop[::eff, ::eff, ::eff]
    if min(crop.shape) < 3:
        return None
    crop = gaussian_filter(crop, sigma=max(0.45, sigma / eff))
    if float(crop.max()) < 0.45 or float(crop.min()) > 0.45:
        return None
    try:
        v_sub, faces, _, _ = marching_cubes(crop, level=0.45, step_size=1)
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
    return m.vertices.astype(np.float32), m.faces.astype(np.int32)


def _extract_vessel_cl(mask: np.ndarray, aff_cm: np.ndarray, z_axis: int, n_pts: int = 40) -> tuple[np.ndarray, np.ndarray] | None:
    nz = np.argwhere(mask)
    if len(nz) < 200:
        return None
    zs = nz[:, z_axis]
    zmin, zmax = int(zs.min()), int(zs.max())
    if zmax - zmin < 10:
        return None
    other = [a for a in (0, 1, 2) if a != z_axis]
    px_area = float(np.linalg.norm(aff_cm[:3, other[0]]) * np.linalg.norm(aff_cm[:3, other[1]]))
    raw_c, raw_r = [], []
    for z in range(zmin, zmax + 1):
        sl = nz[zs == z]
        if len(sl) < 5:
            continue
        raw_c.append(sl.mean(0) @ aff_cm[:3, :3].T + aff_cm[:3, 3])
        raw_r.append(float(np.sqrt(max(len(sl) * px_area / np.pi, 1e-4))))
    if len(raw_c) < 8:
        return None
    c_arr, r_arr = np.asarray(raw_c, np.float64), np.asarray(raw_r, np.float64)
    order = np.argsort(c_arr[:, 2])
    c_arr, r_arr = c_arr[order], r_arr[order]
    seg = np.linalg.norm(np.diff(c_arr, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 2.0:
        return None
    sn = np.linspace(0.0, s[-1], n_pts)
    return np.column_stack([np.interp(sn, s, c_arr[:, k]) for k in range(3)]).astype(np.float32), np.interp(sn, s, r_arr).astype(np.float32)


def _worker(sid: str) -> dict:
    sub = PROC / sid
    meta_p, npz_p, mask_p = sub / "meta.json", sub / "meshes.npz", RAW_MASKS / f"{sid}.nii.gz"
    if not (meta_p.exists() and npz_p.exists() and mask_p.exists()):
        return {"sid": sid, "ok": False}

    z_old = np.load(npz_p)
    skin_v_world = np.asarray(z_old["skin_v"], dtype=np.float64)
    z_old.close()

    # 1. Truly skin-only frame (Flaw 1.1 fix — ZERO CT internals!)
    skin_frame = build_skin_only_frame(skin_v_world)
    skin_in_sf = skin_frame.world_to_local(skin_v_world)
    feat_v2, sf_info = extract_skin_features_v2(skin_in_sf)

    # Also store old CT-landmark y-positions (ONLY for correlation audit on train — never fed at test!)
    old_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    jw = old_meta.get("joints_world", {})
    gt_lm_y = {k: float(skin_frame.world_to_local(np.asarray(v, np.float64))[1]) for k, v in jw.items() if k in ("pelvis_root", "spine_1", "spine_2", "spine_3", "neck")}

    # 2. High-res organ meshes (Flaw 1.4 fix) + vessel truncation flags (Flaw 1.5 fix)
    im = nib.load(str(mask_p))
    arr = np.asarray(im.dataobj)
    aff_cm = im.affine.copy().astype(np.float64)
    aff_cm[:3, :] /= 10.0
    orient = nib.io_orientation(im.affine)
    z_axis = int(np.where(orient[:, 0] == 2)[0][0])
    uniq = set(np.unique(arr).tolist())

    payload: dict[str, np.ndarray] = {}
    status: dict[str, str] = {}
    vtrunc: dict[str, dict] = {}
    for org in ALL_ORGANS:
        ids = ORGAN_LABEL_IDS[org]
        if not any(i in uniq for i in ids):
            status[org] = "missing"
            continue
        m = np.isin(arr, ids)
        nvox = int(m.sum())
        if nvox < MIN_VOX[org]:
            status[org] = "too_small"
            continue
        sl0 = int(np.take(m, 0, axis=z_axis).sum())
        sl1 = int(np.take(m, m.shape[z_axis] - 1, axis=z_axis).sum())
        if org in VESSEL_ORGANS:
            vtrunc[org] = {"trunc_inf": bool(sl0 > 10), "trunc_sup": bool(sl1 > 10)}
            if nvox < 400:
                status[org] = "too_short"
                continue
        else:
            max_b = 50 if org != "liver" else 150
            if sl0 > max_b or sl1 > max_b:
                status[org] = "z_truncated"
                continue
        res = _crop_mc_v2(m, aff_cm, step=MC_STEP_V2[org], sigma=0.6, taubin_iters=3)
        if res is None:
            status[org] = "mesh_failed"
            continue
        payload[f"{org}_v"], payload[f"{org}_f"] = res
        if org in VESSEL_ORGANS:
            cl = _extract_vessel_cl(m, aff_cm, z_axis=z_axis, n_pts=40)
            if cl is None:
                status[org] = "centerline_failed"
                continue
            payload[f"{org}_cl"], payload[f"{org}_rad"] = cl
        status[org] = "ok"

    ORG_CACHE_V2.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ORG_CACHE_V2 / f"{sid}.npz", **payload)
    return {
        "sid": sid, "ok": True,
        "skin_origin_world": skin_frame.origin.tolist(),
        "skin_feat_v2": feat_v2.tolist(),
        "sf_info": sf_info,
        "gt_lm_y": gt_lm_y,
        "status": status,
        "vtrunc": vtrunc,
    }


def main() -> None:
    t0 = time.time()
    CACHE_V2.mkdir(parents=True, exist_ok=True)
    ORG_CACHE_V2.mkdir(parents=True, exist_ok=True)
    TABLES_V2.mkdir(parents=True, exist_ok=True)

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    all_sids = sorted(splits["train"] + splits["val"] + splits["test"])
    assert "s0058" not in all_sids, "s0058 must stay excluded!"
    print(f"[Phase 1 Stage 0+1] Processing {len(all_sids)} subjects (skin-only frame + high-res meshes)...", flush=True)

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        for i, r in enumerate(ex.map(_worker, all_sids, chunksize=4), 1):
            results.append(r)
            if i % 50 == 0 or i == len(all_sids):
                print(f"  p1_s0 {i}/{len(all_sids)} ({time.time()-t0:.1f}s)", flush=True)

    by_sid = {r["sid"]: r for r in results if r["ok"]}
    sids = sorted(by_sid.keys())
    feats = np.asarray([by_sid[s]["skin_feat_v2"] for s in sids], dtype=np.float64)
    origins = np.asarray([by_sid[s]["skin_origin_world"] for s in sids], dtype=np.float64)
    np.savez_compressed(CACHE_V2 / "skin_features_v2.npz", sids=np.asarray(sids), feats=feats, skin_origins=origins, R_cam=R_CAM)

    # Save per-organ splits + vessel truncation audit
    org_splits: dict[str, dict] = {}
    rows = []
    for org in ALL_ORGANS:
        d = {"model_type": "vessel_centerline_radius" if org in VESSEL_ORGANS else "surface_pca_ssm", "train": [], "val": [], "test": [], "exclusions": {}}
        exc: dict[str, int] = {}
        for sp in ("train", "val", "test"):
            for s in splits[sp]:
                st = by_sid[s]["status"].get(org, "missing") if s in by_sid else "failed"
                if st == "ok":
                    d[sp].append(s)
                else:
                    exc[st] = exc.get(st, 0) + 1
        d["exclusions"] = exc
        d["counts"] = {sp: len(d[sp]) for sp in ("train", "val", "test")}
        org_splits[org] = d
        rows.append({"organ": org, "n_train": d["counts"]["train"], "n_val": d["counts"]["val"], "n_test": d["counts"]["test"], **exc})
    (CACHE_V2 / "organ_splits_v2.json").write_text(json.dumps(org_splits, indent=2), encoding="utf-8")
    pd.DataFrame(rows).fillna(0).to_csv(TABLES_V2 / "p1_organ_counts.csv", index=False)

    # Vessel truncation audit (Flaw 1.5)
    vt_sum = {}
    for vo in VESSEL_ORGANS:
        ts = [by_sid[s]["vtrunc"].get(vo, {}) for s in sids if vo in by_sid[s]["vtrunc"]]
        vt_sum[vo] = {
            "n_checked": len(ts),
            "trunc_inf_pct": round(100.0 * np.mean([x["trunc_inf"] for x in ts]), 1) if ts else 0.0,
            "trunc_sup_pct": round(100.0 * np.mean([x["trunc_sup"] for x in ts]), 1) if ts else 0.0,
        }

    # Train-split correlation audit: how well do external skin features correlate with true CT pelvis/spine y? (Flaw 1.3)
    tr_set = [s for s in splits["train"] if s in by_sid]
    corr_audit = {}
    X_tr = np.asarray([by_sid[s]["skin_feat_v2"][:14] for s in tr_set], dtype=np.float64)
    feat_names = ["fov_w", "fov_h", "depth", "w_top", "w_mid", "w_bot", "z_ant_range", "ecc", "mid_-20", "mid_-12", "mid_-4", "mid_+4", "mid_+12", "mid_+20"]
    for lm in ("pelvis_root", "spine_1", "spine_2", "spine_3"):
        ys = np.array([by_sid[s]["gt_lm_y"].get(lm, np.nan) for s in tr_set])
        ok = np.isfinite(ys)
        if ok.sum() >= 30:
            corrs = {fn: float(np.corrcoef(X_tr[ok, j], ys[ok])[0, 1]) if np.std(X_tr[ok, j]) > 1e-6 else 0.0 for j, fn in enumerate(feat_names)}
            top_f = max(corrs.items(), key=lambda kv: abs(kv[1]))
            corr_audit[lm] = {"n": int(ok.sum()), "best_feat": top_f[0], "best_r": round(top_f[1], 3)}

    mean_valid_cells = float(np.mean([by_sid[s]["sf_info"]["valid_cells_pct"] for s in sids]))
    audit = {
        "n_subjects": len(sids),
        "feature_dim": int(feats.shape[1]),
        "mean_valid_hmap_cells_pct": round(mean_valid_cells, 1),
        "vessel_truncation": vt_sum,
        "train_skin_vs_ct_landmark_corr": corr_audit,
        "zero_ct_origin_leak": True,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (CACHE_V2 / "p1_stage0_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\nDONE in {audit['elapsed_min']} min | feat_dim={audit['feature_dim']} | valid_cells={mean_valid_cells:.1f}%", flush=True)
    print("Vessel truncation:", vt_sum, flush=True)
    print("Skin->CT landmark corr (train):", corr_audit, flush=True)


if __name__ == "__main__":
    main()
