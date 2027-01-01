"""Export compact, clean 2D B-mode ultrasound train/val dataset ZIP for Google Colab T4 U-Net training.

Strictly ZERO test-set leakage: only `train` and `val` splits are exported (`s0058` excluded).
Saves `same_extension_results/option_b_us/colab_unet_dataset.zip` (~15-25 MB, uploads in seconds).
"""

from __future__ import annotations

import os
for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_ev, "1")

import concurrent.futures
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "same_extension_results" / "scripts"))
sys.path.insert(0, str(OB_DIR))

import bmode_sim as bs
import mo_fit_and_windows as mf

EXT = ROOT / "same_extension_results"
CACHE_MO = EXT / "cache_mo"
EXPORT_DIR = OB_DIR / "colab_data"
ZIP_PATH = OB_DIR / "colab_unet_dataset.zip"

ORGANS = ["right_kidney", "left_kidney", "bladder", "thyroid"]
N_TRAIN_SUBJ = 150   # thyroid uses all 138 available
N_VAL_SUBJ = 35
N_TRAIN_VIEWS = 6    # includes slight off-center + roll jitter for real generalization!
N_VAL_VIEWS = 5
SEED = 42


def _probe_dist(org: str) -> float:
    return 2.2 if org == "thyroid" else 7.8


def _get_skin_origin(skin_l: np.ndarray, target_c: np.ndarray, dir_out: np.ndarray, org: str) -> np.ndarray:
    rel = skin_l - target_c[None, :]
    proj = rel @ dir_out
    perp = np.linalg.norm(rel - proj[:, None] * dir_out[None, :], axis=1)
    hits = (proj > 0.5) & (proj < 18.0) & (perp < 2.2)
    if hits.sum() >= 3:
        return target_c + dir_out * float(np.percentile(proj[hits], 75))
    return target_c + dir_out * _probe_dist(org)


def _worker(args: tuple[str, str, int, int, bool]) -> tuple[np.ndarray, np.ndarray]:
    org, sid, n_views, base_seed, is_train = args
    ct, mk, w2i, acs = bs.load_ct_and_mask(sid)
    z = np.load(mf.PROC / sid / "meshes.npz")
    skin_l = acs.world_to_local(np.asarray(z["skin_v"], np.float64))
    gm = mf.load_org_local_mesh(sid, org, acs)
    gt_c = gm.vertices.mean(0)

    cands = mf.build_candidate_poses(org, gt_c, offset_cm=_probe_dist(org))
    rng = np.random.default_rng(base_seed)
    idx_pick = rng.choice(len(cands), size=min(n_views, len(cands)), replace=False)

    imgs, masks = [], []
    for k, ci in enumerate(idx_pick):
        _, _, beam = cands[int(ci)]
        d_out = -beam
        orig = _get_skin_origin(skin_l, gt_c, d_out, org)
        if is_train:
            # Mix centered & off-center jittered views so U-Net handles skin-prior misses + empty frames!
            jit_std = 1.8 if (k % 3 == 2) else 0.9
            orig = orig + rng.normal(0.0, jit_std, size=3)
            up = mf._normalize(np.array([0.0, 1.0, 0.0]) + rng.normal(0.0, 0.22, size=3))
        else:
            orig = orig + rng.normal(0.0, 1.0, size=3)
            up = np.array([0.0, 1.0, 0.0])
        fr = bs.simulate_bmode_frame(ct, mk, w2i, acs, org, orig, beam, up, seed=base_seed + k * 23, apply_pose_err=False)
        imgs.append(fr["bmode_u8"])
        masks.append(fr["gt_mask"])
    return np.stack(imgs, axis=0), np.stack(masks, axis=0)


def main() -> None:
    t0 = time.time()
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    org_splits = json.loads((CACHE_MO / "mo_organ_splits.json").read_text(encoding="utf-8"))

    manifest = {"organs": {}, "note": "Train & val splits ONLY (s0058 excluded; zero test-set leakage)."}
    for org in ORGANS:
        ot0 = time.time()
        tr_ids = org_splits[org]["train"][: min(N_TRAIN_SUBJ, len(org_splits[org]["train"]))]
        va_ids = org_splits[org]["val"][: min(N_VAL_SUBJ, len(org_splits[org]["val"]))]
        assert "s0058" not in tr_ids and "s0058" not in va_ids
        assert len(set(tr_ids) & set(org_splits[org]["test"])) == 0
        assert len(set(va_ids) & set(org_splits[org]["test"])) == 0

        print(f"[EXPORT] {org}: {len(tr_ids)}x{N_TRAIN_VIEWS} train + {len(va_ids)}x{N_VAL_VIEWS} val ...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
            tr_res = list(ex.map(_worker, [(org, s, N_TRAIN_VIEWS, SEED + i * 17, True) for i, s in enumerate(tr_ids)], chunksize=3))
            va_res = list(ex.map(_worker, [(org, s, N_VAL_VIEWS, SEED + 9000 + i * 17, False) for i, s in enumerate(va_ids)], chunksize=3))

        tr_x = np.concatenate([r[0] for r in tr_res], axis=0)
        tr_y = np.concatenate([r[1] for r in tr_res], axis=0)
        va_x = np.concatenate([r[0] for r in va_res], axis=0)
        va_y = np.concatenate([r[1] for r in va_res], axis=0)

        out_p = EXPORT_DIR / f"{org}.npz"
        np.savez_compressed(out_p, train_x=tr_x, train_y=tr_y, val_x=va_x, val_y=va_y)
        pos_tr = int((tr_y.sum(axis=(1, 2)) >= 40).sum())
        pos_va = int((va_y.sum(axis=(1, 2)) >= 40).sum())
        manifest["organs"][org] = {
            "shape": list(tr_x.shape[1:]),
            "n_train": int(len(tr_x)), "n_train_pos": pos_tr,
            "n_val": int(len(va_x)), "n_val_pos": pos_va,
            "size_mb": round(out_p.stat().st_size / 1e6, 2),
        }
        print(f"  saved {out_p.name} ({manifest['organs'][org]['size_mb']} MB) | train={len(tr_x)} ({pos_tr} pos), val={len(va_x)} ({pos_va} pos) [{time.time()-ot0:.1f}s]", flush=True)

    (EXPORT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Bundle into single compact ZIP for 1-click Colab upload
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(EXPORT_DIR.glob("*")):
            zf.write(p, arcname=p.name)
    print(f"\nDONE in {time.time()-t0:.1f}s | ZIP: {ZIP_PATH} ({ZIP_PATH.stat().st_size/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
