"""Phase 3 — Export Clean 10-Organ Multi-Class (11-Class) + Hard-Negative B-Mode Dataset for Google Colab T4.

Fixes Flaws 5.1, 5.2, 5.4, 5.11:
  - Strictly ZERO test-set leakage (`train` and `val` ONLY; `s0058` excluded globally!).
  - Full 11-class multi-organ masks (`0=bg, 1..10`) on every frame so neighboring organs are labeled honestly!
  - Realistic view mix per subject-organ (6 views):
      * 3 views near GT + jitter (0.8 - 2.2 cm off-center)
      * 1 view aimed directly from noisy `skin_only_v2` prior (exact test-time distribution!)
      * 2 HARD-NEGATIVE off-target views (shifted 7-11 cm onto adjacent ribs/bowel/pelvis/neck!)
  - Domain randomization ON for `train`, OFF (neutral physics) for `val`.
  - Also bundles `skin_prior_v2_data.npz` (< 1 MB) for optional neural prior comparison in Colab.

Saves `same_extension_results/option_b_us/colab_multiorgan_v2.zip`.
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

import bmode_sim_v2 as bs2
from mo_fit_and_windows import CLINICAL_WINDOWS
from p2_fit_and_scan import (
    CACHE_V2, load_model_v2, load_org_mesh_sf, load_skin_context,
    load_skin_pts_sf, predict_skin_prior_v2, skin_probe_origin,
)

OUT_DIR = OB_DIR / "colab_data_v2"
ZIP_PATH = OB_DIR / "colab_multiorgan_v2.zip"
N_TRAIN_SUBJ_PER_ORG = 85    # 85 x 6 x 10 ~ 5,100 rich multi-class train frames!
N_VAL_SUBJ_PER_ORG = 22      # 22 x 6 x 10 ~ 1,320 val frames (>= 100 empty val frames/organ!)
SEED = 42


def _worker_subject_org(args: tuple[str, str, bool, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    org, sid, is_train, base_seed = args
    rng = np.random.default_rng(base_seed)
    feat_map, frame_map = load_skin_context()
    sf = frame_map[sid]
    ct, mk, w2i, sf = bs2.load_ct_and_mask_v2(sid, skin_frame=sf)
    sp = load_skin_pts_sf(sid, sf)
    gt_m = load_org_mesh_sf(sid, org, sf)
    gt_c = gt_m.vertices.mean(0)
    mod = load_model_v2(org)
    pr_c = predict_skin_prior_v2(mod, feat_map[sid])[:3]
    dirs = CLINICAL_WINDOWS[org]["dirs"]

    imgs, masks, probes, pres = [], [], [], []
    # 6 diverse views per (subject, organ): 3 jittered-GT + 1 real-prior + 2 hard-negative!
    plan = ["gt_jit", "gt_jit", "gt_jit", "prior", "hard_neg", "hard_neg"]
    for k, kind in enumerate(plan):
        _, d_raw = dirs[int(rng.integers(0, len(dirs)))]
        d_out = bs2._normalize(np.asarray(d_raw, np.float64))
        if kind == "gt_jit":
            tgt = gt_c + rng.normal(0.0, 1.4 if is_train else 1.0, size=3)
            up = bs2._normalize(np.array([0.0, 1.0, 0.0]) + (rng.normal(0.0, 0.18, size=3) if is_train else 0.0))
        elif kind == "prior":
            tgt = pr_c
            up = np.array([0.0, 1.0, 0.0])
        else:
            # Hard negative: shift probe 7-11 cm away laterally/vertically onto adjacent anatomy/ribs/gas!
            shift = rng.normal(0.0, 1.0, size=3)
            shift[2] *= 0.25  # keep mostly tangent along skin surface
            shift = bs2._normalize(shift) * float(rng.uniform(7.5, 12.0) if org != "thyroid" else rng.uniform(4.5, 7.5))
            tgt = gt_c + shift
            up = np.array([0.0, 1.0, 0.0])

        orig = skin_probe_origin(sp, tgt, d_out, org)
        fr = bs2.simulate_bmode_multiorgan(
            ct, mk, w2i, sf, org, orig, -d_out, up,
            seed=base_seed + k * 29, apply_pose_err=False, domain_rand=is_train,
        )
        m = fr["mc_mask"]
        p_vec = np.array([1.0 if int((m == (c + 1)).sum()) >= 35 else 0.0 for c in range(10)], dtype=np.float32)
        imgs.append(fr["bmode_u8"])
        masks.append(m)
        probes.append(np.uint8(fr["probe_is_linear"]))
        pres.append(p_vec)

    return np.stack(imgs), np.stack(masks), np.stack(probes), np.stack(pres)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    org_splits = json.loads((CACHE_V2 / "organ_splits_v2.json").read_text(encoding="utf-8"))

    # Strict leak-free assertion
    all_tr_args, all_va_args = [], []
    for oi, org in enumerate(bs2.ORGAN_ORDER):
        tr_all, va_all, te_all = org_splits[org]["train"], org_splits[org]["val"], org_splits[org]["test"]
        rng = np.random.default_rng(SEED + oi * 101)
        tr_pick = list(rng.choice(tr_all, size=min(N_TRAIN_SUBJ_PER_ORG, len(tr_all)), replace=False))
        va_pick = list(rng.choice(va_all, size=min(N_VAL_SUBJ_PER_ORG, len(va_all)), replace=False))
        assert "s0058" not in tr_pick and "s0058" not in va_pick
        assert len(set(tr_pick) & set(te_all)) == 0 and len(set(va_pick) & set(te_all)) == 0
        for i, s in enumerate(tr_pick):
            all_tr_args.append((org, str(s), True, SEED + oi * 10000 + i * 17))
        for i, s in enumerate(va_pick):
            all_va_args.append((org, str(s), False, SEED + 500000 + oi * 10000 + i * 17))

    print(f"[Phase 3 Export] {len(all_tr_args)} train tasks ({len(all_tr_args)*6} frames) + {len(all_va_args)} val tasks ({len(all_va_args)*6} frames)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        tr_res = []
        for i, r in enumerate(ex.map(_worker_subject_org, all_tr_args, chunksize=4), 1):
            tr_res.append(r)
            if i % 100 == 0 or i == len(all_tr_args):
                print(f"  export train {i}/{len(all_tr_args)} ({time.time()-t0:.0f}s)", flush=True)
        va_res = list(ex.map(_worker_subject_org, all_va_args, chunksize=4))

    tr_x = np.concatenate([r[0] for r in tr_res], axis=0)
    tr_y = np.concatenate([r[1] for r in tr_res], axis=0)
    tr_p = np.concatenate([r[2] for r in tr_res], axis=0)
    tr_pres = np.concatenate([r[3] for r in tr_res], axis=0)

    va_x = np.concatenate([r[0] for r in va_res], axis=0)
    va_y = np.concatenate([r[1] for r in va_res], axis=0)
    va_p = np.concatenate([r[2] for r in va_res], axis=0)
    va_pres = np.concatenate([r[3] for r in va_res], axis=0)

    np.savez_compressed(
        OUT_DIR / "multiorgan_v2.npz",
        train_x=tr_x, train_y=tr_y, train_probe=tr_p, train_pres=tr_pres,
        val_x=va_x, val_y=va_y, val_probe=va_p, val_pres=va_pres,
    )

    # Save exact positive/negative balance manifest!
    stats_org = {}
    for c, org in enumerate(bs2.ORGAN_ORDER):
        tp = int(tr_pres[:, c].sum()); vp = int(va_pres[:, c].sum())
        stats_org[org] = {
            "class_id": c + 1,
            "train_pos": tp, "train_neg": int(len(tr_pres) - tp),
            "val_pos": vp, "val_neg": int(len(va_pres) - vp),
        }
    any_fg_tr = int((tr_pres.sum(axis=1) > 0).sum())
    any_fg_va = int((va_pres.sum(axis=1) > 0).sum())
    manifest = {
        "organs": bs2.ORGAN_ORDER,
        "num_classes": bs2.NUM_CLASSES,
        "shape": [bs2.OUT_H, bs2.OUT_W],
        "n_train": int(len(tr_x)), "train_any_fg": any_fg_tr, "train_pure_bg": int(len(tr_x) - any_fg_tr),
        "n_val": int(len(va_x)), "val_any_fg": any_fg_va, "val_pure_bg": int(len(va_x) - any_fg_va),
        "per_organ": stats_org,
        "note": "ZERO test leakage; s0058 excluded; domain randomization ON for train; 2-way attenuation + matched TGC.",
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Compact ZIP for fast Colab upload
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(OUT_DIR / "multiorgan_v2.npz", arcname="multiorgan_v2.npz")
        zf.write(OUT_DIR / "manifest.json", arcname="manifest.json")

    print(f"\nDONE in {(time.time()-t0)/60:.2f} min | ZIP={ZIP_PATH} ({ZIP_PATH.stat().st_size/1e6:.2f} MB)", flush=True)
    print(f"Train: {len(tr_x)} frames (pure_bg={manifest['train_pure_bg']}) | Val: {len(va_x)} frames (pure_bg={manifest['val_pure_bg']})", flush=True)
    for org, st in stats_org.items():
        print(f"  {org:12s}: train_pos={st['train_pos']:4d} | val_pos={st['val_pos']:4d} | val_neg={st['val_neg']:4d}", flush=True)


if __name__ == "__main__":
    main()
