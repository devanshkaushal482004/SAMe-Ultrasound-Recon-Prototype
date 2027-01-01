"""Phase 3 Local Evaluator — Run the Colab 11-Class Multi-Organ U-Net + Presence Head Across All 10 Organs!

Usage after downloading `multiorgan_unet_v2_onnx.zip` from Colab into `same_extension_results/option_b_us/`:
    .\\.venv\\Scripts\\python.exe -u same_extension_results\\option_b_us\\eval_multiorgan_v2.py

Strictly obeys CANONICAL_PROTOCOL.md:
  - ZERO test-time CT inputs (skin-anchored `skin_frame` + `110-D` skin features only!).
  - Presence-head gating tuned strictly on Colab `val` F1 (kills empty-frame hallucinations!).
  - Scout -> Re-center -> 3D consensus filter -> tight in-optimizer scale bounds -> liver-safe warm start!
  - TRUE voxelized Dice/IoU, symmetric hidden ASSD, honest ALL / HIT / MISSED reporting, Best/Median/Worst!
"""

from __future__ import annotations

import os
for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_ev, "1")

import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy import stats
from scipy.ndimage import binary_fill_holes, binary_opening, label as cc_label
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
OB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "same_extension_results" / "scripts"))
sys.path.insert(0, str(OB_DIR))

import bmode_sim_v2 as bs2
import us_segmenter as us
from mo_fit_and_windows import CLINICAL_WINDOWS
from p2_fit_and_scan import (
    CACHE_V2, build_skin_candidate_poses, consensus_filter_3d,
    fit_organ_v2, interleaved_order, load_model_v2, load_org_mesh_sf,
    load_skin_context, load_skin_pts_sf, mesh_from_theta, predict_skin_prior_v2,
)
from v2_metrics import compute_canonical_metrics

ONNX_ZIP = OB_DIR / "multiorgan_unet_v2_onnx.zip"
ONNX_DIR = OB_DIR / "onnx_models_v2"
TAB_OUT = OB_DIR / "tables_mo_v2"
FIG_OUT = OB_DIR / "figures_mo_v2"
N_TEST_SUBJ = 50
SEED = 42


def _predict_mc(sess: ort.InferenceSession, bmode_u8: np.ndarray, is_lin: int, mean: np.ndarray, std: np.ndarray, cls_id: int, pres_thr: float) -> tuple[np.ndarray, np.ndarray, float]:
    x = bmode_u8.astype(np.float32) / 255.0
    ch2 = np.full_like(x, float(is_lin) * 0.5 + x * 0.5)
    rgb = (np.stack([x, x, ch2], axis=0) - mean) / std
    seg_logits, pres_logits = sess.run(None, {"image": rgb[None, ...]})
    pres_prob = float(1.0 / (1.0 + np.exp(-np.clip(pres_logits[0, cls_id - 1], -30.0, 30.0))))
    # Softmax probability map for target organ class
    sl = seg_logits[0]
    sl_m = sl - sl.max(axis=0, keepdims=True)
    ex = np.exp(sl_m)
    prob = (ex[cls_id] / np.maximum(ex.sum(axis=0), 1e-8)).astype(np.float32)
    if pres_prob < pres_thr:
        return np.zeros_like(bmode_u8, dtype=bool), prob, pres_prob
    arg = sl.argmax(axis=0)
    raw = arg == cls_id
    if int(raw.sum()) < 40:
        return np.zeros_like(raw, dtype=bool), prob, pres_prob
    op = binary_opening(raw, iterations=1)
    lab, ncc = cc_label(op if int(op.sum()) >= 40 else raw)
    best_id, best_sc = 0, -1.0
    for cid in range(1, ncc + 1):
        m = lab == cid
        if int(m.sum()) < 40:
            continue
        sc = float(prob[m].sum())
        if sc > best_sc:
            best_sc, best_id = sc, cid
    if best_id == 0:
        return np.zeros_like(raw, dtype=bool), prob, pres_prob
    return binary_fill_holes(lab == best_id).astype(bool), prob, pres_prob


def main() -> None:
    if not ONNX_DIR.is_dir() or not (ONNX_DIR / "unet_v2_meta.json").exists():
        if not ONNX_ZIP.exists():
            raise FileNotFoundError(f"Missing {ONNX_ZIP}. Run train_multiorgan_unet_v2.ipynb on Colab first!")
        ONNX_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ONNX_ZIP, "r") as zf:
            zf.extractall(ONNX_DIR)

    meta = json.loads((ONNX_DIR / "unet_v2_meta.json").read_text(encoding="utf-8"))
    im_mean = np.array(meta["imagenet_mean"], np.float32)[:, None, None]
    im_std = np.array(meta["imagenet_std"], np.float32)[:, None, None]
    sess = ort.InferenceSession(str(ONNX_DIR / "multiorgan_unet_v2.onnx"), providers=["CPUExecutionProvider"])
    org_splits = json.loads((CACHE_V2 / "organ_splits_v2.json").read_text(encoding="utf-8"))
    feat_map, frame_map = load_skin_context()
    TAB_OUT.mkdir(parents=True, exist_ok=True); FIG_OUT.mkdir(parents=True, exist_ok=True)

    all_rows, sum_rows = [], []
    t0 = time.time()
    for org in bs2.ORGAN_ORDER:
        cls_id = bs2.ORG_TO_CLASS[org]
        p_thr = float(meta["per_organ"][org]["thr"])
        model = load_model_v2(org)
        te_ids = org_splits[org]["test"][: min(N_TEST_SUBJ, len(org_splits[org]["test"]))]
        n_views = 12 if org == "liver" else 8
        print(f"\n[MO-v2 ONNX] {org} (cls={cls_id}, pres_thr={p_thr:.2f}, n={len(te_ids)}, {n_views}v)...", flush=True)

        rows_o = []
        for i, sid in enumerate(te_ids):
            sf = frame_map[sid]
            ct, mk, w2i, sf = bs2.load_ct_and_mask_v2(sid, skin_frame=sf)
            sp = load_skin_pts_sf(sid, sf)
            gt_m = load_org_mesh_sf(sid, org, sf)
            th_prior = predict_skin_prior_v2(model, feat_map[sid])
            search_c = th_prior[:3].copy()
            cur_th = th_prior.copy()

            cands0 = build_skin_candidate_poses(org, search_c, sp)
            ord_i = interleaved_order(len(cands0), n_views)
            pv_seg, dices_pos = [], []
            n_vis_gt, n_empty_gt, n_fp_neg = 0, 0, 0

            for k in range(n_views):
                cands = build_skin_candidate_poses(org, search_c, sp)
                _, orig, beam = cands[ord_i[k % len(ord_i)]]
                fr = bs2.simulate_bmode_multiorgan(ct, mk, w2i, sf, org, orig, beam, np.array([0., 1., 0.]), seed=SEED + 10000 + i * 17 + k * 37, apply_pose_err=True, domain_rand=False)
                pred_mk, prob_mk, _ = _predict_mc(sess, fr["bmode_u8"], fr["probe_is_linear"], im_mean, im_std, cls_id, p_thr)
                gt_mk = fr["mc_mask"] == cls_id
                if int(gt_mk.sum()) >= 35:
                    n_vis_gt += 1
                    dices_pos.append(us.dice_2d(pred_mk, gt_mk))
                elif int(gt_mk.sum()) == 0:
                    n_empty_gt += 1
                    if int(pred_mk.sum()) > 0:
                        n_fp_neg += 1
                if int(pred_mk.sum()) > 0:
                    min_echo = 14.0 if org == "bladder" else 26.0
                    p_seg = us.filter_illuminated_contour_pts(pred_mk, fr["bmode_u8"], prob_mk, fr["pts_rec_sf"], max_pts=75, min_echo=min_echo)
                    if len(p_seg) > 0:
                        pv_seg.append(p_seg)
                        obs_tmp = consensus_filter_3d(pv_seg, th_prior[:3], org)
                        if len(obs_tmp) >= 12:
                            cur_th, _ = fit_organ_v2(model, obs_tmp, th_prior, "proposed_shape_prior", max_nfev=22)
                            if org != "liver":
                                search_c = cur_th[:3].copy()

            obs_clean = consensus_filter_3d(pv_seg, th_prior[:3], org)
            fc = gt_m.triangles_center
            seen_s = (cKDTree(obs_clean).query(fc, k=1)[0] <= 0.65) if len(obs_clean) >= 6 else np.zeros(len(fc), dtype=bool)
            for meth, ob, smk in [
                ("same_template", np.zeros((0, 3)), None),
                ("mo_unet_v2", obs_clean, (seen_s if seen_s.any() else None)),
            ]:
                th_h, _ = fit_organ_v2(model, ob, th_prior, "same_template" if meth == "same_template" else "proposed_shape_prior", max_nfev=28)
                pv, pf = mesh_from_theta(model, th_h)
                met = compute_canonical_metrics(pv, pf, gt_m, seen_mask_gt=smk, obs_pts_cm=ob if len(ob) else None, seed=SEED + i)
                rows_o.append({
                    "organ": org, "subject": sid, "method": meth, "n_pts": len(ob),
                    "dice_2d": float(np.mean(dices_pos)) if (meth != "same_template" and dices_pos) else np.nan,
                    "n_vis_gt": n_vis_gt, "n_empty_gt": n_empty_gt, "n_fp_neg": n_fp_neg, **met,
                })
            if (i + 1) % 10 == 0 or (i + 1) == len(te_ids):
                print(f"  {org} {i+1}/{len(te_ids)} ({time.time()-t0:.0f}s)", flush=True)

        df_o = pd.DataFrame(rows_o); df_o.to_csv(TAB_OUT / f"{org}_mo_v2_raw.csv", index=False)
        all_rows.extend(rows_o)
        for m in ("same_template", "mo_unet_v2"):
            sm_a = df_o[df_o.method == m]
            for ss_name, sm in (("ALL", sm_a), ("HIT", sm_a[sm_a.n_vis_gt >= 1]), ("MISSED", sm_a[sm_a.n_vis_gt == 0])):
                if len(sm) == 0: continue
                pr_s = df_o[(df_o.method == "same_template") & (df_o.subject.isin(sm.subject))].sort_values("subject")["assd_mm"].to_numpy()
                md_s = sm.sort_values("subject")["assd_mm"].to_numpy()
                pv = float(stats.wilcoxon(md_s, pr_s).pvalue) if m != "same_template" and len(md_s) >= 5 and np.any(md_s != pr_s) else np.nan
                efp_n, efp_d = int(sm["n_fp_neg"].sum()), int(sm["n_empty_gt"].sum())
                efp_pct = 100.0 * efp_n / max(efp_d, 1) if efp_d > 0 else 0.0
                ms_df = sm_a[sm_a.n_vis_gt == 0]
                abstain_pct = 100.0 * float((ms_df["n_pts"] == 0).mean()) if len(ms_df) > 0 else 100.0
                halluc_score = 0.5 * efp_pct + 0.5 * (100.0 - abstain_pct) if m != "same_template" else 0.0
                sum_rows.append({
                    "organ": org, "method": m, "subset": ss_name, "n": len(sm),
                    "n_pts_mean": round(float(sm["n_pts"].mean()), 1),
                    "dice_2d_mean": round(float(sm["dice_2d"].dropna().mean()), 3) if sm["dice_2d"].notna().any() else np.nan,
                    "assd_mean_mm": round(float(sm["assd_mm"].mean()), 2),
                    "assd_med_mm": round(float(sm["assd_mm"].median()), 2),
                    "sym_hid_med_mm": round(float(sm["hidden_assd_mm"].median()), 2),
                    "hd95_mean_mm": round(float(sm["hd95_mm"].mean()), 2),
                    "vox_dice_med": round(float(sm["dice"].median()), 3),
                    "vox_iou_med": round(float(sm["iou_3d"].median()), 3),
                    "empty_fp": f"{efp_n}/{efp_d}",
                    "empty_fp_pct": round(efp_pct, 2),
                    "missed_abstain_pct": round(abstain_pct, 1),
                    "hallucination_score": round(halluc_score, 2),
                    "p_vs_prior": pv,
                })
        s_all = [r for r in sum_rows if r["organ"] == org and r["method"] == "mo_unet_v2" and r["subset"] == "ALL"][0]
        s_pr = [r for r in sum_rows if r["organ"] == org and r["method"] == "same_template" and r["subset"] == "ALL"][0]
        print(f"  DONE {org:12s} | Prior={s_pr['assd_med_mm']:5.2f} -> MO-v2={s_all['assd_med_mm']:5.2f} | VoxDice={s_all['vox_dice_med']:.3f} | "
              f"EmptyFP={s_all['empty_fp']} ({s_all['empty_fp_pct']:.1f}%) | HallucScore={s_all['hallucination_score']:.1f}/100 | p={s_all['p_vs_prior']:.2e}", flush=True)

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(TAB_OUT / "mo_unet_v2_summary.csv", index=False)
    print(f"\nALL MO-v2 ONNX EVAL DONE in {(time.time()-t0)/60:.2f} min!", flush=True)
    # Print concise overall hallucination table
    ov = df_sum[(df_sum.method == "mo_unet_v2") & (df_sum.subset == "ALL")]
    print("\n=== HALLUCINATION SCORE SUMMARY (0 = zero hallucinations, lower is better!) ===")
    print(ov[["organ", "empty_fp", "empty_fp_pct", "missed_abstain_pct", "hallucination_score", "assd_med_mm", "vox_dice_med", "p_vs_prior"]].to_string(index=False), flush=True)
    print(f"\nMEAN HALLUCINATION SCORE ACROSS ALL 10 ORGANS: {ov['hallucination_score'].mean():.2f} / 100 (empty FP mean: {ov['empty_fp_pct'].mean():.2f}%)", flush=True)


if __name__ == "__main__":
    main()
