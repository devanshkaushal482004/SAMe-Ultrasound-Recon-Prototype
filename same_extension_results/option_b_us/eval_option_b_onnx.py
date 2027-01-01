"""Local CPU ONNX Evaluator for Option B (runs the Colab-trained 2D U-Net models on held-out test set!).

Usage after downloading `trained_unet_onnx.zip` from Google Colab into `same_extension_results/option_b_us/`:
    pip install onnxruntime   (if not already installed in .venv)
    .\\.venv\\Scripts\\python.exe -u same_extension_results\\option_b_us\\eval_option_b_onnx.py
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
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
OB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "same_extension_results" / "scripts"))
sys.path.insert(0, str(OB_DIR))

import bmode_sim as bs
import us_segmenter as us
import mo_fit_and_windows as mf
import run_option_b as rob

ONNX_ZIP = OB_DIR / "trained_unet_onnx.zip"
ONNX_DIR = OB_DIR / "onnx_models"
TAB_OUT = OB_DIR / "tables_unet"
FIG_OUT = OB_DIR / "figures_unet"
ORGANS = ["right_kidney", "left_kidney", "bladder", "thyroid"]
N_TEST_SUBJ = 50
N_TEST_VIEWS = 8
SEED = 42


def _predict_unet_onnx(sess, bmode_u8: np.ndarray, pad_h: int, pad_w: int, thr: float) -> tuple[np.ndarray, np.ndarray]:
    H, W = bmode_u8.shape
    xp = np.zeros((pad_h, pad_w), dtype=np.float32)
    xp[: min(H, pad_h), : min(W, pad_w)] = bmode_u8[: min(H, pad_h), : min(W, pad_w)].astype(np.float32) / 255.0
    inp = np.stack([xp, xp, xp], axis=0)[None, ...]
    logits = sess.run(None, {"image": inp})[0][0, 0]
    prob_full = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    prob = prob_full[:H, :W].astype(np.float32)
    mask = us.postprocess_prob_map(prob, thr=thr, min_px=45, min_mean_prob=max(thr, 0.55))
    return mask, prob


def main() -> None:
    import onnxruntime as ort

    if not ONNX_DIR.is_dir() or not (ONNX_DIR / "unet_meta.json").exists():
        if not ONNX_ZIP.exists():
            raise FileNotFoundError(
                f"Missing {ONNX_ZIP}. Run train_us_unet_colab.ipynb on Google Colab and save trained_unet_onnx.zip here!"
            )
        ONNX_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ONNX_ZIP, "r") as zf:
            zf.extractall(ONNX_DIR)

    meta = json.loads((ONNX_DIR / "unet_meta.json").read_text(encoding="utf-8"))
    org_splits = json.loads((OB_DIR.parent / "cache_mo" / "mo_organ_splits.json").read_text(encoding="utf-8"))
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)

    # Override output figure dir cleanly
    rob.FIG_OB = FIG_OUT
    all_rows, sum_rows, previews, qual_rk = [], [], [], None
    seg_meta = {}
    t_all = time.time()

    for org in ORGANS:
        info = meta[org]
        sess = ort.InferenceSession(str(ONNX_DIR / f"{org}_unet.onnx"), providers=["CPUExecutionProvider"])
        pad_h, pad_w, thr = int(info["pad_h"]), int(info["pad_w"]), float(info["thr"])
        model = mf.load_model(org)
        ext_map = mf.load_ext_map()
        te_ids = org_splits[org]["test"][: min(N_TEST_SUBJ, len(org_splits[org]["test"]))]
        print(f"\n[U-Net ONNX] {org}: evaluating {len(te_ids)} test subjects (thr={thr:.2f})...", flush=True)

        rows_o = []
        best_prev = None
        for i, sid in enumerate(te_ids):
            base_seed = SEED + 10000 + i * 17
            ct, mk, w2i, acs = bs.load_ct_and_mask(sid)
            skin_l = rob._load_skin_local(sid, acs)
            gt_m = mf.load_org_local_mesh(sid, org, acs)
            th_prior = mf.predict_ext_prior(model, ext_map[sid])
            est_c = th_prior[:3].copy()

            cands = mf.build_candidate_poses(org, est_c, offset_cm=rob.probe_dist_cm(org))
            step_i = np.linspace(0, len(cands) - 1, min(N_TEST_VIEWS, len(cands)), dtype=int)
            pts_seg_all, pts_gt_all, dices_2d = [], [], []
            n_vis_gt, n_empty = 0, 0

            for k, ci in enumerate(step_i):
                wname, _, beam = cands[int(ci)]
                orig = rob._get_skin_probe_origin(skin_l, est_c, -beam, org)
                fr = bs.simulate_bmode_frame(ct, mk, w2i, acs, org, orig, beam, np.array([0., 1., 0.]), seed=base_seed + k * 37, apply_pose_err=True)
                pred_mk, prob_mk = _predict_unet_onnx(sess, fr["bmode_u8"], pad_h, pad_w, thr)
                gt_mk = fr["gt_mask"]
                if int(gt_mk.sum()) >= 40:
                    n_vis_gt += 1
                    d2 = us.dice_2d(pred_mk, gt_mk)
                    dices_2d.append(d2)
                    if int(pred_mk.sum()) == 0:
                        n_empty += 1
                    if i < 8 and (best_prev is None or d2 > best_prev["dice_2d"]):
                        best_prev = {"sid": sid, "org": org, "wname": wname, "bmode_u8": fr["bmode_u8"], "gt_mk": gt_mk, "pred_mk": pred_mk, "spec": fr["spec"], "dice_2d": float(d2)}
                elif int(pred_mk.sum()) > 0:
                    dices_2d.append(0.0)

                min_echo = 14.0 if org == "bladder" else 28.0
                p_seg = us.filter_illuminated_contour_pts(pred_mk, fr["bmode_u8"], prob_mk, fr["pts_rec_local"], max_pts=75, min_echo=min_echo)
                p_gt = bs.mask_contour_to_3d(gt_mk, fr["pts_rec_local"], max_pts=75)
                if len(p_seg) > 0:
                    pts_seg_all.append(p_seg)
                if len(p_gt) > 0:
                    pts_gt_all.append(p_gt)

            obs_seg = np.vstack(pts_seg_all) if pts_seg_all else np.zeros((0, 3))
            obs_gt = np.vstack(pts_gt_all) if pts_gt_all else np.zeros((0, 3))
            if len(obs_seg) >= 16:
                mc = np.median(obs_seg, 0)
                dd = np.linalg.norm(obs_seg - mc[None, :], axis=1)
                obs_seg_fit = obs_seg[dd <= np.percentile(dd, 85)]
            else:
                obs_seg_fit = obs_seg

            fc = gt_m.triangles_center
            seen_s = (cKDTree(obs_seg_fit).query(fc, k=1)[0] <= 0.65) if len(obs_seg_fit) >= 6 else np.zeros(len(fc), dtype=bool)
            seen_g = (cKDTree(obs_gt).query(fc, k=1)[0] <= 0.65) if len(obs_gt) >= 6 else np.zeros(len(fc), dtype=bool)
            areas = gt_m.area_faces; tot_a = max(float(areas.sum()), 1e-6)

            for meth, ob, smk, d2m in [
                ("same_template", np.zeros((0, 3)), None, np.nan),
                ("option_b_bmode_seg", obs_seg_fit, (seen_s if seen_s.any() else None), float(np.mean(dices_2d)) if dices_2d else np.nan),
                ("option_b_oracle_gt2d", obs_gt, (seen_g if seen_g.any() else None), 1.0 if n_vis_gt > 0 else np.nan),
            ]:
                fit_m = "proposed_shape_prior" if meth != "same_template" else "same_template"
                th_h, _ = mf.fit_organ_model(model, ob, th_prior, fit_m, max_nfev=26)
                pv, pf = mf.mesh_from_theta(model, th_h)
                met = mf.compute_metrics(pv, pf, gt_m, seen_mask_gt=smk, seed=base_seed)
                cov = float(100.0 * areas[smk].sum() / tot_a) if smk is not None else 0.0
                rows_o.append({"organ": org, "subject": sid, "method": meth, "n_pts": len(ob), "cov_pct": cov, "dice_2d": d2m, "n_vis_gt": n_vis_gt, "n_empty_seg": n_empty, **met})
                if i == 0 and org == "right_kidney" and meth == "option_b_bmode_seg":
                    qual_rk = {"sid": sid, "gt_v": gt_m.vertices.copy(), "gt_f": gt_m.faces.copy(), "pred_v": pv.copy(), "pred_f": pf.copy(), "obs_pts": obs_seg_fit.copy(), "assd_mm": met["assd_mm"], "hid_mm": met["hidden_assd_mm"]}
            if (i + 1) % 10 == 0 or (i + 1) == len(te_ids):
                print(f"  {org} {i+1}/{len(te_ids)} ({time.time()-t_all:.0f}s)", flush=True)

        if best_prev is not None:
            previews.append(best_prev)
        df_o = pd.DataFrame(rows_o)
        df_o.to_csv(TAB_OUT / f"{org}_unet_raw.csv", index=False)
        all_rows.extend(rows_o)

        seg_sub = df_o[df_o["method"] == "option_b_bmode_seg"]
        d2_te = float(seg_sub["dice_2d"].dropna().mean()) if seg_sub["dice_2d"].notna().any() else 0.0
        vt, et = int(seg_sub["n_vis_gt"].sum()), int(seg_sub["n_empty_seg"].sum())
        seg_meta[org] = {"test_dice_2d": d2_te, "val_dice_2d": float(info["best_val_pos_dice"]), "missed_pct": 100.0 * et / max(vt, 1)}
        for m in ("same_template", "option_b_bmode_seg", "option_b_oracle_gt2d"):
            sm = df_o[df_o["method"] == m]
            q1, q3 = np.percentile(sm["assd_mm"], [25, 75])
            sum_rows.append({
                "organ": org, "method": m, "n_test": len(sm),
                "dice_2d_mean": float(sm["dice_2d"].dropna().mean()) if sm["dice_2d"].notna().any() else np.nan,
                "cov_mean_pct": float(sm["cov_pct"].mean()),
                "assd_mean_mm": float(sm["assd_mm"].mean()), "assd_std_mm": float(sm["assd_mm"].std(ddof=1)),
                "assd_med_mm": float(sm["assd_mm"].median()), "assd_iqr_mm": float(q3 - q1),
                "hidden_assd_mean_mm": float(sm["hidden_assd_mm"].mean()), "hidden_assd_std_mm": float(sm["hidden_assd_mm"].std(ddof=1)),
                "hidden_assd_med_mm": float(sm["hidden_assd_mm"].median()),
                "hd95_mean_mm": float(sm["hd95_mm"].mean()),
                "dice_mean": float(sm["dice"].mean()), "dice_std": float(sm["dice"].std(ddof=1)),
                "dice_med": float(sm["dice"].median()),
            })
        pb = df_o[df_o["method"] == "option_b_bmode_seg"].sort_values("subject")["assd_mm"].to_numpy()
        pt = df_o[df_o["method"] == "same_template"].sort_values("subject")["assd_mm"].to_numpy()
        pval = float(stats.wilcoxon(pb, pt).pvalue)
        print(f"  DONE {org}: 2D_Dice={d2_te:.3f} | Prior={pt.mean():.2f} -> U-Net={pb.mean():.2f} (med {np.median(pb):.2f}) | p={pval:.2e}", flush=True)

    df_sum = pd.DataFrame(sum_rows)
    df_all = pd.DataFrame(all_rows)
    df_sum.to_csv(TAB_OUT / "option_b_unet_summary.csv", index=False)
    df_all.to_csv(TAB_OUT / "option_b_unet_all_pairs.csv", index=False)
    rob.make_figures(df_sum, df_all, previews, qual_rk)
    print(f"\nALL U-NET ONNX EVAL DONE in {(time.time()-t_all)/60:.2f} min!", flush=True)
    print(df_sum[["organ", "method", "dice_2d_mean", "assd_mean_mm", "assd_med_mm", "hidden_assd_med_mm", "dice_med"]].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
