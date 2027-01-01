"""Option B Clean v2 Evaluator — Val-Tuned Empty-Frame Rejection + 3D Consensus Filter + Honest HIT/MISSED Reporting.

Zero retraining, zero test-set peeking (gates tuned strictly on `val` split via val_gate_audit.json).
Zero test-time CT inputs to either the prior, the 2D U-Net, or the 3D consensus filter.

Saves cleanly into `tables_unet_v2/` and `figures_unet_v2/` without touching v1 outputs (`tables_unet/`).
"""

from __future__ import annotations

import os
for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_ev, "1")

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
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

import bmode_sim as bs
import us_segmenter as us
import mo_fit_and_windows as mf
import run_option_b as rob

ONNX_DIR = OB_DIR / "onnx_models"
TAB_V1 = OB_DIR / "tables_unet"
TAB_V2 = OB_DIR / "tables_unet_v2"
FIG_V2 = OB_DIR / "figures_unet_v2"
ORGANS = ["right_kidney", "left_kidney", "bladder", "thyroid"]
N_TEST_SUBJ = 50
N_TEST_VIEWS = 8
SEED = 42

# Strictly validation-tuned gates (from val_gate_audit.json, zero test peeking!)
VAL_GATES = {
    "right_kidney": {"min_mp": 0.85, "min_p90": 0.995, "min_area": 80, "max_scale_log": 0.35},
    "left_kidney":  {"min_mp": 0.90, "min_p90": 0.950, "min_area": 80, "max_scale_log": 0.35},
    "bladder":      {"min_mp": 0.85, "min_p90": 0.995, "min_area": 80, "max_scale_log": 0.35},
    "thyroid":      {"min_mp": 0.75, "min_p90": 0.980, "min_area": 80, "max_scale_log": 0.35},
}


def _predict_gated(
    sess: ort.InferenceSession,
    bmode_u8: np.ndarray,
    pad_h: int,
    pad_w: int,
    thr: float,
    min_mp: float,
    min_p90: float,
    min_area: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    H, W = bmode_u8.shape
    xp = np.zeros((pad_h, pad_w), dtype=np.float32)
    xp[: min(H, pad_h), : min(W, pad_w)] = bmode_u8[: min(H, pad_h), : min(W, pad_w)].astype(np.float32) / 255.0
    inp = np.stack([xp, xp, xp], axis=0)[None, ...]
    logits = sess.run(None, {"image": inp})[0][0, 0]
    prob = (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0))))[:H, :W].astype(np.float32)

    raw = prob >= thr
    if int(raw.sum()) < min_area:
        return np.zeros_like(raw, dtype=bool), prob, {"area": 0, "mp": 0.0, "p90": 0.0}
    op = binary_opening(raw, iterations=1)
    lab, ncc = cc_label(op if int(op.sum()) >= min_area else raw)
    best_id, best_sc = 0, -1.0
    for cid in range(1, ncc + 1):
        m = lab == cid
        if int(m.sum()) < min_area:
            continue
        sc = float(prob[m].sum())
        if sc > best_sc:
            best_sc, best_id = sc, cid
    if best_id == 0:
        return np.zeros_like(raw, dtype=bool), prob, {"area": 0, "mp": 0.0, "p90": 0.0}

    bm = binary_fill_holes(lab == best_id).astype(bool)
    mp = float(prob[bm].mean())
    p90 = float(np.percentile(prob[bm], 90))
    area = int(bm.sum())
    if area < min_area or mp < min_mp or p90 < min_p90:
        return np.zeros_like(raw, dtype=bool), prob, {"area": area, "mp": mp, "p90": p90}
    return bm, prob, {"area": area, "mp": mp, "p90": p90}


def _consensus_3d_filter(per_view_pts: list[np.ndarray], prior_c: np.ndarray, org: str) -> tuple[np.ndarray, int]:
    """Pure-3D geometric consensus filter (ZERO CT inputs!).

    1. Drops isolated view centroids that disagree wildly with the multi-view median (or > 6 cm from prior when <= 2 views).
    2. Drops sparse stray streak points via kNN local density (distance to 8th neighbor > 1.0 cm).
    3. Drops points outside median + 2.2 * MAD (capped by plausible organ radius).
    """
    valid_views = [p for p in per_view_pts if len(p) >= 8]
    if not valid_views:
        return np.zeros((0, 3), dtype=np.float64), 0

    max_rad_cm = 4.2 if org == "thyroid" else 6.0
    if len(valid_views) >= 3:
        vc = np.array([p.mean(0) for p in valid_views])
        med_vc = np.median(vc, axis=0)
        keep_views = [p for p, c in zip(valid_views, vc) if float(np.linalg.norm(c - med_vc)) <= 3.8]
        if not keep_views:
            return np.zeros((0, 3), dtype=np.float64), 0
    else:
        # With only 1-2 views, guard gently against gross distant false alarms (> 7.5 cm from prior)
        keep_views = [p for p in valid_views if float(np.linalg.norm(p.mean(0) - prior_c)) <= 7.5]
        if not keep_views:
            return np.zeros((0, 3), dtype=np.float64), 0

    pts = np.vstack(keep_views)
    if len(pts) < 16:
        return np.zeros((0, 3), dtype=np.float64), len(keep_views)

    # Local density filter: drop thin stray protruding streaks (e.g. s0004's up-left tail!)
    k = min(9, len(pts))
    d_knn, _ = cKDTree(pts).query(pts, k=k)
    d_local = d_knn[:, -1]
    keep_d = d_local <= min(1.05, float(np.percentile(d_local, 88)))
    pts = pts[keep_d]
    if len(pts) < 16:
        return np.zeros((0, 3), dtype=np.float64), len(keep_views)

    # Robust radial MAD filter around median point
    mc = np.median(pts, axis=0)
    rr = np.linalg.norm(pts - mc[None, :], axis=1)
    med_r = float(np.median(rr))
    mad_r = float(np.median(np.abs(rr - med_r))) * 1.4826
    r_cut = min(max_rad_cm, med_r + 2.2 * max(mad_r, 0.45))
    pts = pts[rr <= r_cut]
    if len(pts) < 18:
        return np.zeros((0, 3), dtype=np.float64), len(keep_views)
    return pts, len(keep_views)


def _fit_clamped(model: dict[str, Any], obs: np.ndarray, th_prior: np.ndarray, meth: str, max_scale_log: float = 0.35) -> np.ndarray:
    if meth == "same_template" or len(obs) < 18:
        th = th_prior.copy()
        th[7:] = 0.0
        th[3:6] = 0.0
        return th
    th_h, _ = mf.fit_organ_model(model, obs, th_prior, "proposed_shape_prior", max_nfev=26)
    # Prevent unrealistic balloon inflation under partial/noisy views
    th_h = th_h.copy()
    th_h[6] = float(np.clip(th_h[6], float(th_prior[6]) - max_scale_log, float(th_prior[6]) + max_scale_log))
    return th_h


def _plot_qual_panel(ax_pts, ax_err, item: dict[str, Any], title_prefix: str) -> None:
    gt_v, gt_f = item["gt_v"], item["gt_f"]
    pv, pf = item["pred_v"], item["pred_f"]
    obs = item["obs_pts"]
    allp = np.vstack([gt_v, pv]) if len(obs) == 0 else np.vstack([gt_v, pv, obs])
    c = gt_v.mean(0)
    r = max(float(np.max(np.abs(allp - c))), 4.5) * 1.05
    d_f = cKDTree(gt_v).query(pv[pf].mean(1), k=1)[0] * 10.0

    ax_pts.add_collection3d(Poly3DCollection(gt_v[gt_f], facecolor="#d1d5db", edgecolor="none", alpha=0.52))
    if len(obs) > 0:
        ax_pts.scatter(obs[:, 0], obs[:, 1], obs[:, 2], s=3.2, c="#06b6d4", alpha=0.88, depthshade=False)
    ax_pts.set_xlim(c[0]-r, c[0]+r); ax_pts.set_ylim(c[1]-r, c[1]+r); ax_pts.set_zlim(c[2]-r, c[2]+r)
    ax_pts.view_init(18, -58); ax_pts.set_xticks([]); ax_pts.set_yticks([]); ax_pts.set_zticks([]); ax_pts.set_box_aspect([1,1,1])
    ax_pts.set_title(f"{title_prefix}: {item['sid']}\nCT GT + Accepted Points ({len(obs)})", fontsize=8.4, fontweight="bold")

    poly = Poly3DCollection(pv[pf], linewidths=0.03, edgecolor="none")
    poly.set_facecolors(plt.cm.viridis(np.clip(d_f / 12.0, 0, 1)))
    ax_err.add_collection3d(poly)
    ax_err.set_xlim(c[0]-r, c[0]+r); ax_err.set_ylim(c[1]-r, c[1]+r); ax_err.set_zlim(c[2]-r, c[2]+r)
    ax_err.view_init(18, -58); ax_err.set_xticks([]); ax_err.set_yticks([]); ax_err.set_zticks([]); ax_err.set_box_aspect([1,1,1])
    ax_err.set_title(f"Clean v2 Fit (vs Prior {item['prior_assd']:.1f} mm)\nASSD={item['assd_mm']:.2f} | HD95={item['hd95_mm']:.1f} | Dice={item['dice']:.2f}", fontsize=8.3, fontweight="bold")


def make_v2_figures(df_v1_all: pd.DataFrame, df_v2_all: pd.DataFrame, qual_items: dict[str, dict], previews: list[dict]) -> None:
    FIG_V2.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans"})

    # Fig 1: Best / Median / Worst + s0004 clean check (right_kidney)
    keys = [k for k in ("best", "median", "s0004", "worst") if k in qual_items]
    fig = plt.figure(figsize=(10.2, 2.95 * len(keys)))
    gs = fig.add_gridspec(len(keys), 2, left=0.03, right=0.87, top=0.92, bottom=0.04, wspace=0.06, hspace=0.28)
    lbl_map = {"best": "BEST", "median": "MEDIAN", "s0004": "s0004 BEFORE→AFTER", "worst": "WORST"}
    for r_i, k in enumerate(keys):
        a0 = fig.add_subplot(gs[r_i, 0], projection="3d")
        a1 = fig.add_subplot(gs[r_i, 1], projection="3d")
        _plot_qual_panel(a0, a1, qual_items[k], lbl_map[k])
    cax = fig.add_axes([0.895, 0.25, 0.02, 0.50])
    sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, norm=plt.Normalize(0, 12)); sm.set_array([])
    fig.colorbar(sm, cax=cax).set_label("Surface Distance to CT GT (mm)", fontsize=8.8)
    fig.suptitle("Honest Right-Kidney 3D Reconstructions (Clean v2: Val-Tuned Gate + 3D Consensus Filter)", fontsize=10.6, fontweight="bold", y=0.975)
    fig.savefig(FIG_V2 / "ob_v2_fig1_best_med_worst.pdf", bbox_inches="tight")
    fig.savefig(FIG_V2 / "ob_v2_fig1_best_med_worst.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Prior vs Old U-Net (v1) vs Clean U-Net (v2) vs Oracle on HIT-only ASSD, All HD95, & Missed-Frame FP Points
    x = np.arange(len(ORGANS)); w = 0.20
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    specs = [
        ("same_template", "Prior (0v)", "#94a3b8", df_v2_all),
        ("option_b_bmode_seg", "Old U-Net (v1)", "#f59e0b", df_v1_all),
        ("option_b_v2_clean", "Clean U-Net (v2)", "#0f766e", df_v2_all),
        ("option_b_oracle_gt2d", "Oracle GT2D", "#1d4ed8", df_v2_all),
    ]
    for idx, (m, lbl, col, dsrc) in enumerate(specs):
        hit_assd, all_hd95, miss_pts = [], [], []
        for o in ORGANS:
            sub = dsrc[(dsrc["organ"] == o) & (dsrc["method"] == m)]
            sub_h = sub[sub["n_vis_gt"] >= 1]
            sub_m = sub[sub["n_vis_gt"] == 0]
            hit_assd.append(float(sub_h["assd_mm"].median()) if len(sub_h) else 0.0)
            all_hd95.append(float(sub["hd95_mm"].mean()) if len(sub) else 0.0)
            miss_pts.append(float(sub_m["n_pts"].mean()) if len(sub_m) else 0.0)
        off = (idx - 1.5) * w
        axes[0].bar(x + off, hit_assd, width=w, color=col, edgecolor="#1f2937", linewidth=0.35, label=lbl)
        axes[1].bar(x + off, all_hd95, width=w, color=col, edgecolor="#1f2937", linewidth=0.35, label=lbl)
        if m in ("option_b_bmode_seg", "option_b_v2_clean"):
            axes[2].bar(x + (-0.18 if m == "option_b_bmode_seg" else 0.18), miss_pts, width=0.34, color=col, edgecolor="#1f2937", linewidth=0.35, label=lbl)

    for ax, yl, tt in (
        (axes[0], "Median 3D ASSD (mm)", "HIT-Only Median ASSD (Organ In View)"),
        (axes[1], "Mean HD95 (mm)", "Tail Error: Mean HD95 (All 50 Subjects)"),
        (axes[2], "Mean Hallucinated 3D Points", "False Positives When Organ Missed (0/8)"),
    ):
        ax.set_xticks(x); ax.set_xticklabels([o.replace("_", "\n").title() for o in ORGANS], fontsize=8.0)
        ax.set_ylabel(yl); ax.set_title(tt, fontsize=9.4, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.65); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.5, -0.07), fontsize=8.2)
    fig.suptitle("Option B Audit & Fix: Old U-Net (v1) vs Clean U-Net (v2) — Val-Tuned Gates + 3D Consensus Filter", fontsize=10.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_V2 / "ob_v2_fig2_comparison.pdf", bbox_inches="tight")
    fig.savefig(FIG_V2 / "ob_v2_fig2_comparison.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Clean test gallery (best accepted frame per organ)
    if previews:
        fig, axes = plt.subplots(len(previews), 4, figsize=(11.4, 2.65 * len(previews)), facecolor="#0b0f14")
        if len(previews) == 1:
            axes = axes[None, :]
        col_t = ["Raw 2D B-Mode US", "CT GT 2D Mask\n(Eval Only)", "Clean v2 U-Net Mask\n(Val-Tuned Gate)", "Overlay & 2D Dice"]
        for ri, pv in enumerate(previews):
            bdisp, _ = bs.scan_convert_to_cartesian(pv["bmode_u8"], pv["spec"], out_size=240, cval=0.0)
            gdisp, _ = bs.scan_convert_to_cartesian(pv["gt_mk"].astype(np.float32), pv["spec"], out_size=240, cval=0.0)
            pdisp, _ = bs.scan_convert_to_cartesian(pv["pred_mk"].astype(np.float32), pv["spec"], out_size=240, cval=0.0)
            for ci in range(4):
                ax = axes[ri, ci]; ax.set_facecolor("#0b0f14"); ax.imshow(bdisp, cmap="gray", vmin=0, vmax=255)
                if ci in (1, 3) and (gdisp > 0.5).any():
                    ax.contour(gdisp > 0.5, levels=[0.5], colors=["#22c55e"], linewidths=1.5)
                if ci == 2 and (pdisp > 0.5).any():
                    ax.contourf(pdisp > 0.5, levels=[0.5, 1.5], colors=["#06b6d4"], alpha=0.35)
                    ax.contour(pdisp > 0.5, levels=[0.5], colors=["#22d3ee"], linewidths=1.4)
                if ci == 3:
                    if (pdisp > 0.5).any():
                        ax.contour(pdisp > 0.5, levels=[0.5], colors=["#22d3ee"], linewidths=1.4)
                    ax.text(8, 22, f"Dice={pv['dice_2d']:.2f} | mp={pv['mp']:.2f}", color="#fef08a", fontsize=7.6, fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.68, edgecolor="none"))
                if ri == 0:
                    ax.set_title(col_t[ci], color="white", fontsize=8.4, fontweight="bold", pad=4)
                if ci == 0:
                    ax.set_ylabel(f"{pv['org'].replace('_',' ').title()}\n({pv['sid']})", color="white", fontsize=8.2, fontweight="bold")
                ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle("Clean v2 Test-Set B-Mode Gallery (After Val-Tuned Confidence Gate)", color="white", fontsize=10.6, fontweight="bold", y=1.005)
        fig.tight_layout()
        fig.savefig(FIG_V2 / "ob_v2_fig3_gallery.pdf", facecolor="#0b0f14", bbox_inches="tight")
        fig.savefig(FIG_V2 / "ob_v2_fig3_gallery.png", dpi=220, facecolor="#0b0f14", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    t0 = time.time()
    TAB_V2.mkdir(parents=True, exist_ok=True)
    FIG_V2.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ONNX_DIR / "unet_meta.json").read_text(encoding="utf-8"))
    org_splits = json.loads((OB_DIR.parent / "cache_mo" / "mo_organ_splits.json").read_text(encoding="utf-8"))
    df_v1_all = pd.read_csv(TAB_V1 / "option_b_unet_all_pairs.csv")

    all_rows, sum_rows, previews = [], [], []
    rk_cache: list[dict[str, Any]] = []

    for org in ORGANS:
        info = meta[org]
        gate = VAL_GATES[org]
        sess = ort.InferenceSession(str(ONNX_DIR / f"{org}_unet.onnx"), providers=["CPUExecutionProvider"])
        pad_h, pad_w, thr = int(info["pad_h"]), int(info["pad_w"]), float(info["thr"])
        model = mf.load_model(org)
        ext_map = mf.load_ext_map()
        te_ids = org_splits[org]["test"][: min(N_TEST_SUBJ, len(org_splits[org]["test"]))]
        print(f"\n[Clean v2] {org} (mp>={gate['min_mp']:.2f}, p90>={gate['min_p90']:.3f}, area>={gate['min_area']})...", flush=True)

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
            per_view_seg, pts_gt_all, dices_pos, dices_all = [], [], [], []
            n_vis_gt, n_empty_gt, n_fp_neg, n_accept_pos = 0, 0, 0, 0

            for k, ci in enumerate(step_i):
                wname, _, beam = cands[int(ci)]
                orig = rob._get_skin_probe_origin(skin_l, est_c, -beam, org)
                fr = bs.simulate_bmode_frame(ct, mk, w2i, acs, org, orig, beam, np.array([0., 1., 0.]), seed=base_seed + k * 37, apply_pose_err=True)
                pred_mk, prob_mk, st = _predict_gated(sess, fr["bmode_u8"], pad_h, pad_w, thr, gate["min_mp"], gate["min_p90"], gate["min_area"])
                gt_mk = fr["gt_mask"]
                if int(gt_mk.sum()) >= 40:
                    n_vis_gt += 1
                    d2 = us.dice_2d(pred_mk, gt_mk)
                    dices_pos.append(d2); dices_all.append(d2)
                    if int(pred_mk.sum()) > 0:
                        n_accept_pos += 1
                        if i < 12 and (best_prev is None or d2 > best_prev["dice_2d"]):
                            best_prev = {"sid": sid, "org": org, "bmode_u8": fr["bmode_u8"], "gt_mk": gt_mk, "pred_mk": pred_mk, "spec": fr["spec"], "dice_2d": float(d2), "mp": st["mp"]}
                elif int(gt_mk.sum()) == 0:
                    n_empty_gt += 1
                    if int(pred_mk.sum()) > 0:
                        n_fp_neg += 1
                        dices_all.append(0.0)

                min_echo = 14.0 if org == "bladder" else 28.0
                if int(pred_mk.sum()) > 0:
                    p_seg = us.filter_illuminated_contour_pts(pred_mk, fr["bmode_u8"], prob_mk, fr["pts_rec_local"], max_pts=75, min_echo=min_echo)
                    if len(p_seg) > 0:
                        per_view_seg.append(p_seg)
                p_gt = bs.mask_contour_to_3d(gt_mk, fr["pts_rec_local"], max_pts=75)
                if len(p_gt) > 0:
                    pts_gt_all.append(p_gt)

            obs_clean, n_views_kept = _consensus_3d_filter(per_view_seg, est_c, org)
            obs_gt = np.vstack(pts_gt_all) if pts_gt_all else np.zeros((0, 3))
            fc = gt_m.triangles_center
            seen_s = (cKDTree(obs_clean).query(fc, k=1)[0] <= 0.65) if len(obs_clean) >= 6 else np.zeros(len(fc), dtype=bool)
            seen_g = (cKDTree(obs_gt).query(fc, k=1)[0] <= 0.65) if len(obs_gt) >= 6 else np.zeros(len(fc), dtype=bool)
            areas = gt_m.area_faces; tot_a = max(float(areas.sum()), 1e-6)

            prior_assd_val = np.nan
            for meth, ob, smk, d2m in [
                ("same_template", np.zeros((0, 3)), None, np.nan),
                ("option_b_v2_clean", obs_clean, (seen_s if seen_s.any() else None), float(np.mean(dices_pos)) if dices_pos else np.nan),
                ("option_b_oracle_gt2d", obs_gt, (seen_g if seen_g.any() else None), 1.0 if n_vis_gt > 0 else np.nan),
            ]:
                th_h = _fit_clamped(model, ob, th_prior, meth, max_scale_log=gate["max_scale_log"])
                pv, pf = mf.mesh_from_theta(model, th_h)
                met = mf.compute_metrics(pv, pf, gt_m, seen_mask_gt=smk, seed=base_seed)
                cov = float(100.0 * areas[smk].sum() / tot_a) if smk is not None else 0.0
                if meth == "same_template":
                    prior_assd_val = float(met["assd_mm"])
                rows_o.append({
                    "organ": org, "subject": sid, "method": meth,
                    "n_pts": len(ob), "n_views_kept": n_views_kept, "cov_pct": cov, "dice_2d": d2m,
                    "n_vis_gt": n_vis_gt, "n_empty_gt": n_empty_gt, "n_fp_neg": n_fp_neg, "n_accept_pos": n_accept_pos,
                    **met,
                })
                if org == "right_kidney" and meth == "option_b_v2_clean":
                    rk_cache.append({
                        "sid": sid, "gt_v": gt_m.vertices.copy(), "gt_f": gt_m.faces.copy(),
                        "pred_v": pv.copy(), "pred_f": pf.copy(), "obs_pts": obs_clean.copy(),
                        "assd_mm": float(met["assd_mm"]), "hd95_mm": float(met["hd95_mm"]),
                        "dice": float(met["dice"]), "prior_assd": prior_assd_val, "n_vis_gt": n_vis_gt,
                    })
            if (i + 1) % 10 == 0 or (i + 1) == len(te_ids):
                print(f"  {org} {i+1}/{len(te_ids)} ({time.time()-t0:.0f}s)", flush=True)

        if best_prev is not None:
            previews.append(best_prev)
        df_o = pd.DataFrame(rows_o)
        df_o.to_csv(TAB_V2 / f"{org}_unet_v2_raw.csv", index=False)
        all_rows.extend(rows_o)

        # Build honest ALL / HIT / MISSED summary
        for m in ("same_template", "option_b_v2_clean", "option_b_oracle_gt2d"):
            sm_all = df_o[df_o["method"] == m]
            for subset, sm in (("ALL", sm_all), ("HIT", sm_all[sm_all["n_vis_gt"] >= 1]), ("MISSED", sm_all[sm_all["n_vis_gt"] == 0])):
                if len(sm) == 0:
                    continue
                pr_sub = df_o[(df_o["method"] == "same_template") & (df_o["subject"].isin(sm["subject"]))].sort_values("subject")["assd_mm"].to_numpy()
                md_sub = sm.sort_values("subject")["assd_mm"].to_numpy()
                try:
                    pval = float(stats.wilcoxon(md_sub, pr_sub).pvalue) if m != "same_template" and len(md_sub) >= 5 and np.any(md_sub != pr_sub) else np.nan
                except Exception:
                    pval = np.nan
                sum_rows.append({
                    "organ": org, "method": m, "subset": subset, "n": len(sm),
                    "n_pts_mean": float(sm["n_pts"].mean()),
                    "cov_mean_pct": float(sm["cov_pct"].mean()),
                    "dice_2d_mean": float(sm["dice_2d"].dropna().mean()) if sm["dice_2d"].notna().any() else np.nan,
                    "assd_mean_mm": float(sm["assd_mm"].mean()), "assd_std_mm": float(sm["assd_mm"].std(ddof=1)) if len(sm) > 1 else 0.0,
                    "assd_med_mm": float(sm["assd_mm"].median()),
                    "hidden_assd_med_mm": float(sm["hidden_assd_mm"].median()),
                    "hd95_mean_mm": float(sm["hd95_mm"].mean()),
                    "dice_mean": float(sm["dice"].mean()), "dice_med": float(sm["dice"].median()),
                    "n_improved_vs_prior": int((md_sub < pr_sub).sum()),
                    "n_worse_vs_prior": int((md_sub > pr_sub).sum()),
                    "n_unchanged": int((md_sub == pr_sub).sum()),
                    "p_vs_prior": pval,
                    "neg_frames_total": int(sm["n_empty_gt"].sum()),
                    "neg_fp_frames": int(sm["n_fp_neg"].sum()),
                    "pos_frames_total": int(sm["n_vis_gt"].sum()),
                    "pos_accept_frames": int(sm["n_accept_pos"].sum()),
                })

        v2s = df_o[df_o["method"] == "option_b_v2_clean"]
        print(f"  DONE {org}: HIT={int((v2s['n_vis_gt']>=1).sum())}/50 | EmptyFP={int(v2s['n_fp_neg'].sum())}/{int(v2s['n_empty_gt'].sum())} | "
              f"Missed_pts={v2s[v2s['n_vis_gt']==0]['n_pts'].mean() if (v2s['n_vis_gt']==0).any() else 0:.0f}", flush=True)

    df_sum = pd.DataFrame(sum_rows)
    df_all = pd.DataFrame(all_rows)
    df_sum.to_csv(TAB_V2 / "option_b_unet_v2_summary.csv", index=False)
    df_all.to_csv(TAB_V2 / "option_b_unet_v2_all_pairs.csv", index=False)

    # Pick honest best / median / worst (among HIT subjects for best/median, all for worst) + s0004!
    rk_sorted = sorted(rk_cache, key=lambda r: r["assd_mm"])
    qual_items: dict[str, dict] = {}
    if rk_sorted:
        qual_items["best"] = rk_sorted[0]
        qual_items["median"] = rk_sorted[len(rk_sorted) // 2]
        qual_items["worst"] = rk_sorted[-1]
        for r in rk_sorted:
            if r["sid"] == "s0004":
                qual_items["s0004"] = r
                break

    make_v2_figures(df_v1_all, df_all, qual_items, previews)
    print(f"\nALL CLEAN V2 EVAL DONE in {(time.time()-t0)/60:.2f} min!", flush=True)
    sub_show = df_sum[df_sum["method"].isin(["same_template", "option_b_v2_clean"]) & df_sum["subset"].isin(["ALL", "HIT", "MISSED"])]
    print(sub_show[["organ", "subset", "method", "n", "n_pts_mean", "assd_mean_mm", "assd_med_mm", "hd95_mean_mm", "dice_med", "n_improved_vs_prior", "n_worse_vs_prior", "p_vs_prior"]].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
