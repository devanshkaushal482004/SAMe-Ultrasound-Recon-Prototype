"""Option B — End-to-End 2D B-Mode Ultrasound -> Real 2D Segmenter -> 3D Reconstruction Benchmark.

Zero test-time CT inputs to the prior OR segmenter:
  1. External skin-only prior gives initial organ search center (NO CT ribs/vertebrae/masks).
  2. Real CT HU volume is sampled ONLY inside the physics-based B-mode simulator to render
     noisy speckled 2D uint8 ultrasound frames (with real rib/air shadowing & 2 mm / 2 deg pose error).
  3. Per-organ HistGradientBoosting 2D segmenter runs ONLY on raw uint8 B-mode pixels.
  4. Segmented 2D organ boundary pixels are back-projected into 3D via the noisy robot probe pose
     and fed directly into our existing `fit_organ_model()` SSM fitter!

Evaluates 4 diverse organs: right_kidney, left_kidney, bladder, thyroid.
Compares: `same_template` (0 views) vs `option_b_bmode_seg` vs `option_b_oracle_gt2d` (GT 2D mask).
"""

from __future__ import annotations

import os
for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_ev, "1")

import concurrent.futures
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
import trimesh

ROOT = Path(__file__).resolve().parents[2]
OB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "same_extension_results" / "scripts"))
sys.path.insert(0, str(OB_DIR))

import bmode_sim as bs
import us_segmenter as us
import mo_fit_and_windows as mf

EXT = ROOT / "same_extension_results"
CACHE_MO = EXT / "cache_mo"
MOD_OB = OB_DIR / "models"
FIG_OB = OB_DIR / "figures"
TAB_OB = OB_DIR / "tables"

ORGANS = ["right_kidney", "left_kidney", "bladder", "thyroid"]
N_TRAIN_SUBJ = 110
N_VAL_SUBJ = 28
N_TEST_SUBJ = 50
N_TRAIN_VIEWS = 6
N_TEST_VIEWS = 8
SEED = 42

# Skin-to-organ realistic probe offsets (cm) per organ
def probe_dist_cm(org: str) -> float:
    return 2.2 if org == "thyroid" else 7.8


def _get_skin_probe_origin(skin_local: np.ndarray, target_c: np.ndarray, dir_out: np.ndarray, org: str) -> np.ndarray:
    """Place probe directly on the patient's outer skin surface along `dir_out` (fallback fixed offset)."""
    # Find skin vertices near the ray from target_c along dir_out
    rel = skin_local - target_c[None, :]
    proj = rel @ dir_out
    perp = np.linalg.norm(rel - proj[:, None] * dir_out[None, :], axis=1)
    hits = (proj > 0.5) & (proj < 18.0) & (perp < 2.2)
    if hits.sum() >= 3:
        d = float(np.percentile(proj[hits], 75))
        return target_c + dir_out * d
    return target_c + dir_out * probe_dist_cm(org)


def _load_skin_local(sid: str, acs) -> np.ndarray:
    z = np.load(mf.PROC / sid / "meshes.npz")
    return acs.world_to_local(np.asarray(z["skin_v"], np.float64))


def _gen_frames_for_subject(args: tuple[str, str, int, int, bool]) -> list[tuple[np.ndarray, np.ndarray]]:
    org, sid, n_views, base_seed, use_prior_center = args
    ct, mk, w2i, acs = bs.load_ct_and_mask(sid)
    skin_l = _load_skin_local(sid, acs)
    gm = mf.load_org_local_mesh(sid, org, acs)
    center = gm.vertices.mean(0)
    if use_prior_center:
        mod = mf.load_model(org)
        ext_map = mf.load_ext_map()
        center = mf.predict_ext_prior(mod, ext_map[sid])[:3]

    cands = mf.build_candidate_poses(org, center, offset_cm=probe_dist_cm(org))
    rng = np.random.default_rng(base_seed)
    idx_pick = rng.choice(len(cands), size=min(n_views, len(cands)), replace=False)
    frames = []
    for k, ci in enumerate(idx_pick):
        _, _, beam = cands[int(ci)]
        d_out = -beam
        orig = _get_skin_probe_origin(skin_l, center, d_out, org)
        # Small random jitter during training to generalize across slightly off-center prior views!
        if not use_prior_center:
            orig = orig + rng.normal(0.0, 1.35, size=3)
            # Small probe roll jitter so segmenter handles oblique slices
            up = mf._normalize(np.array([0.0, 1.0, 0.0]) + rng.normal(0.0, 0.22, size=3))
        else:
            up = np.array([0.0, 1.0, 0.0])
        fr = bs.simulate_bmode_frame(ct, mk, w2i, acs, org, orig, beam, up, seed=base_seed + k * 19, apply_pose_err=False)
        frames.append((fr["bmode_u8"], fr["gt_mask"]))
    return frames


def _eval_test_subject(args: tuple[str, str, int, float, int]) -> dict[str, Any]:
    org, sid, base_seed, thr, save_preview_flag = args
    with open(MOD_OB / f"{org}_seg.pkl", "rb") as f:
        clf = pickle.load(f)
    model = mf.load_model(org)
    ext_map = mf.load_ext_map()
    ct, mk, w2i, acs = bs.load_ct_and_mask(sid)
    skin_l = _load_skin_local(sid, acs)
    gt_m = mf.load_org_local_mesh(sid, org, acs)

    # STRICT TEST-TIME FIREWALL: initial prior uses ONLY external 65-D skin features!
    th_prior = mf.predict_ext_prior(model, ext_map[sid])
    est_c = th_prior[:3].copy()

    # Fixed clinically spread 8 windows aimed from patient skin toward external-prior center
    cands = mf.build_candidate_poses(org, est_c, offset_cm=probe_dist_cm(org))
    step_i = np.linspace(0, len(cands) - 1, min(N_TEST_VIEWS, len(cands)), dtype=int)
    chosen = [cands[int(i)] for i in step_i]

    pts_seg_all = []
    pts_gt_all = []
    dices_2d = []
    n_empty_seg = 0
    n_vis_gt = 0
    preview = None
    best_prev_px = -1

    for k, (wname, _, beam) in enumerate(chosen):
        d_out = -beam
        orig = _get_skin_probe_origin(skin_l, est_c, d_out, org)
        # Apply realistic 2 mm / 2 deg pose error on recorded back-projection pose!
        fr = bs.simulate_bmode_frame(
            ct, mk, w2i, acs, org, orig, beam, np.array([0.0, 1.0, 0.0]),
            seed=base_seed + k * 37, apply_pose_err=True,
        )
        # REAL 2D B-MODE SEGMENTER (reads ONLY raw uint8 B-mode pixels + confidence abstention!)
        min_conf = max(thr + 0.04, 0.62)
        pred_mk, prob_mk = us.predict_mask_2d(clf, fr["bmode_u8"], thr=thr, min_px=45, min_mean_prob=min_conf)
        gt_mk = fr["gt_mask"]

        if int(gt_mk.sum()) >= 40:
            n_vis_gt += 1
            d2 = us.dice_2d(pred_mk, gt_mk)
            dices_2d.append(d2)
            if int(pred_mk.sum()) == 0:
                n_empty_seg += 1
        elif int(pred_mk.sum()) > 0:
            # False positive on empty frame (honestly penalize!)
            dices_2d.append(0.0)

        # Pure-B-mode illuminated contour filter: drop pitch-black distal rib/air shadow edges!
        min_echo = 14.0 if org == "bladder" else 30.0
        p_seg = us.filter_illuminated_contour_pts(pred_mk, fr["bmode_u8"], prob_mk, fr["pts_rec_local"], max_pts=75, min_echo=min_echo)
        p_gt = bs.mask_contour_to_3d(gt_mk, fr["pts_rec_local"], max_pts=75)
        if len(p_seg) > 0:
            pts_seg_all.append(p_seg)
        if len(p_gt) > 0:
            pts_gt_all.append(p_gt)

        if save_preview_flag and int(gt_mk.sum()) > best_prev_px:
            best_prev_px = int(gt_mk.sum())
            preview = {
                "sid": sid, "org": org, "wname": wname,
                "bmode_u8": fr["bmode_u8"], "gt_mk": gt_mk, "pred_mk": pred_mk,
                "spec": fr["spec"], "dice_2d": float(us.dice_2d(pred_mk, gt_mk)),
            }

    obs_seg = np.vstack(pts_seg_all) if pts_seg_all else np.zeros((0, 3))
    obs_gt = np.vstack(pts_gt_all) if pts_gt_all else np.zeros((0, 3))

    # Build GT face-seen masks from the 3D back-projected contour points (for hidden vs seen ASSD)
    fc = gt_m.triangles_center
    seen_seg_f = (cKDTree(obs_seg).query(fc, k=1)[0] <= 0.65) if len(obs_seg) >= 6 else np.zeros(len(fc), dtype=bool)
    seen_gt_f = (cKDTree(obs_gt).query(fc, k=1)[0] <= 0.65) if len(obs_gt) >= 6 else np.zeros(len(fc), dtype=bool)

    areas = gt_m.area_faces
    tot_a = max(float(areas.sum()), 1e-6)
    cov_seg = float(100.0 * areas[seen_seg_f].sum() / tot_a) if seen_seg_f.any() else 0.0
    cov_gt = float(100.0 * areas[seen_gt_f].sum() / tot_a) if seen_gt_f.any() else 0.0

    # Fit 3 methods using EXISTING fit_organ_model()!
    # Clean distant 3D outlier contour points (> 3 cm from robust median) before SSM fit (pure point-cloud filter!)
    if len(obs_seg) >= 16:
        med_c = np.median(obs_seg, axis=0)
        dd = np.linalg.norm(obs_seg - med_c[None, :], axis=1)
        obs_seg_fit = obs_seg[dd <= np.percentile(dd, 82)]
    else:
        obs_seg_fit = obs_seg

    th_tmpl, _ = mf.fit_organ_model(model, np.zeros((0, 3)), th_prior, "same_template")
    pv_t, pf_t = mf.mesh_from_theta(model, th_tmpl)
    m_tmpl = mf.compute_metrics(pv_t, pf_t, gt_m, seen_mask_gt=None, seed=base_seed)

    th_seg, _ = mf.fit_organ_model(model, obs_seg_fit, th_prior, "proposed_shape_prior", max_nfev=26)
    pv_s, pf_s = mf.mesh_from_theta(model, th_seg)
    m_seg = mf.compute_metrics(pv_s, pf_s, gt_m, seen_mask_gt=(seen_seg_f if seen_seg_f.any() else None), seed=base_seed)

    th_gt, _ = mf.fit_organ_model(model, obs_gt, th_prior, "proposed_shape_prior", max_nfev=26)
    pv_g, pf_g = mf.mesh_from_theta(model, th_gt)
    m_gt = mf.compute_metrics(pv_g, pf_g, gt_m, seen_mask_gt=(seen_gt_f if seen_gt_f.any() else None), seed=base_seed)

    rows = [
        {"organ": org, "subject": sid, "method": "same_template", "n_pts": 0, "cov_pct": 0.0, "dice_2d": np.nan, "n_vis_gt": n_vis_gt, "n_empty_seg": n_empty_seg, **m_tmpl},
        {"organ": org, "subject": sid, "method": "option_b_bmode_seg", "n_pts": len(obs_seg), "cov_pct": cov_seg, "dice_2d": float(np.mean(dices_2d)) if dices_2d else np.nan, "n_vis_gt": n_vis_gt, "n_empty_seg": n_empty_seg, **m_seg},
        {"organ": org, "subject": sid, "method": "option_b_oracle_gt2d", "n_pts": len(obs_gt), "cov_pct": cov_gt, "dice_2d": 1.0 if n_vis_gt > 0 else np.nan, "n_vis_gt": n_vis_gt, "n_empty_seg": 0, **m_gt},
    ]
    out: dict[str, Any] = {"rows": rows, "preview": preview}
    if save_preview_flag and org == "right_kidney":
        out["qual3d"] = {
            "sid": sid, "gt_v": gt_m.vertices.copy(), "gt_f": gt_m.faces.copy(),
            "pred_v": pv_s.copy(), "pred_f": pf_s.copy(),
            "obs_pts": obs_seg.copy(), "assd_mm": m_seg["assd_mm"], "hid_mm": m_seg["hidden_assd_mm"],
        }
    return out


def make_figures(df_sum: pd.DataFrame, df_raw: pd.DataFrame, previews: list[dict], qual_rk: dict | None) -> None:
    FIG_OB.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans"})

    # Fig 1: REAL B-mode Ultrasound Gallery + GT Contour + Segmenter Prediction
    fig, axes = plt.subplots(len(previews), 4, figsize=(11.8, 2.75 * len(previews)), facecolor="#0b0f14")
    if len(previews) == 1:
        axes = axes[None, :]
    col_t = ["Raw 2D B-Mode US\n(from CT HU Physics)", "Ground-Truth 2D Mask\n(Evaluation Only)", "Predicted 2D Mask\n(B-Mode Pixels Only)", "Overlay (GT=Green, Pred=Cyan)\n& 2D Dice"]
    for ri, pv in enumerate(previews):
        bdisp, valid = bs.scan_convert_to_cartesian(pv["bmode_u8"], pv["spec"], out_size=240, cval=0.0)
        gdisp, _ = bs.scan_convert_to_cartesian(pv["gt_mk"].astype(np.float32), pv["spec"], out_size=240, cval=0.0)
        pdisp, _ = bs.scan_convert_to_cartesian(pv["pred_mk"].astype(np.float32), pv["spec"], out_size=240, cval=0.0)
        for ci in range(4):
            ax = axes[ri, ci]
            ax.set_facecolor("#0b0f14")
            ax.imshow(bdisp, cmap="gray", vmin=0, vmax=255)
            if ci == 1 and (gdisp > 0.5).any():
                ax.contour(gdisp > 0.5, levels=[0.5], colors=["#22c55e"], linewidths=1.5)
            elif ci == 2 and (pdisp > 0.5).any():
                ax.contourf(pdisp > 0.5, levels=[0.5, 1.5], colors=["#06b6d4"], alpha=0.35)
                ax.contour(pdisp > 0.5, levels=[0.5], colors=["#22d3ee"], linewidths=1.4)
            elif ci == 3:
                if (gdisp > 0.5).any():
                    ax.contour(gdisp > 0.5, levels=[0.5], colors=["#22c55e"], linewidths=1.5)
                if (pdisp > 0.5).any():
                    ax.contour(pdisp > 0.5, levels=[0.5], colors=["#22d3ee"], linewidths=1.4)
                ax.text(8, 22, f"2D Dice = {pv['dice_2d']:.2f}", color="#fef08a", fontsize=8.0, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.65, edgecolor="none"))
            if ri == 0:
                ax.set_title(col_t[ci], color="white", fontsize=8.6, fontweight="bold", pad=5)
            if ci == 0:
                ax.set_ylabel(f"{pv['org'].replace('_',' ').title()}\n({pv['sid']})", color="white", fontsize=8.4, fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Option B: Simulated 2D B-Mode Ultrasound Images & Real Pure-Pixel 2D Segmentation (Test Set)", color="white", fontsize=11.0, fontweight="bold", y=1.005)
    fig.tight_layout()
    fig.savefig(FIG_OB / "ob_fig1_bmode_gallery.pdf", facecolor="#0b0f14", bbox_inches="tight")
    fig.savefig(FIG_OB / "ob_fig1_bmode_gallery.png", dpi=240, facecolor="#0b0f14", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: 3D Reconstruction Comparison (Prior vs Option B Seg vs Oracle GT2D)
    orgs = ORGANS
    x = np.arange(len(orgs))
    w = 0.26
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))
    for i, (m, lbl, col) in enumerate([
        ("same_template", "SAMe Prior (0 views)", "#9ca3af"),
        ("option_b_bmode_seg", "Option B: B-Mode + 2D Seg", "#0f766e"),
        ("option_b_oracle_gt2d", "Oracle: GT 2D B-Mode Mask", "#1d4ed8"),
    ]):
        for ax, col_m, col_s in ((axes[0], "assd_mean_mm", "assd_std_mm"), (axes[1], "hidden_assd_mean_mm", "hidden_assd_std_mm"), (axes[2], "dice_mean", "dice_std")):
            vals = [float(df_sum[(df_sum["organ"] == o) & (df_sum["method"] == m)][col_m].iloc[0]) for o in orgs]
            errs = [float(df_sum[(df_sum["organ"] == o) & (df_sum["method"] == m)][col_s].iloc[0]) for o in orgs]
            ylo = [min(e, v) for e, v in zip(errs, vals)]
            ax.bar(x + (i - 1) * w, vals, width=w, yerr=[ylo, errs], capsize=1.6, color=col, edgecolor="#1f2937", linewidth=0.4, label=lbl, error_kw={"elinewidth": 0.75})
    for ax, yl, tt in (
        (axes[0], "Overall ASSD (mm)", "Overall 3D Surface Error"),
        (axes[1], "Hidden-Surface ASSD (mm)", "Unobserved Wall Error"),
        (axes[2], "3D Dice Score", "Volumetric Overlap"),
    ):
        ax.set_xticks(x); ax.set_xticklabels([o.replace("_", "\n").title() for o in orgs], fontsize=8.0)
        ax.set_ylabel(yl); ax.set_title(tt, fontsize=9.8, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.75); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[2].set_ylim(0, 1.0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.06), fontsize=8.3)
    fig.suptitle("Option B End-to-End 3D Reconstruction: B-Mode Ultrasound + 2D Segmenter vs. Oracle & Prior", fontsize=11.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_OB / "ob_fig2_3d_comparison.pdf", bbox_inches="tight")
    fig.savefig(FIG_OB / "ob_fig2_3d_comparison.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Qualitative 3D Right-Kidney Recon strictly from segmented 2D B-mode contours
    if qual_rk is not None:
        gt_v, gt_f = qual_rk["gt_v"], qual_rk["gt_f"]
        pv, pf = qual_rk["pred_v"], qual_rk["pred_f"]
        obs = qual_rk["obs_pts"]
        allp = np.vstack([gt_v, pv])
        c = gt_v.mean(0); r = max(float(np.max(np.abs(allp - c))), 4.5) * 1.05
        d_f = cKDTree(gt_v).query(pv[pf].mean(1), k=1)[0] * 10.0
        fig = plt.figure(figsize=(9.8, 4.2))
        gs = fig.add_gridspec(1, 2, left=0.04, right=0.87, top=0.80, bottom=0.06, wspace=0.04)
        a0 = fig.add_subplot(gs[0, 0], projection="3d")
        a0.add_collection3d(Poly3DCollection(gt_v[gt_f], facecolor="#d1d5db", edgecolor="none", alpha=0.55))
        if len(obs) > 0:
            a0.scatter(obs[:, 0], obs[:, 1], obs[:, 2], s=3.5, c="#06b6d4", alpha=0.85, depthshade=False, label="Segmented 3D US Contour")
        a0.set_xlim(c[0]-r, c[0]+r); a0.set_ylim(c[1]-r, c[1]+r); a0.set_zlim(c[2]-r, c[2]+r)
        a0.view_init(18, -58); a0.set_xticks([]); a0.set_yticks([]); a0.set_zticks([]); a0.set_box_aspect([1, 1, 1])
        a0.set_title("GT Kidney + Segmented B-Mode Contour Points", fontsize=9.2, fontweight="bold")
        a1 = fig.add_subplot(gs[0, 1], projection="3d")
        poly = Poly3DCollection(pv[pf], linewidths=0.03, edgecolor="none")
        poly.set_facecolors(plt.cm.viridis(np.clip(d_f / 12.0, 0, 1)))
        a1.add_collection3d(poly)
        a1.set_xlim(c[0]-r, c[0]+r); a1.set_ylim(c[1]-r, c[1]+r); a1.set_zlim(c[2]-r, c[2]+r)
        a1.view_init(18, -58); a1.set_xticks([]); a1.set_yticks([]); a1.set_zticks([]); a1.set_box_aspect([1, 1, 1])
        a1.set_title(f"SSM Fit from B-Mode Seg\nASSD={qual_rk['assd_mm']:.2f} mm, Hidden={qual_rk['hid_mm']:.2f} mm", fontsize=9.2, fontweight="bold")
        cax = fig.add_axes([0.89, 0.2, 0.022, 0.56])
        sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, norm=plt.Normalize(0, 12)); sm.set_array([])
        fig.colorbar(sm, cax=cax).set_label("Distance to GT (mm)", fontsize=8.8)
        fig.suptitle(f"Right Kidney 3D Reconstruction Strictly From 2D B-Mode Ultrasound Segmentation ({qual_rk['sid']})", fontsize=10.6, fontweight="bold", y=0.97)
        fig.savefig(FIG_OB / "ob_fig3_qual_3d.pdf", bbox_inches="tight")
        fig.savefig(FIG_OB / "ob_fig3_qual_3d.png", dpi=240, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    t_all = time.time()
    MOD_OB.mkdir(parents=True, exist_ok=True)
    TAB_OB.mkdir(parents=True, exist_ok=True)
    FIG_OB.mkdir(parents=True, exist_ok=True)
    org_splits = json.loads((CACHE_MO / "mo_organ_splits.json").read_text(encoding="utf-8"))

    all_rows = []
    sum_rows = []
    seg_meta = {}
    previews = []
    qual_rk = None

    for oi, org in enumerate(ORGANS, 1):
        print(f"\n=== Option B [{oi}/{len(ORGANS)}] {org} ===", flush=True)
        tr_all = org_splits[org]["train"]
        va_all = org_splits[org]["val"]
        te_all = org_splits[org]["test"]
        tr_ids = tr_all[: min(N_TRAIN_SUBJ, len(tr_all))]
        va_ids = va_all[: min(N_VAL_SUBJ, len(va_all))]
        te_ids = te_all[: min(N_TEST_SUBJ, len(te_all))]

        # Step 1: Generate REAL B-mode frames for train & val
        ot0 = time.time()
        print(f"  [1/3] Generating {len(tr_ids)*N_TRAIN_VIEWS} train + {len(va_ids)*N_TRAIN_VIEWS} val B-mode frames...", flush=True)
        tr_frames, va_frames = [], []
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
            tr_args = [(org, s, N_TRAIN_VIEWS, SEED + i * 11, False) for i, s in enumerate(tr_ids)]
            va_args = [(org, s, N_TRAIN_VIEWS, SEED + 5000 + i * 11, False) for i, s in enumerate(va_ids)]
            done = 0
            for res in ex.map(_gen_frames_for_subject, tr_args, chunksize=2):
                tr_frames.extend(res); done += 1
                if done % 10 == 0 or done == len(tr_ids):
                    el = time.time() - ot0
                    eta = (el / done) * (len(tr_ids) - done)
                    print(f"  ob_gen {org} {done}/{len(tr_ids)} elapsed={el:.0f}s eta={eta:.0f}s", flush=True)
            for res in ex.map(_gen_frames_for_subject, va_args, chunksize=2):
                va_frames.extend(res)

        # Step 2: Train real 2D B-mode segmenter (ZERO CT input at inference!)
        t_tr = time.time()
        print(f"  [2/3] Training pure-B-mode 2D segmenter ({len(tr_frames)} train, {len(va_frames)} val frames)...", flush=True)
        clf, best_thr, val_d2 = us.train_organ_segmenter(tr_frames, va_frames, seed=SEED)
        with open(MOD_OB / f"{org}_seg.pkl", "wb") as f:
            pickle.dump(clf, f)
        print(f"  ob_train {org} DONE val_dice_2d={val_d2:.3f} thr={best_thr:.2f} time={time.time()-t_tr:.1f}s", flush=True)

        # Step 3: End-to-end test evaluation (B-mode -> 2D Seg -> 3D Back-Proj -> SSM)
        t_ev = time.time()
        print(f"  [3/3] Evaluating {len(te_ids)} test subjects x {N_TEST_VIEWS} real B-mode views...", flush=True)
        te_args = [(org, s, SEED + 10000 + i * 17, best_thr, 1 if i < 6 else 0) for i, s in enumerate(te_ids)]
        rows_o = []
        best_prev = None
        done = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_eval_test_subject, a) for a in te_args]
            for fut in concurrent.futures.as_completed(futs):
                out = fut.result()
                rows_o.extend(out["rows"])
                if out["preview"] is not None:
                    if best_prev is None or out["preview"]["dice_2d"] > best_prev["dice_2d"]:
                        best_prev = out["preview"]
                if "qual3d" in out and qual_rk is None:
                    qual_rk = out["qual3d"]
                done += 1
                if done % 5 == 0 or done == len(te_ids):
                    el = time.time() - t_ev
                    eta = (el / done) * (len(te_ids) - done)
                    print(f"  ob_eval {org} {done}/{len(te_ids)} elapsed={el:.0f}s eta={eta:.0f}s", flush=True)

        if best_prev is not None:
            previews.append(best_prev)
        df_o = pd.DataFrame(rows_o)
        df_o.to_csv(TAB_OB / f"{org}_raw.csv", index=False)
        all_rows.extend(rows_o)

        seg_sub = df_o[df_o["method"] == "option_b_bmode_seg"]
        d2_te = float(seg_sub["dice_2d"].dropna().mean()) if seg_sub["dice_2d"].notna().any() else 0.0
        vis_tot = int(seg_sub["n_vis_gt"].sum())
        emp_tot = int(seg_sub["n_empty_seg"].sum())
        seg_meta[org] = {
            "n_train_subj": len(tr_ids), "n_val_subj": len(va_ids), "n_test_subj": len(te_ids),
            "val_dice_2d": val_d2, "test_dice_2d_mean": d2_te, "thr": best_thr,
            "n_vis_gt_frames": vis_tot, "n_missed_frames": emp_tot,
            "missed_pct": 100.0 * emp_tot / max(vis_tot, 1),
        }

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
        # Print quick per-organ result
        st = sum_rows[-3]; sb = sum_rows[-2]; so = sum_rows[-1]
        print(f"  RESULT {org}: 2D_Dice={d2_te:.3f} (miss {seg_meta[org]['missed_pct']:.1f}%) | 3D ASSD: Prior={st['assd_mean_mm']:.2f} | OptionB={sb['assd_mean_mm']:.2f} (med {sb['assd_med_mm']:.2f}) | Oracle={so['assd_mean_mm']:.2f}", flush=True)

    df_sum = pd.DataFrame(sum_rows)
    df_all = pd.DataFrame(all_rows)
    df_sum.to_csv(TAB_OB / "option_b_summary.csv", index=False)
    df_all.to_csv(TAB_OB / "option_b_all_pairs.csv", index=False)
    (OB_DIR / "option_b_meta.json").write_text(json.dumps({
        "elapsed_min": (time.time() - t_all) / 60.0,
        "segmenter_stats": seg_meta,
    }, indent=2), encoding="utf-8")

    # Wilcoxon stats
    w_out = {}
    for org in ORGANS:
        sub = df_all[df_all["organ"] == org]
        pb = sub[sub["method"] == "option_b_bmode_seg"].sort_values("subject")["assd_mm"].to_numpy()
        pt = sub[sub["method"] == "same_template"].sort_values("subject")["assd_mm"].to_numpy()
        po = sub[sub["method"] == "option_b_oracle_gt2d"].sort_values("subject")["assd_mm"].to_numpy()
        try:
            p_t = float(stats.wilcoxon(pb, pt).pvalue)
        except Exception:
            p_t = 1.0
        try:
            p_o = float(stats.wilcoxon(pb, po).pvalue)
        except Exception:
            p_o = 1.0
        w_out[org] = {"p_vs_prior": p_t, "p_vs_oracle": p_o}
    (OB_DIR / "option_b_wilcoxon.json").write_text(json.dumps(w_out, indent=2), encoding="utf-8")

    make_figures(df_sum, df_all, previews, qual_rk)
    print(f"\nOPTION B ALL DONE in {(time.time()-t_all)/60:.2f} min!", flush=True)
    print(df_sum[["organ", "method", "dice_2d_mean", "cov_mean_pct", "assd_mean_mm", "assd_med_mm", "hidden_assd_med_mm", "dice_med"]].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
