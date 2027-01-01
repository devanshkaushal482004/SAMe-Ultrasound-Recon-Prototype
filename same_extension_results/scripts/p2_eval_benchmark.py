"""Phase 2 Unified Leak-Free 10-Organ Benchmark (ZERO GT Shortcuts, True Voxel Metrics!).

Obeys CANONICAL_PROTOCOL.md strictly:
  - Input at test time: `skin_frame` + `110-D` skin features ONLY (zero CT pelvis_root!).
  - Probe origin: ray-cast directly onto patient's real `skin_v` surface (Flaw 4.5).
  - Real bone/air ray-cast occlusion + 1.5 mm noise + 2 mm / 2 deg pose error on ALL runs.
  - Zero GT-centered probes or GT-face fallbacks (Flaw 4.1).
  - Canonical metrics: symmetric ASSD, symmetric hidden ASSD, HD95, TRUE voxelized Dice & IoU (Flaws 4.2, 4.3).
  - Compares `same_template` (0v) vs `fixed_sweep` (interleaved) vs `random_valid` (3 seeds) vs
    `proposed_scout_nbv` (scout -> re-center on detected organ -> occlusion-aware NBV -> consensus filter).
  - Also runs method ablation (`template_icp`, `ssm_no_prior`, `proposed_map`, `proposed_shape_prior`)
    on the EXACT same real occluded NBV observations!
  - Honest qualitative plots: programmatic Best / Median / Worst (never hardcoded `s0004`!).

Saves under `same_extension_results/tables_v2/` and `same_extension_results/figures_v2/`.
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
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mo_fit_and_windows import ALL_ORGANS, simulate_organ_view
from p2_fit_and_scan import (
    CACHE_V2, EXT, build_skin_candidate_poses, consensus_filter_3d,
    fit_organ_v2, interleaved_order, load_model_v2, load_occ_sf,
    load_org_mesh_sf, load_skin_context, load_skin_pts_sf,
    mesh_from_theta, predict_skin_prior_v2, score_nbv_occlusion_aware,
)
from v2_metrics import compute_canonical_metrics

TABLES_V2 = EXT / "tables_v2"
FIG_V2 = EXT / "figures_v2"
CACHE_P2 = CACHE_V2 / "p2_org"
N_TEST_CAP = 50
RAND_SEEDS = (101, 202, 303)
SEED = 42


def max_views_for(org: str) -> int:
    return 12 if org == "liver" else 8


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals); order = np.argsort(pvals); adj = np.empty(m); prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * pvals[idx]))
        adj[idx] = val; prev = val
    return adj.tolist()


def _run_episode(
    org: str,
    model: dict[str, Any],
    gt_m,
    skin_pts: np.ndarray,
    bm,
    am,
    th_prior: np.ndarray,
    strategy: str,
    ep_seed: int,
    n_views: int,
) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray]:
    areas = gt_m.area_faces; tot_a = max(float(areas.sum()), 1e-6)
    seen_mask = np.zeros(len(gt_m.faces), dtype=bool)
    per_view_pts: list[np.ndarray] = []
    used_beams: list[np.ndarray] = []
    blocked_beams: list[np.ndarray] = []
    used_names: set[str] = set()

    cur_th, cur_pv = fit_organ_v2(model, np.zeros((0, 3)), th_prior, "proposed_shape_prior")
    # Track current search center (STARTS at noisy skin prior, RE-CENTERS on first real hit!)
    search_c = th_prior[:3].copy()
    has_hit = False
    rng = np.random.default_rng(ep_seed)
    cands_init = build_skin_candidate_poses(org, search_c, skin_pts)
    fix_ord = interleaved_order(len(cands_init), n_views)

    rows = []
    obs_clean = np.zeros((0, 3), dtype=np.float64)
    for vi in range(1, n_views + 1):
        cands = build_skin_candidate_poses(org, search_c, skin_pts)
        if strategy == "fixed_sweep":
            chosen = cands[fix_ord[(vi - 1) % len(fix_ord)]]
        elif strategy == "random_valid":
            avail = [c for c in cands if c[0] not in used_names] or cands
            chosen = avail[int(rng.integers(0, len(avail)))]
        else:  # proposed_scout_nbv
            est_v, _ = mesh_from_theta(model, cur_th)
            if len(obs_clean) >= 6:
                obs_v_mask = cKDTree(obs_clean).query(est_v, k=1)[0] < 0.70
            else:
                obs_v_mask = np.zeros(len(est_v), dtype=bool)
            best_sc, chosen = -1e9, cands[0]
            for c in cands:
                sc = score_nbv_occlusion_aware(c[1], c[2], est_v, cur_pv, obs_v_mask, used_beams, blocked_beams)
                if sc > best_sc:
                    best_sc, chosen = sc, c

        cname, orig, beam = chosen
        used_names.add(cname); used_beams.append(beam)
        pts, sm = simulate_organ_view(org, gt_m, bm, am, orig, beam, seed=ep_seed + vi * 31, n_az=19, n_el=11, noise_mm=1.5)
        if len(pts) >= 6:
            per_view_pts.append(pts)
            seen_mask |= sm
            has_hit = True
            # Consensus outlier filter (Flaw 4.9) + immediate re-centering on organ!
            obs_clean = consensus_filter_3d(per_view_pts, th_prior[:3], org)
            if len(obs_clean) >= 6:
                cur_th, cur_pv = fit_organ_v2(model, obs_clean, th_prior, "proposed_shape_prior", max_nfev=24)
                search_c = cur_th[:3].copy()  # Scout -> Re-center!
        else:
            # Immediately penalize this blocked/empty direction (Flaw 4.6)!
            blocked_beams.append(beam)

        if vi in (4, n_views):
            pv, pf = mesh_from_theta(model, cur_th)
            met = compute_canonical_metrics(pv, pf, gt_m, seen_mask_gt=(seen_mask if seen_mask.any() else None), obs_pts_cm=obs_clean, seed=ep_seed + vi)
            cov = float(100.0 * areas[seen_mask].sum() / tot_a)
            rows.append({"strategy": strategy, "view": vi, "seed": ep_seed, "hit": int(has_hit), "coverage_pct": cov, "n_obs": len(obs_clean), **met})
    return rows, obs_clean, seen_mask, cur_th


_WC: dict[str, Any] = {}


def _worker(args: tuple[str, str, int]) -> dict[str, Any]:
    org, sid, base_seed = args
    if "feat_map" not in _WC:
        _WC["feat_map"], _WC["frame_map"] = load_skin_context()
    if _WC.get("org") != org:
        _WC["model"] = load_model_v2(org)
        _WC["org"] = org
    model = _WC["model"]
    sf = _WC["frame_map"][sid]
    feat = _WC["feat_map"][sid]
    gt_m = load_org_mesh_sf(sid, org, sf)
    sp = load_skin_pts_sf(sid, sf)
    bm, am = load_occ_sf(sid, sf)
    th_prior = predict_skin_prior_v2(model, feat)  # ZERO CT!
    nv = max_views_for(org)

    out_rows = []
    # 0-view prior baseline
    th0, _ = fit_organ_v2(model, np.zeros((0, 3)), th_prior, "same_template")
    pv0, pf0 = mesh_from_theta(model, th0)
    m0 = compute_canonical_metrics(pv0, pf0, gt_m, seen_mask_gt=None, seed=base_seed)
    out_rows.append({"organ": org, "subject": sid, "strategy": "same_template", "view": 0, "seed": base_seed, "hit": 0, "coverage_pct": 0.0, "n_obs": 0, **m0})

    # Proposed scout -> re-center -> occlusion-aware NBV
    r_nbv, obs_nbv, seen_nbv, th_nbv = _run_episode(org, model, gt_m, sp, bm, am, th_prior, "proposed_scout_nbv", base_seed, nv)
    for r in r_nbv:
        out_rows.append({"organ": org, "subject": sid, **r})

    # Fair interleaved fixed sweep
    r_fix, _, _, _ = _run_episode(org, model, gt_m, sp, bm, am, th_prior, "fixed_sweep", base_seed, nv)
    for r in r_fix:
        out_rows.append({"organ": org, "subject": sid, **r})

    # Random valid (3 seeds averaged downstream)
    for rs in RAND_SEEDS:
        r_rd, _, _, _ = _run_episode(org, model, gt_m, sp, bm, am, th_prior, "random_valid", base_seed + rs, nv)
        for r in r_rd:
            out_rows.append({"organ": org, "subject": sid, **r})

    # Method ablation strictly on the SAME real occluded NBV observations (ZERO GT fallback!)
    abl_rows = []
    cov_fin = float(100.0 * gt_m.area_faces[seen_nbv].sum() / max(float(gt_m.area_faces.sum()), 1e-6))
    for meth in ("template_icp", "ssm_no_prior", "proposed_map", "proposed_shape_prior"):
        th_m, _ = fit_organ_v2(model, obs_nbv, th_prior, meth, max_nfev=30)
        pvm, pfm = mesh_from_theta(model, th_m)
        mm = compute_canonical_metrics(pvm, pfm, gt_m, seen_mask_gt=(seen_nbv if seen_nbv.any() else None), obs_pts_cm=obs_nbv, seed=base_seed + 99)
        abl_rows.append({"organ": org, "subject": sid, "method": meth, "hit": int(len(obs_nbv) >= 6), "coverage_pct": cov_fin, "n_obs": len(obs_nbv), **mm})

    qual = None
    if org == "right_kidney":
        pvn, pfn = mesh_from_theta(model, th_nbv)
        fin = [x for x in r_nbv if x["view"] == nv][0]
        qual = {
            "sid": sid, "assd_mm": fin["assd_mm"], "hid_mm": fin["hidden_assd_mm"], "hd95_mm": fin["hd95_mm"],
            "dice": fin["dice"], "prior_assd": m0["assd_mm"], "cov_pct": fin["coverage_pct"], "hit": fin["hit"],
            "gt_v": np.asarray(gt_m.vertices, np.float32), "gt_f": np.asarray(gt_m.faces, np.int32),
            "pv": pvn.astype(np.float32), "pf": pfn.astype(np.int32), "obs": obs_nbv.astype(np.float32),
        }
    return {"nbv": out_rows, "abl": abl_rows, "qual": qual}


def make_figures(df_sum: pd.DataFrame, rk_quals: list[dict]) -> None:
    FIG_V2.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans"})

    # Fig 1: 10-organ final-view ASSD (Prior vs Fixed vs Random vs Scout-NBV)
    x = np.arange(len(ALL_ORGANS)); w = 0.20
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.3))
    for i, (st, lbl, col) in enumerate([
        ("same_template", "Skin Prior (0v)", "#94a3b8"),
        ("random_valid", "Random (3 seeds)", "#f59e0b"),
        ("fixed_sweep", "Interleaved Fixed", "#3b82f6"),
        ("proposed_scout_nbv", "Scout→NBV (Ours)", "#0f766e"),
    ]):
        am = [float(df_sum[(df_sum.organ == o) & (df_sum.strategy == st)]["assd_med_mm"].iloc[0]) for o in ALL_ORGANS]
        hr = [float(df_sum[(df_sum.organ == o) & (df_sum.strategy == st)]["hit_rate_pct"].iloc[0]) for o in ALL_ORGANS]
        axes[0].bar(x + (i - 1.5) * w, am, width=w, color=col, edgecolor="#1f2937", linewidth=0.35, label=lbl)
        if st != "same_template":
            axes[1].bar(x + (i - 2.0) * 0.26, hr, width=0.25, color=col, edgecolor="#1f2937", linewidth=0.35, label=lbl)
    axes[0].set_xticks(x); axes[0].set_xticklabels([o.replace("_", "\n").title() for o in ALL_ORGANS], fontsize=7.0)
    axes[0].set_ylabel("Median Symmetric ASSD (mm)"); axes[0].set_title("Phase 2 Leak-Free 10-Organ Median ASSD (8v / 12v Liver)", fontsize=9.6, fontweight="bold")
    axes[0].grid(True, axis="y", alpha=0.55); axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)
    axes[1].set_xticks(x); axes[1].set_xticklabels([o.replace("_", "\n").title() for o in ALL_ORGANS], fontsize=7.0)
    axes[1].set_ylabel("Organ Hit Rate (%)"); axes[1].set_ylim(0, 108); axes[1].set_title("Scout→Re-center Organ Hit Rate (Skin-Only Prior!)", fontsize=9.6, fontweight="bold")
    axes[1].grid(True, axis="y", alpha=0.55); axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.5, -0.07), fontsize=8.2)
    fig.tight_layout()
    fig.savefig(FIG_V2 / "p2_fig1_10organ_summary.pdf", bbox_inches="tight")
    fig.savefig(FIG_V2 / "p2_fig1_10organ_summary.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Honest Best / Median / Worst right-kidney (programmatic, NEVER hardcoded s0004!)
    if rk_quals:
        rs = sorted(rk_quals, key=lambda d: d["assd_mm"])
        picks = [("BEST", rs[0]), ("MEDIAN", rs[len(rs) // 2]), ("WORST", rs[-1])]
        fig = plt.figure(figsize=(10.0, 8.6))
        gs = fig.add_gridspec(3, 2, left=0.03, right=0.87, top=0.92, bottom=0.04, wspace=0.05, hspace=0.25)
        for ri, (tag, it) in enumerate(picks):
            gv, gf, pv, pf, ob = it["gt_v"], it["gt_f"], it["pv"], it["pf"], it["obs"]
            allp = np.vstack([gv, pv]) if len(ob) == 0 else np.vstack([gv, pv, ob])
            c = gv.mean(0); r = max(float(np.max(np.abs(allp - c))), 4.5) * 1.05
            df_c = cKDTree(gv).query(pv[pf].mean(1), k=1)[0] * 10.0
            a0 = fig.add_subplot(gs[ri, 0], projection="3d")
            a0.add_collection3d(Poly3DCollection(gv[gf], facecolor="#d1d5db", edgecolor="none", alpha=0.5))
            if len(ob) > 0:
                a0.scatter(ob[:, 0], ob[:, 1], ob[:, 2], s=3.0, c="#06b6d4", depthshade=False)
            a0.set_xlim(c[0]-r, c[0]+r); a0.set_ylim(c[1]-r, c[1]+r); a0.set_zlim(c[2]-r, c[2]+r)
            a0.view_init(18, -58); a0.set_axis_off(); a0.set_box_aspect([1, 1, 1])
            a0.set_title(f"{tag}: {it['sid']} (cov {it['cov_pct']:.1f}%, {len(ob)} pts)", fontsize=8.8, fontweight="bold")
            a1 = fig.add_subplot(gs[ri, 1], projection="3d")
            poly = Poly3DCollection(pv[pf], linewidths=0.03, edgecolor="none")
            poly.set_facecolors(plt.cm.viridis(np.clip(df_c / 12.0, 0, 1)))
            a1.add_collection3d(poly)
            a1.set_xlim(c[0]-r, c[0]+r); a1.set_ylim(c[1]-r, c[1]+r); a1.set_zlim(c[2]-r, c[2]+r)
            a1.view_init(18, -58); a1.set_axis_off(); a1.set_box_aspect([1, 1, 1])
            a1.set_title(f"ASSD={it['assd_mm']:.2f} | SymHid={it['hid_mm']:.2f} | VoxDice={it['dice']:.2f} (pr {it['prior_assd']:.1f})", fontsize=8.4, fontweight="bold")
        cax = fig.add_axes([0.895, 0.25, 0.02, 0.50])
        sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, norm=plt.Normalize(0, 12)); sm.set_array([])
        fig.colorbar(sm, cax=cax).set_label("Surface Distance to GT (mm)", fontsize=8.8)
        fig.suptitle("Phase 2 Leak-Free Right Kidney: Best / Median / Worst (Zero CT, True Skin Frame)", fontsize=10.8, fontweight="bold", y=0.975)
        fig.savefig(FIG_V2 / "p2_fig2_best_med_worst.pdf", bbox_inches="tight")
        fig.savefig(FIG_V2 / "p2_fig2_best_med_worst.png", dpi=220, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    t0 = time.time()
    CACHE_P2.mkdir(parents=True, exist_ok=True); TABLES_V2.mkdir(parents=True, exist_ok=True); FIG_V2.mkdir(parents=True, exist_ok=True)
    org_splits = json.loads((CACHE_V2 / "organ_splits_v2.json").read_text(encoding="utf-8"))

    sum_rows, abl_sum_rows, rk_quals = [], [], []
    for org in ALL_ORGANS:
        nv = max_views_for(org)
        cp = CACHE_P2 / f"{org}.csv"
        ap = CACHE_P2 / f"{org}_abl.csv"
        qp = CACHE_P2 / "rk_quals.npy"
        if cp.exists() and ap.exists() and (org != "right_kidney" or qp.exists()):
            print(f"[SKIP] Phase 2 {org} cached.", flush=True)
            df_n = pd.read_csv(cp); df_a = pd.read_csv(ap)
        else:
            te_ids = org_splits[org]["test"][: min(N_TEST_CAP, len(org_splits[org]["test"]))]
            print(f"[Phase 2] {org}: {len(te_ids)} test x {nv}v (skin-frame, zero CT, real occlusion)...", flush=True)
            ot0 = time.time()
            n_rows, a_rows, qs = [], [], []
            with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(_worker, (org, s, SEED + i * 13)) for i, s in enumerate(te_ids)]
                for done, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    out = fut.result()
                    n_rows.extend(out["nbv"]); a_rows.extend(out["abl"])
                    if out["qual"] is not None:
                        qs.append(out["qual"])
                    if done % 10 == 0 or done == len(te_ids):
                        el = time.time() - ot0
                        print(f"  p2 {org} {done}/{len(te_ids)} ({el:.0f}s)", flush=True)
            df_n = pd.DataFrame(n_rows); df_a = pd.DataFrame(a_rows)
            df_n.to_csv(cp, index=False); df_a.to_csv(ap, index=False)
            if org == "right_kidney" and qs:
                rk_quals = qs
                np.save(CACHE_P2 / "rk_quals.npy", np.array(qs, dtype=object), allow_pickle=True)

        # Aggregate random seeds per subject
        fin_n = df_n[(df_n["view"] == 0) | (df_n["view"] == nv)]
        agg = fin_n.groupby(["strategy", "subject"], as_index=False)[["assd_mm", "hidden_assd_mm", "hd95_mm", "dice", "iou_3d", "coverage_pct", "hit", "centroid_err_mm"]].mean()
        p_nbv = agg[agg.strategy == "proposed_scout_nbv"].sort_values("subject")
        for st in ("same_template", "random_valid", "fixed_sweep", "proposed_scout_nbv"):
            sub = agg[agg.strategy == st].sort_values("subject")
            try:
                pv = float(stats.wilcoxon(p_nbv["assd_mm"], sub["assd_mm"]).pvalue) if st != "proposed_scout_nbv" else np.nan
            except Exception:
                pv = 1.0
            sum_rows.append({
                "organ": org, "strategy": st, "views": 0 if st == "same_template" else nv, "n_test": len(sub),
                "hit_rate_pct": round(100.0 * float(sub["hit"].mean()), 1),
                "cov_mean_pct": round(float(sub["coverage_pct"].mean()), 2),
                "assd_mean_mm": round(float(sub["assd_mm"].mean()), 2),
                "assd_med_mm": round(float(sub["assd_mm"].median()), 2),
                "sym_hid_med_mm": round(float(sub["hidden_assd_mm"].median()), 2),
                "hd95_mean_mm": round(float(sub["hd95_mm"].mean()), 2),
                "vox_dice_med": round(float(sub["dice"].median()), 3),
                "vox_iou_med": round(float(sub["iou_3d"].median()), 3),
                "p_vs_nbv": pv,
            })

        # Ablation summary (on exact same occluded NBV points!)
        for m in ("template_icp", "ssm_no_prior", "proposed_map", "proposed_shape_prior"):
            sm = df_a[df_a.method == m]
            sm_h = sm[sm.hit == 1]
            abl_sum_rows.append({
                "organ": org, "method": m, "n_test": len(sm), "n_hit": len(sm_h),
                "all_assd_med_mm": round(float(sm["assd_mm"].median()), 2),
                "hit_assd_med_mm": round(float(sm_h["assd_mm"].median()), 2) if len(sm_h) else np.nan,
                "hit_sym_hid_med_mm": round(float(sm_h["hidden_assd_mm"].median()), 2) if len(sm_h) else np.nan,
                "hit_vox_dice_med": round(float(sm_h["dice"].median()), 3) if len(sm_h) else np.nan,
            })
        nb_r = [r for r in sum_rows if r["organ"] == org and r["strategy"] == "proposed_scout_nbv"][0]
        pr_r = [r for r in sum_rows if r["organ"] == org and r["strategy"] == "same_template"][0]
        print(f"  DONE {org:12s}: HIT={nb_r['hit_rate_pct']:5.1f}% | cov={nb_r['cov_mean_pct']:5.1f}% | Prior={pr_r['assd_med_mm']:5.2f} -> ScoutNBV={nb_r['assd_med_mm']:5.2f} (VoxDice={nb_r['vox_dice_med']:.3f})", flush=True)

    df_sum = pd.DataFrame(sum_rows)
    df_abl = pd.DataFrame(abl_sum_rows)
    df_sum.to_csv(TABLES_V2 / "p2_nbv_benchmark.csv", index=False)
    df_abl.to_csv(TABLES_V2 / "p2_method_ablation.csv", index=False)
    if not rk_quals and (CACHE_P2 / "rk_quals.npy").exists():
        rk_quals = list(np.load(CACHE_P2 / "rk_quals.npy", allow_pickle=True))
    make_figures(df_sum, rk_quals)
    print(f"\nALL PHASE 2 BENCHMARK DONE in {(time.time()-t0)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
