"""Stage 6 — Publication-Quality Multi-Organ Figures (Vector PDF + 300 DPI PNG).

Generates:
  1. mo_fig1_pipeline.pdf/.png             - External skin-only multi-organ pipeline diagram
  2. mo_fig2_step2_ext_vs_ct.pdf/.png      - External skin-only vs CT-skeleton (upper bound) Step 2
  3. mo_fig3_nbv_8views_bars.pdf/.png      - REQUIRED: per-organ ASSD bar chart at 8 views (3 strategies)
  4. mo_fig4_qualitative_multiorgan.pdf/.png - REQUIRED: 1 median test subject, ALL organs, GT vs recon colored by error
  5. mo_fig5_nbv_curves_grid.pdf/.png      - Per-organ ASSD & Coverage curves vs views (8v; 12v liver)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import trimesh

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mo_fit_and_windows import (
    ALL_ORGANS, CACHE_MO, EXT, TABLES,
    fit_organ_model, load_acs, load_ext_map, load_model, load_occ_local, load_org_local_mesh,
    mesh_from_theta, predict_ext_prior,
)
from mo_stage4_step5 import _controlled_partial_obs

FIG_DIR = EXT / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.9,
    "grid.color": "#e5e7eb",
    "grid.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})


def save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {stem}.pdf & {stem}.png", flush=True)


def pretty(org: str) -> str:
    return "IVC" if org == "ivc" else org.replace("_", " ").title()


def make_fig1_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(10.8, 3.3))
    ax.set_xlim(0, 10.8); ax.set_ylim(0, 3.3); ax.axis("off")
    boxes = [
        (0.2, 1.15, 2.25, 1.4, "#f3f4f6", "#1f2937",
         "1. External Skin-Only\nPrior (No Test CT)",
         "Front-torso height map +\n7 geometric skin landmarks\n→ pose/scale/shape prior"),
        (2.9, 1.15, 2.25, 1.4, "#e0f2fe", "#0369a1",
         "2. Clinical-Window\nPartial Ultrasound",
         "Organ-specific windows;\nbone & air shadow dropout,\nnoise σ=1.5 mm, 2 mm/2°"),
        (5.6, 1.15, 2.25, 1.4, "#dcfce7", "#15803d",
         "3. Per-Organ Shape /\nVessel Model Update",
         "8 PCA SSMs + 2 vessel\ncentreline-radius models;\nval-tuned covariance + Huber"),
        (8.3, 1.15, 2.25, 1.4, "#fef3c7", "#b45309",
         "4. Dynamic Next\nBest View (NBV)",
         "Re-aim around current\ncenter; max unobserved var.\n− angular similarity penalty"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.text(x + w / 2, y + h - 0.36, title, ha="center", va="center", fontsize=8.3, fontweight="bold", color="#111827")
        ax.text(x + w / 2, y + 0.42, body, ha="center", va="center", fontsize=6.9, color="#374151", linespacing=1.35)
    for x0, x1 in ((2.5, 2.85), (5.2, 5.55), (7.9, 8.25)):
        ax.add_patch(FancyArrowPatch((x0, 1.85), (x1, 1.85), arrowstyle="-|>,head_length=6,head_width=4", color="#111827", linewidth=1.6))
    ax.plot([9.425, 9.425, 4.025, 4.025], [1.09, 0.52, 0.52, 1.09], color="#4b5563", linewidth=1.5, linestyle="--")
    ax.add_patch(FancyArrowPatch((4.025, 0.7), (4.025, 1.09), arrowstyle="-|>,head_length=6,head_width=4", color="#4b5563", linewidth=1.5))
    ax.text(6.725, 0.36, "Closed loop up to 8 views (12 views for liver); lungs & heart excluded", ha="center", va="top", fontsize=7.9, style="italic", color="#374151")
    ax.text(5.4, 2.95, "Multi-Organ Ultrasound-Only Reconstruction Pipeline (Zero Test-Time CT Inputs)", ha="center", va="center", fontsize=11.4, fontweight="bold", color="#111827")
    save_both(fig, "mo_fig1_pipeline")


def make_fig2_step2() -> None:
    df = pd.read_csv(TABLES / "mo_step2_external_vs_ct.csv")
    df_s = df[df["method"] == "same_linear"]
    orgs = ALL_ORGANS
    x = np.arange(len(orgs))
    w = 0.26
    ext_m, ct_m, tm_m = [], [], []
    for o in orgs:
        e = df_s[(df_s["organ"] == o) & (df_s["feature_mode"] == "external_skin_only")].iloc[0]
        c = df_s[(df_s["organ"] == o) & (df_s["feature_mode"] == "ct_skeleton_upper_bound")].iloc[0]
        t = df[(df["organ"] == o) & (df["feature_mode"] == "external_skin_only") & (df["method"] == "template_mean")].iloc[0]
        ext_m.append(float(e["centroid_median_mm"]))
        ct_m.append(float(c["centroid_median_mm"]))
        tm_m.append(float(t["centroid_median_mm"]))

    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    ax.bar(x - w, tm_m, width=w, color="#9ca3af", edgecolor="#1f2937", linewidth=0.4, label="Template Mean (no features)")
    ax.bar(x, ext_m, width=w, color="#0f766e", edgecolor="#1f2937", linewidth=0.4, label="External Skin-Only (NO test CT)")
    ax.bar(x + w, ct_m, width=w, color="#1d4ed8", edgecolor="#1f2937", linewidth=0.4, label="Skeleton from CT (upper bound)")
    ax.set_xticks(x)
    ax.set_xticklabels([pretty(o) for o in orgs], rotation=22, ha="right")
    ax.set_ylabel("Median Centroid Error (mm)")
    ax.set_ylim(0, max(max(tm_m), max(ext_m), max(ct_m)) * 1.14)
    ax.set_title("Step 2 Anatomy Priors: External Skin-Only vs. Skeleton from CT (Upper Bound)", pad=22)
    ax.grid(True, axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#d1d5db", fontsize=8.2, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.005))
    fig.tight_layout()
    save_both(fig, "mo_fig2_step2_ext_vs_ct")


def make_fig3_nbv_bars() -> None:
    """REQUIRED: per-organ bar chart of ASSD at 8 views for the three view strategies."""
    df = pd.read_csv(TABLES / "mo_step6_nbv_results.csv")
    d8 = df[df["view"] == 8]
    orgs = ALL_ORGANS
    x = np.arange(len(orgs))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11.8, 4.7))
    for i, (st, lbl, col) in enumerate([
        ("proposed_nbv", "Proposed Dynamic NBV", "#0f766e"),
        ("fixed_sweep", "Fixed Clinical Sweep", "#1d4ed8"),
        ("random_valid", "Random Valid (5 seeds)", "#b45309"),
    ]):
        vals, errs = [], []
        for o in orgs:
            r = d8[(d8["organ"] == o) & (d8["strategy"] == st)].iloc[0]
            vals.append(float(r["assd_mean_mm"]))
            errs.append(float(r["assd_std_mm"]))
        ylo = [min(e, v) for e, v in zip(errs, vals)]
        ax.bar(x + (i - 1.0) * w, vals, width=w, yerr=[ylo, errs], capsize=1.6, color=col,
               edgecolor="#1f2937", linewidth=0.4, label=lbl, error_kw={"elinewidth": 0.75, "ecolor": "#4b5563"})
        for xi, v in zip(x + (i - 1.0) * w, vals):
            ax.text(xi, max(1.0, v * 0.48), f"{v:.1f}", ha="center", va="center", fontsize=6.0,
                    rotation=90, color="white", fontweight="bold")
    ax.axhline(3.0, color="#991b1b", linestyle="--", linewidth=1.1, label="Target: 3.0 mm")
    ax.set_xticks(x)
    ax.set_xticklabels([pretty(o) for o in orgs], rotation=22, ha="right")
    ax.set_ylabel("ASSD at 8 Views (mm, Mean ± 1 Std)")
    ax.set_ylim(0, 48)
    ax.set_title("Per-Organ Surface Reconstruction Error (ASSD) After 8 Ultrasound Views", pad=22)
    ax.grid(True, axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#d1d5db", fontsize=8.2, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.005))
    fig.tight_layout()
    save_both(fig, "mo_fig3_nbv_8views_bars")


def make_fig4_qualitative_multiorgan() -> None:
    """REQUIRED: 1 median test subject showing ALL available organs, GT vs reconstruction colored by error."""
    qinfo = json.loads((CACHE_MO / "mo_step5_qual_subject.json").read_text(encoding="utf-8"))
    sid = qinfo["subject"]
    orgs = qinfo["organs"]
    acs = load_acs(sid)
    bm, am = load_occ_local(sid, acs)
    ext_map = load_ext_map()

    gt_meshes, pred_meshes, errs_all, centers = [], [], [], []
    for org in orgs:
        mod = load_model(org)
        gt_m = load_org_local_mesh(sid, org, acs)
        th_p = predict_ext_prior(mod, ext_map[sid])
        obs, _, _ = _controlled_partial_obs(org, gt_m, bm, am, th_p[:3], 0.30, 42)
        th_h, _ = fit_organ_model(mod, obs, th_p, "proposed_shape_prior", max_nfev=26)
        pv, pf = mesh_from_theta(mod, th_h)
        pm = trimesh.Trimesh(pv, pf, process=False)
        gt_tree = cKDTree(gt_m.vertices)
        df_err = gt_tree.query(pm.triangles_center, k=1)[0] * 10.0
        gt_meshes.append((org, gt_m))
        pred_meshes.append((org, pm, df_err))
        errs_all.append(float(df_err.mean()))
        centers.append(gt_m.vertices.mean(0))

    all_v = np.vstack([m.vertices for _, m in gt_meshes] + [m.vertices for _, m, _ in pred_meshes])
    # Tight 98% zoom around organ cluster (ignores rare extreme tube tips for clean zoom)
    c = np.median(all_v, axis=0)
    r = float(np.percentile(np.max(np.abs(all_v - c), axis=1), 98)) * 1.10
    vmax = 15.0
    cmap = plt.cm.viridis

    fig = plt.figure(figsize=(11.4, 6.2))
    gs = fig.add_gridspec(1, 2, left=0.02, right=0.88, top=0.86, bottom=0.14, wspace=0.02)

    a0 = fig.add_subplot(gs[0, 0], projection="3d")
    org_cols = plt.cm.tab10(np.linspace(0, 1, max(len(orgs), 1)))
    handles = []
    from matplotlib.patches import Patch
    for i, (org, gm) in enumerate(gt_meshes):
        poly = Poly3DCollection(gm.vertices[gm.faces], linewidths=0.03, edgecolors="none", alpha=0.78)
        poly.set_facecolor(org_cols[i])
        a0.add_collection3d(poly)
        handles.append(Patch(facecolor=org_cols[i], edgecolor="#374151", linewidth=0.4, label=f"{pretty(org)} ({errs_all[i]:.1f} mm)"))
    a0.set_xlim(c[0]-r, c[0]+r); a0.set_ylim(c[1]-r, c[1]+r); a0.set_zlim(c[2]-r, c[2]+r)
    a0.view_init(elev=14, azim=-72); a0.set_xticks([]); a0.set_yticks([]); a0.set_zticks([]); a0.set_box_aspect([1, 1, 1])
    a0.set_title(f"Ground-Truth Organs ({sid}, n={len(orgs)})", fontsize=10.4, pad=2)

    a1 = fig.add_subplot(gs[0, 1], projection="3d")
    for (org, pm, df_err) in pred_meshes:
        poly = Poly3DCollection(pm.vertices[pm.faces], linewidths=0.03, edgecolors="none", alpha=0.88)
        poly.set_facecolors(cmap(np.clip(df_err / vmax, 0, 1)))
        a1.add_collection3d(poly)
    a1.set_xlim(c[0]-r, c[0]+r); a1.set_ylim(c[1]-r, c[1]+r); a1.set_zlim(c[2]-r, c[2]+r)
    a1.view_init(elev=14, azim=-72); a1.set_xticks([]); a1.set_yticks([]); a1.set_zticks([]); a1.set_box_aspect([1, 1, 1])
    a1.set_title("Reconstructed Organs (30% Seen, Colored by Error)", fontsize=10.4, pad=2)

    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=True, facecolor="white", edgecolor="#d1d5db",
               fontsize=7.3, bbox_to_anchor=(0.45, 0.015), title="GT Organ Color (Per-Organ Mean Surface Error in Parentheses)", title_fontsize=7.6)

    cax = fig.add_axes([0.90, 0.22, 0.02, 0.56])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax)); sm.set_array([])
    fig.colorbar(sm, cax=cax).set_label("Surface Distance to GT (mm)", fontsize=9.0)
    fig.suptitle(f"Multi-Organ Qualitative Reconstruction — Median Test Subject ({sid}, mean ASSD = {qinfo['mean_assd_30pct_mm']:.2f} mm)", fontsize=11.6, fontweight="bold", y=0.95)
    save_both(fig, "mo_fig4_qualitative_multiorgan")


def make_fig5_nbv_curves() -> None:
    df = pd.read_csv(TABLES / "mo_step6_nbv_results.csv")
    fig, axes = plt.subplots(2, 5, figsize=(14.0, 5.8), sharey=False)
    for ax, org in zip(axes.ravel(), ALL_ORGANS):
        sub = df[df["organ"] == org]
        for st, lbl, col, ls in [
            ("proposed_nbv", "NBV", "#0f766e", "-"),
            ("fixed_sweep", "Fixed", "#1d4ed8", "--"),
            ("random_valid", "Random", "#b45309", ":"),
        ]:
            s = sub[sub["strategy"] == st].sort_values("view")
            ax.plot(s["view"], s["assd_mean_mm"], color=col, linestyle=ls, linewidth=1.6, label=lbl, marker="o", markersize=2.6)
        ax.set_title(pretty(org), fontsize=8.8)
        ax.set_xlabel("Views", fontsize=7.5)
        if ax in axes[:, 0]:
            ax.set_ylabel("ASSD (mm)", fontsize=7.8)
        ax.grid(True, axis="y", alpha=0.75)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=7.0)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=True, facecolor="white", edgecolor="#d1d5db", fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Closed-Loop ASSD vs. Ultrasound Views Across All 10 Organs (8 Views; 12 for Liver)", fontsize=11.6, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_both(fig, "mo_fig5_nbv_curves_grid")


def main() -> None:
    print("Stage 6: Generating multi-organ figures...", flush=True)
    make_fig1_pipeline()
    make_fig2_step2()
    make_fig3_nbv_bars()
    make_fig4_qualitative_multiorgan()
    make_fig5_nbv_curves()
    print("Stage 6 figures DONE.", flush=True)


if __name__ == "__main__":
    main()
