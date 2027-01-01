"""Follow-up Step 7: Publication-quality figures (vector PDF + 300 DPI PNG) for full v2.0.1 run.

Generates:
  1. fig1_pipeline_overview.{pdf,png}     - Pipeline incl. shape-conditioned prior & fixed NBV
  2. fig_feedback_loop_rk.{pdf,png}       - Right-kidney Eq. (28) feedback loop (mean +/- std)
  3. fig_reconstruction_bars.{pdf,png}    - Overall ASSD, Hidden ASSD & Dice at 0/5/10/30/50%
  4. fig4_nbv_assd_vs_views.{pdf,png}     - ASSD, Hidden ASSD & Coverage (%) vs Views (0..8)
  5. fig5_qualitative_kidneys.{pdf,png}   - Best, median, worst test kidneys (30% seen)
  6. fig6_visibility_per_organ.{pdf,png}  - Corrected per-organ visibility (bone & air occlusion)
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

OUT_DIR = Path(__file__).resolve().parents[1]
TABLES_DIR = OUT_DIR / "tables"
CACHE_DIR = OUT_DIR / "cache_full"
FIG_DIR = OUT_DIR / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.9,
    "xtick.color": "#1f2937",
    "ytick.color": "#1f2937",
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
    print(f"  Saved {stem}.pdf & {stem}.png")


def make_fig1_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(10.6, 3.35))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 3.35)
    ax.axis("off")

    boxes = [
        (0.25, 1.15, 2.15, 1.38, "#f3f4f6", "#1f2937",
         "1. Shape-Conditioned\nSAMe Prior",
         "Skeleton + body features →\nprior mean [pose, scale, shape]\n& full val. residual covariance"),
        (2.90, 1.15, 2.15, 1.38, "#e0f2fe", "#0369a1",
         "2. Realistic Partial\nUltrasound View",
         "Convex footprint (≤ 15 cm),\nbone and air shadow dropout,\nnoise (σ = 1.5 mm), pose error"),
        (5.55, 1.15, 2.15, 1.38, "#dcfce7", "#15803d",
         "3. Statistical Shape\nModel MAP Update",
         "Joint pose + scale + shape fit\nwith full covariance prior\n+ per-vertex uncertainty (mm)"),
        (8.20, 1.15, 2.15, 1.38, "#fef3c7", "#b45309",
         "4. Dynamic Next\nBest View (NBV)",
         "Re-aim poses at current center;\nmaximize unobserved variance\ndrop − angular similarity penalty"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.text(x + w / 2, y + h - 0.36, title, ha="center", va="center", fontsize=8.3, fontweight="bold", color="#111827")
        ax.text(x + w / 2, y + 0.42, body, ha="center", va="center", fontsize=6.9, color="#374151", linespacing=1.35)

    for x0, x1 in ((2.45, 2.85), (5.10, 5.50), (7.75, 8.15)):
        ax.add_patch(FancyArrowPatch((x0, 1.84), (x1, 1.84), arrowstyle="-|>,head_length=6,head_width=4", color="#111827", linewidth=1.6))

    ly = 0.54
    ax.plot([9.275, 9.275, 3.975, 3.975], [1.09, ly, ly, 1.09], color="#4b5563", linewidth=1.5, linestyle="--")
    ax.add_patch(FancyArrowPatch((3.975, 0.72), (3.975, 1.09), arrowstyle="-|>,head_length=6,head_width=4", color="#4b5563", linewidth=1.5))
    ax.text(6.625, ly - 0.16, "Closed loop: re-aim candidate windows at updated kidney center and accumulate observations (up to 8 views)", ha="center", va="top", fontsize=7.9, style="italic", color="#374151")
    ax.text(5.30, 2.95, "Closed-Loop Right-Kidney Shape Reconstruction Pipeline (Full TotalSegmentator v2.0.1)", ha="center", va="center", fontsize=11.6, fontweight="bold", color="#111827")
    save_both(fig, "fig1_pipeline_overview")


def make_fig_recon_bars() -> None:
    df = pd.read_csv(TABLES_DIR / "reconstruction_results.csv")
    fracs = sorted(df["target_frac_pct"].unique())
    methods = [
        ("same_template", "SAMe Template (No Obs.)", "#9ca3af"),
        ("template_icp", "Template + Rigid ICP", "#60a5fa"),
        ("ssm_no_prior", "SSM (No Prior)", "#f59e0b"),
        ("proposed_map", "Pose-Only Prior (MAP)", "#7c3aed"),
        ("proposed_shape_prior", "Proposed Shape-Conditioned Prior", "#0f766e"),
    ]
    x = np.arange(len(fracs))
    w = 0.155

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.55))
    for mi, (m, lbl, col) in enumerate(methods):
        sub = df[df["method"] == m].sort_values("target_frac_pct")
        off = (mi - 2.0) * w
        for ax, cm, cs in (
            (axes[0], "assd_mean_mm", "assd_std_mm"),
            (axes[1], "hidden_assd_mean_mm", "hidden_assd_std_mm"),
        ):
            ym = sub[cm].to_numpy()
            ys = sub[cs].to_numpy()
            ylo = np.minimum(ys, ym)
            yhi = ys
            ax.bar(x + off, ym, width=w, yerr=[ylo, yhi], capsize=1.4, color=col, label=lbl,
                   edgecolor="#1f2937", linewidth=0.35, error_kw={"elinewidth": 0.75, "ecolor": "#374151"})
        yd = sub["dice_mean"].to_numpy()
        yds = sub["dice_std"].to_numpy()
        axes[2].bar(x + off, yd, width=w, yerr=[np.minimum(yds, yd), np.minimum(yds, 1.0 - yd)], capsize=1.4,
                    color=col, label=lbl, edgecolor="#1f2937", linewidth=0.35, error_kw={"elinewidth": 0.75, "ecolor": "#374151"})

    for ax, yl, tt in (
        (axes[0], "Overall ASSD (mm)", "Overall Surface Distance (Lower Better)"),
        (axes[1], "Hidden-Surface ASSD (mm)", "Unobserved Surface Distance (Lower Better)"),
        (axes[2], "3D Dice Overlap Score", "Volumetric Overlap (Higher Better)"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels([f"{f}%" for f in fracs])
        ax.set_xlabel("Observed Kidney Surface Area (%)")
        ax.set_ylabel(yl)
        ax.set_title(tt, fontsize=9.8)
        ax.grid(True, axis="y", alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylim(0, 48)
    axes[1].set_ylim(0, 48)
    for ax in (axes[0], axes[1]):
        ax.text(0.98, 0.96, "Note: upper error bars clipped\n(same_template std ≈ 125 mm, outlier s0048)",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.7, color="#4b5563",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#d1d5db", alpha=0.9))
    axes[2].set_ylim(0, 1.0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=True, facecolor="white", edgecolor="#d1d5db", fontsize=8.0, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Right-Kidney Reconstruction Across Observed Surface Fractions (Full TotalSegmentator v2.0.1)", fontsize=11.6, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_both(fig, "fig_reconstruction_bars")


def make_fig4_nbv() -> None:
    df = pd.read_csv(TABLES_DIR / "nbv_results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.3))
    styles = [
        ("proposed_nbv", "Proposed Dynamic NBV", "#0f766e", "o", "-"),
        ("fixed_sweep", "Fixed Clinical Sweep", "#1d4ed8", "s", "--"),
        ("random_valid", "Random Valid Poses (5 seeds)", "#b45309", "^", ":"),
    ]
    for strat, label, color, mk, ls in styles:
        sub = df[df["strategy"] == strat].sort_values("view")
        if sub.empty:
            continue
        x = sub["view"].to_numpy()
        for ax, col_m, col_s in (
            (axes[0], "assd_mean_mm", "assd_std_mm"),
            (axes[1], "hidden_assd_mean_mm", "hidden_assd_std_mm"),
            (axes[2], "coverage_mean_pct", "coverage_std_pct"),
        ):
            y = sub[col_m].to_numpy()
            s = sub[col_s].fillna(0).to_numpy()
            ax.plot(x, y, label=label, color=color, marker=mk, linestyle=ls, linewidth=2.0, markersize=5)
            ax.fill_between(x, np.maximum(0.0, y - s), y + s, color=color, alpha=0.13)

    axes[0].axhline(3.0, color="#991b1b", linestyle="-.", linewidth=1.0, label="Target: 3.0 mm")
    for ax, yl, tt in (
        (axes[0], "Overall ASSD (mm)", "Overall Surface Distance vs. Views"),
        (axes[1], "Hidden-Surface ASSD (mm)", "Unobserved Surface Distance vs. Views"),
        (axes[2], "Cumulative Observed Surface (%)", "Cumulative Kidney Coverage vs. Views"),
    ):
        ax.set_xlabel("Number of Ultrasound Views")
        ax.set_ylabel(yl)
        ax.set_title(tt, fontsize=9.8)
        ax.set_xticks(range(0, int(df["view"].max()) + 1))
        ax.grid(True, axis="y", alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=True, facecolor="white", edgecolor="#d1d5db", fontsize=8.3, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Closed-Loop Next-Best-View Comparison (Full TotalSegmentator v2.0.1 Test Set)", fontsize=11.6, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_both(fig, "fig4_nbv_assd_vs_views")


def _plot_mesh(ax, verts, faces, colors_face=None, single_color="#d1d5db", alpha=1.0, obs=None, lim=None):
    poly = Poly3DCollection(verts[faces], linewidths=0.04, edgecolors="#374151" if colors_face is None else "none", alpha=alpha)
    if colors_face is not None:
        poly.set_facecolors(colors_face)
    else:
        poly.set_facecolor(single_color)
    ax.add_collection3d(poly)
    if obs is not None and len(obs) > 0:
        ax.scatter(obs[:, 0], obs[:, 1], obs[:, 2], s=3, c="#0284c7", alpha=0.75, depthshade=False)
    if lim is not None:
        cx, cy, cz, r = lim
        ax.set_xlim(cx - r, cx + r)
        ax.set_ylim(cy - r, cy + r)
        ax.set_zlim(cz - r, cz + r)
    ax.view_init(elev=18, azim=-55)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_box_aspect([1, 1, 1])


def make_fig5_qualitative() -> None:
    z = np.load(CACHE_DIR / "step5_qualitative.npz")
    meta = json.loads((CACHE_DIR / "step5_meta.json").read_text(encoding="utf-8"))
    labels = [("best", "Best Case"), ("median", "Median Case"), ("worst", "Worst Case")]
    vmax = 12.0
    cmap = plt.cm.viridis

    fig = plt.figure(figsize=(10.5, 9.2))
    gs = fig.add_gridspec(3, 3, left=0.07, right=0.88, top=0.90, bottom=0.05, wspace=0.04, hspace=0.14)
    col_titles = [
        "Ground Truth Right Kidney\n(with 30% Simulated Points)",
        "SAMe Stretched Template\n(No Ultrasound Observations)",
        "Proposed Shape-Prior Fit\n(Colored by Surface Error, mm)",
    ]
    for ri, (key, ltxt) in enumerate(labels):
        sid = str(z[f"{key}_sid"][0])
        gt_v, gt_f = z[f"{key}_gt_v"], z[f"{key}_gt_f"]
        same_v, same_f = z[f"{key}_same_v"], z[f"{key}_same_f"]
        prop_v, prop_f = z[f"{key}_prop_v"], z[f"{key}_prop_f"]
        obs_l = z[f"{key}_obs_l"]

        all_pts = np.vstack([gt_v, same_v, prop_v])
        c = gt_v.mean(0)
        r = max(float(np.max(np.abs(all_pts - c))), 4.5) * 1.05
        lim = (c[0], c[1], c[2], r)
        gt_tree = cKDTree(gt_v)
        d_same = gt_tree.query(same_v[same_f].mean(axis=1), k=1)[0] * 10.0
        d_prop = gt_tree.query(prop_v[prop_f].mean(axis=1), k=1)[0] * 10.0

        a0 = fig.add_subplot(gs[ri, 0], projection="3d")
        _plot_mesh(a0, gt_v, gt_f, single_color="#d1d5db", alpha=0.85, obs=obs_l, lim=lim)
        pk = meta["qualitative_picks"][key]
        a0.text2D(-0.10, 0.5, f"{ltxt} ({sid})\nASSD = {pk['assd_mm_30pct']:.2f} mm\nHidden = {pk['hidden_assd_mm_30pct']:.2f} mm",
                  transform=a0.transAxes, rotation=90, va="center", ha="center", fontsize=8.3, fontweight="bold", color="#111827")
        a1 = fig.add_subplot(gs[ri, 1], projection="3d")
        _plot_mesh(a1, same_v, same_f, colors_face=cmap(np.clip(d_same / vmax, 0, 1)), lim=lim)
        a2 = fig.add_subplot(gs[ri, 2], projection="3d")
        _plot_mesh(a2, prop_v, prop_f, colors_face=cmap(np.clip(d_prop / vmax, 0, 1)), lim=lim)
        if ri == 0:
            for ax, ct in zip((a0, a1, a2), col_titles):
                ax.set_title(ct, fontsize=9.6, fontweight="bold", pad=6)

    cax = fig.add_axes([0.90, 0.22, 0.022, 0.54])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=vmax))
    sm.set_array([])
    fig.colorbar(sm, cax=cax).set_label("Distance to Ground-Truth Kidney Surface (mm)", fontsize=9.5)
    fig.suptitle("Qualitative Right-Kidney Reconstruction at 30% Observed Surface Area (Full v2.0.1)", fontsize=12.0, fontweight="bold", y=0.96)
    save_both(fig, "fig5_qualitative_kidneys")


def make_fig6_visibility() -> None:
    df = pd.read_csv(TABLES_DIR / "visibility_per_organ.csv").sort_values("surface_seen_mean_pct")
    organs = [o.upper() if o == "ivc" else o.replace("_", " ").title() for o in df["organ"]]
    y = np.arange(len(organs))
    h = 0.37
    sm, ss = df["surface_seen_mean_pct"].to_numpy(), df["surface_seen_std_pct"].fillna(0).to_numpy()
    bm, bs = df["rays_blocked_mean_pct"].to_numpy(), df["rays_blocked_std_pct"].fillna(0).to_numpy()
    slo, shi = np.minimum(ss, sm), np.minimum(ss, 100.0 - sm)
    blo, bhi = np.minimum(bs, bm), np.minimum(bs, 100.0 - bm)

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.barh(y + h / 2, sm, height=h, xerr=[slo, shi], capsize=2.3, error_kw={"elinewidth": 1.0, "ecolor": "#374151"}, color="#0f766e", label="Visible Organ Surface Area (%) — First-Hit Front Faces Only")
    ax.barh(y - h / 2, bm, height=h, xerr=[blo, bhi], capsize=2.3, error_kw={"elinewidth": 1.0, "ecolor": "#374151"}, color="#b91c1c", alpha=0.85, label="Organ-Aimed Rays Blocked by Bone or Air (%)")
    for i, (m1, h1, m2, h2) in enumerate(zip(sm, shi, bm, bhi)):
        ax.text(min(m1 + h1 + 1.4, 101.5), i + h / 2, f"{m1:.1f}%", va="center", fontsize=7.6, color="#0f766e", fontweight="bold")
        ax.text(min(m2 + h2 + 1.4, 101.5), i - h / 2, f"{m2:.1f}%", va="center", fontsize=7.6, color="#991b1b")
    ax.set_yticks(y); ax.set_yticklabels(organs)
    ax.set_xlabel("Percentage (%)"); ax.set_xlim(0, 112)
    ax.set_title("Corrected Single-Window Ultrasound Visibility Across All 11 Organs\n(Full TotalSegmentator v2.0.1 Test Set; Bone and Air Occlusion, Max Depth 15 cm)")
    ax.grid(True, axis="x", alpha=0.8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#d1d5db", fontsize=8.4, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    save_both(fig, "fig6_visibility_per_organ")


def make_fig_feedback_loop() -> None:
    df = pd.read_csv(TABLES_DIR / "feedback_loop_rk.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    x = df["touch"].to_numpy()
    y = df["err_mean_mm"].to_numpy()
    s = df["err_std_mm"].fillna(0).to_numpy()
    ax.plot(x, df["prior_static_mean_mm"].to_numpy(), linestyle="--", color="#6b7280", linewidth=1.6, label="Static SAMe Prior (No Updates)")
    ax.plot(x, y, marker="o", color="#0f766e", linewidth=2.2, label="Online Bayesian Update (Mean ± 1 Std)")
    ax.fill_between(x, np.maximum(0.0, y - s), y + s, color="#0f766e", alpha=0.16)
    ax.set_xlabel("Number of Ultrasound Probe Touches")
    ax.set_ylabel("Right-Kidney Centroid Error (mm)")
    ax.set_title("Right-Kidney Online Feedback Loop (Full TotalSegmentator v2.0.1 Test Set)")
    ax.set_xticks(x); ax.grid(True, axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#d1d5db", fontsize=8.4)
    save_both(fig, "fig_feedback_loop_rk")


def main() -> None:
    print("Generating full-v2.0.1 publication-quality figures...")
    make_fig1_pipeline()
    if (TABLES_DIR / "visibility_per_organ.csv").exists():
        make_fig6_visibility()
    if (TABLES_DIR / "feedback_loop_rk.csv").exists():
        make_fig_feedback_loop()
    if (TABLES_DIR / "reconstruction_results.csv").exists():
        make_fig_recon_bars()
        make_fig5_qualitative()
    if (TABLES_DIR / "nbv_results.csv").exists():
        make_fig4_nbv()
    print("Done.")


if __name__ == "__main__":
    main()
