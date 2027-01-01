"""Step 7: Generate publication-quality figures (vector PDF + 300 DPI PNG).

Produces:
  1. fig1_pipeline_overview.{pdf,png}     - SAMe prior -> simulated view -> shape update -> next view
  2. fig4_nbv_assd_vs_views.{pdf,png}     - ASSD (mm) vs number of views (mean +/- std band)
  3. fig5_qualitative_kidneys.{pdf,png}   - Best, median, worst test kidneys colored by surface error
  4. fig6_visibility_per_organ.{pdf,png}  - Corrected per-organ visible surface (%) and rays blocked (%)
  5. fig_feedback_loop_rk.{pdf,png}       - Right-kidney Eq. (28) online feedback loop (mean +/- std)
  6. fig_reconstruction_bars.{pdf,png}    - Reconstruction ASSD/Dice across 10/30/50% surface seen

No shorthand in labels or captions; clear units on every axis.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

OUT_DIR = Path(__file__).resolve().parents[1]
TABLES_DIR = OUT_DIR / "tables"
CACHE_DIR = OUT_DIR / "cache"
FIG_DIR = OUT_DIR / "figures"

# Clean light publication theme
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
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
    fig, ax = plt.subplots(figsize=(10.5, 3.3))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.3)
    ax.axis("off")

    boxes = [
        (0.25, 1.15, 2.05, 1.35, "#f3f4f6", "#1f2937",
         "1. Skeleton-Conditioned\nSAMe Prior",
         "Body skeleton (10-D features)\n→ initial position, orientation,\nand scale prior (zero views)"),
        (2.85, 1.15, 2.05, 1.35, "#e0f2fe", "#0369a1",
         "2. Realistic Partial\nUltrasound View",
         "Convex footprint (≤ 15 cm),\nbone and air shadow dropout,\nnoise (σ = 1.5 mm), pose error"),
        (5.45, 1.15, 2.05, 1.35, "#dcfce7", "#15803d",
         "3. Statistical Shape\nModel MAP Update",
         "Joint pose + scale + shape fit\nwith SAMe & Gaussian priors\n+ per-vertex uncertainty (mm)"),
        (8.05, 1.15, 2.20, 1.35, "#fef3c7", "#b45309",
         "4. Uncertainty-Driven\nNext Best View",
         "Score unvisited clinical skin\nwindows (subcostal, intercostal,\nflank) by expected variance drop"),
    ]

    for x, y, w, h, fc, ec, title, body in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                               facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.36, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color="#111827")
        ax.text(x + w / 2, y + 0.42, body, ha="center", va="center",
                fontsize=6.9, color="#374151", linespacing=1.35)

    # Forward arrows
    for x0, x1 in ((2.36, 2.79), (4.96, 5.39), (7.56, 7.99)):
        arr = FancyArrowPatch((x0, 1.82), (x1, 1.82), arrowstyle="-|>,head_length=6,head_width=4",
                              color="#111827", linewidth=1.6)
        ax.add_patch(arr)

    # Closed-loop feedback arrow from box 4 back to box 2
    loop_y = 0.55
    ax.plot([9.15, 9.15, 3.875, 3.875], [1.09, loop_y, loop_y, 1.09], color="#4b5563", linewidth=1.5, linestyle="--")
    arr_up = FancyArrowPatch((3.875, 0.72), (3.875, 1.09), arrowstyle="-|>,head_length=6,head_width=4",
                             color="#4b5563", linewidth=1.5)
    ax.add_patch(arr_up)
    ax.text(6.51, loop_y - 0.16, "Closed loop: repeat up to 8 ultrasound views, accumulating partial surface observations",
            ha="center", va="top", fontsize=8.0, style="italic", color="#374151")

    ax.text(5.25, 2.93, "Closed-Loop Right-Kidney Shape Reconstruction Pipeline",
            ha="center", va="center", fontsize=12.0, fontweight="bold", color="#111827")
    save_both(fig, "fig1_pipeline_overview")


def make_fig4_nbv() -> None:
    df = pd.read_csv(TABLES_DIR / "nbv_results.csv")
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    styles = [
        ("proposed_nbv", "Proposed Next-Best-View (uncertainty-guided)", "#0f766e", "o", "-"),
        ("fixed_sweep", "Fixed Clinical Sweep (subcostal to flank)", "#1d4ed8", "s", "--"),
        ("random_valid", "Random Valid Clinical Poses (mean of 5 seeds)", "#b45309", "^", ":"),
    ]
    for strat, label, color, mk, ls in styles:
        sub = df[df["strategy"] == strat].sort_values("view")
        if sub.empty:
            continue
        x = sub["view"].to_numpy()
        y = sub["assd_mean_mm"].to_numpy()
        s = sub["assd_std_mm"].fillna(0).to_numpy()
        ax.plot(x, y, label=label, color=color, marker=mk, linestyle=ls, linewidth=2.1, markersize=6)
        ax.fill_between(x, np.maximum(0.0, y - s), y + s, color=color, alpha=0.14)

    ax.axhline(3.0, color="#991b1b", linestyle="-.", linewidth=1.1, label="Target threshold: Average Symmetric Surface Distance = 3.0 mm")
    ax.set_xlabel("Number of Ultrasound Views (0 = SAMe Skeleton-Conditioned Prior Only)")
    ax.set_ylabel("Average Symmetric Surface Distance (mm)")
    ax.set_title("Right-Kidney Reconstruction Error vs. Number of Ultrasound Views")
    ax.set_xticks(range(0, int(df["view"].max()) + 1))
    ax.grid(True, axis="y", linestyle="-", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#d1d5db", fontsize=8.3, loc="upper right")
    save_both(fig, "fig4_nbv_assd_vs_views")


def _plot_mesh(ax, verts, faces, colors_face=None, single_color="#9ca3af", alpha=1.0, elev=18, azim=-55, obs=None, lim=None):
    tris = verts[faces]
    poly = Poly3DCollection(tris, linewidths=0.05, edgecolors="#374151" if colors_face is None else "none", alpha=alpha)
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
    ax.view_init(elev=elev, azim=azim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_box_aspect([1, 1, 1])


def make_fig5_qualitative() -> None:
    z = np.load(CACHE_DIR / "step5_qualitative.npz")
    meta = json.loads((CACHE_DIR / "step5_meta.json").read_text(encoding="utf-8"))
    labels = [("best", "Best Case"), ("median", "Median Case"), ("worst", "Worst Case")]

    # Determine shared error color scale (0 to 12 mm capped cleanly at 95th percentile)
    vmax = 12.0
    cmap = plt.cm.viridis

    fig = plt.figure(figsize=(10.5, 9.2))
    gs = fig.add_gridspec(3, 3, left=0.06, right=0.88, top=0.90, bottom=0.05, wspace=0.04, hspace=0.14)
    col_titles = [
        "Ground Truth Right Kidney\n(with 30% Simulated Points)",
        "SAMe Stretched Template\n(No Ultrasound Observations)",
        "Proposed Reconstruction\n(Colored by Surface Error, mm)",
    ]

    for row_i, (key, label_txt) in enumerate(labels):
        sid = str(z[f"{key}_sid"][0])
        gt_v, gt_f = z[f"{key}_gt_v"], z[f"{key}_gt_f"]
        same_v, same_f = z[f"{key}_same_v"], z[f"{key}_same_f"]
        prop_v, prop_f = z[f"{key}_prop_v"], z[f"{key}_prop_f"]
        obs_l = z[f"{key}_obs_l"]

        # Shared bounding cube centered on ground truth
        all_pts = np.vstack([gt_v, same_v, prop_v])
        c = gt_v.mean(axis=0)
        r = max(float(np.max(np.abs(all_pts - c))), 4.5) * 1.05
        lim = (c[0], c[1], c[2], r)

        # Face surface error to ground truth (mm)
        gt_tree = cKDTree(gt_v)
        same_fc = same_v[same_f].mean(axis=1)
        d_same_mm, _ = gt_tree.query(same_fc, k=1)
        d_same_mm *= 10.0

        prop_fc = prop_v[prop_f].mean(axis=1)
        d_prop_mm, _ = gt_tree.query(prop_fc, k=1)
        d_prop_mm *= 10.0

        same_colors = cmap(np.clip(d_same_mm / vmax, 0, 1))
        prop_colors = cmap(np.clip(d_prop_mm / vmax, 0, 1))

        ax0 = fig.add_subplot(gs[row_i, 0], projection="3d")
        _plot_mesh(ax0, gt_v, gt_f, single_color="#d1d5db", alpha=0.85, obs=obs_l, lim=lim)
        ax0.text2D(-0.08, 0.5, f"{label_txt}\n({sid})\nASSD = {meta['qualitative_picks'][key]['assd_mm_30pct']:.2f} mm",
                   transform=ax0.transAxes, rotation=90, va="center", ha="center",
                   fontsize=8.8, fontweight="bold", color="#111827")

        ax1 = fig.add_subplot(gs[row_i, 1], projection="3d")
        _plot_mesh(ax1, same_v, same_f, colors_face=same_colors, lim=lim)

        ax2 = fig.add_subplot(gs[row_i, 2], projection="3d")
        _plot_mesh(ax2, prop_v, prop_f, colors_face=prop_colors, lim=lim)

        if row_i == 0:
            for ax, ct in zip((ax0, ax1, ax2), col_titles):
                ax.set_title(ct, fontsize=9.8, fontweight="bold", pad=6)

    cax = fig.add_axes([0.90, 0.22, 0.022, 0.54])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=vmax))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("Distance to Ground-Truth Kidney Surface (mm)", fontsize=9.5)

    fig.suptitle("Qualitative Right-Kidney Reconstruction at 30% Observed Surface Area",
                 fontsize=12.5, fontweight="bold", y=0.96)
    save_both(fig, "fig5_qualitative_kidneys")


def make_fig6_visibility() -> None:
    df = pd.read_csv(TABLES_DIR / "visibility_per_organ.csv").sort_values("surface_seen_mean_pct")
    organs = [o.upper() if o == "ivc" else o.replace("_", " ").title() for o in df["organ"]]
    y = np.arange(len(organs))
    h = 0.37

    seen_mean = df["surface_seen_mean_pct"].to_numpy()
    seen_std = df["surface_seen_std_pct"].fillna(0).to_numpy()
    blk_mean = df["rays_blocked_mean_pct"].to_numpy()
    blk_std = df["rays_blocked_std_pct"].fillna(0).to_numpy()
    # Clip visual error bars to physical [0, 100]% bounds
    seen_lo = np.minimum(seen_std, seen_mean)
    seen_hi = np.minimum(seen_std, 100.0 - seen_mean)
    blk_lo = np.minimum(blk_std, blk_mean)
    blk_hi = np.minimum(blk_std, 100.0 - blk_mean)

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.barh(y + h / 2, seen_mean, height=h, xerr=[seen_lo, seen_hi], capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#374151"},
            color="#0f766e", label="Visible Organ Surface Area (%) — First-Hit Front Faces Only")
    ax.barh(y - h / 2, blk_mean, height=h, xerr=[blk_lo, blk_hi], capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#374151"},
            color="#b91c1c", alpha=0.85, label="Organ-Aimed Rays Blocked by Bone or Air (%)")

    for i, (sm, sh, bm, bh) in enumerate(zip(seen_mean, seen_hi, blk_mean, blk_hi)):
        ax.text(min(sm + sh + 1.4, 101.2), i + h / 2, f"{sm:.1f}%", va="center", fontsize=7.6, color="#0f766e", fontweight="bold")
        ax.text(min(bm + bh + 1.4, 101.2), i - h / 2, f"{bm:.1f}%", va="center", fontsize=7.6, color="#991b1b")

    ax.set_yticks(y)
    ax.set_yticklabels(organs)
    ax.set_xlabel("Percentage (%)")
    ax.set_xlim(0, 112)
    ax.set_title("Corrected Single-Window Ultrasound Visibility Across All 11 Organs\n(TotalSegmentator Test Set; Bone and Air Occlusion, Maximum Depth 15 cm)")
    ax.grid(True, axis="x", linestyle="-", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#d1d5db", fontsize=8.4,
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    save_both(fig, "fig6_visibility_per_organ")


def make_fig_feedback_loop() -> None:
    df = pd.read_csv(TABLES_DIR / "feedback_loop_rk.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    x = df["touch"].to_numpy()
    y = df["err_mean_mm"].to_numpy()
    s = df["err_std_mm"].fillna(0).to_numpy()
    y0 = df["prior_static_mean_mm"].to_numpy()

    ax.plot(x, y0, linestyle="--", color="#6b7280", linewidth=1.6, label="Static SAMe Prior (No Updates)")
    ax.plot(x, y, marker="o", color="#0f766e", linewidth=2.2, label="Online Bayesian Update (Mean ± 1 Std)")
    ax.fill_between(x, np.maximum(0.0, y - s), y + s, color="#0f766e", alpha=0.16)

    ax.set_xlabel("Number of Ultrasound Probe Touches")
    ax.set_ylabel("Right-Kidney Centroid Error (mm)")
    ax.set_title("Right-Kidney Online Feedback Loop Across All Test Subjects\n(Realistic Noisy Partial-Surface Observations with Bone/Air Shadows)")
    ax.set_xticks(x)
    ax.grid(True, axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#d1d5db", fontsize=8.5)
    save_both(fig, "fig_feedback_loop_rk")


def make_fig_recon_bars() -> None:
    df = pd.read_csv(TABLES_DIR / "reconstruction_results.csv")
    fracs = sorted(df["target_frac_pct"].unique())
    methods = [
        ("same_template", "SAMe Template (No Observations)", "#9ca3af"),
        ("template_icp", "Template + Rigid ICP", "#60a5fa"),
        ("ssm_no_prior", "Shape Model (No SAMe Prior)", "#f59e0b"),
        ("proposed_map", "Proposed Shape Model + SAMe Prior", "#0f766e"),
    ]
    x = np.arange(len(fracs))
    w = 0.19

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3))
    for mi, (m, lbl, col) in enumerate(methods):
        sub = df[df["method"] == m].sort_values("target_frac_pct")
        off = (mi - 1.5) * w
        ax1.bar(x + off, sub["assd_mean_mm"], width=w, yerr=sub["assd_std_mm"], capsize=2,
                color=col, label=lbl, edgecolor="#1f2937", linewidth=0.4)
        ax2.bar(x + off, sub["dice_mean"], width=w, yerr=sub["dice_std"], capsize=2,
                color=col, label=lbl, edgecolor="#1f2937", linewidth=0.4)

    for ax, ylabel, title in (
        (ax1, "Average Symmetric Surface Distance (mm)", "Surface Distance Error (Lower Is Better)"),
        (ax2, "3D Dice Overlap Score", "Volumetric Overlap (Higher Is Better)"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels([f"{f}% Surface Seen" for f in fracs])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax2.set_ylim(0, 1.0)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True,
               facecolor="white", edgecolor="#d1d5db", fontsize=8.5, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Right-Kidney Full-Shape Reconstruction Across Observed Surface Fractions",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_both(fig, "fig_reconstruction_bars")


def main() -> None:
    print("Generating publication-quality figures...")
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
    print("All figures generated in", FIG_DIR)


if __name__ == "__main__":
    main()
