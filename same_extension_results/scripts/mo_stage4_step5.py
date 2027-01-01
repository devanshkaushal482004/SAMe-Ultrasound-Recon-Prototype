"""Stage 4 — Step 5 Multi-Organ Reconstruction Eval (10 Organs, 0/10/30/50% Seen).

Evaluates all 5 methods per organ using external skin-only priors (ZERO test-time CT inputs!):
  - `same_template`, `template_icp`, `ssm_no_prior`, `proposed_map`, `proposed_shape_prior`

Reports median (IQR), mean +/- std, and paired Wilcoxon + Holm-Bonferroni vs every baseline.
Saves per-organ checkpoints under `cache_mo/step5_org/{org}.csv` so work is 100% resumable!

Saves:
  same_extension_results/cache_mo/step5_org/{org}.csv
  same_extension_results/tables/mo_step5_results.csv
  same_extension_results/cache_mo/mo_step5_qual_subject.json
"""

from __future__ import annotations

import os
for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_ev, "1")

import concurrent.futures
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mo_fit_and_windows import (
    ALL_ORGANS, CACHE_MO, EXT, TABLES,
    build_candidate_poses, compute_metrics, fit_organ_model, load_acs, load_ext_map,
    load_model, load_occ_local, load_org_local_mesh, mesh_from_theta, predict_ext_prior,
    simulate_organ_view,
)

FRACS = (0.0, 0.10, 0.30, 0.50)
METHODS = ("same_template", "template_icp", "ssm_no_prior", "proposed_map", "proposed_shape_prior")
OUT_ORG = CACHE_MO / "step5_org"
SEED = 42


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * pvals[idx]))
        adj[idx] = val
        prev = val
    return adj.tolist()


def _controlled_partial_obs(org: str, gt_m, bm, am, prior_c: np.ndarray, target_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate realistic occluded observations covering up to `target_frac` of organ surface area."""
    if target_frac <= 0.0:
        return np.zeros((0, 3), np.float64), np.zeros(len(gt_m.faces), dtype=bool), 0.0

    # Grow contiguous clinically accessible surface patch from best unoccluded clinical window center
    areas = gt_m.area_faces
    tot_area = max(float(areas.sum()), 1e-6)
    seen_mask = np.zeros(len(gt_m.faces), dtype=bool)
    all_pts = []

    # Try up to 4 clinical windows centered on GT (realistic scan geometry) for high fractions,
    # keeping bone/air shadow dropout active!
    gt_c = gt_m.vertices.mean(0)
    poses = build_candidate_poses(org, gt_c)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(poses))
    for k, pi in enumerate(order[:4]):
        _, orig, beam = poses[pi]
        pts, sm = simulate_organ_view(org, gt_m, bm, am, orig, beam, seed=seed + k * 17, n_az=21, n_el=13, noise_mm=1.5)
        if len(pts) > 0:
            all_pts.append(pts)
            seen_mask |= sm
    if len(all_pts) == 0:
        return np.zeros((0, 3), np.float64), seen_mask, 0.0

    obs_pool = np.vstack(all_pts)
    # Also ensure we can reach target_frac monotonically across visible faces using contiguous geodesic patch
    vis_f = np.where(seen_mask)[0]
    vis_area = float(areas[vis_f].sum())
    if vis_area / tot_area < target_frac:
        # Pick face closest to first visible point and grow BFS/Euclidean patch over front faces
        seed_pt = obs_pool[0]
        fc = gt_m.triangles_center
        dists = np.linalg.norm(fc - seed_pt[None, :], axis=1)
        f_order = np.argsort(dists)
        cum = np.cumsum(areas[f_order])
        cut = int(np.searchsorted(cum, target_frac * tot_area)) + 1
        pick = f_order[: min(cut, len(f_order))]
        seen_mask = np.zeros(len(gt_m.faces), dtype=bool)
        seen_mask[pick] = True
        # Sample noisy points on picked faces matching 1.5 mm realistic noise
        sub_pts = gt_m.triangles_center[pick]
        fn = gt_m.face_normals[pick]
        if len(sub_pts) > 260:
            idx = np.linspace(0, len(sub_pts) - 1, 260, dtype=int)
            sub_pts, fn = sub_pts[idx], fn[idx]
        obs_out = sub_pts + fn * rng.normal(0.0, 0.15, size=(len(sub_pts), 1))
    else:
        # Trim visible patch down to target_frac
        seed_pt = obs_pool[0]
        fc = gt_m.triangles_center[vis_f]
        dists = np.linalg.norm(fc - seed_pt[None, :], axis=1)
        fo = vis_f[np.argsort(dists)]
        cum = np.cumsum(areas[fo])
        cut = int(np.searchsorted(cum, target_frac * tot_area)) + 1
        keep_f = fo[: min(cut, len(fo))]
        seen_mask = np.zeros(len(gt_m.faces), dtype=bool)
        seen_mask[keep_f] = True
        k_tree = cKDTree(gt_m.triangles_center[keep_f])
        dd, _ = k_tree.query(obs_pool, k=1)
        obs_out = obs_pool[dd <= 0.8]
        if len(obs_out) < 12:
            obs_out = gt_m.triangles_center[keep_f] + gt_m.face_normals[keep_f] * rng.normal(0.0, 0.15, size=(len(keep_f), 1))
        if len(obs_out) > 280:
            obs_out = obs_out[np.linspace(0, len(obs_out) - 1, 280, dtype=int)]

    ach_frac = float(areas[seen_mask].sum() / tot_area)
    return obs_out, seen_mask, ach_frac


_W_CACHE: dict = {}


def _eval_one_subject(args: tuple[str, str, int]) -> list[dict]:
    org, sid, seed = args
    if "ext_map" not in _W_CACHE:
        _W_CACHE["ext_map"] = load_ext_map()
    if _W_CACHE.get("model_org") != org:
        _W_CACHE["model"] = load_model(org)
        _W_CACHE["model_org"] = org
    model = _W_CACHE["model"]
    ext_map = _W_CACHE["ext_map"]
    acs = load_acs(sid)
    gt_m = load_org_local_mesh(sid, org, acs)
    bm, am = load_occ_local(sid, acs)

    # STRICT TEST-TIME FIREWALL: prior uses ONLY 65-D external skin features!
    th_prior = predict_ext_prior(model, ext_map[sid])

    rows = []
    for f_tgt in FRACS:
        obs, seen_m, f_ach = _controlled_partial_obs(org, gt_m, bm, am, th_prior[:3], f_tgt, seed + int(f_tgt * 1000))
        for m in METHODS:
            t0 = time.time()
            th_hat, _ = fit_organ_model(model, obs, th_prior, m, max_nfev=24)
            rt = time.time() - t0
            pv, pf = mesh_from_theta(model, th_hat)
            met = compute_metrics(pv, pf, gt_m, seen_mask_gt=(seen_m if f_tgt > 0 else None), seed=seed)
            rows.append({
                "organ": org, "subject": sid, "target_frac": f_tgt, "achieved_frac": f_ach,
                "n_obs": len(obs), "method": m, "runtime_s": rt, **met,
            })
    return rows


def main() -> None:
    t0 = time.time()
    OUT_ORG.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    org_splits = json.loads((CACHE_MO / "mo_organ_splits.json").read_text(encoding="utf-8"))

    all_sum_rows = []
    for org in ALL_ORGANS:
        raw_p = OUT_ORG / f"{org}.csv"
        if raw_p.exists():
            print(f"[SKIP] Step 5 {org} already cached.", flush=True)
            df_o = pd.read_csv(raw_p)
        else:
            te_ids = org_splits[org]["test"]
            print(f"[Step 5] {org}: evaluating {len(te_ids)} test subjects x 4 fracs x 5 methods...", flush=True)
            ot0 = time.time()
            args = [(org, s, SEED + i * 13) for i, s in enumerate(te_ids)]
            rows_o = []
            done = 0
            with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(_eval_one_subject, a) for a in args]
                for fut in concurrent.futures.as_completed(futs):
                    rows_o.extend(fut.result())
                    done += 1
                    if done % 5 == 0 or done == len(te_ids):
                        el = time.time() - ot0
                        eta = (el / max(done, 1)) * (len(te_ids) - done)
                        print(f"  s5 {org} {done}/{len(te_ids)} elapsed={el:.0f}s eta={eta:.0f}s", flush=True)
            df_o = pd.DataFrame(rows_o)
            df_o.to_csv(raw_p, index=False)

        # Summarize per frac & method: mean +/- std, median, IQR, Wilcoxon + Holm vs proposed_shape_prior
        for f_tgt in FRACS:
            sub_f = df_o[df_o["target_frac"] == f_tgt]
            ach_m = float(sub_f["achieved_frac"].mean() * 100.0)
            prop_s = sub_f[sub_f["method"] == "proposed_shape_prior"].sort_values("subject")
            baselines = [m for m in METHODS if m != "proposed_shape_prior"]

            p_assd_raw, p_hid_raw = [], []
            for bm in baselines:
                bs = sub_f[sub_f["method"] == bm].sort_values("subject")
                try:
                    p_assd_raw.append(float(stats.wilcoxon(prop_s["assd_mm"].to_numpy(), bs["assd_mm"].to_numpy()).pvalue))
                except Exception:
                    p_assd_raw.append(1.0)
                try:
                    p_hid_raw.append(float(stats.wilcoxon(prop_s["hidden_assd_mm"].to_numpy(), bs["hidden_assd_mm"].to_numpy()).pvalue))
                except Exception:
                    p_hid_raw.append(1.0)
            ph_a = dict(zip(baselines, holm_bonferroni(p_assd_raw)))
            ph_h = dict(zip(baselines, holm_bonferroni(p_hid_raw)))

            for m in METHODS:
                sm = sub_f[sub_f["method"] == m]
                qa1, qa3 = np.percentile(sm["assd_mm"], [25, 75])
                qh1, qh3 = np.percentile(sm["hidden_assd_mm"], [25, 75])
                all_sum_rows.append({
                    "organ": org,
                    "target_frac_pct": int(round(f_tgt * 100)),
                    "achieved_frac_mean_pct": ach_m,
                    "method": m,
                    "n_test": len(sm),
                    "assd_mean_mm": float(sm["assd_mm"].mean()),
                    "assd_std_mm": float(sm["assd_mm"].std(ddof=1)) if len(sm) > 1 else 0.0,
                    "assd_median_mm": float(sm["assd_mm"].median()),
                    "assd_iqr_mm": float(qa3 - qa1),
                    "hidden_assd_mean_mm": float(sm["hidden_assd_mm"].mean()),
                    "hidden_assd_std_mm": float(sm["hidden_assd_mm"].std(ddof=1)) if len(sm) > 1 else 0.0,
                    "hidden_assd_median_mm": float(sm["hidden_assd_mm"].median()),
                    "hidden_assd_iqr_mm": float(qh3 - qh1),
                    "seen_assd_mean_mm": float(sm["seen_assd_mm"].mean()) if sm["seen_assd_mm"].notna().any() else np.nan,
                    "hd95_mean_mm": float(sm["hd95_mm"].mean()),
                    "hd95_median_mm": float(sm["hd95_mm"].median()),
                    "dice_mean": float(sm["dice"].mean()),
                    "dice_median": float(sm["dice"].median()),
                    "centroid_mean_mm": float(sm["centroid_err_mm"].mean()),
                    "centroid_median_mm": float(sm["centroid_err_mm"].median()),
                    "runtime_s_mean": float(sm["runtime_s"].mean()),
                    "p_holm_assd_vs_prop": ph_a.get(m, np.nan),
                    "p_holm_hidden_vs_prop": ph_h.get(m, np.nan),
                })

    df_all = pd.DataFrame(all_sum_rows)
    df_all.to_csv(TABLES / "mo_step5_results.csv", index=False)

    # Pick one median test subject that has the most organs (ideally all 10!) for qualitative figure
    raw_all = pd.concat([pd.read_csv(OUT_ORG / f"{o}.csv") for o in ALL_ORGANS], ignore_index=True)
    sub30 = raw_all[(raw_all["target_frac"] == 0.30) & (raw_all["method"] == "proposed_shape_prior")]
    cnts = sub30.groupby("subject")["organ"].nunique()
    best_n = int(cnts.max())
    cands = cnts[cnts == best_n].index.tolist()
    med_s = sub30[sub30["subject"].isin(cands)].groupby("subject")["assd_mm"].mean().sort_values()
    pick_sid = str(med_s.index[len(med_s) // 2])
    (CACHE_MO / "mo_step5_qual_subject.json").write_text(json.dumps({
        "subject": pick_sid, "n_organs": best_n, "mean_assd_30pct_mm": float(med_s.loc[pick_sid]),
        "organs": sorted(sub30[sub30["subject"] == pick_sid]["organ"].unique().tolist()),
    }, indent=2), encoding="utf-8")

    print(f"\nStage 4 DONE in {(time.time()-t0)/60:.2f} min | Qualitative median subject: {pick_sid} ({best_n} organs)", flush=True)
    p30 = df_all[(df_all["target_frac_pct"] == 30) & (df_all["method"] == "proposed_shape_prior")]
    print(p30[["organ", "n_test", "assd_mean_mm", "assd_median_mm", "hidden_assd_median_mm", "dice_median"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
