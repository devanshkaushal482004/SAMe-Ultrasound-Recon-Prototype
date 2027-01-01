"""Stage 5 — Step 6 Per-Organ Dynamic Next-Best-View (8 Views; 12 for Liver).

Compares `proposed_nbv` vs `fixed_sweep` vs `random_valid` (5 seeds) across all 10 active organs:
  - Dynamic re-aiming around CURRENT estimated organ center after every view
  - Same observation-centroid warm start as Step 5 (`fit_organ_model`)
  - Scores each candidate by normalized expected reduction in summed per-vertex variance over
    NOT-YET-OBSERVED surface minus angular-similarity penalty to views already taken
  - Logs ASSD, hidden-surface ASSD, Dice, and cumulative coverage % vs views
  - Runs paired Wilcoxon at view 4 and final view (8, plus 12 for liver)
  - Runs equal-coverage consistency check vs Step 5 per organ
  - Produces the ONE summary table: one row per organ, ASSD at 30% seen & at 8 views (plus 12 for liver),
    proposed vs SAMe template!

Saves:
  same_extension_results/cache_mo/step6_org/{org}.csv
  same_extension_results/tables/mo_step6_nbv_results.csv
  same_extension_results/tables/mo_summary_per_organ.csv
  same_extension_results/cache_mo/mo_step6_summary.json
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mo_fit_and_windows import (
    ALL_ORGANS, CACHE_MO, EXT, TABLES,
    build_candidate_poses, compute_metrics, fit_organ_model, load_acs, load_ext_map,
    load_model, load_occ_local, load_org_local_mesh, mesh_from_theta, predict_ext_prior,
    simulate_organ_view,
)

OUT_ORG = CACHE_MO / "step6_org"
RANDOM_SEEDS = (101, 202, 303, 404, 505)
ANG_PENALTY = 0.35
SEED = 42


def max_views_for(org: str) -> int:
    return 12 if org == "liver" else 8


def _score_nbv_candidate(
    orig: np.ndarray,
    beam: np.ndarray,
    est_v: np.ndarray,
    est_pv_std: np.ndarray,
    obs_seen_mask_v: np.ndarray,
    used_beams: list[np.ndarray],
) -> float:
    # Project vertices relative to probe beam direction (proxy for expected visible unobserved region)
    to_p = orig[None, :] - est_v
    dn = np.maximum(np.linalg.norm(to_p, axis=1, keepdims=True), 1e-6)
    dir_p = to_p / dn
    align = -np.einsum("ij,j->i", dir_p, beam)  # >0 means facing probe
    in_fov = (align > 0.35) & (dn[:, 0] < 16.5) & (~obs_seen_mask_v)
    gain = float(np.sum((est_pv_std[in_fov] ** 2) * align[in_fov])) if in_fov.any() else 0.0
    if used_beams:
        max_sim = max(float(np.clip(np.dot(beam, ub), 0.0, 1.0)) for ub in used_beams)
    else:
        max_sim = 0.0
    denom = max(float(np.sum(est_pv_std**2)), 1.0)
    return (gain / denom) - ANG_PENALTY * max_sim


def _run_episode(
    org: str,
    model: dict,
    gt_m,
    bm,
    am,
    th_prior: np.ndarray,
    strategy: str,
    ep_seed: int,
    n_views: int,
) -> list[dict]:
    areas = gt_m.area_faces
    tot_area = max(float(areas.sum()), 1e-6)
    seen_mask = np.zeros(len(gt_m.faces), dtype=bool)
    obs_list = []
    used_beams: list[np.ndarray] = []
    used_names: set[str] = set()

    cur_th, cur_pv = fit_organ_model(model, np.zeros((0, 3)), th_prior, "proposed_shape_prior")
    pv0, pf0 = mesh_from_theta(model, cur_th)
    m0 = compute_metrics(pv0, pf0, gt_m, seen_mask_gt=None, seed=ep_seed)
    rows = [{"view": 0, "strategy": strategy, "seed": ep_seed, "coverage_pct": 0.0, "n_obs": 0, **m0}]

    rng = np.random.default_rng(ep_seed)
    for v_idx in range(1, n_views + 1):
        est_v, _ = mesh_from_theta(model, cur_th)
        est_c = est_v.mean(0)
        # Recompute candidate clinical poses around CURRENT estimate every view!
        cands = build_candidate_poses(org, est_c)

        if strategy == "fixed_sweep":
            chosen = cands[(v_idx - 1) % len(cands)]
        elif strategy == "random_valid":
            avail = [c for c in cands if c[0] not in used_names] or cands
            chosen = avail[int(rng.integers(0, len(avail)))]
        else:  # proposed_nbv
            # Mark estimated vertices close to any observed point as already observed
            if obs_list:
                from scipy.spatial import cKDTree
                ob_all = np.vstack(obs_list)
                dd, _ = cKDTree(ob_all).query(est_v, k=1)
                obs_v_mask = dd < 0.7
            else:
                obs_v_mask = np.zeros(len(est_v), dtype=bool)
            best_sc, chosen = -1e9, cands[0]
            for c in cands:
                sc = _score_nbv_candidate(c[1], c[2], est_v, cur_pv, obs_v_mask, used_beams)
                if sc > best_sc:
                    best_sc, chosen = sc, c

        cname, orig, beam = chosen
        used_names.add(cname)
        used_beams.append(beam)

        pts, sm = simulate_organ_view(org, gt_m, bm, am, orig, beam, seed=ep_seed + v_idx * 31, n_az=19, n_el=11, noise_mm=1.5)
        if len(pts) > 0:
            obs_list.append(pts)
            seen_mask |= sm
        obs_cat = np.vstack(obs_list) if obs_list else np.zeros((0, 3))
        if len(obs_cat) >= 6:
            cur_th, cur_pv = fit_organ_model(model, obs_cat, th_prior, "proposed_shape_prior", max_nfev=18)
        pv, pf = mesh_from_theta(model, cur_th)
        met = compute_metrics(pv, pf, gt_m, seen_mask_gt=seen_mask if seen_mask.any() else None, seed=ep_seed + v_idx)
        cov = float(100.0 * areas[seen_mask].sum() / tot_area)
        rows.append({"view": v_idx, "strategy": strategy, "seed": ep_seed, "coverage_pct": cov, "n_obs": len(obs_cat), **met})
    return rows


_W_CACHE: dict = {}


def _worker_subj(args: tuple[str, str, int]) -> list[dict]:
    org, sid, base_seed = args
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
    th_prior = predict_ext_prior(model, ext_map[sid])  # STRICT NO-CT FIREWALL!
    nv = max_views_for(org)

    out = []
    for strat in ("proposed_nbv", "fixed_sweep"):
        for r in _run_episode(org, model, gt_m, bm, am, th_prior, strat, base_seed, nv):
            r["organ"] = org; r["subject"] = sid
            out.append(r)
    for rs in RANDOM_SEEDS:
        for r in _run_episode(org, model, gt_m, bm, am, th_prior, "random_valid", base_seed + rs, nv):
            r["organ"] = org; r["subject"] = sid
            out.append(r)
    return out


def main() -> None:
    t0 = time.time()
    OUT_ORG.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    org_splits = json.loads((CACHE_MO / "mo_organ_splits.json").read_text(encoding="utf-8"))
    df_s5 = pd.read_csv(TABLES / "mo_step5_results.csv")

    nbv_rows = []
    sum_stats = {"elapsed_min": 0.0, "organs": {}}
    org_table_rows = []

    for org in ALL_ORGANS:
        nv = max_views_for(org)
        raw_p = OUT_ORG / f"{org}.csv"
        if raw_p.exists():
            print(f"[SKIP] Step 6 {org} already cached.", flush=True)
            df_o = pd.read_csv(raw_p)
        else:
            te_ids = org_splits[org]["test"]
            print(f"[Step 6] {org}: {len(te_ids)} test x {nv} views x (NBV + Fixed + 5 Random)...", flush=True)
            ot0 = time.time()
            args = [(org, s, SEED + i * 7) for i, s in enumerate(te_ids)]
            rr = []
            done = 0
            with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(_worker_subj, a) for a in args]
                for fut in concurrent.futures.as_completed(futs):
                    rr.extend(fut.result())
                    done += 1
                    if done % 5 == 0 or done == len(te_ids):
                        el = time.time() - ot0
                        eta = (el / max(done, 1)) * (len(te_ids) - done)
                        print(f"  s6 {org} {done}/{len(te_ids)} elapsed={el:.0f}s eta={eta:.0f}s", flush=True)
            df_o = pd.DataFrame(rr)
            df_o.to_csv(raw_p, index=False)

        # Average random_valid across the 5 seeds per (subject, view) for paired Wilcoxon!
        df_agg = df_o.groupby(["strategy", "subject", "view"], as_index=False)[["assd_mm", "hidden_assd_mm", "dice", "coverage_pct", "n_obs"]].mean()

        for strat in ("proposed_nbv", "fixed_sweep", "random_valid"):
            for v in range(0, nv + 1):
                sv = df_agg[(df_agg["strategy"] == strat) & (df_agg["view"] == v)]
                q1, q3 = np.percentile(sv["assd_mm"], [25, 75])
                nbv_rows.append({
                    "organ": org, "strategy": strat, "view": v, "n_test": len(sv),
                    "assd_mean_mm": float(sv["assd_mm"].mean()), "assd_std_mm": float(sv["assd_mm"].std(ddof=1)),
                    "assd_median_mm": float(sv["assd_mm"].median()), "assd_iqr_mm": float(q3 - q1),
                    "hidden_assd_mean_mm": float(sv["hidden_assd_mm"].mean()), "hidden_assd_std_mm": float(sv["hidden_assd_mm"].std(ddof=1)),
                    "hidden_assd_median_mm": float(sv["hidden_assd_mm"].median()),
                    "dice_mean": float(sv["dice"].mean()), "dice_median": float(sv["dice"].median()),
                    "coverage_mean_pct": float(sv["coverage_pct"].mean()), "coverage_std_pct": float(sv["coverage_pct"].std(ddof=1)),
                })

        # Wilcoxon at view 4 and final view (8, and 12 for liver)
        w_res = {}
        for vchk in sorted({4, 8, nv}):
            p_nb = df_agg[(df_agg["strategy"] == "proposed_nbv") & (df_agg["view"] == vchk)].sort_values("subject")
            for base in ("fixed_sweep", "random_valid"):
                p_b = df_agg[(df_agg["strategy"] == base) & (df_agg["view"] == vchk)].sort_values("subject")
                try:
                    pa = float(stats.wilcoxon(p_nb["assd_mm"], p_b["assd_mm"]).pvalue)
                    ph = float(stats.wilcoxon(p_nb["hidden_assd_mm"], p_b["hidden_assd_mm"]).pvalue)
                    pc = float(stats.wilcoxon(p_nb["coverage_pct"], p_b["coverage_pct"]).pvalue)
                except Exception:
                    pa, ph, pc = 1.0, 1.0, 1.0
                w_res[f"v{vchk}_vs_{base}"] = {"p_assd": pa, "p_hidden": ph, "p_cov": pc}

        # Consistency check at final view vs Step 5 interpolated at equal coverage
        s5_org = df_s5[(df_s5["organ"] == org) & (df_s5["method"] == "proposed_shape_prior")].sort_values("achieved_frac_mean_pct")
        xs_c = s5_org["achieved_frac_mean_pct"].to_numpy()
        ys_a = s5_org["assd_mean_mm"].to_numpy()
        nb_fin = df_agg[(df_agg["strategy"] == "proposed_nbv") & (df_agg["view"] == nv)]
        fcov = float(nb_fin["coverage_pct"].mean())
        fassd = float(nb_fin["assd_mm"].mean())
        s5_interp = float(np.interp(fcov, xs_c, ys_a))
        ratio = fassd / max(s5_interp, 1e-6)
        sum_stats["organs"][org] = {"max_views": nv, "wilcoxon": w_res, "final_cov_pct": fcov, "final_assd_mm": fassd, "step5_interp_assd_mm": s5_interp, "ratio": ratio, "gt_20pct_worse": bool(ratio > 1.20)}

        # Multi-organ summary table row: ASSD at 30% seen & at 8 views (proposed vs SAMe template)
        s5_p30 = df_s5[(df_s5["organ"] == org) & (df_s5["target_frac_pct"] == 30) & (df_s5["method"] == "proposed_shape_prior")].iloc[0]
        s5_t30 = df_s5[(df_s5["organ"] == org) & (df_s5["target_frac_pct"] == 30) & (df_s5["method"] == "same_template")].iloc[0]
        nb8 = df_agg[(df_agg["strategy"] == "proposed_nbv") & (df_agg["view"] == 8)]
        fx8 = df_agg[(df_agg["strategy"] == "fixed_sweep") & (df_agg["view"] == 8)]
        rd8 = df_agg[(df_agg["strategy"] == "random_valid") & (df_agg["view"] == 8)]
        row_t = {
            "organ": org,
            "n_test": int(s5_p30["n_test"]),
            "same_template_assd_mm": float(s5_t30["assd_mean_mm"]),
            "same_template_med_mm": float(s5_t30["assd_median_mm"]),
            "prop_30pct_assd_mm": float(s5_p30["assd_mean_mm"]),
            "prop_30pct_med_mm": float(s5_p30["assd_median_mm"]),
            "prop_30pct_hid_med_mm": float(s5_p30["hidden_assd_median_mm"]),
            "nbv_8v_assd_mm": float(nb8["assd_mm"].mean()),
            "nbv_8v_med_mm": float(nb8["assd_mm"].median()),
            "nbv_8v_cov_pct": float(nb8["coverage_pct"].mean()),
            "fixed_8v_assd_mm": float(fx8["assd_mm"].mean()),
            "random_8v_assd_mm": float(rd8["assd_mm"].mean()),
            "nbv_12v_assd_mm": fassd if nv == 12 else np.nan,
            "nbv_12v_cov_pct": fcov if nv == 12 else np.nan,
            "consistency_ratio": ratio,
        }
        org_table_rows.append(row_t)

    df_nbv = pd.DataFrame(nbv_rows)
    df_nbv.to_csv(TABLES / "mo_step6_nbv_results.csv", index=False)
    df_sum = pd.DataFrame(org_table_rows)
    df_sum.to_csv(TABLES / "mo_summary_per_organ.csv", index=False)
    sum_stats["elapsed_min"] = (time.time() - t0) / 60.0
    (CACHE_MO / "mo_step6_summary.json").write_text(json.dumps(sum_stats, indent=2), encoding="utf-8")

    print(f"\nStage 5 DONE in {sum_stats['elapsed_min']:.2f} min", flush=True)
    print(df_sum[["organ", "same_template_assd_mm", "prop_30pct_assd_mm", "nbv_8v_assd_mm", "fixed_8v_assd_mm", "random_8v_assd_mm", "consistency_ratio"]].round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
