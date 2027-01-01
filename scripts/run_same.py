"""End-to-end SAMe Path B Prototype CLI: complaint -> CSG -> ARI -> ATI -> ζ_k (+ Bayesian Update)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from same_proto.ari.geometry import decompose_organ_instance, voxel_support_iou
from same_proto.ari.prior import fit_organ_prior, instantiate_organ
from same_proto.ari.totalsegmentator import load_totalseg_cache
from same_proto.ati.contact import compute_control_state
from same_proto.csg.grounder import ClinicalSemanticsGrounder
from same_proto.csg.index import SemanticFaissIndex
from same_proto.csg.ontology import AnatomyOntology
from same_proto.schemas import CORE_ORGANS
from same_proto.update.bayesian import OnlineBayesianUpdater, simulate_us_observation


def _split_totalseg_subjects(subjects: list[dict], train_frac: float = 0.65) -> tuple[list[dict], list[dict]]:
    n_tr = max(4, int(len(subjects) * train_frac))
    return subjects[:n_tr], subjects[n_tr:]


def run_ari_benchmark(subjects: list[dict]) -> dict:
    """Table-1b-style benchmark on REAL TotalSegmentator CT organs (disjoint patient train/test)."""
    train_subj, test_subj = _split_totalseg_subjects(subjects, train_frac=0.65)

    res = {}
    priors = {}
    for org in CORE_ORGANS:
        n_tr_org = sum(1 for s in train_subj if org in s["organs_world"])
        n_te_org = sum(1 for s in test_subj if org in s["organs_world"])
        if n_tr_org >= 6 and n_te_org >= 2:
            priors[org] = fit_organ_prior(org, train_subj, ref_subject_idx=0, ridge_alpha=1.0)

    if not priors:
        raise RuntimeError("No organs had enough real TotalSegmentator train/test subjects.")

    # Measure online CPU inference latency matching SAMe Table 1 / p. 8
    ref_org = "liver" if "liver" in priors else next(iter(priors.keys()))
    s0 = next(s for s in test_subj if ref_org in s["organs_world"])
    t0 = time.perf_counter()
    _ = instantiate_organ(priors[ref_org], s0["acs"], s0["joints_world"], mode="same_linear")
    single_infer_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    for org in priors:
        _ = instantiate_organ(priors[org], s0["acs"], s0["joints_world"], mode="same_linear")
    all_infer_ms = (time.perf_counter() - t1) * 1000.0

    for mode in ("template_mean", "same_linear"):
        errs_all, errs_xyz, sc_errs, ious = [], [], [], []
        per_organ = {}
        for org, prior in priors.items():
            o_errs, o_sc, o_iou = [], [], []
            org_tests = [s for s in test_subj if org in s["organs_world"]]
            for s in org_tests:
                inst = instantiate_organ(prior, s["acs"], s["joints_world"], mode=mode)
                gt_w, gt_f = s["organs_world"][org]
                gt_l = s["acs"].world_to_local(gt_w)
                pred_l = inst.vertices_local
                diff_mm = np.abs(pred_l.mean(axis=0) - gt_l.mean(axis=0)) * 10.0
                errs_xyz.append(diff_mm)
                e = float(np.linalg.norm(diff_mm))
                errs_all.append(e)
                o_errs.append(e)
                _, _, gt_ls, _ = decompose_organ_instance(gt_l, prior.template_vertices_local)
                sc_gt = np.exp(gt_ls)
                sc_e = float(np.mean(np.abs(inst.scale_hat - sc_gt) / np.maximum(sc_gt, 1e-6)) * 100.0)
                sc_errs.append(sc_e)
                o_sc.append(sc_e)
                iou = voxel_support_iou(pred_l, inst.faces, gt_l, gt_f, pitch=1.3)
                ious.append(iou)
                o_iou.append(iou)
            per_organ[org] = {
                "n_train": prior.n_train_raw,
                "n_kept": prior.n_train_kept,
                "n_test": len(org_tests),
                "centroid_mm": round(float(np.mean(o_errs)), 2),
                "scale_pct": round(float(np.mean(o_sc)), 2),
                "iou": round(float(np.mean(o_iou)), 3),
            }
        xyz_mean = np.mean(errs_xyz, axis=0)
        res[mode] = {
            "overall_centroid_err_mm": round(float(np.mean(errs_all)), 2),
            "x_mm": round(float(xyz_mean[0]), 2),
            "y_mm": round(float(xyz_mean[1]), 2),
            "z_mm": round(float(xyz_mean[2]), 2),
            "scale_err_pct": round(float(np.mean(sc_errs)), 2),
            "support_iou_mean": round(float(np.mean(ious)), 3),
            "n_organs_evaluated": len(priors),
            "n_total_test_pairs": len(errs_all),
            "per_organ": per_organ,
        }

    res["cpu_inference_ms"] = {
        f"{ref_org}_only": round(single_infer_ms, 3),
        f"all_{len(priors)}_organs": round(all_infer_ms, 3),
    }
    res["data_source"] = "TotalSegmentator v2.0.1 real human CTs (Zenodo 10.5281/zenodo.10047263, CC BY 4.0)"
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Run paper-faithful SAMe prototype (MedCaseReasoning CSG -> ARI -> ATI).")
    parser.add_argument(
        "--query",
        type=str,
        default="Right upper quadrant abdominal pain with jaundice, fever, and dark urine",
        help="Free-text clinical complaint.",
    )
    parser.add_argument("--min-sim", type=float, default=0.72, help="OOD similarity threshold for CSG abstention (0=off).")
    parser.add_argument("--simulate-updates", type=int, default=0, help="Optional Eq.(28) extension steps (0=strict paper SAMe).")
    parser.add_argument("--benchmark", action="store_true", help="Run Table-1b-style 11-organ ARI benchmark.")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to save output JSON.")
    args = parser.parse_args()

    csg_dir = ROOT / "data" / "processed" / "csg"
    if not (csg_dir / "faiss_index" / "same_db.faiss").exists():
        print("ERROR: CSG index not built yet. Run `python scripts/build_csg.py` first.")
        return 1

    t_start = time.perf_counter()
    # Stage 1: CSG (Stanford MedCaseReasoning + Uberon + Faiss)
    ontology = AnatomyOntology.load(csg_dir / "ontology.json")
    faiss_idx = SemanticFaissIndex.load(csg_dir / "faiss_index")
    grounder = ClinicalSemanticsGrounder(faiss_idx, ontology, top_k=15, min_sim_threshold=args.min_sim)
    t_csg = time.perf_counter()
    csg_out = grounder.ground(args.query, max_rois=5, mode="rag")
    csg_ms = (time.perf_counter() - t_csg) * 1000.0

    if csg_out.organ == "out_of_scope":
        print("=" * 72)
        print("SAMe Prototype (MedCaseReasoning CSG) — Out-of-Scope Query")
        print("=" * 72)
        print(f"Query (c):   {args.query}")
        print(f"[CSG] Status: ABSTAINED ({csg_out.notes})")
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({"csg": csg_out.to_dict()}, indent=2), encoding="utf-8")
        return 0

    # Stage 2: ARI (REAL TotalSegmentator v2.0.1 human CTs -> Marching Cubes -> ACS -> OLS/Ridge!)
    ts_subjects = load_totalseg_cache(ROOT / "data" / "processed" / "ari_totalseg")
    train_all, test_all = _split_totalseg_subjects(ts_subjects, train_frac=0.65)
    # Pick a held-out real patient who has the grounded target organ (+ skin mesh preferred)
    org_test_candidates = [s for s in test_all if csg_out.organ in s["organs_world"]]
    if not org_test_candidates:
        org_test_candidates = [s for s in ts_subjects if csg_out.organ in s["organs_world"]]
    with_skin = [s for s in org_test_candidates if s["skin_world"] is not None]
    test_subj = with_skin[0] if with_skin else org_test_candidates[0]
    train_subj = [s for s in train_all if s["subject_id"] != test_subj["subject_id"]]

    t_ari = time.perf_counter()
    prior = fit_organ_prior(csg_out.organ, train_subj, ref_subject_idx=0, ridge_alpha=1.0)
    t_inf0 = time.perf_counter()
    organ_inst = instantiate_organ(prior, test_subj["acs"], test_subj["joints_world"], mode="same_linear")
    ari_infer_ms = (time.perf_counter() - t_inf0) * 1000.0
    ari_total_ms = (time.perf_counter() - t_ari) * 1000.0

    # Stage 3: ATI -> explicit control-facing state ζ_k (Eq. 27) on REAL patient skin & rib cage!
    t_ati = time.perf_counter()
    if test_subj["skin_world"] is None:
        raise RuntimeError(f"Subject {test_subj['subject_id']} has no extracted skin mesh.")
    skin_w, skin_f = test_subj["skin_world"]
    zeta = compute_control_state(
        organ_inst,
        csg_out.roi_locations,
        skin_w,
        skin_f,
        skeleton_points_world=test_subj["skeleton_points_world"],
        delta_skel_cm=1.5,
        k_cand=3,
    )
    ati_ms = (time.perf_counter() - t_ati) * 1000.0

    # Stage 4 (Novel SAMe+ Extension): Online Bayesian Update loop ζ_k^+ = F(ζ_k, y) (Eq. 28)
    update_trace = []
    if args.simulate_updates > 0:
        gt_w, _ = test_subj["organs_world"][csg_out.organ]
        gt_l = test_subj["acs"].world_to_local(gt_w)
        gt_dc, _, gt_ls, _ = decompose_organ_instance(gt_l, prior.template_vertices_local)
        updater = OnlineBayesianUpdater(prior, zeta, test_subj["acs"])
        rng = np.random.default_rng(123)
        err0_mm = float(np.linalg.norm(updater.mu[:3] - gt_dc) * 10.0)
        update_trace.append({
            "step": 0,
            "event": "initial_prior",
            "centroid_err_mm": round(err0_mm, 2),
            "sigma_pos_mm": [round(float(np.sqrt(v) * 10.0), 2) for v in np.diag(updater.P[:3, :3])],
        })
        for step_i in range(1, args.simulate_updates + 1):
            obs = simulate_us_observation(gt_dc, gt_ls, rng, step_idx=step_i, dropout_prob=0.2)
            zeta, info = updater.step(obs)
            err_mm = float(np.linalg.norm(updater.mu[:3] - gt_dc) * 10.0)
            update_trace.append({
                "step": step_i,
                "event": obs.obs_type,
                "accepted": info["accepted"],
                "centroid_err_mm": round(err_mm, 2),
                "sigma_pos_mm": [round(float(np.sqrt(v) * 10.0), 2) for v in np.diag(updater.P[:3, :3])],
                "note": obs.note,
            })

    print("=" * 72)
    print("SAMe Path B Prototype — End-to-End Run")
    print("=" * 72)
    print(f"Query (c):         {args.query}")
    print(f"[CSG]  Organ (o):  {csg_out.organ} ({csg_out.organ_uberon_id})")
    print(f"[CSG]  Task  (τ):  {csg_out.task_type} (conf={csg_out.tau_confidence:.2f})")
    print(f"[CSG]  ROIs  (r):  {csg_out.roi_locations}")
    print(f"[CSG]  Secondary:  {csg_out.secondary_organs}")
    print(f"[CSG]  Top PMC evidence:")
    for hit in csg_out.retrieved_units[:3]:
        print(f"         - PMID:{hit['pmid']} sim={hit['similarity']:.3f} | dx={hit['diagnosis']} | locs={hit['locations'][:3]}")
    print(f"[ARI]  Subject:    {test_subj['subject_id']} (real TotalSegmentator CT; n_train={prior.n_train_kept}/{prior.n_train_raw})")
    print(f"[ARI]  Joints:     {organ_inst.joint_names_used} | Δc_hat(cm)={np.round(organ_inst.delta_c_hat, 2).tolist()} | scale={np.round(organ_inst.scale_hat, 3).tolist()}")
    print(f"[ATI]  Target:     {zeta.target_name} @ {np.round(zeta.target_point_world, 2).tolist()} cm")
    print(f"[ATI]  Top {len(zeta.candidates)} contact candidates (Eq. 27):")
    for cand in zeta.candidates:
        print(
            f"         #{cand.rank} q={np.round(cand.contact_point_world, 2).tolist()} cm | "
            f"s_align={cand.s_align:.3f} | d_skel={cand.d_skel_cm:.2f} cm (s_skel={cand.s_skel:.3f}) | score={cand.score:.3f}"
        )
    if update_trace:
        print("[SAMe+] Online Bayesian Update F(ζ_k, y) trace (Eq. 28):")
        for tr in update_trace:
            print(f"         step {tr['step']}: {tr['event']:<15} | err={tr['centroid_err_mm']:>6.2f} mm | σ_pos(mm)={tr['sigma_pos_mm']}")
    print(
        f"Runtime: CSG={csg_ms:.1f}ms | ARI_infer={ari_infer_ms:.2f}ms (fit+infer={ari_total_ms:.1f}ms) "
        f"| ATI={ati_ms:.1f}ms | total={((time.perf_counter()-t_start)*1000):.1f}ms"
    )

    payload = {
        "csg": csg_out.to_dict(),
        "ari": {
            "organ": organ_inst.organ,
            "query_subject_id": test_subj["subject_id"],
            "n_train_kept": prior.n_train_kept,
            "n_train_raw": prior.n_train_raw,
            "joints_used": organ_inst.joint_names_used,
            "delta_c_cm": [round(float(x), 3) for x in organ_inst.delta_c_hat],
            "scale": [round(float(x), 3) for x in organ_inst.scale_hat],
            "data_source": "TotalSegmentator v2.0.1 real human CTs (Zenodo 10.5281/zenodo.10047263, CC BY 4.0)",
        },
        "ati_zeta_k": zeta.to_summary_dict(),
        "same_plus_update_trace": update_trace,
        "runtime_ms": {
            "csg": round(csg_ms, 2),
            "ari_infer": round(ari_infer_ms, 3),
            "ati": round(ati_ms, 2),
        },
    }

    if args.benchmark:
        print("\n[Benchmark] Running real TotalSegmentator CT ARI benchmark...")
        bench = run_ari_benchmark(ts_subjects)
        payload["ari_benchmark_totalsegmentator"] = bench
        print(json.dumps(bench, indent=2))

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved output JSON -> {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
