"""Build SAMe CSG backend from authentic open data.

Default dataset: **Stanford `zou-lab/MedCaseReasoning` (MIT License)** + **Uberon `basic.obo` (CC BY 3.0)**.
Respects Stanford's official `train` / `val` / `test` splits with zero leakage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from same_proto.csg.distill import save_units_jsonl
from same_proto.csg.grounder import ClinicalSemanticsGrounder, evaluate_csg_holdout
from same_proto.csg.index import SemanticFaissIndex
from same_proto.csg.medcase_distill import distill_medcasereasoning
from same_proto.csg.ontology import build_anatomy_ontology


def main() -> int:
    parser = argparse.ArgumentParser(description="Build SAMe CSG backend from MedCaseReasoning + Uberon.")
    parser.add_argument("--embedder", choices=["fastembed", "tfidf_svd"], default="fastembed")
    parser.add_argument("--distiller", choices=["deterministic", "llm"], default="deterministic", help="Use `llm` for SAMe's 3-stage LLM distillation + ontology constraint.")
    parser.add_argument("--llm-backend", choices=["ollama", "openai_compatible", "gemini", "anthropic"], default="ollama")
    parser.add_argument("--llm-model", type=str, default="", help="Model name (e.g. qwen2.5:3b, gemini-2.5-flash, gpt-4o-mini).")
    parser.add_argument("--llm-base-url", type=str, default="", help="Optional custom endpoint URL.")
    parser.add_argument("--max-cases", type=int, default=500, help="Max cases to run when `--distiller llm`.")
    parser.add_argument("--require-location-match", action="store_true", help="Only keep cases with subregion matches.")
    parser.add_argument("--eval-split", choices=["val", "test", "val+test"], default="test")
    parser.add_argument("--min-sim", type=float, default=0.0, help="Optional OOD cosine threshold (0=disabled).")
    args = parser.parse_args()

    raw_dir = ROOT / "data" / "raw"
    out_dir = ROOT / "data" / "processed" / "csg"
    out_dir.mkdir(parents=True, exist_ok=True)

    obo_path = raw_dir / "uberon_basic.obo"
    mcr_path = raw_dir / "medcasereasoning" / "medcasereasoning_core.csv"
    if not obo_path.exists() or not mcr_path.exists():
        print("ERROR: Missing `uberon_basic.obo` or `medcasereasoning_core.csv`.")
        return 1

    t0 = time.perf_counter()
    print("[1/4] Parsing real Uberon ontology (`uberon_basic.obo`)...")
    ontology = build_anatomy_ontology(obo_path, max_depth=2, max_children_per_organ=40)
    ontology.save(out_dir / "ontology.json")
    total_locs = sum(len(v) for v in ontology.locations_by_organ.values())
    print(
        f"      Parsed {ontology.total_uberon_terms_parsed:,} active Uberon terms -> "
        f"11 core organs, {total_locs} anatomy locations ({ontology.total_matched_uberon_locations} Uberon-ID linked) "
        f"in {time.perf_counter() - t0:.2f}s"
    )

    t1 = time.perf_counter()
    if args.distiller == "llm":
        from same_proto.csg.llm_distill import create_llm_client, distill_medcasereasoning_llm

        client = create_llm_client(args.llm_backend, model_name=args.llm_model, base_url=args.llm_base_url)
        ckpt = out_dir / f"llm_distill_checkpoint_{args.llm_backend}.jsonl"
        print(f"[2/4] Running 3-stage LLM distillation ({args.llm_backend} / {client.model_name}, max_cases={args.max_cases}) + Uberon constraint...")

        def _prog(done: int, total: int, kept: int) -> None:
            if done % 10 == 0 or done == total:
                print(f"      [{done}/{total}] core-organ units kept={kept} elapsed={time.perf_counter()-t1:.1f}s")

        train_u, val_u, test_u, stats = distill_medcasereasoning_llm(
            mcr_path, ontology, client, checkpoint_path=ckpt, max_cases=args.max_cases, progress_cb=_prog
        )
    else:
        print("[2/4] Distilling Stanford `MedCaseReasoning` (deterministic fallback, official splits)...")
        train_u, val_u, test_u, stats = distill_medcasereasoning(
            mcr_path,
            ontology,
            require_location_match=args.require_location_match,
        )
    save_units_jsonl(train_u, out_dir / "index_units.jsonl")
    save_units_jsonl(val_u, out_dir / "val_units.jsonl")
    save_units_jsonl(test_u, out_dir / "holdout_units.jsonl")
    print(
        f"      Scanned {stats['rows_scanned']:,} cases -> kept {stats['total_units']:,} core-organ units "
        f"(train={len(train_u):,}, val={len(val_u):,}, test={len(test_u):,}) in {time.perf_counter() - t1:.2f}s"
    )
    print(f"      Per-organ units: {stats['units_per_organ']}")
    if "unique_locations" in stats:
        print(f"      Unique locations: {stats['unique_locations']} | Uberon-linked: {stats['uberon_linked_locations']:,}/{stats['total_location_mentions']:,}")
    else:
        print(f"      Rejected hallucinated locations: {stats['rejected_hallucinated_locations']} | organ fallbacks: {stats['organ_fallback_units']}")

    t2 = time.perf_counter()
    print(f"[3/4] Building Faiss index on official TRAIN split (`embedder={args.embedder}`)...")
    idx = SemanticFaissIndex.build(train_u, embedder_kind=args.embedder)
    idx.save(out_dir / "faiss_index")
    print(f"      Saved Faiss index ({idx.index.ntotal:,} vectors, dim={idx.index.d}) in {time.perf_counter() - t2:.2f}s")

    t3 = time.perf_counter()
    if args.eval_split == "val":
        eval_u = val_u
    elif args.eval_split == "val+test":
        eval_u = val_u + test_u
    else:
        eval_u = test_u

    print(f"[4/4] Evaluating No-RAG Baseline vs. MedCaseReasoning SAMe-DB RAG on `{args.eval_split}` ({len(eval_u)} cases)...")
    grounder = ClinicalSemanticsGrounder(idx, ontology, top_k=15, min_sim_threshold=args.min_sim)
    base_res = evaluate_csg_holdout(grounder, eval_u, mode="baseline_no_rag", max_rois=3)
    rag_res = evaluate_csg_holdout(grounder, eval_u, mode="rag", max_rois=3)

    # Strict subregion-only evaluation (excludes generic organ-name fallback inflation!)
    sub_eval = [u for u in eval_u if u.a_locations != [u.o_organ.replace("_", " ")]]
    base_sub = evaluate_csg_holdout(grounder, sub_eval, mode="baseline_no_rag", max_rois=3) if sub_eval else {}
    rag_sub = evaluate_csg_holdout(grounder, sub_eval, mode="rag", max_rois=3) if sub_eval else {}

    # Exact-diagnosis-leak-free subset
    clean_eval = [u for u in eval_u if not (len(u.d_diagnosis) >= 5 and u.d_diagnosis.lower() in u.s_symptom.lower())]
    rag_clean = evaluate_csg_holdout(grounder, clean_eval, mode="rag", max_rois=3) if clean_eval else {}

    report = {
        "dataset": "Stanford zou-lab/MedCaseReasoning (MIT) + Uberon (CC BY 3.0)",
        "disclaimer": (
            "Path B open-data prototype built from Stanford MedCaseReasoning (MIT; underlying peer-reviewed PMC OA cases) "
            "+ Uberon (CC BY 3.0). Replaces MIMIC-IV-Note v2.2; numbers are NOT directly comparable to SAMe Fig. 4 MIMIC results."
        ),
        "ontology": {
            "total_uberon_terms_parsed": ontology.total_uberon_terms_parsed,
            "total_locations": total_locs,
            "uberon_linked_locations": ontology.total_matched_uberon_locations,
        },
        "distillation_stats": stats,
        "embedder": args.embedder,
        "eval_split": args.eval_split,
        "min_sim_threshold": args.min_sim,
        "baseline_no_rag": base_res,
        "rag_same_db_medcasereasoning": rag_res,
        "subregion_only_eval": {
            "n_queries": len(sub_eval),
            "baseline_no_rag": base_sub,
            "rag_same_db_medcasereasoning": rag_sub,
        },
        "exact_dx_leak_free_eval": {
            "n_queries": len(clean_eval),
            "rag_same_db_medcasereasoning": rag_clean,
        },
        "deltas_rag_minus_baseline": {
            k: round(rag_res[k] - base_res[k], 4)
            for k in (
                "organ_top1_acc",
                "organ_f1_macro",
                "organ_f1_micro",
                "location_f1_macro",
                "location_f1_micro",
                "location_precision_macro",
                "location_recall_macro",
                "overgeneration_macro",
                "subset_acc",
            )
        },
        "eval_seconds": round(time.perf_counter() - t3, 2),
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== CSG Overall Evaluation (MedCaseReasoning `{args.eval_split}`, organ words masked) ===")
    print(f"{'Metric':<28} {'Baseline':>10} {'SAMe-DB RAG':>12} {'Delta':>10}")
    print("-" * 62)
    for k in (
        "organ_top1_acc",
        "organ_f1_macro",
        "organ_f1_micro",
        "location_f1_macro",
        "location_f1_micro",
        "location_recall_macro",
        "overgeneration_macro",
        "subset_acc",
    ):
        print(f"{k:<28} {base_res[k]:>10.4f} {rag_res[k]:>12.4f} {report['deltas_rag_minus_baseline'][k]:>+10.4f}")
    if sub_eval:
        print(f"\n=== CSG Strict Subregion-Only Evaluation ({len(sub_eval)} cases, NO organ fallback) ===")
        for k in ("organ_top1_acc", "organ_f1_macro", "location_f1_macro", "location_f1_micro", "location_recall_macro"):
            print(f"  {k:<25} base={base_sub[k]:.4f} | rag={rag_sub[k]:.4f} | delta={rag_sub[k]-base_sub[k]:+.4f}")
    print(f"\nSaved full report -> {out_dir / 'eval_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
