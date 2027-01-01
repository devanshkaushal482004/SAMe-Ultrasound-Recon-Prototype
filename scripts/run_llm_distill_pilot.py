"""Stratified, resumable 3-stage Gemini LLM distillation pilot for MedCaseReasoning CSG.

Builds a clean, balanced, ontology-constrained CSG backend under `data/processed/csg_llm/`
(preserving existing `data/processed/csg/` for side-by-side comparison!).
Uses polite RPM pacing so free-tier Gemini keys run cleanly without burst 429 failures.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from same_proto.csg.distill import load_units_jsonl, save_units_jsonl
from same_proto.csg.grounder import ClinicalSemanticsGrounder, evaluate_csg_holdout
from same_proto.csg.index import SemanticFaissIndex
from same_proto.csg.llm_distill import create_llm_client, distill_single_case_3stage
from same_proto.csg.ontology import AnatomyOntology
from same_proto.schemas import CORE_ORGANS, SemanticUnit

csv.field_size_limit(20 * 1024 * 1024)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stratified 3-stage LLM CSG distillation pilot.")
    parser.add_argument("--backend", choices=["anthropic", "gemini", "openai_compatible", "ollama"], default="anthropic")
    parser.add_argument("--model", type=str, default="claude-haiku-5-5")
    parser.add_argument("--out-dir", type=str, default="", help="Defaults to data/processed/csg_<backend>.")
    parser.add_argument("--per-organ-train", type=int, default=15, help="Stratified train cases per organ (x11).")
    parser.add_argument("--per-organ-eval", type=int, default=5, help="Stratified eval (val+test) cases per organ (x11).")
    parser.add_argument("--min-interval", type=float, default=0.0, help="Seconds between API calls (0 for paid/high-RPM).")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "data" / "processed" / f"csg_{args.backend}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.jsonl"
    det_dir = ROOT / "data" / "processed" / "csg"

    ont = AnatomyOntology.load(det_dir / "ontology.json")
    ont.save(out_dir / "ontology.json")

    # Select balanced stratified PMCIDs from official Stanford splits
    by_org_tr: dict[str, list[str]] = defaultdict(list)
    by_org_ev: dict[str, list[str]] = defaultdict(list)
    for u in load_units_jsonl(det_dir / "index_units.jsonl"):
        if len(by_org_tr[u.o_organ]) < args.per_organ_train:
            by_org_tr[u.o_organ].append(u.pmid)
    for fname in ("val_units.jsonl", "holdout_units.jsonl"):
        for u in load_units_jsonl(det_dir / fname):
            if len(by_org_ev[u.o_organ]) < args.per_organ_eval:
                by_org_ev[u.o_organ].append(u.pmid)

    wanted_split: dict[str, str] = {}
    for org in CORE_ORGANS:
        for pid in by_org_tr[org]:
            wanted_split[pid] = "train"
        for pid in by_org_ev[org]:
            wanted_split[pid] = "eval"

    # Load matching raw rows from MedCaseReasoning CSV
    raw_rows: dict[str, dict] = {}
    with (ROOT / "data" / "raw" / "medcasereasoning" / "medcasereasoning_core.csv").open(
        "r", encoding="utf-8", errors="replace", newline=""
    ) as f:
        for r in csv.DictReader(f):
            pid = (r.get("pmcid") or "").strip()
            if pid in wanted_split:
                raw_rows[pid] = r

    # Resume existing checkpoint
    done_ids: set[str] = set()
    train_u: list[SemanticUnit] = []
    eval_u: list[SemanticUnit] = []
    rejected_total = 0
    fallback_total = 0
    skipped_total = 0
    error_total = 0

    if ckpt_path.exists():
        with ckpt_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                done_ids.add(rec["pmcid"])
                if rec.get("unit"):
                    u = SemanticUnit.from_dict(rec["unit"])
                    if rec["split"] == "train":
                        train_u.append(u)
                    else:
                        eval_u.append(u)
                    rejected_total += len(rec.get("audit", {}).get("rejected_locations", []))
                    fallback_total += int(bool(rec.get("audit", {}).get("used_organ_fallback")))
                else:
                    skipped_total += 1

    client = create_llm_client(args.backend, model_name=args.model)
    if hasattr(client, "min_interval_sec"):
        client.min_interval_sec = args.min_interval

    todo = [pid for pid in wanted_split if pid in raw_rows and pid not in done_ids]
    print(
        f"[LLM Pilot] model={client.model_name} | target={len(wanted_split)} cases "
        f"(train={sum(1 for v in wanted_split.values() if v=='train')}, "
        f"eval={sum(1 for v in wanted_split.values() if v=='eval')}) | todo={len(todo)} | pacing={args.min_interval}s/req"
    )
    t0 = time.perf_counter()

    with ckpt_path.open("a", encoding="utf-8") as fc:
        for idx, pid in enumerate(todo, start=1):
            r = raw_rows[pid]
            sp = wanted_split[pid]
            try:
                unit, audit = distill_single_case_3stage(
                    client=client,
                    ontology=ont,
                    case_prompt=(r.get("case_prompt") or "").strip(),
                    final_diagnosis=(r.get("final_diagnosis") or "").strip(),
                    diagnostic_reasoning=(r.get("diagnostic_reasoning") or "").strip(),
                    title=(r.get("title") or "").strip(),
                    pmcid=pid,
                    journal=(r.get("journal") or "").strip(),
                    article_link=(r.get("article_link") or "").strip(),
                    pub_date=(r.get("publication_date") or "").strip(),
                    unit_id=f"mcr_gemini_{pid}",
                )
            except Exception as exc:
                error_total += 1
                unit, audit = None, {"pmcid": pid, "skipped": f"error:{str(exc)[:180]}"}
                if "429" in str(exc):
                    print(f"      [{idx}/{len(todo)}] Hit persistent 429 quota wall on {pid}; saving checkpoint and stopping cleanly.")
                    fc.write(json.dumps({"pmcid": pid, "split": sp, "unit": None, "audit": audit}, ensure_ascii=False) + "\n")
                    fc.flush()
                    break

            fc.write(
                json.dumps(
                    {"pmcid": pid, "split": sp, "unit": unit.to_dict() if unit else None, "audit": audit},
                    ensure_ascii=False,
                )
                + "\n"
            )
            fc.flush()
            if unit is not None:
                (train_u if sp == "train" else eval_u).append(unit)
                rejected_total += len(audit.get("rejected_locations", []))
                fallback_total += int(bool(audit.get("used_organ_fallback")))
            else:
                skipped_total += 1

            if idx % 10 == 0 or idx == len(todo):
                print(
                    f"      [{idx}/{len(todo)}] train_kept={len(train_u)} eval_kept={len(eval_u)} "
                    f"rej_halluc={rejected_total} fallback={fallback_total} elapsed={time.perf_counter()-t0:.1f}s"
                )

    if len(train_u) < 5 or len(eval_u) < 2:
        print(f"Not enough units yet to build/eval index (train={len(train_u)}, eval={len(eval_u)}).")
        return 1

    save_units_jsonl(train_u, out_dir / "index_units.jsonl")
    save_units_jsonl(eval_u, out_dir / "holdout_units.jsonl")

    idx_obj = SemanticFaissIndex.build(train_u, embedder_kind="fastembed")
    idx_obj.save(out_dir / "faiss_index")
    grounder = ClinicalSemanticsGrounder(idx_obj, ont, top_k=min(10, len(train_u)), min_sim_threshold=0.0)
    base_res = evaluate_csg_holdout(grounder, eval_u, mode="baseline_no_rag", max_rois=3)
    rag_res = evaluate_csg_holdout(grounder, eval_u, mode="rag", max_rois=3)

    all_u = train_u + eval_u
    org_counts: dict[str, int] = {}
    for u in all_u:
        org_counts[u.o_organ] = org_counts.get(u.o_organ, 0) + 1

    report = {
        "source": f"Stanford MedCaseReasoning (MIT) + 3-stage {args.backend} ({client.model_name}) + Uberon ontology constraint",
        "train_units": len(train_u),
        "eval_units": len(eval_u),
        "total_units": len(all_u),
        "units_per_organ": dict(sorted(org_counts.items())),
        "rejected_hallucinated_locations": rejected_total,
        "organ_fallback_units": fallback_total,
        "organ_fallback_pct": round(100.0 * fallback_total / max(1, len(all_u)), 1),
        "skipped_cases": skipped_total,
        "error_cases": error_total,
        "baseline_no_rag": base_res,
        "rag_3stage_llm": rag_res,
        "deltas": {
            k: round(rag_res[k] - base_res[k], 4)
            for k in ("organ_top1_acc", "organ_f1_macro", "location_f1_macro", "location_f1_micro", "location_recall_macro", "overgeneration_macro", "subset_acc")
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== 3-Stage Gemini LLM CSG Pilot Summary ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
