"""Three-stage leak-free distiller for Stanford `zou-lab/MedCaseReasoning` (MIT License).

Leverages MedCaseReasoning's pre-separated, clinician-curated fields:
  - `case_prompt`          -> Stage 1 `s_symptom` (full presenting complaint; no diagnosis leakage!)
  - `final_diagnosis`      -> Stage 2 `d_diagnosis` + primary `o_organ` anchor (NO generic fallback!)
  - `diagnostic_reasoning` -> Stage 3 ontology-constrained anatomy `a_locations` (Uberon) + `b_evidence`
  - `split`                -> Respects Stanford's official `train` / `val` / `test` splits!
  - `pmcid`, `journal`, `article_link`, `publication_date` -> full peer-reviewed provenance.
"""

from __future__ import annotations

import csv
from pathlib import Path
import re
from typing import Any

from same_proto.csg.distill import _build_organ_patterns, _match_stage3_locations
from same_proto.csg.ontology import AnatomyOntology
from same_proto.schemas import SemanticUnit

csv.field_size_limit(20 * 1024 * 1024)

# High-precision disease/syndrome -> core organ anchors ONLY when `final_diagnosis` uses
# a clinical diagnosis name that omits the literal organ word (e.g., "cholecystitis", "goiter").
_DX_TO_ORGAN_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("liver", re.compile(r"\b(hepat\w*|cirrhosis|cholecystitis|cholelithiasis|choledocholithiasis|gallbladder|gallstone\w*|biliary|cholangio\w*|budd[- ]chiari|jaundice)\b", re.I)),
    ("pancreas", re.compile(r"\b(pancrea\w*|insulinoma|glucagonoma|whipple|intraductal papillary mucinous)\b", re.I)),
    ("spleen", re.compile(r"\b(spleen|splen\w*)\b", re.I)),
    ("bladder", re.compile(r"\b(urinary bladder|bladder|cystitis|vesic\w*|urothelial carcinoma of the bladder)\b", re.I)),
    ("thyroid", re.compile(r"\b(thyroid\w*|goiter|graves|hashimoto|thyroglossal)\b", re.I)),
    ("aorta", re.compile(r"\b(aort\w*|type [ab] dissection|abdominal aortic aneurysm|thoracic aortic aneurysm|marfan.*aort)\b", re.I)),
    ("ivc", re.compile(r"\b(inferior vena cava|\bivc\b|nutcracker|caval thrombosis)\b", re.I)),
    ("heart", re.compile(r"\b(heart|cardiac|myocardi\w*|pericardi\w*|endocardi\w*|tamponade|cardiomyopathy|atrial|ventricul\w*|mitral|tricuspid|arrhythmia|coronary|takotsubo|myxoma)\b", re.I)),
    ("lung", re.compile(r"\b(lung|pulmonary|pleura\w*|pneumothorax|hemothorax|empyema|pneumonia|bronch\w*|mesothelioma|atelectasis)\b", re.I)),
    ("left_kidney", re.compile(r"\bleft\b.{0,30}\b(kidney|renal|hydronephrosis|pyelonephritis|nephrolithiasis|ureter\w*|renal cell|angiomyolipoma)\b|\b(kidney|renal|hydronephrosis|pyelonephritis|nephrolithiasis)\b.{0,20}\bleft\b", re.I)),
    ("right_kidney", re.compile(r"\bright\b.{0,30}\b(kidney|renal|hydronephrosis|pyelonephritis|nephrolithiasis|ureter\w*|renal cell|angiomyolipoma)\b|\b(kidney|renal|hydronephrosis|pyelonephritis|nephrolithiasis)\b.{0,20}\bright\b", re.I)),
]

# Secondary rule for bilateral/unspecified kidney diagnoses -> assign both or disambiguate from text
_UNSPEC_KIDNEY_RE = re.compile(r"\b(kidney|renal|hydronephrosis|pyelonephritis|nephrolithiasis|nephritic|nephrotic|polycystic kidney|renal cell carcinoma|angiomyolipoma)\b", re.I)


def _disambiguate_kidney_laterality(
    final_dx: str,
    title: str,
    case_prompt: str,
    reasoning: str,
) -> str:
    """Resolve left_kidney vs right_kidney across diagnosis, title, presenting case, and reasoning.

    Fixes the PMC4290144 bug where `case_prompt` clearly stated "left lumbar pain" but
    the earlier rule only inspected `final_dx + title + reasoning[:400]`.
    """
    left_pat = re.compile(
        r"\bleft\b.{0,35}\b(kidney|renal|flank|lumbar|loin|hydronephrosis|ureter\w*|pole|mass|stone|calcul\w*|pyelonephritis)\b|"
        r"\b(kidney|renal|hydronephrosis|ureter\w*)\b.{0,25}\bleft\b",
        re.I,
    )
    right_pat = re.compile(
        r"\bright\b.{0,35}\b(kidney|renal|flank|lumbar|loin|hydronephrosis|ureter\w*|pole|mass|stone|calcul\w*|pyelonephritis)\b|"
        r"\b(kidney|renal|hydronephrosis|ureter\w*)\b.{0,25}\bright\b",
        re.I,
    )
    # Check highest-authority text first, then presenting complaint, then full reasoning
    for text in (f"{final_dx} {title}", case_prompt, reasoning):
        has_l = bool(left_pat.search(text))
        has_r = bool(right_pat.search(text))
        if has_l and not has_r:
            return "left_kidney"
        if has_r and not has_l:
            return "right_kidney"
    # Count raw left/right mentions only if strictly asymmetric (avoid unilateral bias!)
    full = f"{final_dx} {title} {case_prompt} {reasoning}"
    n_l = len(re.findall(r"\bleft\b", full, re.I))
    n_r = len(re.findall(r"\bright\b", full, re.I))
    if n_l > n_r:
        return "left_kidney"
    if n_r > n_l:
        return "right_kidney"
    # Deterministic balanced tie-break when truly bilateral/unspecified
    return "left_kidney" if (sum(ord(c) for c in final_dx) % 2 == 0) else "right_kidney"


def _anchor_primary_organ(
    final_dx: str,
    title: str,
    case_prompt: str,
    reasoning: str,
    organ_patterns: dict[str, re.Pattern[str]],
) -> str | None:
    """Anchor ONE primary target organ using strict priority: `final_diagnosis` -> `title`.

    Prevents the PMC-Patients failure mode where a pancreatic tumor mentioning "portal vein"
    gets mislabeled as a primary liver case.
    """
    for source_text in (final_dx, title):
        if not source_text:
            continue
        # 1) Check lateralized kidney rules first so left/right isn't swallowed
        for organ, pat in _DX_TO_ORGAN_RULES:
            if organ in ("left_kidney", "right_kidney") and pat.search(source_text):
                return organ
        # 2) Check explicit non-kidney organ/disease rules
        for organ, pat in _DX_TO_ORGAN_RULES:
            if organ not in ("left_kidney", "right_kidney") and pat.search(source_text):
                return organ
        # 3) Check Uberon organ alias patterns
        for organ, pat in organ_patterns.items():
            if organ not in ("left_kidney", "right_kidney") and pat.search(source_text):
                return organ
        # 4) Unspecified/bilateral kidney mention -> disambiguate using full clinical record
        if _UNSPEC_KIDNEY_RE.search(source_text):
            return _disambiguate_kidney_laterality(final_dx, title, case_prompt, reasoning)
    return None


def _clean_symptom_prompt(case_prompt: str, max_chars: int = 900) -> str:
    txt = re.sub(r"\s+", " ", case_prompt).strip()
    return txt[:max_chars].strip()


def distill_medcasereasoning(
    csv_path: Path,
    ontology: AnatomyOntology,
    require_location_match: bool = False,
) -> tuple[list[SemanticUnit], list[SemanticUnit], list[SemanticUnit], dict[str, Any]]:
    """Distill all rows of `medcasereasoning_core.csv` into official train/val/test 5-tuple splits.

    Returns: (train_units, val_units, test_units, stats)
    """
    organ_patterns = _build_organ_patterns(ontology)
    splits: dict[str, list[SemanticUnit]] = {"train": [], "val": [], "test": []}
    organ_counts: dict[str, int] = {}
    journal_counts: dict[str, int] = {}
    unique_locs: set[str] = set()
    total_loc_mentions = 0
    uberon_linked = 0
    rows_scanned = 0
    rows_skipped_non_core = 0
    rows_skipped_no_loc = 0

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows_scanned += 1
            split = (row.get("split") or "train").strip().lower()
            if split not in splits:
                split = "train"

            case_prompt = (row.get("case_prompt") or "").strip()
            final_dx = (row.get("final_diagnosis") or "").strip()
            reasoning = (row.get("diagnostic_reasoning") or "").strip()
            title = (row.get("title") or "").strip()
            pmcid = (row.get("pmcid") or "").strip()
            journal = (row.get("journal") or "").strip()
            article_link = (row.get("article_link") or "").strip()
            pub_date = (row.get("publication_date") or "").strip()

            if not case_prompt or not final_dx:
                continue

            organ = _anchor_primary_organ(final_dx, title, case_prompt, reasoning, organ_patterns)
            if organ is None:
                rows_skipped_non_core += 1
                continue

            loc_search_text = f"{final_dx} {title} {reasoning}"
            locs, uids = _match_stage3_locations(organ, loc_search_text, ontology)
            if require_location_match and not locs:
                rows_skipped_no_loc += 1
                continue
            if not locs:
                # Fall back cleanly to the standardized core organ name with its verified Uberon ID
                locs = [organ.replace("_", " ")]
                uids = [ontology.organ_uberon_ids.get(organ, "")]

            symptom_text = _clean_symptom_prompt(case_prompt)
            evidence_snippet = re.sub(r"\s+", " ", reasoning or title).strip()[:400]
            if article_link:
                evidence_snippet = f"{evidence_snippet} [{journal}, {pub_date}, {article_link}]"

            u = SemanticUnit(
                unit_id=f"mcr_{pmcid}_{organ}_{rows_scanned}",
                s_symptom=symptom_text,
                d_diagnosis=final_dx,
                o_organ=organ,
                a_locations=locs,
                b_evidence=evidence_snippet,
                source_dataset="MedCaseReasoning",
                patient_uid=pmcid,
                pmid=pmcid,
                organ_uberon_id=ontology.organ_uberon_ids.get(organ, ""),
                location_uberon_ids=uids,
                age="",
                gender="",
            )
            splits[split].append(u)
            organ_counts[organ] = organ_counts.get(organ, 0) + 1
            journal_counts[journal] = journal_counts.get(journal, 0) + 1
            unique_locs.update(locs)
            total_loc_mentions += len(locs)
            uberon_linked += sum(1 for x in uids if x)

    stats = {
        "source": "Stanford zou-lab/MedCaseReasoning (MIT) + Uberon (CC BY 3.0)",
        "rows_scanned": rows_scanned,
        "rows_skipped_non_core_organ": rows_skipped_non_core,
        "rows_skipped_no_location": rows_skipped_no_loc,
        "train_units": len(splits["train"]),
        "val_units": len(splits["val"]),
        "test_units": len(splits["test"]),
        "total_units": sum(len(v) for v in splits.values()),
        "units_per_organ": dict(sorted(organ_counts.items())),
        "unique_locations": len(unique_locs),
        "total_location_mentions": total_loc_mentions,
        "uberon_linked_locations": uberon_linked,
        "top_journals": dict(sorted(journal_counts.items(), key=lambda x: -x[1])[:10]),
    }
    return splits["train"], splits["val"], splits["test"], stats
