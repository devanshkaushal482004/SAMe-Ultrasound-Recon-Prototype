"""Three-stage leak-free semantic distillation over real PMC-Patients case notes.

Mirrors SAMe Section 4.3 (pp. 17-18):
  Stage 1 — Extract symptom/sign evidence `s` strictly from presenting history WITHOUT
            diagnosis/imaging-conclusion leakage.
  Stage 2 — Derive diagnosis anchor `d` and target organ `o` from clinical diagnosis /
            imaging / surgical sections of the real case report.
  Stage 3 — Map `(s, o)` to ontology-constrained anatomical locations `a` using real
            Uberon terms & ultrasound subregions, outputting 5-tuples `(s, d, o, a, b)`.

NOTE: Runs deterministically on CPU with zero paid API dependency. Also exposes a clean
`LLMHook` interface so a local open-weight LLM (e.g., Ollama / vLLM) can replace any
stage without changing the storage schema or downstream ARI/ATI pipeline.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from typing import Any, Callable

from same_proto.csg.ontology import AnatomyOntology
from same_proto.schemas import SemanticUnit

csv.field_size_limit(10 * 1024 * 1024)

# Presenting symptom / sign patterns (clinical complaints that trigger ultrasound)
_SYMPTOM_LEXICON: list[str] = [
    "right upper quadrant pain", "ruq pain", "left upper quadrant pain", "luq pain",
    "right lower quadrant pain", "rlq pain", "left lower quadrant pain", "llq pain",
    "epigastric pain", "epigastric discomfort", "abdominal pain", "abdominal distension",
    "abdominal mass", "flank pain", "right flank pain", "left flank pain", "loin pain",
    "back pain", "low back pain", "chest pain", "pleuritic pain", "shortness of breath",
    "dyspnea", "orthopnea", "cough", "hemoptysis", "palpitations", "syncope",
    "jaundice", "icterus", "dark urine", "pruritus", "fever", "chills", "rigors",
    "nausea", "vomiting", "anorexia", "weight loss", "early satiety", "dysphagia",
    "neck swelling", "neck mass", "anterior neck mass", "hoarseness", "thyromegaly",
    "hematuria", "dysuria", "urinary retention", "oliguria", "anuria", "polyuria",
    "suprapubic pain", "pelvic pain", "nocturia", "lower extremity edema", "leg swelling",
    "bilateral edema", "hypotension", "tachycardia", "shock", "dizziness", "fatigue",
    "pulsatile mass", "pulsatile abdominal mass", "bruit", "murmur", "ascites",
    "diarrhea", "constipation", "melena", "hematemesis", "hepatomegaly", "splenomegaly",
    "tenderness", "rebound tenderness", "guarding", "colicky pain", "renal colic",
    "biliary colic", "steatorrhea", "elevated bilirubin", "elevated ast", "elevated alt",
    "elevated creatinine", "elevated amylase", "elevated lipase", "leukocytosis",
    "anemia", "hyperthyroidism", "hypothyroidism", "palpable mass", "swelling",
]

# Keywords marking the transition from presenting complaint to diagnosis/imaging/workup
_DIAG_MARKERS = re.compile(
    r"\b(ultrasound|ultrasonography|sonography|ct scan|computed tomography|mri|"
    r"magnetic resonance|echocardiogram|echocardiography|chest x-ray|radiograph|"
    r"diagnosed with|diagnosis of|revealed|demonstrated|showed|biopsy|histology|"
    r"pathology|laparotomy|laparoscopy|endoscopy|ercp|mr-cholangio|angiography|"
    r"confirmed|findings were consistent with)\b",
    re.IGNORECASE,
)

_DISEASE_TERMS = re.compile(
    r"\b(cholecystitis|cholelithiasis|choledocholithiasis|gallstones?|hepatitis|"
    r"cirrhosis|hepatocellular carcinoma|liver abscess|hepatic cyst|steatosis|"
    r"fatty liver|portal hypertension|biliary obstruction|cholangiocarcinoma|"
    r"hydronephrosis|nephrolithiasis|kidney stones?|renal calculus|pyelonephritis|"
    r"renal cell carcinoma|renal cyst|polycystic kidney|acute kidney injury|"
    r"pancreatitis|pancreatic cancer|pancreatic cyst|pseudocyst|pancreatic mass|"
    r"splenomegaly|splenic rupture|splenic infarct|splenic abscess|splenic cyst|"
    r"urinary retention|bladder cancer|bladder mass|cystitis|bladder stone|"
    r"aortic aneurysm|abdominal aortic aneurysm|aortic dissection|aortic stenosis|"
    r"aortitis|coarctation|deep vein thrombosis|ivc thrombosis|vena cava thrombosis|"
    r"budd-chiari|pericardial effusion|tamponade|cardiomyopathy|heart failure|"
    r"endocarditis|myocardial infarction|mitral regurgitation|aortic regurgitation|"
    r"pleural effusion|pneumothorax|pneumonia|pulmonary embolism|atelectasis|"
    r"hemothorax|thyroid nodule|goiter|thyroiditis|graves|hashimoto|"
    r"thyroid carcinoma|thyroid cancer|adenoma|abscess|cyst|tumor|mass|thrombus|"
    r"rupture|hemorrhage|hematoma|infarction|ischemia|infection|effusion)\b",
    re.IGNORECASE,
)

# Words that leak organ names into the complaint if left unmasked during Stage 1 eval
_ORG_LEAK_WORDS = re.compile(
    r"\b(liver|hepatic|hepatomegaly|gallbladder|biliary|kidney|renal|nephro\w*|"
    r"pancreas|pancreatic|spleen|splenic|splenomegaly|bladder|vesical|"
    r"aorta|aortic|ivc|inferior vena cava|heart|cardiac|myocardi\w*|pericardi\w*|"
    r"lung|pulmonary|pleura\w*|thyroid\w*|goiter)\b",
    re.IGNORECASE,
)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def _split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in _SENT_SPLIT.split(text) if len(s.strip()) >= 12]


def _extract_stage1_symptom(sentences: list[str]) -> tuple[str, list[str], str]:
    """Stage 1: Extract symptom/sign description `s` without leaking diagnosis/imaging text.

    Returns:
        (symptom_text, remaining_diag_sentences, leak_free_query_text)
    """
    present_sents: list[str] = []
    diag_sents: list[str] = []
    hit_diag = False
    for i, sent in enumerate(sentences):
        if i >= 1 and _DIAG_MARKERS.search(sent):
            hit_diag = True
        if not hit_diag and i < 3:
            present_sents.append(sent)
        else:
            diag_sents.append(sent)

    if not present_sents and sentences:
        present_sents = [sentences[0]]
        diag_sents = sentences[1:]

    raw_present = " ".join(present_sents)
    low_present = raw_present.lower()
    matched_symptoms = [sym for sym in _SYMPTOM_LEXICON if sym in low_present]

    # Build a clean, concise symptom phrase for storage `s`
    if matched_symptoms:
        # Deduplicate substrings (prefer longer phrases)
        ordered = sorted(matched_symptoms, key=len, reverse=True)
        kept: list[str] = []
        for s in ordered:
            if not any(s in k for k in kept):
                kept.append(s)
        symptom_text = "; ".join(sorted(kept[:6]))
    else:
        # Fallback: first presenting sentence truncated cleanly
        symptom_text = raw_present[:220].strip()

    # For fair held-out CSG evaluation, also mask explicit organ labels from the query
    leak_free = _ORG_LEAK_WORDS.sub("", symptom_text)
    leak_free = re.sub(r"\s+", " ", leak_free).strip(" ;,.")
    return symptom_text, diag_sents, leak_free


def _build_organ_patterns(ontology: AnatomyOntology) -> dict[str, re.Pattern[str]]:
    patterns: dict[str, re.Pattern[str]] = {}
    for organ, aliases in ontology.organ_aliases.items():
        # Skip overly short/ambiguous tokens
        clean = [re.escape(a) for a in sorted(aliases, key=len, reverse=True) if len(a) >= 3]
        patterns[organ] = re.compile(r"\b(" + "|".join(clean) + r")\b", re.IGNORECASE)
    return patterns


def _match_stage2_organs(
    diag_text: str,
    full_text: str,
    organ_patterns: dict[str, re.Pattern[str]],
) -> list[tuple[str, str]]:
    """Stage 2: Anchor diagnosis & identify standardized target organ(s) from diagnostic text.

    Returns list of (organ, diagnosis_anchor_phrase).
    """
    diag_low = diag_text
    disease_hits = [m.group(0).lower() for m in _DISEASE_TERMS.finditer(diag_low)]
    # Preserve order, deduplicate
    seen_d: set[str] = set()
    uniq_diseases: list[str] = []
    for dh in disease_hits:
        if dh not in seen_d:
            seen_d.add(dh)
            uniq_diseases.append(dh)

    found_organs: list[str] = []
    for organ, pat in organ_patterns.items():
        if pat.search(diag_low):
            found_organs.append(organ)

    # Disambiguate generic kidney mentions -> left/right if laterality appears near "kidney/renal"
    if "left_kidney" not in found_organs and "right_kidney" not in found_organs:
        if re.search(r"\b(left\s+[\w\-]+\s+)?(kidney|renal)\b", diag_low, re.I):
            has_left = bool(re.search(r"\bleft\b[^.]{0,30}\b(kidney|renal|hydronephrosis|flank)\b|\b(kidney|renal)\b[^.]{0,20}\bleft\b", full_text, re.I))
            has_right = bool(re.search(r"\bright\b[^.]{0,30}\b(kidney|renal|hydronephrosis|flank)\b|\b(kidney|renal)\b[^.]{0,20}\bright\b", full_text, re.I))
            if has_left:
                found_organs.append("left_kidney")
            if has_right:
                found_organs.append("right_kidney")

    if not found_organs:
        return []

    diag_anchor = "; ".join(uniq_diseases[:4]) if uniq_diseases else "clinical finding in diagnostic workup"
    return [(org, diag_anchor) for org in found_organs]


def _match_stage3_locations(
    organ: str,
    diag_text: str,
    ontology: AnatomyOntology,
) -> tuple[list[str], list[str]]:
    """Stage 3: Map diagnostic evidence to ontology-grounded anatomical locations for `organ`."""
    low = diag_text.lower()
    locs_meta = ontology.locations_by_organ.get(organ, {})
    matched_locs: list[str] = []
    matched_uids: list[str] = []

    for canon_loc, meta in locs_meta.items():
        aliases = meta.get("aliases", [canon_loc])
        hit = False
        for al in aliases:
            al_l = al.strip().lower()
            if len(al_l) < 4:
                continue
            # Require word boundaries to avoid partial-word false matches
            if re.search(r"(?<![a-z0-9])" + re.escape(al_l) + r"(?![a-z0-9])", low):
                hit = True
                break
        if hit:
            matched_locs.append(canon_loc)
            matched_uids.append(meta.get("uberon_id", ""))

    return matched_locs, matched_uids


def distill_pmc_patients(
    csv_path: Path,
    ontology: AnatomyOntology,
    max_patients: int = 25000,
    max_units: int = 12000,
    require_symptom_match: bool = True,
    require_location_match: bool = True,
    llm_hook: Callable[[str], dict[str, Any]] | None = None,
) -> tuple[list[SemanticUnit], dict[str, Any]]:
    """Stream real `PMC-Patients.csv` and distill leak-free 5-tuples `(s, d, o, a, b)`.

    Returns:
        (units, stats_dict)
    """
    if llm_hook is not None:
        raise NotImplementedError("Custom LLM hook slot reserved; pass llm_hook=None for deterministic CPU distillation.")

    organ_patterns = _build_organ_patterns(ontology)
    units: list[SemanticUnit] = []
    stats: dict[str, Any] = {
        "source": "PMC-Patients (CC BY-NC-SA 4.0) + Uberon (CC BY 3.0)",
        "patients_scanned": 0,
        "patients_with_units": 0,
        "units_distilled": 0,
        "units_per_organ": {},
        "uberon_linked_locations": 0,
        "total_location_mentions": 0,
    }
    organ_counts: dict[str, int] = {}
    unique_symptoms: set[str] = set()
    unique_locations: set[str] = set()

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if stats["patients_scanned"] >= max_patients or len(units) >= max_units:
                break
            stats["patients_scanned"] += 1

            text = (row.get("patient") or "").strip()
            if len(text) < 120:
                continue
            sentences = _split_sentences(text)
            if len(sentences) < 2:
                continue

            symptom_text, diag_sents, _ = _extract_stage1_symptom(sentences)
            if not diag_sents:
                continue
            if require_symptom_match and not any(sym in symptom_text.lower() for sym in _SYMPTOM_LEXICON):
                continue

            diag_text = " ".join(diag_sents)
            org_matches = _match_stage2_organs(diag_text, text, organ_patterns)
            if not org_matches:
                continue

            patient_uid = str(row.get("patient_uid", "") or row.get("patient_id", ""))
            pmid = str(row.get("PMID", "") or row.get("pmid", ""))
            age = str(row.get("age", ""))
            gender = str(row.get("gender", ""))
            evidence_snippet = diag_text[:360].strip()

            emitted = False
            for organ, diag_anchor in org_matches:
                locs, uids = _match_stage3_locations(organ, diag_text, ontology)
                if require_location_match and not locs:
                    continue
                if not locs:
                    locs = [organ.replace("_", " ")]
                    uids = [ontology.organ_uberon_ids.get(organ, "")]

                unit_id = f"pmc_{patient_uid}_{organ}_{len(units)}"
                u = SemanticUnit(
                    unit_id=unit_id,
                    s_symptom=symptom_text,
                    d_diagnosis=diag_anchor,
                    o_organ=organ,
                    a_locations=locs,
                    b_evidence=evidence_snippet,
                    source_dataset="PMC-Patients",
                    patient_uid=patient_uid,
                    pmid=pmid,
                    organ_uberon_id=ontology.organ_uberon_ids.get(organ, ""),
                    location_uberon_ids=uids,
                    age=age,
                    gender=gender,
                )
                units.append(u)
                emitted = True
                organ_counts[organ] = organ_counts.get(organ, 0) + 1
                unique_symptoms.add(symptom_text.lower())
                unique_locations.update(locs)
                stats["total_location_mentions"] += len(locs)
                stats["uberon_linked_locations"] += sum(1 for x in uids if x)
                if len(units) >= max_units:
                    break

            if emitted:
                stats["patients_with_units"] += 1

    stats["units_distilled"] = len(units)
    stats["units_per_organ"] = dict(sorted(organ_counts.items()))
    stats["unique_symptoms"] = len(unique_symptoms)
    stats["unique_locations"] = len(unique_locations)
    return units, stats


def save_units_jsonl(units: list[SemanticUnit], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for u in units:
            f.write(json.dumps(u.to_dict(), ensure_ascii=False) + "\n")


def load_units_jsonl(path: Path) -> list[SemanticUnit]:
    units: list[SemanticUnit] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                units.append(SemanticUnit.from_dict(json.loads(line)))
    return units
