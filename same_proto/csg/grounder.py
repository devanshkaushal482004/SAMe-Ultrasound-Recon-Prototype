"""Clinical Semantics Grounding (CSG) runtime & offline held-out evaluator (Eq. 1).

Maps free-text clinical complaint `c` -> `(o, tau, r)`:
  - `o`: standardized primary target organ (11 SAMe core organs)
  - `tau`: task type inferred dynamically at query time (NOT stored in SAMe-DB)
  - `r`: prioritized ontology-grounded anatomical subregions/ROIs
"""

from __future__ import annotations

from collections import defaultdict
import re
from typing import Any
import numpy as np

from same_proto.csg.index import SemanticFaissIndex
from same_proto.csg.ontology import AnatomyOntology
from same_proto.schemas import CSGOutput, SemanticUnit, TaskType

# Simple symptom-to-organ heuristic ONLY for the No-RAG baseline comparison
_BASELINE_KEYWORDS: dict[str, list[str]] = {
    "liver": ["ruq", "right upper quadrant", "jaundice", "icterus", "bilirubin", "dark urine", "ascites", "ast", "alt", "biliary"],
    "right_kidney": ["right flank", "right loin", "hematuria", "renal colic", "dysuria", "creatinine", "flank pain"],
    "left_kidney": ["left flank", "left loin", "left lower back"],
    "pancreas": ["epigastric", "amylase", "lipase", "steatorrhea", "radiating to back"],
    "spleen": ["luq", "left upper quadrant"],
    "bladder": ["suprapubic", "urinary retention", "oliguria", "nocturia", "pelvic pain"],
    "heart": ["chest pain", "palpitations", "murmur", "orthopnea", "syncope"],
    "lung": ["dyspnea", "shortness of breath", "cough", "hemoptysis", "pleuritic"],
    "thyroid": ["neck swelling", "neck mass", "hoarseness", "thyromegaly"],
    "aorta": ["pulsatile", "bruit", "tearing back pain", "hypotension"],
    "ivc": ["leg swelling", "lower extremity edema", "bilateral edema"],
}

_TASK_TYPE_PATTERNS: list[tuple[TaskType, re.Pattern[str]]] = [
    ("fluid_detection", re.compile(r"\b(effusion|ascites|free fluid|hemoperitoneum|pneumothorax|tamponade|hematoma|fast exam|fluid)\b", re.I)),
    ("biometry_assessment", re.compile(r"\b(measure|size|volume|diameter|thickness|nodule|cyst|mass|aneurysm|enlarge|megaly|calculus|stone)\b", re.I)),
    ("standard_view_acquisition", re.compile(r"\b(standard view|protocol|ejection fraction|valve|doppler|flow|function|guideline)\b", re.I)),
    ("screening", re.compile(r"\b(screen|rule out|check|evaluate|assess|pain|hurts?|ache|fever|dyspnea|swelling|jaundice)\b", re.I)),
]

# General lay-English -> clinical terminology expansion (bridges everyday patient speech
# to formal MedCaseReasoning vignettes across ALL 11 core organs without hardcoding cases).
_LAY_TO_CLINICAL_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:right\s+under|below|under)\s+(?:my\s+|the\s+)?ribs?\s+(?:on\s+the\s+|in\s+the\s+)?right\b|\bright\s+side\b.{0,22}\b(?:under|below)\s+(?:my\s+|the\s+)?ribs?\b|\bupper\s+right\s+(?:belly|stomach|abdomen|side)\b|\bright\s+upper\s+(?:belly|stomach|side)\b", re.I),
     "right upper quadrant abdominal pain biliary liver gallbladder"),
    (re.compile(r"\b(?:left\s+under|below|under)\s+(?:my\s+|the\s+)?ribs?\s+(?:on\s+the\s+|in\s+the\s+)?left\b|\bleft\s+side\b.{0,22}\b(?:under|below)\s+(?:my\s+|the\s+)?ribs?\b|\bupper\s+left\s+(?:belly|stomach|abdomen|side)\b|\bleft\s+upper\s+(?:belly|stomach|side)\b", re.I),
     "left upper quadrant abdominal pain spleen splenic"),
    (re.compile(r"\b(?:oily|fatty|greasy|heavy|fried)\s+(?:food|meals?|diet)\b", re.I),
     "postprandial fatty meal biliary colic cholecystitis cholelithiasis"),
    (re.compile(r"\b(?:sharper|worse|hurts?(?:\s+more)?)\s+(?:if|when)\s+(?:i|you|we)?\s*press(?:ed)?\b|\btender(?:ness)?\s+(?:when|if)\s+press(?:ed)?\b", re.I),
     "localized tenderness Murphy sign cholecystitis"),
    (re.compile(r"\byellow(?:ish)?\s+(?:eyes|skin|face)\b|\beyes\s+(?:look|turned?)\s+yellow\b", re.I),
     "jaundice icterus hyperbilirubinemia"),
    (re.compile(r"\bdark\s+(?:urine|pee)\b|\b(?:urine|pee)\s+(?:is|looks?)\s+(?:dark|brown|tea)\b", re.I),
     "dark urine cholestasis bilirubinuria jaundice"),
    (re.compile(r"\b(?:lower\s+left\s+back|left\s+(?:lower\s+)?back|left\s+side\s+of\s+(?:my\s+)?lower\s+back)\b", re.I),
     "left flank pain renal colic left kidney"),
    (re.compile(r"\b(?:lower\s+right\s+back|right\s+(?:lower\s+)?back|right\s+side\s+of\s+(?:my\s+)?lower\s+back)\b", re.I),
     "right flank pain renal colic right kidney"),
    (re.compile(r"\b(?:blood|pink|red)\s+in\s+(?:my\s+)?(?:pee|urine)\b|\bpeeing\s+blood\b", re.I),
     "gross hematuria nephrolithiasis renal"),
    (re.compile(r"\bburning\s+(?:when|while)\s+(?:i\s+)?(?:pee|urinate|peeing)\b", re.I),
     "dysuria urinary tract infection pyelonephritis"),
    (re.compile(r"\b(?:middle|center|centre)\s+(?:upper\s+)?(?:belly|stomach)\b|\bupper\s+(?:middle\s+)?(?:belly|stomach)\b", re.I),
     "epigastric abdominal pain pancreas pancreatitis"),
    (re.compile(r"\b(?:going|goes|radiat\w*|shooting)\s+(?:straight\s+)?to\s+(?:my\s+|the\s+)?back\b", re.I),
     "epigastric pain radiating to back pancreatitis elevated lipase"),
    (re.compile(r"\b(?:throw(?:ing)?\s+up|threw\s+up|puking)\b", re.I),
     "nausea vomiting"),
    (re.compile(r"\blower\s+(?:belly|stomach|abdomen)\b.{0,50}\b(?:pee|urinat\w*|bladder)\b|\b(?:barely\s+anything\s+comes?\s+out|can'?t\s+pee|difficulty\s+urinating|hard\s+to\s+pee|unable\s+to\s+pee)\b", re.I),
     "suprapubic pain urinary retention bladder outlet obstruction"),
    (re.compile(r"\b(?:out\s+of\s+breath|short\s+of\s+breath|trouble\s+breathing)\b.{0,30}\b(?:lying\s+flat|lying\s+down|in\s+bed)\b", re.I),
     "orthopnea dyspnea heart failure"),
    (re.compile(r"\bchest\s+(?:feels?\s+tight|tightness|pressure)\b", re.I),
     "chest pain cardiac"),
    (re.compile(r"\b(?:ankles?|feet|legs?)\s+(?:are|got|is)\s+(?:really\s+)?swollen\b|\bswollen\s+(?:ankles?|legs?|feet)\b", re.I),
     "bilateral lower extremity edema"),
    (re.compile(r"\b(?:both|two)\s+(?:of\s+my\s+)?legs?\b.{0,45}\b(?:swollen|heavy|edema)\b", re.I),
     "bilateral lower extremity edema venous thrombosis inferior vena cava"),
    (re.compile(r"\b(?:deep\s+breath|breathing\s+in|inhaling)\b", re.I),
     "pleuritic chest pain inspiration pulmonary"),
    (re.compile(r"\b(?:ripping|tearing)\s+pain\b.{0,30}\bback\b|\bpulsing\b.{0,25}\b(?:belly|stomach|abdomen)\b", re.I),
     "tearing back pain pulsatile abdominal mass aortic dissection aneurysm"),
    (re.compile(r"\b(?:feel|feeling)\s+(?:faint|dizzy|lightheaded)\b", re.I),
     "hypotension syncope"),
    (re.compile(r"\b(?:lump|bump|swelling)\b.{0,25}\b(?:front\s+of\s+(?:my\s+)?)?neck\b", re.I),
     "anterior neck mass thyroid nodule"),
    (re.compile(r"\bvoice\s+(?:is|has\s+become|sounds?)\s+hoarse\b|\bhoarse(?:ness)?\b", re.I),
     "hoarseness thyroid"),
    (re.compile(r"\b(?:got\s+hit|punched|kicked|trauma|injured)\b.{0,35}\b(?:left|under)\b", re.I),
     "blunt abdominal trauma splenic injury spleen"),
]

# Non-torso anatomical regions clearly outside SAMe's 11 core ultrasound organs
_OOD_NON_TORSO_RE = re.compile(
    r"\b(ankle|wrist|finger|thumb|toe|knee|elbow|shoulder|shin|calf|heel|foot|hand|forearm|"
    r"tooth|toothache|molar|gum|jaw|ear|earache|eye|vision|blurry|migraine|headache|scalp|"
    r"sinus|nosebleed|skin\s+rash|pimples?|hair\s+loss|nail|sprain\w*|fractured?\s+(?:arm|leg|wrist|ankle|finger))\b",
    re.I,
)
_CORE_REGION_MENTION_RE = re.compile(
    r"\b(belly|stomach|abdomen|abdominal|rib|ribs|flank|lower\s+back|chest|heart|lung|breath|"
    r"pee|urine|urinary|bladder|kidney|liver|gallbladder|pancreas|spleen|thyroid|neck|aorta|"
    r"ivc|vena\s+cava|pulsing|pulsatile|jaundice|yellow\s+eyes|groin|suprapubic|epigastric|ruq|luq)\b",
    re.I,
)


def normalize_lay_complaint(query: str) -> tuple[str, list[str]]:
    """Expand everyday patient wording with matched standard clinical phrases."""
    additions: list[str] = []
    for pat, clinical in _LAY_TO_CLINICAL_RULES:
        if pat.search(query):
            additions.append(clinical)
    if not additions:
        return query, []
    return f"{query}. Clinical terms: {'; '.join(additions)}", additions


def is_clearly_out_of_scope(query: str) -> bool:
    """Reject complaints confined purely to non-torso regions (teeth, ankle, ear, eye, etc.)."""
    return bool(_OOD_NON_TORSO_RE.search(query)) and not bool(_CORE_REGION_MENTION_RE.search(query))


def infer_task_type(query: str, retrieved_evidence: str = "") -> tuple[TaskType, float]:
    """Infer task type `tau` dynamically from query + retrieved evidence (Eq. 1)."""
    combined = f"{query} {retrieved_evidence}"
    for task, pat in _TASK_TYPE_PATTERNS:
        if pat.search(query):
            return task, 0.85
    for task, pat in _TASK_TYPE_PATTERNS:
        if pat.search(combined):
            return task, 0.65
    return "localization", 0.50


class ClinicalSemanticsGrounder:
    """Path B implementation of f_CSG(c) -> (o, tau, r)."""

    def __init__(
        self,
        index: SemanticFaissIndex,
        ontology: AnatomyOntology,
        top_k: int = 15,
        min_sim_threshold: float = 0.0,
    ) -> None:
        self.index = index
        self.ontology = ontology
        self.top_k = top_k
        self.min_sim_threshold = min_sim_threshold

    def ground(self, query: str, max_rois: int = 5, mode: str = "rag") -> CSGOutput:
        if mode == "baseline_no_rag":
            return self._ground_baseline_no_rag(query, max_rois=max_rois)
        return self._ground_rag(query, max_rois=max_rois)

    def _ground_rag(self, query: str, max_rois: int = 5) -> CSGOutput:
        # 1) Reject complaints clearly outside the 11 torso/neck organs (e.g., ankle sprain, toothache, earache)
        if self.min_sim_threshold > 0.0 and is_clearly_out_of_scope(query):
            tau, tau_conf = infer_task_type(query, "")
            return CSGOutput(
                query=query,
                organ="out_of_scope",
                task_type=tau,
                roi_locations=[],
                mode="rag",
                backend=f"path_b_medcasereasoning_{self.index.embedder_kind}",
                tau_confidence=tau_conf,
                notes="Abstained (OOD): complaint refers to a non-supported anatomical region outside the 11 core organs.",
            )

        # 2) Expand everyday lay language -> standard clinical wording before Faiss retrieval
        norm_query, lay_expansions = normalize_lay_complaint(query)
        hits = self.index.search(norm_query, top_k=self.top_k)
        if not hits:
            return self._ground_baseline_no_rag(query, max_rois=max_rois)

        top_sim = float(hits[0][1])
        if self.min_sim_threshold > 0.0 and top_sim < self.min_sim_threshold:
            tau, tau_conf = infer_task_type(norm_query, "")
            return CSGOutput(
                query=query,
                organ="out_of_scope",
                task_type=tau,
                roi_locations=[],
                mode="rag",
                backend=f"path_b_medcasereasoning_{self.index.embedder_kind}",
                tau_confidence=tau_conf,
                notes=f"Abstained (OOD): top similarity {top_sim:.3f} < threshold {self.min_sim_threshold:.3f}.",
            )

        organ_scores: dict[str, float] = defaultdict(float)
        loc_scores_by_organ: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        loc_uberon_map: dict[str, str] = {}
        ev_snippets: list[str] = []
        retrieved_meta: list[dict[str, Any]] = []

        # Exponentially sharpen cosine similarity scores so closest clinical cases dominate
        sims = np.array([s for _, s in hits], dtype=np.float64)
        temp = 0.08
        weights = np.exp((sims - sims.max()) / temp)

        for (unit, sim), w in zip(hits, weights):
            organ_scores[unit.o_organ] += float(w)
            for loc, uid in zip(unit.a_locations, unit.location_uberon_ids):
                loc_scores_by_organ[unit.o_organ][loc] += float(w)
                if uid:
                    loc_uberon_map[loc] = uid
            ev_snippets.append(f"{unit.d_diagnosis} {unit.b_evidence[:100]}")
            if len(retrieved_meta) < 5:
                retrieved_meta.append({
                    "pmid": unit.pmid,
                    "patient_uid": unit.patient_uid,
                    "similarity": round(float(sim), 4),
                    "organ": unit.o_organ,
                    "diagnosis": unit.d_diagnosis,
                    "locations": unit.a_locations,
                    "symptom_match": unit.s_symptom[:140],
                })

        total_w = sum(organ_scores.values()) or 1.0
        norm_org_scores = {k: v / total_w for k, v in sorted(organ_scores.items(), key=lambda x: -x[1])}
        primary_organ = next(iter(norm_org_scores.keys()))

        # Respect explicit query laterality when grounded organ is a kidney
        if primary_organ in ("left_kidney", "right_kidney"):
            ql = query.lower()
            has_left = bool(re.search(r"\bleft\b", ql))
            has_right = bool(re.search(r"\bright\b", ql))
            if has_left and not has_right and primary_organ == "right_kidney":
                primary_organ = "left_kidney"
            elif has_right and not has_left and primary_organ == "left_kidney":
                primary_organ = "right_kidney"

        secondary_organs = [o for o, sc in list(norm_org_scores.items())[1:4] if o != primary_organ and sc >= 0.12]

        primary_locs_raw = loc_scores_by_organ[primary_organ]
        if not primary_locs_raw:
            # Mirror kidney subregion names across laterality if swapped
            alt = "right_kidney" if primary_organ == "left_kidney" else "left_kidney"
            if alt in loc_scores_by_organ:
                src_word = "right" if primary_organ == "left_kidney" else "left"
                dst_word = "left" if primary_organ == "left_kidney" else "right"
                primary_locs_raw = {
                    k.replace(src_word, dst_word): v for k, v in loc_scores_by_organ[alt].items()
                }
        total_loc_w = sum(primary_locs_raw.values()) or 1.0
        norm_loc_scores = {
            k: v / total_loc_w
            for k, v in sorted(primary_locs_raw.items(), key=lambda x: -x[1])
        }
        top_rois = list(norm_loc_scores.keys())[:max_rois]
        roi_uberon = {
            r: (
                loc_uberon_map.get(r)
                or self.ontology.locations_by_organ.get(primary_organ, {}).get(r, {}).get("uberon_id", "")
                or self.ontology.organ_uberon_ids.get(primary_organ, "")
            )
            for r in top_rois
        }

        tau, tau_conf = infer_task_type(norm_query, " ".join(ev_snippets[:5]))
        note_str = "Path B open-data substitute (Stanford MedCaseReasoning + Uberon); NOT MIMIC-IV-Note v2.2."
        if lay_expansions:
            note_str += f" Lay terms mapped: {', '.join(lay_expansions[:3])}."
        return CSGOutput(
            query=query,
            organ=primary_organ,
            task_type=tau,
            roi_locations=top_rois,
            secondary_organs=secondary_organs,
            organ_scores={k: round(v, 4) for k, v in list(norm_org_scores.items())[:5]},
            location_scores={k: round(v, 4) for k, v in list(norm_loc_scores.items())[:max_rois]},
            organ_uberon_id=self.ontology.organ_uberon_ids.get(primary_organ, ""),
            location_uberon_ids=roi_uberon,
            retrieved_units=retrieved_meta,
            mode="rag",
            backend=f"path_b_medcasereasoning_{self.index.embedder_kind}",
            tau_confidence=tau_conf,
            notes=note_str,
        )

    def _ground_baseline_no_rag(self, query: str, max_rois: int = 5) -> CSGOutput:
        low = query.lower()
        scores: dict[str, float] = {}
        for org, kws in _BASELINE_KEYWORDS.items():
            hits = sum(1 for kw in kws if kw in low)
            if hits > 0:
                scores[org] = float(hits)
        if not scores:
            # Generic fallback when query has no keyword match
            primary_organ = "liver"
            org_scores = {"liver": 1.0}
        else:
            tot = sum(scores.values())
            org_scores = {k: v / tot for k, v in sorted(scores.items(), key=lambda x: -x[1])}
            primary_organ = next(iter(org_scores.keys()))

        # Without SAMe-DB, baseline only returns organ's generic top location names
        default_locs = list(self.ontology.locations_by_organ.get(primary_organ, {}).keys())[:2]
        tau, tau_conf = infer_task_type(query, "")
        return CSGOutput(
            query=query,
            organ=primary_organ,
            task_type=tau,
            roi_locations=default_locs[:max_rois],
            organ_scores={k: round(v, 4) for k, v in list(org_scores.items())[:5]},
            organ_uberon_id=self.ontology.organ_uberon_ids.get(primary_organ, ""),
            mode="baseline_no_rag",
            backend="keyword_baseline_no_rag",
            tau_confidence=tau_conf,
            notes="No-RAG baseline using keyword heuristics only.",
        )


def _set_f1(pred: set[str], gold: set[str]) -> tuple[float, float, float]:
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    if not pred or not gold:
        return 0.0, 0.0, 0.0
    tp = len(pred & gold)
    p = tp / len(pred)
    r = tp / len(gold)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


def evaluate_csg_holdout(
    grounder: ClinicalSemanticsGrounder,
    holdout_units: list[SemanticUnit],
    mode: str = "rag",
    max_rois: int = 3,
) -> dict[str, Any]:
    """Evaluate CSG on held-out real PMC-Patients units (same metric family as Fig. 4).

    IMPORTANT: Uses symptom-only text `u.s_symptom` with explicit organ words masked out
    so evaluation tests genuine symptom-to-organ/location grounding without label leakage.
    """
    from same_proto.csg.distill import _ORG_LEAK_WORDS

    org_f1s: list[float] = []
    loc_f1s: list[float] = []
    loc_ps: list[float] = []
    loc_rs: list[float] = []
    overgen: list[float] = []
    subset_hits = 0
    org_hits = 0

    tp_org = fp_org = fn_org = 0
    tp_loc = fp_loc = fn_loc = 0

    for u in holdout_units:
        q = _ORG_LEAK_WORDS.sub("", u.s_symptom)
        q = re.sub(r"\s+", " ", q).strip(" ;,.")
        if len(q) < 4:
            q = u.s_symptom

        out = grounder.ground(q, max_rois=max_rois, mode=mode)

        gold_org = {u.o_organ}
        pred_org = {out.organ} | set(out.secondary_organs[:1]) if out.secondary_organs else {out.organ}
        # Primary organ exact accuracy
        if out.organ == u.o_organ:
            org_hits += 1

        _, _, of1 = _set_f1(pred_org, gold_org)
        org_f1s.append(of1)
        tp_org += len(pred_org & gold_org)
        fp_org += len(pred_org - gold_org)
        fn_org += len(gold_org - pred_org)

        gold_loc = set(u.a_locations)
        pred_loc = set(out.roi_locations)
        lp, lr, lf1 = _set_f1(pred_loc, gold_loc)
        loc_ps.append(lp)
        loc_rs.append(lr)
        loc_f1s.append(lf1)
        overgen.append(len(pred_loc - gold_loc) / max(1, len(pred_loc)))
        if pred_loc == gold_loc:
            subset_hits += 1
        tp_loc += len(pred_loc & gold_loc)
        fp_loc += len(pred_loc - gold_loc)
        fn_loc += len(gold_loc - pred_loc)

    n = max(1, len(holdout_units))
    micro_org = (2 * tp_org / (2 * tp_org + fp_org + fn_org)) if (2 * tp_org + fp_org + fn_org) > 0 else 0.0
    micro_loc = (2 * tp_loc / (2 * tp_loc + fp_loc + fn_loc)) if (2 * tp_loc + fp_loc + fn_loc) > 0 else 0.0

    return {
        "mode": mode,
        "dataset": "Stanford MedCaseReasoning held-out (Path B; NOT MIMIC-IV-Note v2.2)",
        "n_queries": len(holdout_units),
        "organ_top1_acc": round(org_hits / n, 4),
        "organ_f1_macro": round(float(np.mean(org_f1s)), 4),
        "organ_f1_micro": round(micro_org, 4),
        "location_f1_macro": round(float(np.mean(loc_f1s)), 4),
        "location_f1_micro": round(micro_loc, 4),
        "location_precision_macro": round(float(np.mean(loc_ps)), 4),
        "location_recall_macro": round(float(np.mean(loc_rs)), 4),
        "overgeneration_macro": round(float(np.mean(overgen)), 4),
        "subset_acc": round(subset_hits / n, 4),
    }
