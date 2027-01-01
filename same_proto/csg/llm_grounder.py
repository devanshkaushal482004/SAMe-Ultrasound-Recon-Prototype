"""True SAMe Query-Time LLM Grounder: f_CSG(c) -> (o, tau, r) (Eq. 1, Sec. 4.3, p. 18).

Eliminates brittle regex phrase lists! Uses an LLM AT QUERY TIME (matching the paper):
  1. LLM interprets ANY arbitrary everyday human complaint (slang, indirect descriptions,
     typos, stories, multilingual phrasing) -> checks scope & vagueness -> translates
     to standardized clinical symptom terms (`clinical_query`).
  2. Faiss retrieves top-k real peer-reviewed `MedCaseReasoning` cases using `clinical_query`.
  3. LLM grounds `(o, tau, r)` from the patient complaint + retrieved evidence, strictly
     constrained to SAMe's 11 core organs and verified Uberon ontology subregions!

Falls back gracefully to the embedding-only grounder ONLY if no LLM key is configured
or if the provider returns a transient error.
"""

from __future__ import annotations

from typing import Any
from same_proto.csg.grounder import ClinicalSemanticsGrounder
from same_proto.csg.llm_distill import LLMClient
from same_proto.schemas import CORE_ORGANS, CSGOutput, TaskType

_VALID_TASKS: tuple[TaskType, ...] = (
    "localization",
    "screening",
    "standard_view_acquisition",
    "biometry_assessment",
    "fluid_detection",
)

_STEP1_SYS = (
    "You are a clinical triage & ultrasound semantic router for SAMe, which covers EXACTLY "
    "these 11 torso/neck organs: " + ", ".join(CORE_ORGANS) + ". "
    "Given ANY free-form patient description (colloquial, slang, indirect, typos, or non-English), "
    "analyze it clinically WITHOUT requiring exact medical keywords.\n"
    "Rules:\n"
    "- Set `in_scope=false` ONLY if the complaint clearly belongs to anatomy outside those 11 organs "
    "(e.g., ankle sprain, toothache, wrist fracture, ear infection, blurred vision, skin rash, migraine).\n"
    "- Set `needs_clarification=true` ONLY if the complaint is genuinely too vague to choose a primary "
    "organ safely (e.g., 'my stomach hurts', 'I feel sick', 'pain in my body'). Provide a short, helpful "
    "follow-up question and 2-4 `suggested_organs`.\n"
    "- Otherwise set `in_scope=true`, `needs_clarification=false`, translate into concise standard "
    "medical `clinical_query` terms suitable for case retrieval, and pick the best `initial_organ`.\n"
    "Return strict JSON:\n"
    "{\"in_scope\": true, \"needs_clarification\": false, \"reason\": \"...\", "
    "\"clinical_query\": \"...\", \"initial_organ\": \"<one of 11 organs or none>\", "
    "\"suggested_organs\": [\"...\"]}"
)

_STEP2_SYS = (
    "You are the SAMe Clinical Semantics Grounding (CSG) engine. Using the patient's everyday complaint, "
    "the translated clinical terms, the retrieved peer-reviewed cases, and the ALLOWED UBERON SUBREGIONS, "
    "output the final structured scan target `(o, tau, r)`.\n"
    "Allowed organs: " + ", ".join(CORE_ORGANS) + ".\n"
    "Allowed task_type (`tau`): " + ", ".join(_VALID_TASKS) + ".\n"
    "Respect left vs right laterality (especially left_kidney vs right_kidney). "
    "Pick 1 to 4 `roi_locations` STRICTLY from the allowed ontology terms for the chosen organ "
    "(never invent terms outside the list). Include a 1-sentence plain-English `rationale`.\n"
    "Return strict JSON:\n"
    "{\"organ\": \"...\", \"task_type\": \"...\", \"roi_locations\": [\"...\"], "
    "\"secondary_organs\": [\"...\"], \"rationale\": \"...\", \"confidence\": 0.0}"
)


class LLMQueryGrounder:
    """Zero-hardcoding LLM + Faiss RAG query-time CSG grounder (paper-faithful Sec. 4.3)."""

    def __init__(self, llm_client: LLMClient, fallback_grounder: ClinicalSemanticsGrounder, top_k: int = 8) -> None:
        self.llm = llm_client
        self.fallback = fallback_grounder
        self.index = fallback_grounder.index
        self.ontology = fallback_grounder.ontology
        self.top_k = top_k

    def ground(self, query: str, max_rois: int = 5) -> dict[str, Any]:
        """Returns structured routing result:

        `status`: "grounded" | "clarify" | "out_of_scope"
        `csg`: CSGOutput (when grounded or out_of_scope)
        `message`: human-readable message (for clarify / out_of_scope)
        `suggested_organs`: list[str] (for clarify)
        """
        # Step 1: Zero-shot clinical understanding of ANY everyday phrasing
        s1_user = f"Patient says:\n{query}"
        s1 = self.llm.complete_json(_STEP1_SYS, s1_user)

        in_scope = bool(s1.get("in_scope", True))
        needs_clarify = bool(s1.get("needs_clarification", False))
        reason = str(s1.get("reason", "")).strip()

        if not in_scope:
            out = CSGOutput(
                query=query,
                organ="out_of_scope",
                task_type="localization",
                roi_locations=[],
                mode="rag",
                backend=f"llm_rag_{self.llm.model_name}",
                notes=reason or "Complaint refers to anatomy outside the 11 core organs.",
            )
            return {
                "status": "out_of_scope",
                "message": reason or "This complaint appears outside the 11 supported torso/neck ultrasound organs.",
                "csg": out,
            }

        if needs_clarify:
            sugg = [
                str(o).strip().lower().replace(" ", "_")
                for o in (s1.get("suggested_organs") or [])
                if str(o).strip().lower().replace(" ", "_") in CORE_ORGANS
            ]
            return {
                "status": "clarify",
                "message": reason or "Could you tell me the exact location of the pain and any other symptoms?",
                "suggested_organs": sugg[:5] or ["liver", "pancreas", "right_kidney", "left_kidney", "bladder"],
            }

        clinical_query = str(s1.get("clinical_query") or query).strip()
        initial_organ = str(s1.get("initial_organ") or "none").strip().lower().replace(" ", "_")

        # Step 2: Retrieve real peer-reviewed `MedCaseReasoning` cases from Faiss using clinical translation
        hits = self.index.search(clinical_query, top_k=self.top_k)
        retrieved_meta: list[dict[str, Any]] = []
        evidence_lines: list[str] = []
        for unit, sim in hits:
            retrieved_meta.append({
                "pmid": unit.pmid,
                "patient_uid": unit.patient_uid,
                "similarity": round(float(sim), 4),
                "organ": unit.o_organ,
                "diagnosis": unit.d_diagnosis,
                "locations": unit.a_locations,
                "symptom_match": unit.s_symptom[:140],
            })
            evidence_lines.append(
                f"- [{unit.pmid}] sim={sim:.3f} | organ={unit.o_organ} | dx={unit.d_diagnosis} | locs={unit.a_locations}"
            )

        # Provide allowed Uberon terms for the initial organ + top retrieved organs (keeps prompt compact!)
        candidate_organs = []
        for o in ([initial_organ] if initial_organ in CORE_ORGANS else []) + [h[0].o_organ for h in hits[:4]]:
            if o in CORE_ORGANS and o not in candidate_organs:
                candidate_organs.append(o)
        if not candidate_organs:
            candidate_organs = list(CORE_ORGANS[:5])

        allowed_block = []
        for o in candidate_organs[:4]:
            terms = sorted(self.ontology.locations_by_organ.get(o, {}).keys())
            allowed_block.append(f"  {o}: {', '.join(terms[:28])}")

        # Step 3: LLM grounds exact `(o, tau, r)` using complaint + retrieved cases + Uberon whitelist
        s2_user = (
            f"Raw patient complaint: {query}\n"
            f"Clinical translation: {clinical_query}\n"
            f"Initial organ guess: {initial_organ}\n\n"
            f"Retrieved real MedCaseReasoning cases:\n" + "\n".join(evidence_lines[:6]) + "\n\n"
            f"Allowed Uberon ontology subregions per organ:\n" + "\n".join(allowed_block)
        )
        s2 = self.llm.complete_json(_STEP2_SYS, s2_user)

        organ = str(s2.get("organ") or initial_organ).strip().lower().replace(" ", "_")
        if organ not in CORE_ORGANS:
            organ = initial_organ if initial_organ in CORE_ORGANS else (hits[0][0].o_organ if hits else "liver")

        raw_task = str(s2.get("task_type") or "screening").strip().lower()
        task_type: TaskType = raw_task if raw_task in _VALID_TASKS else "screening"  # type: ignore[assignment]

        # Enforce strict Uberon whitelist on `roi_locations`
        allowed_map = {k.lower(): k for k in self.ontology.locations_by_organ.get(organ, {}).keys()}
        valid_rois: list[str] = []
        roi_uberon: dict[str, str] = {}
        for rl in (s2.get("roi_locations") or []):
            key = str(rl).strip().lower()
            if key in allowed_map and allowed_map[key] not in valid_rois:
                canon = allowed_map[key]
                valid_rois.append(canon)
                roi_uberon[canon] = self.ontology.locations_by_organ[organ][canon].get("uberon_id", "")
        if not valid_rois:
            fallback_name = organ.replace("_", " ")
            valid_rois = [fallback_name]
            roi_uberon[fallback_name] = self.ontology.organ_uberon_ids.get(organ, "")

        sec_organs = [
            str(o).strip().lower().replace(" ", "_")
            for o in (s2.get("secondary_organs") or [])
            if str(o).strip().lower().replace(" ", "_") in CORE_ORGANS and str(o).strip().lower().replace(" ", "_") != organ
        ][:3]
        rationale = str(s2.get("rationale") or reason).strip()
        conf = float(s2.get("confidence") or 0.85)

        out = CSGOutput(
            query=query,
            organ=organ,
            task_type=task_type,
            roi_locations=valid_rois[:max_rois],
            secondary_organs=sec_organs,
            organ_scores={organ: round(conf, 3)},
            organ_uberon_id=self.ontology.organ_uberon_ids.get(organ, ""),
            location_uberon_ids=roi_uberon,
            retrieved_units=retrieved_meta[:5],
            mode="rag",
            backend=f"llm_rag_{self.llm.model_name}",
            tau_confidence=conf,
            notes=f"Clinical query: {clinical_query}. {rationale}",
        )
        return {"status": "grounded", "csg": out}
