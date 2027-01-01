"""3-Stage LLM Semantic Distillation + Ontology-Constrained Anatomy Mapping (SAMe Sec. 4.3).

Replaces deterministic regex extraction with SAMe's exact 3-stage LLM pipeline:
  Stage 1 — Symptom/Sign Extraction (NO diagnosis leakage):
            Sees ONLY the presenting clinical text (`case_prompt`). Never sees
            `final_diagnosis` or `diagnostic_reasoning`!
  Stage 2 — Diagnosis-Anchored Organ Assignment:
            Uses `final_diagnosis` + `diagnostic_reasoning` (plus Stage 1 symptoms)
            to assign ONE standardized core organ from SAMe's 11 core organs (or `none`).
  Stage 3 — Ontology-Constrained Anatomy Mapping:
            Presents the EXACT valid Uberon-grounded subregion vocabulary for the
            chosen organ and REJECTS any hallucinated anatomy term not in the ontology!

Supported backends (zero extra pip deps — uses stdlib urllib/requests):
  - `ollama`            : Local offline open-weight LLM (e.g., `qwen2.5:3b`, `llama3.2:3b`)
  - `openai_compatible` : OpenAI, DeepSeek, Qwen/DashScope, Groq, vLLM, LM Studio
  - `gemini`            : Google Gemini REST API
  - `anthropic`         : Anthropic Claude Messages API
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Protocol
import requests

from same_proto.csg.ontology import AnatomyOntology
from same_proto.schemas import CORE_ORGANS, SemanticUnit

csv.field_size_limit(20 * 1024 * 1024)

_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")


class LLMClient(Protocol):
    """Minimal chat-completion interface for any local or cloud LLM backend."""

    model_name: str

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        ...


def _parse_json_response(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_BLOCK_RE.search(text)
        if m:
            return json.loads(m.group(0))
        raise ValueError(f"LLM did not return valid JSON: {text[:240]!r}")


class OllamaClient:
    """Local offline Ollama client (recommended for privacy & zero API cost)."""

    def __init__(self, model_name: str = "qwen2.5:3b", base_url: str = "http://127.0.0.1:11434", timeout: int = 120) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model_name,
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.0},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
        return _parse_json_response(content)


class OpenAICompatibleClient:
    """Works with OpenAI, DeepSeek, Groq, Qwen/DashScope, OpenRouter, vLLM, LM Studio."""

    def __init__(
        self,
        model_name: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: int = 90,
    ) -> None:
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={
                "model": self.model_name,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return _parse_json_response(content)


class GeminiClient:
    """Google Gemini REST API client (`GEMINI_API_KEY` or `GOOGLE_API_KEY`).

    Includes polite per-request pacing (`min_interval_sec`) so free-tier RPM caps
    (e.g., 15 RPM -> ~4.2 s/request) are respected cleanly without burst 429s.
    """

    def __init__(
        self,
        model_name: str = "gemini-flash-lite-latest",
        api_key: str = "",
        timeout: int = 90,
        min_interval_sec: float = 4.2,
    ) -> None:
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout
        self.min_interval_sec = min_interval_sec
        self._last_call_ts = 0.0

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if self.min_interval_sec > 0.0:
            wait = self.min_interval_sec - (time.monotonic() - self._last_call_ts)
            if wait > 0:
                time.sleep(wait)
        self._last_call_ts = time.monotonic()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        resp = requests.post(
            url,
            params={"key": self.api_key},
            json={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        return _parse_json_response(text)


class AnthropicClient:
    """Anthropic Claude Messages API client (`ANTHROPIC_API_KEY`)."""

    def __init__(self, model_name: str = "claude-haiku-4-5", api_key: str = "", timeout: int = 90) -> None:
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model_name,
                "max_tokens": 512,
                "temperature": 0.0,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        text = resp.json()["content"][0]["text"]
        return _parse_json_response(text)


def create_llm_client(backend: str, model_name: str = "", base_url: str = "") -> LLMClient:
    """Factory creating a live LLM client from environment variables / local Ollama."""
    if backend == "ollama":
        return OllamaClient(
            model_name=model_name or "qwen2.5:3b",
            base_url=base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        )
    if backend == "openai_compatible":
        key = (
            os.environ.get("OPENAI_API_KEY")
            or os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("GROQ_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
            or ""
        )
        if not key:
            raise EnvironmentError("Set OPENAI_API_KEY (or DEEPSEEK_API_KEY / GROQ_API_KEY / OPENROUTER_API_KEY).")
        return OpenAICompatibleClient(
            model_name=model_name or "gpt-4o-mini",
            api_key=key,
            base_url=base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
    if backend == "gemini":
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        if not key:
            raise EnvironmentError("Set GEMINI_API_KEY or GOOGLE_API_KEY.")
        return GeminiClient(model_name=model_name or "gemini-2.5-flash", api_key=key)
    if backend == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY") or ""
        if not key:
            raise EnvironmentError("Set ANTHROPIC_API_KEY.")
        return AnthropicClient(model_name=model_name or "claude-haiku-4-5", api_key=key)
    raise ValueError(f"Unsupported LLM backend: {backend}")


# ---------------------------------------------------------------------------
# Exact SAMe 3-Stage Prompts (Sec. 4.3, pp. 17-18)
# ---------------------------------------------------------------------------

STAGE1_SYSTEM = (
    "You are a clinical information extractor performing Stage 1 of SAMe semantic distillation. "
    "Extract ONLY presenting symptoms, physical signs, and objective clinical complaints from the "
    "patient presentation text. STRICT RULE: DO NOT include final diagnoses, suspected disease labels, "
    "or treatment decisions. Return strict JSON: {\"symptoms\": [\"...\"], \"symptom_summary\": \"...\"}."
)

STAGE2_SYSTEM = (
    "You are a physician annotator performing Stage 2 of SAMe semantic distillation "
    "(diagnosis-anchored organ assignment). Given the confirmed diagnosis, clinical reasoning, "
    "and extracted symptoms, assign the SINGLE primary ultrasound-relevant target organ from the "
    "allowed list below, or \"none\" if the primary pathology is not in these 11 organs. "
    "Respect kidney laterality (left_kidney vs right_kidney). "
    "Allowed organs: " + ", ".join(CORE_ORGANS) + ", none. "
    "Return strict JSON: {\"organ\": \"<allowed_organ_or_none>\", \"diagnosis_anchor\": \"...\", \"confidence\": 0.0}."
)

STAGE3_SYSTEM = (
    "You are an anatomy ontology mapper performing Stage 3 of SAMe semantic distillation. "
    "Given the target organ, clinical evidence, and the ALLOWED ONTOLOGY TERMS list for that organ, "
    "select 1 to 5 anatomical locations strictly from the allowed list. "
    "NEVER invent terms outside the allowed list. "
    "Return strict JSON: {\"locations\": [\"<exact term from allowed list>\"], \"evidence_quote\": \"...\"}."
)


def _call_with_retry(client: LLMClient, system_prompt: str, user_prompt: str, max_retries: int = 4) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return client.complete_json(system_prompt, user_prompt)
        except requests.HTTPError as exc:
            last_err = exc
            status = exc.response.status_code if exc.response is not None else 0
            if status == 429 and attempt < max_retries:
                ra = exc.response.headers.get("Retry-After") if exc.response is not None else None
                sleep_s = float(ra) if (ra and ra.isdigit()) else min(65.0, 15.0 * (2 ** attempt))
                time.sleep(sleep_s)
                continue
            if 500 <= status < 600 and attempt < max_retries:
                time.sleep(3.0 * (attempt + 1))
                continue
            break
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after {max_retries + 1} attempts: {last_err}")


def distill_single_case_3stage(
    client: LLMClient,
    ontology: AnatomyOntology,
    case_prompt: str,
    final_diagnosis: str,
    diagnostic_reasoning: str,
    title: str = "",
    pmcid: str = "",
    journal: str = "",
    article_link: str = "",
    pub_date: str = "",
    unit_id: str = "",
) -> tuple[SemanticUnit | None, dict[str, Any]]:
    """Run SAMe's exact 3-stage LLM distillation + Uberon ontology constraint on ONE case.

    Returns `(unit_or_none, audit_dict)` including any rejected out-of-ontology terms!
    """
    audit: dict[str, Any] = {"pmcid": pmcid, "model": client.model_name, "rejected_locations": []}

    # STAGE 1: Symptom extraction — STRICTLY NO diagnosis or reasoning passed in!
    s1_user = f"Presenting clinical text:\n{case_prompt[:1400]}"
    s1 = _call_with_retry(client, STAGE1_SYSTEM, s1_user)
    symptoms_list = [str(x).strip() for x in (s1.get("symptoms") or []) if str(x).strip()]
    symptom_summary = str(s1.get("symptom_summary") or "; ".join(symptoms_list)).strip()
    if not symptom_summary:
        audit["skipped"] = "empty_stage1_symptoms"
        return None, audit
    audit["stage1_symptoms"] = symptom_summary[:200]

    # STAGE 2: Diagnosis-anchored organ assignment (uses final_diagnosis + reasoning)
    s2_user = (
        f"Confirmed diagnosis: {final_diagnosis}\n"
        f"Case title: {title}\n"
        f"Presenting symptoms (Stage 1): {symptom_summary}\n"
        f"Diagnostic reasoning excerpt: {diagnostic_reasoning[:1200]}"
    )
    s2 = _call_with_retry(client, STAGE2_SYSTEM, s2_user)
    raw_organ = str(s2.get("organ") or "none").strip().lower().replace(" ", "_")
    if raw_organ not in CORE_ORGANS:
        audit["skipped"] = f"non_core_or_invalid_organ:{raw_organ}"
        return None, audit
    dx_anchor = str(s2.get("diagnosis_anchor") or final_diagnosis).strip()
    audit["stage2_organ"] = raw_organ

    # STAGE 3: Ontology-constrained anatomy mapping (strict whitelist enforcement!)
    allowed_locs = sorted(ontology.locations_by_organ.get(raw_organ, {}).keys())
    allowed_set = {loc.lower(): loc for loc in allowed_locs}
    organ_fallback = raw_organ.replace("_", " ")

    s3_user = (
        f"Target organ: {raw_organ}\n"
        f"Diagnosis anchor: {dx_anchor}\n"
        f"Case title: {title}\n"
        f"Clinical reasoning: {diagnostic_reasoning[:1400]}\n\n"
        f"ALLOWED ONTOLOGY TERMS (Uberon-grounded, select ONLY exact strings from this list):\n"
        + "\n".join(f"- {loc}" for loc in allowed_locs)
    )
    s3 = _call_with_retry(client, STAGE3_SYSTEM, s3_user)
    raw_locs = [str(x).strip() for x in (s3.get("locations") or []) if str(x).strip()]

    # STRICT ONTOLOGY CONSTRAINT: keep ONLY exact ontology members; log rejected hallucinations!
    valid_locs: list[str] = []
    valid_uids: list[str] = []
    seen: set[str] = set()
    for rl in raw_locs:
        key = rl.lower()
        if key in allowed_set:
            canon = allowed_set[key]
            if canon not in seen:
                seen.add(canon)
                valid_locs.append(canon)
                valid_uids.append(ontology.locations_by_organ[raw_organ][canon].get("uberon_id", ""))
        else:
            audit["rejected_locations"].append(rl)

    if not valid_locs:
        # Honest fallback to standardized organ term with verified Uberon ID
        valid_locs = [organ_fallback]
        valid_uids = [ontology.organ_uberon_ids.get(raw_organ, "")]
        audit["used_organ_fallback"] = True

    quote = str(s3.get("evidence_quote") or diagnostic_reasoning[:360]).strip()
    if article_link:
        quote = f"{quote[:340]} [{journal}, {pub_date}, {article_link}]"

    unit = SemanticUnit(
        unit_id=unit_id or f"mcr_llm_{pmcid}_{raw_organ}",
        s_symptom=symptom_summary,
        d_diagnosis=dx_anchor,
        o_organ=raw_organ,
        a_locations=valid_locs[:5],
        b_evidence=quote,
        source_dataset="MedCaseReasoning+3StageLLM",
        patient_uid=pmcid,
        pmid=pmcid,
        organ_uberon_id=ontology.organ_uberon_ids.get(raw_organ, ""),
        location_uberon_ids=valid_uids[:5],
    )
    return unit, audit


def distill_medcasereasoning_llm(
    csv_path: Path,
    ontology: AnatomyOntology,
    client: LLMClient,
    checkpoint_path: Path,
    max_cases: int = 500,
    progress_cb: Callable[[int, int, int], None] | None = None,
) -> tuple[list[SemanticUnit], list[SemanticUnit], list[SemanticUnit], dict[str, Any]]:
    """Run resumable 3-stage LLM distillation over `medcasereasoning_core.csv`.

    Checkpoints every processed row to `checkpoint_path` (JSONL) so long local CPU runs
    can pause and resume cleanly with zero lost work.
    """
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    processed_ids: set[str] = set()
    splits: dict[str, list[SemanticUnit]] = {"train": [], "val": [], "test": []}
    rejected_total = 0
    fallback_total = 0
    skipped_total = 0
    errors_total = 0

    # Resume existing checkpoint if present
    if checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                processed_ids.add(rec["pmcid"])
                if rec.get("unit"):
                    splits[rec.get("split", "train")].append(SemanticUnit.from_dict(rec["unit"]))
                if rec.get("audit", {}).get("used_organ_fallback"):
                    fallback_total += 1
                rejected_total += len(rec.get("audit", {}).get("rejected_locations", []))
                if rec.get("audit", {}).get("skipped"):
                    skipped_total += 1

    scanned = len(processed_ids)
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f_in, checkpoint_path.open(
        "a", encoding="utf-8"
    ) as f_ckpt:
        reader = csv.DictReader(f_in)
        for row in reader:
            if scanned >= max_cases:
                break
            pmcid = (row.get("pmcid") or "").strip()
            if not pmcid or pmcid in processed_ids:
                continue
            split = (row.get("split") or "train").strip().lower()
            if split not in splits:
                split = "train"
            scanned += 1
            processed_ids.add(pmcid)

            try:
                unit, audit = distill_single_case_3stage(
                    client=client,
                    ontology=ontology,
                    case_prompt=(row.get("case_prompt") or "").strip(),
                    final_diagnosis=(row.get("final_diagnosis") or "").strip(),
                    diagnostic_reasoning=(row.get("diagnostic_reasoning") or "").strip(),
                    title=(row.get("title") or "").strip(),
                    pmcid=pmcid,
                    journal=(row.get("journal") or "").strip(),
                    article_link=(row.get("article_link") or "").strip(),
                    pub_date=(row.get("publication_date") or "").strip(),
                    unit_id=f"mcr_llm_{pmcid}_{scanned}",
                )
            except Exception as exc:
                errors_total += 1
                unit, audit = None, {"pmcid": pmcid, "skipped": f"error:{exc}"}

            f_ckpt.write(
                json.dumps(
                    {"pmcid": pmcid, "split": split, "unit": unit.to_dict() if unit else None, "audit": audit},
                    ensure_ascii=False,
                )
                + "\n"
            )
            f_ckpt.flush()

            if unit is not None:
                splits[split].append(unit)
                if audit.get("used_organ_fallback"):
                    fallback_total += 1
                rejected_total += len(audit.get("rejected_locations", []))
            else:
                skipped_total += 1

            if progress_cb:
                progress_cb(scanned, max_cases, sum(len(v) for v in splits.values()))

    all_u = splits["train"] + splits["val"] + splits["test"]
    org_counts: dict[str, int] = {}
    for u in all_u:
        org_counts[u.o_organ] = org_counts.get(u.o_organ, 0) + 1
    stats = {
        "source": f"Stanford MedCaseReasoning (MIT) + 3-stage LLM ({client.model_name}) + Uberon ontology constraint",
        "rows_scanned": scanned,
        "train_units": len(splits["train"]),
        "val_units": len(splits["val"]),
        "test_units": len(splits["test"]),
        "total_units": len(all_u),
        "units_per_organ": dict(sorted(org_counts.items())),
        "rejected_hallucinated_locations": rejected_total,
        "organ_fallback_units": fallback_total,
        "skipped_cases": skipped_total,
        "error_cases": errors_total,
        "checkpoint_path": str(checkpoint_path),
    }
    return splits["train"], splits["val"], splits["test"], stats
