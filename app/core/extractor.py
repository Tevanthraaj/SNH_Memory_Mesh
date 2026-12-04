"""Groq LLM integration for structured fact extraction, equivalence tie-breaking, and grounded synthesis."""

import json
import logging
from typing import Any

from groq import Groq

from app.config import Settings, get_settings
from app.schemas.memory import (
    CandidateMatch,
    ExtractedFact,
    NormalizedFact,
    RetrievedMemoryItem,
)

logger = logging.getLogger(__name__)

_EXTRACTION_SYSTEM_PROMPT = """You are a precise knowledge extraction engine for a domain-agnostic long-term memory system.
Extract all atomic factual claims from the user's input as strict JSON matching this schema:
{
  "facts": [
    {
      "subject": "entity or concept name",
      "predicate": "concise snake_case relation (e.g., works_at, uses_database, headquarters_location, pricing_tier)",
      "value": "concise factual value",
      "context": {"optional_key": "optional_value"},
      "valid_from": "ISO-8601 datetime string or null",
      "valid_to": "ISO-8601 datetime string or null",
      "is_update_claim": true or false,
      "uncertainty_markers": ["list of hedging/uncertainty words found, or empty"],
      "confidence": 0.0 to 1.0,
      "reasoning": "brief 1-sentence justification"
    }
  ]
}

Rules:
- Keep context flexible and domain-agnostic (e.g. {"environment": "production"}, {"scope": "europe"}, or {} if none).
- Set is_update_claim=true ONLY if the statement explicitly indicates a change/transition over time (e.g., "now", "moved to", "switched to", "upgraded to", "changed to", "as of 2026", "no longer").
- If the statement uses hedging or weak attribution (e.g., "maybe", "possibly", "I heard", "rumored", "unconfirmed", "might"), list those words in uncertainty_markers and lower confidence below 0.55.
- Return valid JSON only."""


class GroqExtractor:
    """Bounded LLM helper using Groq for language interpretation only."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client: Groq | None = None

    def _get_client(self) -> Groq:
        if not self._settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is not configured.")
        if self._client is None:
            self._client = Groq(api_key=self._settings.groq_api_key)
        return self._client

    def extract_facts(self, text: str) -> list[ExtractedFact]:
        """Extract structured atomic facts from natural-language text."""
        client = self._get_client()
        response = client.chat.completions.create(
            model=self._settings.groq_model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
        )
        raw_content = response.choices[0].message.content or "{}"
        payload = json.loads(raw_content)
        raw_facts = payload.get("facts", [])
        if not isinstance(raw_facts, list) or len(raw_facts) == 0:
            raise ValueError(f"Groq returned no structured facts for input: {text!r}")

        facts: list[ExtractedFact] = []
        for item in raw_facts:
            if not isinstance(item, dict):
                continue
            facts.append(ExtractedFact.model_validate(item))
        if not facts:
            raise ValueError("No valid ExtractedFact objects parsed from Groq response.")
        return facts

    def check_semantic_equivalence(self, fact: NormalizedFact, candidate: CandidateMatch) -> bool:
        """Advisory tie-breaker for borderline similarity candidates."""
        try:
            client = self._get_client()
            prompt = (
                "Determine if these two atomic facts express the exact same real-world claim "
                "(paraphrase/synonym) rather than different values.\n"
                f"Existing: ({candidate.subject}, {candidate.predicate}, {candidate.value}, context={candidate.context})\n"
                f"Incoming: ({fact.subject}, {fact.predicate}, {fact.value}, context={fact.context})\n"
                'Respond with JSON: {"equivalent": true or false}'
            )
            response = client.chat.completions.create(
                model=self._settings.groq_model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}],
            )
            data = json.loads(response.choices[0].message.content or "{}")
            return bool(data.get("equivalent", False))
        except Exception as exc:
            logger.warning("Equivalence tie-breaker failed, defaulting to False: %s", exc)
            return False

    def synthesize_answer(self, query: str, items: list[RetrievedMemoryItem]) -> str:
        """Generate a concise answer grounded strictly in retrieved memory versions."""
        if not items:
            return "No matching memories were found for this query."
        try:
            client = self._get_client()
            serialized = [
                {
                    "memory_id": str(i.memory_id),
                    "version": i.version_number,
                    "status": i.status.value,
                    "subject": i.subject,
                    "predicate": i.predicate,
                    "value": i.value,
                    "context": i.context,
                    "valid_from": i.valid_from.isoformat() if i.valid_from else None,
                    "valid_to": i.valid_to.isoformat() if i.valid_to else None,
                    "recorded_at": i.recorded_at.isoformat(),
                    "confidence": i.confidence,
                }
                for i in items
            ]
            prompt = (
                "Answer the user's query using ONLY the retrieved memory records below. "
                "Explicitly distinguish between 'current' and 'superseded' (historical) facts when both appear.\n\n"
                f"Query: {query}\n\n"
                f"Retrieved memories:\n{json.dumps(serialized, indent=2)}"
            )
            response = client.chat.completions.create(
                model=self._settings.groq_model,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}],
            )
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            logger.warning("Answer synthesis failed: %s", exc)
            return "Retrieved matching memories (LLM synthesis unavailable)."

