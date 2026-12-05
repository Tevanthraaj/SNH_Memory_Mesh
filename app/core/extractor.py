
"""Groq LLM integration for structured fact extraction, equivalence tie-breaking, and grounded synthesis."""

import json
import logging
from threading import Lock

from groq import Groq

from app.config import Settings, get_settings
from app.schemas.memory import (
    CandidateMatch,
    ExtractedFact,
    NormalizedFact,
    RetrievedMemoryItem,
)

logger = logging.getLogger(__name__)


_EXTRACTION_SYSTEM_PROMPT = """You are a precise knowledge extraction engine for a
domain-agnostic, conflict-aware long-term memory system.

Extract every distinct atomic factual claim from the user's input.

Return strict JSON matching this structure:
{
  "facts": [
    {
      "subject": "canonical entity identifier",
      "predicate": "canonical snake_case relationship or attribute",
      "value": "concise factual value",
      "context": {},
      "valid_from": null,
      "valid_to": null,
      "is_update_claim": false,
      "uncertainty_markers": [],
      "confidence": 0.85,
      "reasoning": "brief explanation"
    }
  ]
}

ENTITY AND RELATION NORMALIZATION RULES:

1. Represent subjects consistently.
   - Use lowercase snake_case identifiers.
   - "Production Server", "production server", and
     "production_server" should use "production_server".
   - Preserve meaningful entity distinctions.
   - Do not assume two differently named entities are identical
     without sufficient evidence.

2. Represent predicates consistently.
   - Use concise, lowercase snake_case identifiers.
   - Prefer stable attributes or relationships over vague verbs.
   - For example, express a server's Python version using
     subject="production_server",
     predicate="python_version",
     value="3.10".
   - "Production server uses Python 3.10" and
     "Production server Python version is 3.10" should
     use the same subject and predicate.
   - Do not invent relationships or collapse genuinely different
     predicates into one.

3. Separate subject, predicate, and value.
   - The subject identifies the entity.
   - The predicate identifies the property or relationship.
   - The value contains the property's value or related entity.
   - Do not place an attribute name inside the subject when
     the statement describes a property of an existing entity.

4. Preserve context.
   - Extract relevant environment, location, organization,
     time scope, and other contextual information.
   - Example: {"environment": "production"}.
   - Use an empty object when no context is established.
   - Never invent context to force two facts to match.
   - Preserve distinctions such as production and development.

5. Preserve temporal information.
   - Set is_update_claim=true only when the statement explicitly
     describes a change or transition.
   - Examples: "migrated to", "upgraded to", "changed to",
     "switched to", "now uses", "no longer uses".
   - Extract valid_from and valid_to only when supported by
     the statement.
   - Do not invent timestamps.
   - A statement describing a current value without indicating
     a transition is not automatically an update claim.

6. Preserve uncertainty.
   - Record hedging and weak attribution in uncertainty_markers.
   - Examples: maybe, possibly, rumored, unconfirmed, might.
   - Reduce confidence below 0.55 when the claim is materially
     uncertain.
   - Do not confuse source reliability with extraction confidence.

7. Confidence must be between 0.0 and 1.0.
   - Reflect how clearly the statement supports the extracted fact.
   - Do not assign high confidence to ambiguous interpretations.

8. Extract only claims supported by the input.
   - Do not add assumptions, inferred facts, or external knowledge.
   - Do not merge distinct facts.
   - Return valid JSON only.
"""


class GroqExtractor:
    """Bounded LLM helper using Groq for language interpretation only."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client: Groq | None = None
        self._client_lock = Lock()

    def _get_client(self) -> Groq:
        """Initialize the Groq client once, including under concurrent requests."""
        if not self._settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is not configured.")

        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self._client = Groq(
                        api_key=self._settings.groq_api_key
                    )

        return self._client

    def extract_facts(self, text: str) -> list[ExtractedFact]:
        """Extract structured atomic facts from natural-language text."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must not be empty.")

        client = self._get_client()

        response = client.chat.completions.create(
            model=self._settings.groq_model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": _EXTRACTION_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": text.strip(),
                },
            ],
        )

        raw_content = response.choices[0].message.content or "{}"

        try:
            payload = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            logger.exception("Groq returned invalid JSON during extraction.")
            raise ValueError(
                "The extraction service returned invalid structured data."
            ) from exc

        if not isinstance(payload, dict):
            raise ValueError("Groq returned an invalid extraction structure.")

        raw_facts = payload.get("facts")

        if not isinstance(raw_facts, list) or not raw_facts:
            raise ValueError(
                "Groq returned no structured facts for the supplied input."
            )

        facts: list[ExtractedFact] = []

        for index, item in enumerate(raw_facts):
            if not isinstance(item, dict):
                logger.warning(
                    "Skipping invalid extracted fact at index %d.",
                    index,
                )
                continue

            try:
                fact = ExtractedFact.model_validate(item)
                facts.append(fact)
            except Exception as exc:
                logger.warning(
                    "Skipping invalid extracted fact at index %d: %s",
                    index,
                    exc,
                )

        if not facts:
            raise ValueError(
                "No valid ExtractedFact objects were parsed from Groq output."
            )

        return facts

    def check_semantic_equivalence(
        self,
        fact: NormalizedFact,
        candidate: CandidateMatch,
    ) -> bool:
        """
        Advisory tie-breaker for borderline similarity candidates.

        Returns True only when both records express the same real-world
        fact with equivalent subject, predicate, value, and context.
        Different values must not be treated as duplicates.
        """
        try:
            client = self._get_client()

            existing = {
                "subject": candidate.subject,
                "predicate": candidate.predicate,
                "value": candidate.value,
                "context": candidate.context,
            }

            incoming = {
                "subject": fact.subject,
                "predicate": fact.predicate,
                "value": fact.value,
                "context": fact.context,
            }

            prompt = (
                "Determine whether these two records express the exact "
                "same real-world factual claim.\n\n"
                "Consider reasonable paraphrases and synonymous wording.\n"
                "The subject, predicate, value, and relevant context must "
                "refer to the same claim.\n\n"
                "Important rules:\n"
                "- Different values are conflicting claims, not duplicates.\n"
                "- Different environments or scopes are not equivalent "
                "when those differences change the claim.\n"
                "- Similar wording alone is insufficient.\n"
                "- If uncertain, return false.\n\n"
                f"Existing fact:\n{json.dumps(existing, ensure_ascii=False)}\n\n"
                f"Incoming fact:\n{json.dumps(incoming, ensure_ascii=False)}\n\n"
                'Return JSON only: {"equivalent": true} or '
                '{"equivalent": false}.'
            )

            response = client.chat.completions.create(
                model=self._settings.groq_model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
            )

            raw_content = response.choices[0].message.content or "{}"
            data = json.loads(raw_content)

            # Do not use bool(value): bool("false") is True in Python.
            equivalent = data.get("equivalent")

            if isinstance(equivalent, bool):
                return equivalent

            logger.warning(
                "Equivalence service returned a non-boolean result."
            )
            return False

        except Exception as exc:
            logger.warning(
                "Equivalence tie-breaker failed; defaulting to False: %s",
                exc,
            )
            return False

    def synthesize_answer(
        self,
        query: str,
        items: list[RetrievedMemoryItem],
    ) -> str:
        """Generate an answer grounded strictly in retrieved memory versions."""
        if not items:
            return "No matching memories were found for this query."

        try:
            client = self._get_client()

            serialized = [
                {
                    "memory_id": str(item.memory_id),
                    "version": item.version_number,
                    "status": item.status.value,
                    "subject": item.subject,
                    "predicate": item.predicate,
                    "value": item.value,
                    "context": item.context,
                    "valid_from": (
                        item.valid_from.isoformat()
                        if item.valid_from
                        else None
                    ),
                    "valid_to": (
                        item.valid_to.isoformat()
                        if item.valid_to
                        else None
                    ),
                    "recorded_at": item.recorded_at.isoformat(),
                    "confidence": item.confidence,
                }
                for item in items
            ]

            prompt = (
                "You are answering a question using a retrieved snapshot "
                "of MemoryMesh long-term memory.\n\n"
                "STRICT RULES:\n"
                "1. Use only the supplied memory records.\n"
                "2. Do not invent facts or fill gaps using outside knowledge.\n"
                "3. Distinguish current, superseded, and retracted information.\n"
                "4. Explain contextual differences when facts apply to "
                "different environments or scopes.\n"
                "5. Identify conflicting claims when the records disagree.\n"
                "6. Mention confidence when it is relevant to the answer.\n"
                "7. If the retrieved records do not establish an answer, "
                "say so clearly.\n\n"
                f"User query:\n{query}\n\n"
                "Retrieved memory records:\n"
                f"{json.dumps(serialized, indent=2, ensure_ascii=False)}"
            )

            response = client.chat.completions.create(
                model=self._settings.groq_model,
                temperature=0.1,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
            )

            answer = (
                response.choices[0].message.content or ""
            ).strip()

            if not answer:
                logger.warning("Groq returned an empty synthesized answer.")
                return (
                    "Matching memories were retrieved, but answer "
                    "synthesis returned no content."
                )

            return answer

        except Exception as exc:
            logger.warning("Answer synthesis failed: %s", exc)
            return (
                "Retrieved matching memories "
                "(LLM synthesis unavailable)."
            )
