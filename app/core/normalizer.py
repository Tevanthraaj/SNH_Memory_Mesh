
"""Deterministic normalization and canonical key/context hashing."""

import hashlib
import json
import math
import re
from typing import Any

from app.schemas.memory import ExtractedFact, NormalizedFact


_EMPTY_MARKERS = {
    "",
    "unknown",
    "none",
    "null",
    "n/a",
    "na",
    "unspecified",
}


def normalize_text(text: str) -> str:
    """Trim, collapse whitespace, and lowercase text."""
    if not isinstance(text, str):
        raise TypeError("Text to normalize must be a string.")

    cleaned = re.sub(r"\s+", " ", text.strip())
    return cleaned.lower()


def normalize_subject(subject: str) -> str:
    """
    Normalize entity names into a consistent identifier.

    Examples:
        "Production Server" -> "production_server"
        "production_server" -> "production_server"
        "PRODUCTION  SERVER" -> "production_server"
        "production-server" -> "production_server"
    """
    cleaned = normalize_text(subject)
    cleaned = re.sub(r"[\s-]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)

    return cleaned.strip("_")


_PREDICATE_SYNONYMS: dict[str, str] = {
    "role": "job_title",
    "title": "job_title",
    "job_role": "job_title",
    "position": "job_title",
    "language": "programming_language",
    "coding_language": "programming_language",
    "backend_language": "programming_language",
    "primary_language": "programming_language",
    "residence": "lives_in",
    "resides_in": "lives_in",
    "city_of_residence": "lives_in",
    "home_city": "lives_in",
    "employer": "works_at",
    "employed_by": "works_at",
}


def normalize_predicate(predicate: str) -> str:
    """Normalize predicate formatting into a canonical snake_case identifier."""
    cleaned = normalize_text(predicate)
    cleaned = re.sub(r"[\s/\\-]+", "_", cleaned)
    cleaned = re.sub(r"[^a-z0-9_]", "", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)
    canonical = cleaned.strip("_") or "related_to"
    return _PREDICATE_SYNONYMS.get(canonical, canonical)


def _normalize_context_key(key: Any) -> str:
    """
    Normalize context keys without converting invalid keys into
    the fallback predicate 'related_to'.
    """
    raw_key = normalize_text(str(key))

    if raw_key in _EMPTY_MARKERS:
        return ""

    normalized = re.sub(r"[\s/\\-]+", "_", raw_key)
    normalized = re.sub(r"[^a-z0-9_]", "", normalized)
    normalized = re.sub(r"_+", "_", normalized)

    return normalized.strip("_")


def _normalize_ctx_value(value: Any) -> Any:
    """Recursively normalize context values while preserving data types."""

    if isinstance(value, str):
        normalized = normalize_text(value)
        return None if normalized in _EMPTY_MARKERS else normalized

    if isinstance(value, dict):
        normalized: dict[str, Any] = {}

        entries = sorted(
            value.items(),
            key=lambda item: (str(item[0]).lower(), str(item[0])),
        )

        for key, nested_value in entries:
            normalized_key = _normalize_context_key(key)

            if not normalized_key:
                continue

            if normalized_key in normalized:
                raise ValueError(
                    f"Context contains duplicate normalized key: {normalized_key}"
                )

            normalized_value = _normalize_ctx_value(nested_value)

            if normalized_value is not None:
                normalized[normalized_key] = normalized_value

        return normalized or None

    if isinstance(value, list):
        normalized_items = [
            _normalize_ctx_value(item)
            for item in value
        ]

        cleaned_items = [
            item
            for item in normalized_items
            if item is not None
        ]

        return cleaned_items or None

    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Context cannot contain NaN or infinite numbers.")

    return value


def normalize_context(
    context: dict[str, Any] | None,
) -> tuple[dict[str, Any], str]:
    """
    Return a normalized context dictionary and deterministic SHA-256 hash.

    Dictionary keys are normalized consistently, nested dictionaries are
    processed recursively, and list order is preserved.
    """
    if context is None:
        normalized: dict[str, Any] = {}

    elif not isinstance(context, dict):
        raise TypeError("Fact context must be a dictionary or None.")

    else:
        normalized = {}

        entries = sorted(
            context.items(),
            key=lambda item: (str(item[0]).lower(), str(item[0])),
        )

        for key, value in entries:
            normalized_key = _normalize_context_key(key)

            if not normalized_key:
                continue

            if normalized_key in normalized:
                raise ValueError(
                    f"Context contains duplicate normalized key: {normalized_key}"
                )

            normalized_value = _normalize_ctx_value(value)

            if normalized_value is not None:
                normalized[normalized_key] = normalized_value

    canonical_json = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )

    context_hash = hashlib.sha256(
        canonical_json.encode("utf-8")
    ).hexdigest()

    return normalized, context_hash


def compute_canonical_key(
    subject_norm: str,
    predicate_norm: str,
    context_hash: str,
) -> str:
    """Compute a stable key scoped to subject, predicate, and context."""
    raw = f"{subject_norm}|{predicate_norm}|{context_hash}"

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


def _format_context_value(value: Any) -> str:
    """Format nested context values deterministically for embedding text."""
    if isinstance(value, (dict, list)):
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    return str(value)


def build_canonical_text(
    subject: str,
    predicate: str,
    value: str,
    context: dict[str, Any],
) -> str:
    """Build deterministic text for local embedding generation."""
    predicate_human = predicate.replace("_", " ").strip()

    base = (
        f"{subject.strip()} "
        f"{predicate_human} "
        f"{value.strip()}"
    ).strip()

    if not context:
        return base

    context_parts = ", ".join(
        f"{key}={_format_context_value(context_value)}"
        for key, context_value in sorted(context.items())
    )

    return f"{base} (context: {context_parts})"


def normalize_fact(fact: ExtractedFact) -> NormalizedFact:
    """Normalize an extracted fact into a deterministic representation."""

    subject_clean = re.sub(
        r"\s+",
        " ",
        fact.subject.strip(),
    )

    predicate_clean = normalize_predicate(fact.predicate)

    value_clean = re.sub(
        r"\s+",
        " ",
        fact.value.strip(),
    )

    subject_norm = normalize_subject(subject_clean)
    predicate_norm = predicate_clean
    value_norm = normalize_text(value_clean)

    if not subject_norm:
        raise ValueError("Fact subject cannot be empty.")

    if not value_norm:
        raise ValueError("Fact value cannot be empty.")

    normalized_context, context_hash = normalize_context(fact.context)

    canonical_key = compute_canonical_key(
        subject_norm,
        predicate_norm,
        context_hash,
    )

    canonical_text = build_canonical_text(
        subject_clean,
        predicate_clean,
        value_clean,
        normalized_context,
    )

    return NormalizedFact(
        subject=subject_clean,
        predicate=predicate_clean,
        value=value_clean,
        subject_norm=subject_norm,
        predicate_norm=predicate_norm,
        value_norm=value_norm,
        context=normalized_context,
        context_hash=context_hash,
        canonical_key=canonical_key,
        canonical_text=canonical_text,
        valid_from=fact.valid_from,
        valid_to=fact.valid_to,
        is_update_claim=fact.is_update_claim,
        uncertainty_markers=fact.uncertainty_markers,
        confidence=fact.confidence,
        reasoning=fact.reasoning,
    )
