"""Deterministic normalization and canonical key/context hashing."""

import hashlib
import json
import re
from typing import Any

from app.schemas.memory import ExtractedFact, NormalizedFact

_EMPTY_MARKERS = {"", "unknown", "none", "null", "n/a", "na", "unspecified"}


def normalize_text(text: str) -> str:
    """Trim, collapse whitespace, and lowercase."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    return cleaned.lower()


def normalize_predicate(predicate: str) -> str:
    """Normalize predicate into snake_case identifier."""
    cleaned = normalize_text(predicate)
    cleaned = re.sub(r"[\s\-/]+", "_", cleaned)
    cleaned = re.sub(r"[^a-z0-9_]", "", cleaned)
    return cleaned.strip("_") or "related_to"


def _normalize_ctx_value(val: Any) -> Any:
    if isinstance(val, str):
        v = normalize_text(val)
        return None if v in _EMPTY_MARKERS else v
    if isinstance(val, dict):
        nested = {
            normalize_text(str(k)): _normalize_ctx_value(v)
            for k, v in val.items()
        }
        cleaned = {k: v for k, v in nested.items() if k and v is not None}
        return cleaned or None
    if isinstance(val, list):
        items = [_normalize_ctx_value(item) for item in val]
        cleaned_list = [item for item in items if item is not None]
        return cleaned_list or None
    return val


def normalize_context(context: dict[str, Any] | None) -> tuple[dict[str, Any], str]:
    """Return canonicalized context dict and deterministic SHA-256 hash."""
    if not context:
        empty_hash = hashlib.sha256(b"{}").hexdigest()
        return {}, empty_hash

    normalized: dict[str, Any] = {}
    for key, val in context.items():
        norm_key = normalize_text(str(key))
        if not norm_key or norm_key in _EMPTY_MARKERS:
            continue
        norm_val = _normalize_ctx_value(val)
        if norm_val is not None:
            normalized[norm_key] = norm_val

    canonical_json = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    ctx_hash = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return normalized, ctx_hash


def compute_canonical_key(subject_norm: str, predicate_norm: str, context_hash: str) -> str:
    """Compute stable logical memory key scoped to (subject, predicate, context)."""
    raw = f"{subject_norm}|{predicate_norm}|{context_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_canonical_text(
    subject: str,
    predicate: str,
    value: str,
    context: dict[str, Any],
) -> str:
    """Build deterministic text string for local embedding generation."""
    pred_human = predicate.replace("_", " ").strip()
    base = f"{subject.strip()} {pred_human} {value.strip()}".strip()
    if context:
        ctx_parts = ", ".join(f"{k}={v}" for k, v in sorted(context.items()))
        return f"{base} (context: {ctx_parts})"
    return base


def normalize_fact(fact: ExtractedFact) -> NormalizedFact:
    """Normalize an extracted fact into a deterministic representation."""
    subject_clean = re.sub(r"\s+", " ", fact.subject.strip())
    predicate_clean = normalize_predicate(fact.predicate)
    value_clean = re.sub(r"\s+", " ", fact.value.strip())

    subject_norm = normalize_text(subject_clean)
    predicate_norm = predicate_clean
    value_norm = normalize_text(value_clean)

    norm_context, context_hash = normalize_context(fact.context)
    canonical_key = compute_canonical_key(subject_norm, predicate_norm, context_hash)
    canonical_text = build_canonical_text(subject_clean, predicate_clean, value_clean, norm_context)

    return NormalizedFact(
        subject=subject_clean,
        predicate=predicate_clean,
        value=value_clean,
        subject_norm=subject_norm,
        predicate_norm=predicate_norm,
        value_norm=value_norm,
        context=norm_context,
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

