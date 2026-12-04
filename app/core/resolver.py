"""Deterministic conflict-aware memory resolution engine."""

from datetime import datetime, timezone
from typing import Callable

from app.config import Settings, get_settings
from app.schemas.memory import (
    CandidateMatch,
    NormalizedFact,
    ResolutionDecision,
    ResolutionOutcome,
)

EquivalenceChecker = Callable[[NormalizedFact, CandidateMatch], bool]


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _is_newer_temporal(new_valid_from: datetime | None, existing_valid_from: datetime | None) -> bool:
    if new_valid_from is None:
        return False
    if existing_valid_from is None:
        return True
    new_utc = _ensure_utc(new_valid_from)
    old_utc = _ensure_utc(existing_valid_from)
    assert new_utc is not None and old_utc is not None
    return new_utc > old_utc


class MemoryResolver:
    """Deterministic state machine for resolving incoming facts against existing knowledge."""

    def __init__(
        self,
        settings: Settings | None = None,
        equivalence_checker: EquivalenceChecker | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._equivalence_checker = equivalence_checker

    def resolve(
        self,
        fact: NormalizedFact,
        candidates: list[CandidateMatch],
        source_reliability: float = 0.80,
    ) -> ResolutionDecision:
        """Determine the exact resolution outcome and human-readable explanation."""
        top_candidate = candidates[0] if candidates else None
        base_details = {
            "candidate_count": len(candidates),
            "top_candidate_memory_id": str(top_candidate.memory_id) if top_candidate else None,
            "top_candidate_version_id": str(top_candidate.version_id) if top_candidate else None,
            "top_similarity": round(top_candidate.similarity, 4) if top_candidate else None,
            "top_match_source": top_candidate.match_source if top_candidate else None,
        }

        # 1. Uncertain or unsupported observation check
        if fact.confidence < self._settings.low_confidence_threshold or len(fact.uncertainty_markers) > 0:
            reasons: list[str] = []
            if fact.confidence < self._settings.low_confidence_threshold:
                reasons.append(
                    f"extraction confidence ({fact.confidence:.2f}) is below threshold "
                    f"({self._settings.low_confidence_threshold:.2f})"
                )
            if fact.uncertainty_markers:
                reasons.append(f"uncertainty markers detected: {', '.join(fact.uncertainty_markers)}")

            return ResolutionDecision(
                outcome=ResolutionOutcome.UNCERTAIN_PENDING_REVIEW,
                target_memory_id=top_candidate.memory_id if top_candidate else None,
                target_version_id=top_candidate.version_id if top_candidate else None,
                explanation=(
                    f"Observation queued for review because {' and '.join(reasons)}. "
                    "Established knowledge was not modified."
                ),
                comparison_details={**base_details, "uncertainty_markers": fact.uncertainty_markers},
            )

        # 2. No related candidates found -> accept as new logical memory
        if not candidates:
            return ResolutionDecision(
                outcome=ResolutionOutcome.ACCEPTED_NEW,
                explanation=(
                    f"No related existing memory found for ({fact.subject}, {fact.predicate}). "
                    "Created new logical memory at version 1."
                ),
                comparison_details=base_details,
            )

        # 3. Exact canonical key match (same subject, predicate, and context)
        exact_match = next(
            (c for c in candidates if c.canonical_key == fact.canonical_key),
            None,
        )
        if exact_match is not None:
            return self._resolve_same_key(fact, exact_match, source_reliability, base_details)

        # 4. Same (subject_norm, predicate_norm) but different context_hash -> contextual coexistence
        same_sp_diff_ctx = next(
            (
                c
                for c in candidates
                if c.subject_norm == fact.subject_norm
                and c.predicate_norm == fact.predicate_norm
                and c.context_hash != fact.context_hash
            ),
            None,
        )
        if same_sp_diff_ctx is not None:
            return ResolutionDecision(
                outcome=ResolutionOutcome.CONTEXTUAL_COEXISTENCE,
                target_memory_id=same_sp_diff_ctx.memory_id,
                target_version_id=same_sp_diff_ctx.version_id,
                explanation=(
                    f"Same subject and predicate ({fact.subject}, {fact.predicate}) but distinct context "
                    f"({fact.context or '{}'} vs {same_sp_diff_ctx.context or '{}'}). "
                    "Stored as a coexisting contextual memory without overwriting the existing fact."
                ),
                comparison_details={
                    **base_details,
                    "existing_context": same_sp_diff_ctx.context,
                    "incoming_context": fact.context,
                },
            )

        # 5. Vector-only match (e.g., paraphrased predicate) under the same context
        for cand in candidates:
            if cand.context_hash != fact.context_hash:
                continue
            if cand.similarity >= self._settings.duplicate_similarity_threshold:
                return ResolutionDecision(
                    outcome=ResolutionOutcome.DUPLICATE,
                    target_memory_id=cand.memory_id,
                    target_version_id=cand.version_id,
                    explanation=(
                        f"Semantically equivalent to existing memory v{cand.version_number} "
                        f"(similarity={cand.similarity:.3f}). Attached new evidence without creating a duplicate."
                    ),
                    comparison_details={**base_details, "matched_via": "vector_duplicate"},
                )
            if (
                cand.similarity >= self._settings.borderline_similarity_threshold
                and self._equivalence_checker is not None
                and self._equivalence_checker(fact, cand)
            ):
                return ResolutionDecision(
                    outcome=ResolutionOutcome.DUPLICATE,
                    target_memory_id=cand.memory_id,
                    target_version_id=cand.version_id,
                    explanation=(
                        f"Confirmed semantically equivalent to existing memory v{cand.version_number} "
                        f"(similarity={cand.similarity:.3f}). Attached new evidence without creating a duplicate."
                    ),
                    comparison_details={**base_details, "matched_via": "borderline_equivalence"},
                )

        # 6. Otherwise accept as a distinct new memory
        return ResolutionDecision(
            outcome=ResolutionOutcome.ACCEPTED_NEW,
            explanation=(
                f"Related memories were inspected (top similarity={top_candidate.similarity:.3f}), "
                "but this claim represents a distinct fact. Created new logical memory at version 1."
            ),
            comparison_details=base_details,
        )

    def _resolve_same_key(
        self,
        fact: NormalizedFact,
        existing: CandidateMatch,
        source_reliability: float,
        base_details: dict,
    ) -> ResolutionDecision:
        details = {
            **base_details,
            "existing_value": existing.value,
            "incoming_value": fact.value,
            "existing_version": existing.version_number,
        }

        # Exact normalized value match -> Duplicate
        if fact.value_norm == existing.value_norm:
            return ResolutionDecision(
                outcome=ResolutionOutcome.DUPLICATE,
                target_memory_id=existing.memory_id,
                target_version_id=existing.version_id,
                explanation=(
                    f"Exact normalized match with current v{existing.version_number} "
                    f"({existing.subject} / {existing.predicate} = {existing.value}). "
                    "Attached new provenance without creating a new version."
                ),
                comparison_details={**details, "matched_via": "exact_value"},
            )

        # Differing normalized values under the same (subject, predicate, context):
        # Check explicit update signals before any paraphrase/duplicate check so shared
        # subject+predicate text never masks a genuine value change.
        newer_valid = _is_newer_temporal(fact.valid_from, existing.valid_from)
        higher_authority = (
            source_reliability > existing.confidence and fact.confidence >= existing.confidence
        )

        if fact.is_update_claim or newer_valid:
            signals: list[str] = []
            if fact.is_update_claim:
                signals.append("explicit update phrasing")
            if newer_valid:
                signals.append("newer valid_from timestamp")
            return ResolutionDecision(
                outcome=ResolutionOutcome.UPDATED,
                target_memory_id=existing.memory_id,
                target_version_id=existing.version_id,
                close_previous_valid_to=True,
                explanation=(
                    f"Genuine update detected ({', '.join(signals)}). "
                    f"Superseded v{existing.version_number} ('{existing.value}') with "
                    f"v{existing.version_number + 1} ('{fact.value}') under memory {existing.memory_id}."
                ),
                comparison_details={**details, "update_signals": signals},
            )

        if (
            existing.similarity >= self._settings.borderline_similarity_threshold
            and self._equivalence_checker is not None
            and self._equivalence_checker(fact, existing)
        ):
            return ResolutionDecision(
                outcome=ResolutionOutcome.DUPLICATE,
                target_memory_id=existing.memory_id,
                target_version_id=existing.version_id,
                explanation=(
                    f"Equivalent value to current v{existing.version_number} "
                    f"(similarity={existing.similarity:.3f}). Attached new provenance without creating a new version."
                ),
                comparison_details={**details, "matched_via": "borderline_equivalence"},
            )

        if higher_authority:
            return ResolutionDecision(
                outcome=ResolutionOutcome.UPDATED,
                target_memory_id=existing.memory_id,
                target_version_id=existing.version_id,
                close_previous_valid_to=True,
                explanation=(
                    f"Genuine update detected (higher source reliability). "
                    f"Superseded v{existing.version_number} ('{existing.value}') with "
                    f"v{existing.version_number + 1} ('{fact.value}') under memory {existing.memory_id}."
                ),
                comparison_details={**details, "update_signals": ["higher source reliability"]},
            )

        return ResolutionDecision(
            outcome=ResolutionOutcome.CONFLICT_PENDING_REVIEW,
            target_memory_id=existing.memory_id,
            target_version_id=existing.version_id,
            explanation=(
                f"Contradiction detected against current v{existing.version_number} "
                f"('{existing.value}' vs '{fact.value}') without clear temporal progression or "
                "higher source authority. Preserved established knowledge and queued observation for review."
            ),
            comparison_details={**details, "conflict_reason": "no_update_progression_signal"},
        )

