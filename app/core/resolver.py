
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
    """Normalize a datetime to UTC."""
    if dt is None:
        return None

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)

    return dt.astimezone(timezone.utc)


def _is_newer_temporal(
    new_valid_from: datetime | None,
    existing_valid_from: datetime | None,
) -> bool:
    """Return whether the incoming fact has a strictly newer valid_from."""
    if new_valid_from is None:
        return False

    if existing_valid_from is None:
        return True

    new_utc = _ensure_utc(new_valid_from)
    old_utc = _ensure_utc(existing_valid_from)

    assert new_utc is not None
    assert old_utc is not None

    return new_utc > old_utc


def _is_older_temporal(
    new_valid_from: datetime | None,
    existing_valid_from: datetime | None,
) -> bool:
    """Return whether the incoming fact predates the existing fact."""
    if new_valid_from is None or existing_valid_from is None:
        return False

    new_utc = _ensure_utc(new_valid_from)
    old_utc = _ensure_utc(existing_valid_from)

    assert new_utc is not None
    assert old_utc is not None

    return new_utc < old_utc


def _is_simultaneous_temporal(
    new_valid_from: datetime | None,
    existing_valid_from: datetime | None,
) -> bool:
    """Return whether both facts assert the exact same valid_from timestamp."""
    if new_valid_from is None or existing_valid_from is None:
        return False

    new_utc = _ensure_utc(new_valid_from)
    old_utc = _ensure_utc(existing_valid_from)

    assert new_utc is not None
    assert old_utc is not None

    return new_utc == old_utc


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
        """Determine the resolution outcome and its explanation."""

        # Retained for API compatibility. Source reliability must not be
        # compared with extraction confidence; those are separate metrics.
        del source_reliability

        top_candidate = candidates[0] if candidates else None

        base_details = {
            "candidate_count": len(candidates),
            "top_candidate_memory_id": (
                str(top_candidate.memory_id) if top_candidate else None
            ),
            "top_candidate_version_id": (
                str(top_candidate.version_id) if top_candidate else None
            ),
            "top_similarity": (
                round(top_candidate.similarity, 4) if top_candidate else None
            ),
            "top_match_source": (
                top_candidate.match_source if top_candidate else None
            ),
        }

        # 1. Uncertain or unsupported observation.
        if (
            fact.confidence < self._settings.low_confidence_threshold
            or fact.uncertainty_markers
        ):
            reasons: list[str] = []

            if fact.confidence < self._settings.low_confidence_threshold:
                reasons.append(
                    f"extraction confidence ({fact.confidence:.2f}) is below "
                    f"threshold ({self._settings.low_confidence_threshold:.2f})"
                )

            if fact.uncertainty_markers:
                reasons.append(
                    "uncertainty markers detected: "
                    + ", ".join(fact.uncertainty_markers)
                )

            return ResolutionDecision(
                outcome=ResolutionOutcome.UNCERTAIN_PENDING_REVIEW,
                target_memory_id=(
                    top_candidate.memory_id if top_candidate else None
                ),
                target_version_id=(
                    top_candidate.version_id if top_candidate else None
                ),
                explanation=(
                    f"Observation queued for review because {' and '.join(reasons)}. "
                    "Established knowledge was not modified."
                ),
                comparison_details={
                    **base_details,
                    "uncertainty_markers": fact.uncertainty_markers,
                },
            )

        # 2. No related candidates: accept as a new logical memory.
        if not candidates:
            return ResolutionDecision(
                outcome=ResolutionOutcome.ACCEPTED_NEW,
                explanation=(
                    f"No related existing memory found for "
                    f"({fact.subject}, {fact.predicate}). "
                    "Created new logical memory at version 1."
                ),
                comparison_details=base_details,
            )

        # 3. Exact canonical key: same subject, predicate, and context.
        exact_match = next(
            (
                candidate
                for candidate in candidates
                if candidate.canonical_key == fact.canonical_key
            ),
            None,
        )

        if exact_match is not None:
            return self._resolve_same_key(
                fact,
                exact_match,
                base_details,
            )

        # 4. Same subject and predicate, but a different context.
        same_sp_diff_ctx = next(
            (
                candidate
                for candidate in candidates
                if candidate.subject_norm == fact.subject_norm
                and candidate.predicate_norm == fact.predicate_norm
                and candidate.context_hash != fact.context_hash
            ),
            None,
        )

        if same_sp_diff_ctx is not None:
            return ResolutionDecision(
                outcome=ResolutionOutcome.CONTEXTUAL_COEXISTENCE,
                target_memory_id=same_sp_diff_ctx.memory_id,
                target_version_id=same_sp_diff_ctx.version_id,
                explanation=(
                    f"Same subject and predicate ({fact.subject}, {fact.predicate}) "
                    f"but distinct context ({fact.context or '{}'} vs "
                    f"{same_sp_diff_ctx.context or '{}'}). "
                    "Stored as a coexisting contextual memory without "
                    "overwriting the existing fact."
                ),
                comparison_details={
                    **base_details,
                    "existing_context": same_sp_diff_ctx.context,
                    "incoming_context": fact.context,
                },
            )

        # 5. Check vector candidates within the same context.
        for candidate in candidates:
            if candidate.context_hash != fact.context_hash:
                continue

            similarity = candidate.similarity

            if similarity < self._settings.borderline_similarity_threshold:
                continue

            # Embedding similarity alone is not proof of equivalence.
            if self._equivalence_checker is None:
                return ResolutionDecision(
                    outcome=ResolutionOutcome.UNCERTAIN_PENDING_REVIEW,
                    target_memory_id=candidate.memory_id,
                    target_version_id=candidate.version_id,
                    explanation=(
                        f"A related candidate was found "
                        f"(similarity={similarity:.3f}), but no semantic "
                        "equivalence checker is available. Queued for review "
                        "instead of automatically merging the claims."
                    ),
                    comparison_details={
                        **base_details,
                        "matched_via": "unverified_vector_similarity",
                        "candidate_similarity": round(similarity, 4),
                    },
                )

            equivalent = self._equivalence_checker(fact, candidate)

            if equivalent:
                match_type = (
                    "high_similarity_equivalence"
                    if similarity >= self._settings.duplicate_similarity_threshold
                    else "borderline_equivalence"
                )

                return ResolutionDecision(
                    outcome=ResolutionOutcome.DUPLICATE,
                    target_memory_id=candidate.memory_id,
                    target_version_id=candidate.version_id,
                    explanation=(
                        f"Semantic equivalence confirmed against existing "
                        f"memory v{candidate.version_number} "
                        f"(similarity={similarity:.3f}). "
                        "Attached new evidence without creating a duplicate."
                    ),
                    comparison_details={
                        **base_details,
                        "matched_via": match_type,
                    },
                )

        # 6. Related but distinct facts are accepted independently.
        return ResolutionDecision(
            outcome=ResolutionOutcome.ACCEPTED_NEW,
            explanation=(
                f"Related memories were inspected "
                f"(top similarity={top_candidate.similarity:.3f}), "
                "but semantic equivalence was not established. "
                "Created a distinct logical memory."
            ),
            comparison_details=base_details,
        )

    def _resolve_same_key(
        self,
        fact: NormalizedFact,
        existing: CandidateMatch,
        base_details: dict,
    ) -> ResolutionDecision:
        """Resolve facts sharing the same canonical key."""

        details = {
            **base_details,
            "existing_value": existing.value,
            "incoming_value": fact.value,
            "existing_version": existing.version_number,
        }

        # 1. Exact normalized value: duplicate.
        if fact.value_norm == existing.value_norm:
            return ResolutionDecision(
                outcome=ResolutionOutcome.DUPLICATE,
                target_memory_id=existing.memory_id,
                target_version_id=existing.version_id,
                explanation=(
                    f"Exact normalized match with current v"
                    f"{existing.version_number} "
                    f"({existing.subject} / {existing.predicate} = "
                    f"{existing.value}). "
                    "Attached new provenance without creating a new version."
                ),
                comparison_details={
                    **details,
                    "matched_via": "exact_value",
                },
            )

        # 2. Detect temporal direction before accepting an update.
        newer_valid = _is_newer_temporal(
            fact.valid_from,
            existing.valid_from,
        )

        older_valid = _is_older_temporal(
            fact.valid_from,
            existing.valid_from,
        )

        simultaneous_valid = _is_simultaneous_temporal(
            fact.valid_from,
            existing.valid_from,
        )

        if simultaneous_valid:
            return ResolutionDecision(
                outcome=ResolutionOutcome.CONFLICT_PENDING_REVIEW,
                target_memory_id=existing.memory_id,
                target_version_id=existing.version_id,
                explanation=(
                    f"Simultaneous conflicting values detected for the same intent "
                    f"('{existing.value}' vs '{fact.value}' at the same valid_from). "
                    "Preserved established knowledge and queued the observation for review."
                ),
                comparison_details={
                    **details,
                    "conflict_reason": "simultaneous_conflicting_records",
                    "valid_from": (
                        fact.valid_from.isoformat()
                        if fact.valid_from else None
                    ),
                },
            )

        if older_valid:
            return ResolutionDecision(
                outcome=ResolutionOutcome.CONFLICT_PENDING_REVIEW,
                target_memory_id=existing.memory_id,
                target_version_id=existing.version_id,
                explanation=(
                    f"The incoming value ('{fact.value}') has an older "
                    f"valid_from timestamp than the established value "
                    f"('{existing.value}'). It cannot safely supersede "
                    "the current version. Queued for review."
                ),
                comparison_details={
                    **details,
                    "conflict_reason": "incoming_fact_predates_current",
                    "incoming_valid_from": (
                        fact.valid_from.isoformat()
                        if fact.valid_from else None
                    ),
                    "existing_valid_from": (
                        existing.valid_from.isoformat()
                        if existing.valid_from else None
                    ),
                },
            )

        # An already-ended historical interval (valid_to set) must never supersede
        # an open-ended current version or a newer version.
        if fact.valid_to is not None and (
            existing.valid_to is None
            or (
                existing.valid_from is not None
                and _ensure_utc(fact.valid_to) <= _ensure_utc(existing.valid_from)  # type: ignore[operator]
            )
        ):
            return ResolutionDecision(
                outcome=ResolutionOutcome.CONFLICT_PENDING_REVIEW,
                target_memory_id=existing.memory_id,
                target_version_id=existing.version_id,
                explanation=(
                    f"The incoming value ('{fact.value}') already has a bounded "
                    f"valid_to ({fact.valid_to.isoformat()}) and cannot supersede "
                    f"current version '{existing.value}'. Queued for review."
                ),
                comparison_details={
                    **details,
                    "conflict_reason": "ended_interval_cannot_supersede_current",
                    "incoming_valid_to": fact.valid_to.isoformat(),
                },
            )

        # 3. A valid update requires an explicit update claim or
        # a strictly newer valid_from timestamp.
        update_signals: list[str] = []

        if fact.is_update_claim:
            update_signals.append("explicit update phrasing")

        if newer_valid:
            update_signals.append("newer valid_from timestamp")

        if update_signals:
            return ResolutionDecision(
                outcome=ResolutionOutcome.UPDATED,
                target_memory_id=existing.memory_id,
                target_version_id=existing.version_id,
                close_previous_valid_to=True,
                explanation=(
                    f"Genuine update detected "
                    f"({', '.join(update_signals)}). "
                    f"Superseded v{existing.version_number} "
                    f"('{existing.value}') with "
                    f"v{existing.version_number + 1} ('{fact.value}') "
                    f"under memory {existing.memory_id}."
                ),
                comparison_details={
                    **details,
                    "update_signals": update_signals,
                },
            )

        # 4. If values differ and there is no update signal,
        # semantic similarity must not silently merge them.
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
                    f"Semantic equivalence confirmed against current "
                    f"v{existing.version_number} "
                    f"(similarity={existing.similarity:.3f}). "
                    "Attached new provenance without creating a new version."
                ),
                comparison_details={
                    **details,
                    "matched_via": "borderline_equivalence",
                },
            )

        # 5. Different values without temporal progression or an explicit
        # update signal are genuine unresolved contradictions.
        return ResolutionDecision(
            outcome=ResolutionOutcome.CONFLICT_PENDING_REVIEW,
            target_memory_id=existing.memory_id,
            target_version_id=existing.version_id,
            explanation=(
                f"Contradiction detected against current v"
                f"{existing.version_number} "
                f"('{existing.value}' vs '{fact.value}') without "
                "clear temporal progression. "
                "Preserved established knowledge and queued "
                "the observation for review."
            ),
            comparison_details={
                **details,
                "conflict_reason": "no_update_progression_signal",
            },
        )
