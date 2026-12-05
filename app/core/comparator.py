
"""Candidate retrieval and multi-factor comparison for MemoryMesh."""

from typing import Protocol

from app.config import Settings, get_settings
from app.schemas.memory import CandidateMatch, NormalizedFact


class CandidateStore(Protocol):
    """Protocol for retrieving candidate current memory versions."""

    def find_candidates(
        self,
        canonical_key: str,
        subject_norm: str,
        predicate_norm: str,
        embedding: list[float],
        similarity_threshold: float,
        limit: int = 10,
    ) -> list[CandidateMatch]:
        ...


class MemoryComparator:
    """
    Retrieves, deduplicates, and ranks existing memory candidates.

    Candidate retrieval is delegated to the repository. This class ensures
    that the resolver receives a deterministic, prioritized candidate list.
    """

    _MATCH_PRIORITY = {
        "exact_key": 0,
        "subject_predicate": 1,
        "vector": 2,
    }

    def __init__(
        self,
        store: CandidateStore,
        settings: Settings | None = None,
    ) -> None:
        self._store = store
        self._settings = settings or get_settings()

    def retrieve_candidates(
        self,
        fact: NormalizedFact,
        embedding: list[float],
    ) -> list[CandidateMatch]:
        """
        Retrieve and rank candidate existing current memory versions.

        Priority:
        1. Exact canonical-key matches.
        2. Same normalized subject and predicate.
        3. Semantic/vector similarity matches.

        Duplicate versions returned through multiple retrieval paths are
        consolidated, retaining their strongest match classification.
        """

        candidates = self._store.find_candidates(
            canonical_key=fact.canonical_key,
            subject_norm=fact.subject_norm,
            predicate_norm=fact.predicate_norm,
            embedding=embedding,
            similarity_threshold=self._settings.candidate_similarity_threshold,
            limit=self._settings.candidate_limit,
        )

        # Deduplicate by version ID because a candidate may be returned
        # by more than one retrieval strategy.
        unique_candidates: dict[str, CandidateMatch] = {}

        for candidate in candidates:
            version_id = str(candidate.version_id)
            existing = unique_candidates.get(version_id)

            if existing is None:
                unique_candidates[version_id] = candidate
                continue

            candidate_priority = self._MATCH_PRIORITY.get(
                candidate.match_source, 3
            )
            existing_priority = self._MATCH_PRIORITY.get(
                existing.match_source, 3
            )

            # Keep the strongest match classification. If both candidates
            # have the same classification, retain the higher similarity.
            if (
                candidate_priority < existing_priority
                or (
                    candidate_priority == existing_priority
                    and candidate.similarity > existing.similarity
                )
            ):
                unique_candidates[version_id] = candidate

        # Deterministic ranking: match type first, similarity second,
        # followed by stable identifiers to resolve ties.
        ranked_candidates = sorted(
            unique_candidates.values(),
            key=lambda candidate: (
                self._MATCH_PRIORITY.get(candidate.match_source, 3),
                -candidate.similarity,
                str(candidate.memory_id),
                candidate.version_number,
                str(candidate.version_id),
            ),
        )

        return ranked_candidates
