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
    ) -> list[CandidateMatch]: ...


class MemoryComparator:
    """Fetches related existing facts and orders them for deterministic resolution."""

    def __init__(self, store: CandidateStore, settings: Settings | None = None) -> None:
        self._store = store
        self._settings = settings or get_settings()

    def retrieve_candidates(
        self,
        fact: NormalizedFact,
        embedding: list[float],
    ) -> list[CandidateMatch]:
        """Retrieve and rank candidate existing current versions."""
        candidates = self._store.find_candidates(
            canonical_key=fact.canonical_key,
            subject_norm=fact.subject_norm,
            predicate_norm=fact.predicate_norm,
            embedding=embedding,
            similarity_threshold=self._settings.candidate_similarity_threshold,
            limit=self._settings.candidate_limit,
        )

        # Rank exact_key first, then subject_predicate, then highest vector similarity
        priority = {"exact_key": 0, "subject_predicate": 1, "vector": 2}
        candidates.sort(
            key=lambda c: (priority.get(c.match_source, 3), -c.similarity),
        )
        return candidates

