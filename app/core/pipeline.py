"""End-to-end MemoryMesh ingestion and conflict-resolution pipeline."""

import logging
from typing import Protocol
from uuid import UUID

from app.config import Settings, get_settings
from app.core.comparator import MemoryComparator
from app.core.normalizer import normalize_fact
from app.core.resolver import MemoryResolver
from app.schemas.memory import (
    ExtractedFact,
    FactIngestionResult,
    IngestRequest,
    IngestResponse,
    NormalizedFact,
    ObservationRecord,
    ResolutionOutcome,
)

logger = logging.getLogger(__name__)


class FactExtractor(Protocol):
    def extract_facts(self, text: str) -> list[ExtractedFact]: ...
    def check_semantic_equivalence(self, fact: NormalizedFact, candidate: object) -> bool: ...


class TextEmbedder(Protocol):
    def embed_text(self, text: str) -> list[float]: ...


class MemoryPipeline:
    """Orchestrates Input -> Extraction -> Normalization -> Embedding -> Comparison -> Resolution -> Storage."""

    def __init__(
        self,
        repo: object,
        extractor: FactExtractor,
        embedder: TextEmbedder,
        settings: Settings | None = None,
    ) -> None:
        self._repo = repo
        self._extractor = extractor
        self._embedder = embedder
        self._settings = settings or get_settings()
        self._comparator = MemoryComparator(repo, self._settings)  # type: ignore[arg-type]
        self._resolver = MemoryResolver(
            self._settings,
            equivalence_checker=self._extractor.check_semantic_equivalence,
        )

    def ingest(self, request: IngestRequest) -> IngestResponse:
        """Process a natural-language statement through the full deterministic pipeline."""
        source_id = self._repo.create_source(  # type: ignore[attr-defined]
            source_type=request.source_type,
            source_label=request.source_label,
            raw_input=request.text,
            reliability_weight=request.reliability_weight,
            metadata=request.metadata,
        )

        extracted_facts = self._extractor.extract_facts(request.text)
        results: list[FactIngestionResult] = []

        for raw_fact in extracted_facts:
            norm_fact = normalize_fact(raw_fact)
            embedding = self._embedder.embed_text(norm_fact.canonical_text)
            candidates = self._comparator.retrieve_candidates(norm_fact, embedding)
            decision = self._resolver.resolve(
                norm_fact,
                candidates,
                source_reliability=request.reliability_weight,
            )

            memory_id = decision.target_memory_id
            version_id = decision.target_version_id

            if decision.outcome in (
                ResolutionOutcome.ACCEPTED_NEW,
                ResolutionOutcome.CONTEXTUAL_COEXISTENCE,
            ):
                memory_id, version_id = self._repo.create_new_memory(  # type: ignore[attr-defined]
                    fact=norm_fact,
                    embedding=embedding,
                    source_id=source_id,
                    excerpt=request.text,
                    support_strength=request.reliability_weight,
                    decision_reason=decision.explanation,
                )
            elif decision.outcome == ResolutionOutcome.DUPLICATE:
                assert version_id is not None
                self._repo.attach_evidence_to_version(  # type: ignore[attr-defined]
                    version_id=version_id,
                    source_id=source_id,
                    excerpt=request.text,
                    support_strength=request.reliability_weight,
                )
            elif decision.outcome == ResolutionOutcome.UPDATED:
                assert memory_id is not None
                version_id = self._repo.create_new_version(  # type: ignore[attr-defined]
                    memory_id=memory_id,
                    fact=norm_fact,
                    embedding=embedding,
                    source_id=source_id,
                    excerpt=request.text,
                    support_strength=request.reliability_weight,
                    decision_reason=decision.explanation,
                    close_previous_valid_to=decision.close_previous_valid_to,
                )
            # CONFLICT_PENDING_REVIEW and UNCERTAIN_PENDING_REVIEW intentionally leave memories untouched

            observation_id = self._repo.record_observation(  # type: ignore[attr-defined]
                source_id=source_id,
                raw_statement=request.text,
                fact=norm_fact,
                embedding=embedding,
                outcome=decision.outcome,
                target_memory_id=memory_id,
                target_version_id=version_id,
                explanation=decision.explanation,
                comparison_details=decision.comparison_details,
            )

            logger.info(
                "Ingested fact (%s, %s) -> outcome=%s memory_id=%s version_id=%s",
                norm_fact.subject_norm,
                norm_fact.predicate_norm,
                decision.outcome.value,
                memory_id,
                version_id,
            )

            results.append(
                FactIngestionResult(
                    observation_id=observation_id,
                    memory_id=memory_id,
                    version_id=version_id,
                    outcome=decision.outcome,
                    explanation=decision.explanation,
                    fact=norm_fact,
                    comparison_details=decision.comparison_details,
                )
            )

        return IngestResponse(
            source_id=source_id,
            raw_input=request.text,
            results=results,
        )

    def resolve_pending_observation(
        self,
        observation_id: UUID,
        action: str,
        review_note: str = "",
    ) -> ObservationRecord:
        """Manually resolve a pending conflict or uncertain observation in the Conflict Lab."""
        obs = self._repo.get_observation(observation_id)  # type: ignore[attr-defined]
        if obs is None:
            raise ValueError(f"Observation {observation_id} not found.")
        if obs.outcome not in (
            ResolutionOutcome.CONFLICT_PENDING_REVIEW,
            ResolutionOutcome.UNCERTAIN_PENDING_REVIEW,
        ):
            raise ValueError(f"Observation {observation_id} is not pending review (status={obs.outcome.value}).")

        if action == "reject":
            return self._repo.mark_observation_reviewed(  # type: ignore[attr-defined]
                observation_id=observation_id,
                new_outcome=ResolutionOutcome.REJECTED,
                target_memory_id=obs.target_memory_id,
                target_version_id=obs.target_version_id,
                review_note=review_note or "Rejected during Conflict Lab review.",
            )

        fact = NormalizedFact.model_validate(obs.extracted_payload)
        embedding = self._repo.get_observation_embedding(observation_id)  # type: ignore[attr-defined]
        if embedding is None:
            embedding = self._embedder.embed_text(fact.canonical_text)

        if action == "accept_as_update":
            if obs.target_memory_id is None:
                raise ValueError("Cannot accept as update without a target_memory_id.")
            new_ver_id = self._repo.create_new_version(  # type: ignore[attr-defined]
                memory_id=obs.target_memory_id,
                fact=fact,
                embedding=embedding,
                source_id=obs.source_id,
                excerpt=obs.raw_statement,
                support_strength=obs.extraction_confidence,
                decision_reason=f"Manually accepted as update: {review_note or 'Conflict Lab approval'}",
                close_previous_valid_to=True,
            )
            return self._repo.mark_observation_reviewed(  # type: ignore[attr-defined]
                observation_id=observation_id,
                new_outcome=ResolutionOutcome.RESOLVED_ACCEPTED,
                target_memory_id=obs.target_memory_id,
                target_version_id=new_ver_id,
                review_note=review_note or "Accepted as update via Conflict Lab.",
            )

        if action == "accept_as_new":
            new_mem_id, new_ver_id = self._repo.create_new_memory(  # type: ignore[attr-defined]
                fact=fact,
                embedding=embedding,
                source_id=obs.source_id,
                excerpt=obs.raw_statement,
                support_strength=obs.extraction_confidence,
                decision_reason=f"Manually accepted as new memory: {review_note or 'Conflict Lab approval'}",
            )
            return self._repo.mark_observation_reviewed(  # type: ignore[attr-defined]
                observation_id=observation_id,
                new_outcome=ResolutionOutcome.RESOLVED_ACCEPTED,
                target_memory_id=new_mem_id,
                target_version_id=new_ver_id,
                review_note=review_note or "Accepted as new memory via Conflict Lab.",
            )

        raise ValueError(f"Unsupported review action: {action}")

