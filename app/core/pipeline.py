"""End-to-end MemoryMesh ingestion and conflict-resolution pipeline."""

from contextlib import nullcontext
from datetime import datetime, timezone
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

PENDING_REVIEW_OUTCOMES = {
    ResolutionOutcome.CONFLICT_PENDING_REVIEW,
    ResolutionOutcome.UNCERTAIN_PENDING_REVIEW,
}

SUPPORTED_REVIEW_ACTIONS = {
    "reject",
    "accept_as_update",
    "accept_as_new",
}


class FactExtractor(Protocol):
    def extract_facts(self, text: str) -> list[ExtractedFact]: ...

    def check_semantic_equivalence(
        self,
        fact: NormalizedFact,
        candidate: object,
    ) -> bool: ...


class TextEmbedder(Protocol):
    def embed_text(self, text: str) -> list[float]: ...


class GraphCacheInvalidator(Protocol):
    def invalidate_cache(self) -> None: ...


class MemoryPipeline:
    """Orchestrates extraction, normalization, comparison, resolution, and storage."""

    def __init__(
        self,
        repo: object,
        extractor: FactExtractor,
        embedder: TextEmbedder,
        settings: Settings | None = None,
        graph_engine: GraphCacheInvalidator | None = None,
    ) -> None:
        self._repo = repo
        self._extractor = extractor
        self._embedder = embedder
        self._settings = settings or get_settings()
        self._graph_engine = graph_engine

        self._comparator = MemoryComparator(
            repo,
            self._settings,
        )  # type: ignore[arg-type]

        self._resolver = MemoryResolver(
            self._settings,
            equivalence_checker=self._extractor.check_semantic_equivalence,
        )

    def _invalidate_graph_cache(self) -> None:
        """Invalidate graph data after a successful database mutation."""
        if self._graph_engine is not None:
            self._graph_engine.invalidate_cache()

    def _transaction(self):
        """Return a repository transaction or a fallback context for test doubles."""
        if hasattr(self._repo, "transaction"):
            return self._repo.transaction()  # type: ignore[attr-defined]

        return nullcontext(self._repo)

    @staticmethod
    def _ensure_pending_observation(obs: ObservationRecord) -> None:
        """Prevent already-reviewed observations from being processed again."""
        if obs.outcome not in PENDING_REVIEW_OUTCOMES:
            raise ValueError(
                f"Observation {obs.id} is not pending review "
                f"(status={obs.outcome.value})."
            )

    def ingest(self, request: IngestRequest) -> IngestResponse:
        """Process a natural-language statement through the ingestion pipeline."""

        # LLM extraction and embedding generation happen outside the DB transaction.
        extracted_facts = self._extractor.extract_facts(request.text)

        if not extracted_facts:
            raise ValueError("No valid facts were extracted from the supplied text.")

        prepared: list[tuple[NormalizedFact, list[float]]] = []

        for raw_fact in extracted_facts:
            norm_fact = normalize_fact(raw_fact)
            embedding = self._embedder.embed_text(norm_fact.canonical_text)
            prepared.append((norm_fact, embedding))

        # Process dated facts chronologically by effective valid_from so
        # reverse-order or out-of-order batches establish the true timeline.
        _max_dt = datetime.max.replace(tzinfo=timezone.utc)
        prepared_indexed = list(enumerate(prepared))
        prepared_indexed.sort(
            key=lambda pair: (
                0 if pair[1][0].valid_from is not None else 1,
                (
                    pair[1][0].valid_from.replace(tzinfo=timezone.utc)
                    if pair[1][0].valid_from is not None and pair[1][0].valid_from.tzinfo is None
                    else (pair[1][0].valid_from.astimezone(timezone.utc) if pair[1][0].valid_from is not None else _max_dt)
                ),
                pair[0],
            )
        )
        ordered_prepared = [item for _, item in prepared_indexed]

        results: list[FactIngestionResult] = []
        mutated_graph = False
        source_id: UUID | None = None

        with self._transaction() as tx_repo:
            # Acquire advisory locks in sorted order to avoid lock-order deadlocks.
            if hasattr(tx_repo, "acquire_fact_lock"):
                canonical_keys = sorted(
                    {fact.canonical_key for fact, _ in prepared}
                )

                for key in canonical_keys:
                    tx_repo.acquire_fact_lock(key)  # type: ignore[attr-defined]

            comparator = MemoryComparator(
                tx_repo,
                self._settings,
            )  # type: ignore[arg-type]

            source_id = tx_repo.create_source(  # type: ignore[attr-defined]
                source_type=request.source_type,
                source_label=request.source_label,
                raw_input=request.text,
                reliability_weight=request.reliability_weight,
                metadata=request.metadata,
            )

            for norm_fact, embedding in ordered_prepared:
                candidates = comparator.retrieve_candidates(
                    norm_fact,
                    embedding,
                )

                decision = self._resolver.resolve(
                    norm_fact,
                    candidates,
                    source_reliability=request.reliability_weight,
                )

                # Idempotency: if an incoming older/ended fact matches an already-recorded
                # historical version of the same logical memory, attach provenance instead
                # of creating a false conflict.
                if (
                    decision.outcome == ResolutionOutcome.CONFLICT_PENDING_REVIEW
                    and decision.target_memory_id is not None
                    and decision.comparison_details.get("conflict_reason")
                    in ("incoming_fact_predates_current", "ended_interval_cannot_supersede_current")
                    and hasattr(tx_repo, "get_memory_history")
                ):
                    hist_versions = tx_repo.get_memory_history(decision.target_memory_id)  # type: ignore[attr-defined]
                    norm_vf = (
                        norm_fact.valid_from.replace(tzinfo=timezone.utc)
                        if norm_fact.valid_from is not None and norm_fact.valid_from.tzinfo is None
                        else (norm_fact.valid_from.astimezone(timezone.utc) if norm_fact.valid_from is not None else None)
                    )
                    matched_hist = None
                    for hv in hist_versions:
                        if hv.value.strip().lower() != norm_fact.value_norm:
                            continue
                        hv_vf = (
                            hv.valid_from.replace(tzinfo=timezone.utc)
                            if hv.valid_from is not None and hv.valid_from.tzinfo is None
                            else (hv.valid_from.astimezone(timezone.utc) if hv.valid_from is not None else None)
                        )
                        if norm_vf is None or hv_vf == norm_vf:
                            matched_hist = hv
                            break
                    if matched_hist is not None:
                        from app.schemas.memory import ResolutionDecision

                        decision = ResolutionDecision(
                            outcome=ResolutionOutcome.DUPLICATE,
                            target_memory_id=decision.target_memory_id,
                            target_version_id=matched_hist.id,
                            explanation=(
                                f"Idempotent match with historical v{matched_hist.version_number} "
                                f"({matched_hist.value}). Attached provenance without creating a new version."
                            ),
                            comparison_details={
                                **decision.comparison_details,
                                "matched_via": "historical_version_duplicate",
                                "matched_version_number": matched_hist.version_number,
                            },
                        )

                memory_id = decision.target_memory_id
                version_id = decision.target_version_id

                if decision.outcome in (
                    ResolutionOutcome.ACCEPTED_NEW,
                    ResolutionOutcome.CONTEXTUAL_COEXISTENCE,
                ):
                    memory_id, version_id = tx_repo.create_new_memory(  # type: ignore[attr-defined]
                        fact=norm_fact,
                        embedding=embedding,
                        source_id=source_id,
                        excerpt=request.text,
                        support_strength=request.reliability_weight,
                        decision_reason=decision.explanation,
                    )
                    mutated_graph = True

                elif decision.outcome == ResolutionOutcome.DUPLICATE:
                    if version_id is None:
                        raise RuntimeError(
                            "Duplicate resolution did not provide a target version."
                        )

                    tx_repo.attach_evidence_to_version(  # type: ignore[attr-defined]
                        version_id=version_id,
                        source_id=source_id,
                        excerpt=request.text,
                        support_strength=request.reliability_weight,
                    )
                    mutated_graph = True

                elif decision.outcome == ResolutionOutcome.UPDATED:
                    if memory_id is None:
                        raise RuntimeError(
                            "Update resolution did not provide a target memory."
                        )

                    version_id = tx_repo.create_new_version(  # type: ignore[attr-defined]
                        memory_id=memory_id,
                        fact=norm_fact,
                        embedding=embedding,
                        source_id=source_id,
                        excerpt=request.text,
                        support_strength=request.reliability_weight,
                        decision_reason=decision.explanation,
                        close_previous_valid_to=decision.close_previous_valid_to,
                    )
                    mutated_graph = True

                # Pending conflicts and uncertain observations do not mutate memories.
                observation_id = tx_repo.record_observation(  # type: ignore[attr-defined]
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

        # The transaction has committed before graph-cache invalidation.
        if mutated_graph:
            self._invalidate_graph_cache()

        if source_id is None:
            raise RuntimeError("Ingestion completed without creating a source record.")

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
        """Manually resolve a pending conflict or uncertain observation."""

        # Reject unsupported actions before any database or embedding work.
        if action not in SUPPORTED_REVIEW_ACTIONS:
            raise ValueError(f"Unsupported review action: {action}")

        # Read the observation and prepare an embedding before taking the row lock.
        # The observation is locked and its status rechecked inside the transaction.
        initial_obs = self._repo.get_observation(observation_id)  # type: ignore[attr-defined]

        if initial_obs is None:
            raise ValueError(f"Observation {observation_id} not found.")

        self._ensure_pending_observation(initial_obs)

        initial_fact = NormalizedFact.model_validate(
            initial_obs.extracted_payload
        )

        prepared_embedding = self._repo.get_observation_embedding(  # type: ignore[attr-defined]
            observation_id
        )

        if prepared_embedding is None and action != "reject":
            prepared_embedding = self._embedder.embed_text(
                initial_fact.canonical_text
            )

        updated_observation: ObservationRecord | None = None
        mutated_graph = False

        with self._transaction() as tx_repo:
            # The repository implementation must use SELECT ... FOR UPDATE
            # when get_observation is called through a transaction-bound repo.
            obs = tx_repo.get_observation(  # type: ignore[attr-defined]
                observation_id
            )

            if obs is None:
                raise ValueError(f"Observation {observation_id} not found.")

            # Critical: check status again after acquiring the row lock.
            self._ensure_pending_observation(obs)

            if action == "reject":
                updated_observation = tx_repo.mark_observation_reviewed(  # type: ignore[attr-defined]
                    observation_id=observation_id,
                    new_outcome=ResolutionOutcome.REJECTED,
                    target_memory_id=obs.target_memory_id,
                    target_version_id=obs.target_version_id,
                    review_note=review_note
                    or "Rejected during Conflict Lab review.",
                )

            else:
                fact = NormalizedFact.model_validate(
                    obs.extracted_payload
                )

                # Prefer the embedding prepared before the transaction.
                # If it was not available, generate it as a fallback.
                embedding = prepared_embedding

                if embedding is None:
                    embedding = self._embedder.embed_text(
                        fact.canonical_text
                    )

                if hasattr(tx_repo, "acquire_fact_lock"):
                    tx_repo.acquire_fact_lock(  # type: ignore[attr-defined]
                        fact.canonical_key
                    )

                if action == "accept_as_update":
                    if obs.target_memory_id is None:
                        raise ValueError(
                            "Cannot accept as update without a target_memory_id."
                        )

                    new_version_id = tx_repo.create_new_version(  # type: ignore[attr-defined]
                        memory_id=obs.target_memory_id,
                        fact=fact,
                        embedding=embedding,
                        source_id=obs.source_id,
                        excerpt=obs.raw_statement,
                        support_strength=obs.extraction_confidence,
                        decision_reason=(
                            "Manually accepted as update: "
                            f"{review_note or 'Conflict Lab approval'}"
                        ),
                        close_previous_valid_to=True,
                    )

                    updated_observation = tx_repo.mark_observation_reviewed(  # type: ignore[attr-defined]
                        observation_id=observation_id,
                        new_outcome=ResolutionOutcome.RESOLVED_ACCEPTED,
                        target_memory_id=obs.target_memory_id,
                        target_version_id=new_version_id,
                        review_note=review_note
                        or "Accepted as update via Conflict Lab.",
                    )

                elif action == "accept_as_new":
                    new_memory_id, new_version_id = tx_repo.create_new_memory(  # type: ignore[attr-defined]
                        fact=fact,
                        embedding=embedding,
                        source_id=obs.source_id,
                        excerpt=obs.raw_statement,
                        support_strength=obs.extraction_confidence,
                        decision_reason=(
                            "Manually accepted as new memory: "
                            f"{review_note or 'Conflict Lab approval'}"
                        ),
                    )

                    updated_observation = tx_repo.mark_observation_reviewed(  # type: ignore[attr-defined]
                        observation_id=observation_id,
                        new_outcome=ResolutionOutcome.RESOLVED_ACCEPTED,
                        target_memory_id=new_memory_id,
                        target_version_id=new_version_id,
                        review_note=review_note
                        or "Accepted as new memory via Conflict Lab.",
                    )

                mutated_graph = True

        # Only invalidate after the review transaction commits.
        if mutated_graph:
            self._invalidate_graph_cache()

        if updated_observation is None:
            raise RuntimeError(
                f"Review of observation {observation_id} did not produce a result."
            )

        return updated_observation