
"""Semantic, temporal, and graph-assisted memory retrieval service."""

from datetime import datetime
from typing import Protocol
from uuid import UUID

from app.schemas.memory import (
    GraphPath,
    RetrieveRequest,
    RetrieveResponse,
    RetrievedMemoryItem,
)


class RetrievalEmbedder(Protocol):
    def embed_text(self, text: str) -> list[float]: ...


class RetrievalStore(Protocol):
    def search_memories(
        self,
        query_embedding: list[float],
        include_historical: bool = False,
        as_of: datetime | None = None,
        top_k: int = 8,
    ) -> list[RetrievedMemoryItem]: ...


class GraphExpander(Protocol):
    def find_connected_memories(
        self,
        seed_memory_ids: list[UUID],
        max_hops: int = 1,
        include_historical: bool = False,
        as_of: datetime | None = None,
    ) -> tuple[list[RetrievedMemoryItem], list[GraphPath]]: ...


class AnswerSynthesizer(Protocol):
    def synthesize_answer(
        self,
        query: str,
        items: list[RetrievedMemoryItem],
    ) -> str: ...


class MemoryRetriever:
    """Retrieve current, historical, or point-in-time memories using
    pgvector semantic search and optional NetworkX graph expansion.
    """

    def __init__(
        self,
        store: RetrievalStore,
        embedder: RetrievalEmbedder,
        synthesizer: AnswerSynthesizer | None = None,
        graph_engine: GraphExpander | None = None,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._synthesizer = synthesizer
        self._graph_engine = graph_engine

    @staticmethod
    def _merge_unique_versions(
        initial_items: list[RetrievedMemoryItem],
        expanded_items: list[RetrievedMemoryItem],
    ) -> list[RetrievedMemoryItem]:
        """Preserve semantic ranking and append unseen graph discoveries."""

        merged = list(initial_items)
        seen_version_ids = {item.version_id for item in merged}

        for item in expanded_items:
            if item.version_id in seen_version_ids:
                continue

            seen_version_ids.add(item.version_id)
            merged.append(item)

        return merged

    def retrieve(self, request: RetrieveRequest) -> RetrieveResponse:
        """Execute semantic retrieval with optional temporal and graph expansion."""

        # 1. Generate the query embedding.
        query_embedding = self._embedder.embed_text(request.query)

        # 2. Retrieve semantically relevant memories.
        semantic_items = self._store.search_memories(
            query_embedding=query_embedding,
            include_historical=request.include_historical,
            as_of=request.as_of,
            top_k=request.top_k,
        )

        # Copy results so graph expansion never mutates the store's list.
        items = list(semantic_items)

        graph_paths: list[GraphPath] = []
        integrity_warnings: list[str] = []

        # 3. Expand semantic results through the memory graph.
        if (
            request.use_graph_expansion
            and self._graph_engine is not None
            and items
        ):
            # Sorting makes graph traversal seeds deterministic.
            seed_memory_ids = sorted(
                {item.memory_id for item in items},
                key=str,
            )

            expanded_items, graph_paths = (
                self._graph_engine.find_connected_memories(
                    seed_memory_ids=seed_memory_ids,
                    max_hops=request.graph_hops,
                    include_historical=request.include_historical,
                    as_of=request.as_of,
                )
            )

            # Capture graph integrity diagnostics from this traversal.
            integrity_warnings = list(
                getattr(
                    self._graph_engine,
                    "last_integrity_warnings",
                    [],
                )
            )

            # Keep semantic ranking intact and append unseen graph versions.
            items = self._merge_unique_versions(
                initial_items=items,
                expanded_items=expanded_items,
            )

        # 4. Optionally synthesize an answer from retrieved evidence.
        synthesized_answer: str | None = None

        if request.synthesize_answer and self._synthesizer is not None:
            synthesized_answer = self._synthesizer.synthesize_answer(
                request.query,
                items,
            )

        # 5. Return memories, graph paths, and integrity diagnostics.
        return RetrieveResponse(
            query=request.query,
            include_historical=request.include_historical,
            as_of=request.as_of,
            items=items,
            graph_paths=graph_paths,
            integrity_warnings=integrity_warnings,
            synthesized_answer=synthesized_answer,
        )
