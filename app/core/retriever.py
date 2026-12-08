
"""Semantic, temporal, and graph-assisted memory retrieval service."""

from datetime import datetime
from typing import Any, Iterator, Protocol
from uuid import UUID

from app.schemas.memory import (
    GraphPath,
    RetrievalEvent,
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

    def retrieve_stream(self, request: RetrieveRequest) -> Iterator[RetrievalEvent]:
        """Yield real-time RetrievalEvent objects across every actual retrieval stage."""
        try:
            yield RetrievalEvent(
                event="retrieval_started",
                data={
                    "query": request.query,
                    "include_historical": request.include_historical,
                    "as_of": request.as_of.isoformat() if request.as_of else None,
                    "use_graph_expansion": request.use_graph_expansion,
                    "graph_hops": request.graph_hops,
                },
            )

            yield RetrievalEvent(
                event="semantic_search_started",
                data={"top_k": request.top_k},
            )

            query_embedding = self._embedder.embed_text(request.query)
            semantic_items = self._store.search_memories(
                query_embedding=query_embedding,
                include_historical=request.include_historical,
                as_of=request.as_of,
                top_k=request.top_k,
            )
            items = list(semantic_items)

            for item in items:
                yield RetrievalEvent(
                    event="memory_retrieved",
                    data={
                        "memory_id": str(item.memory_id),
                        "version_id": str(item.version_id),
                        "content": f"{item.subject} {item.predicate} {item.value}",
                        "retrieval_method": "semantic",
                        "score": round(item.similarity, 4),
                        "item": item.model_dump(mode="json"),
                    },
                )

            yield RetrievalEvent(
                event="semantic_search_completed",
                data={"count": len(items)},
            )

            graph_paths: list[GraphPath] = []
            integrity_warnings: list[str] = []

            if request.use_graph_expansion and self._graph_engine is not None and items:
                seed_memory_ids = sorted(
                    {item.memory_id for item in items},
                    key=str,
                )
                seen_version_ids = {item.version_id for item in items}

                yield RetrievalEvent(
                    event="graph_traversal_started",
                    data={
                        "seed_memory_ids": [str(mid) for mid in seed_memory_ids],
                        "max_hops": request.graph_hops,
                    },
                )

                expanded_items, graph_paths = self._graph_engine.find_connected_memories(
                    seed_memory_ids=seed_memory_ids,
                    max_hops=request.graph_hops,
                    include_historical=request.include_historical,
                    as_of=request.as_of,
                )
                integrity_warnings = list(
                    getattr(self._graph_engine, "last_integrity_warnings", [])
                )

                path_by_memory = {p.target_memory_id: p for p in graph_paths}
                for g_item in expanded_items:
                    if g_item.version_id in seen_version_ids:
                        continue
                    seen_version_ids.add(g_item.version_id)
                    path = path_by_memory.get(g_item.memory_id)
                    yield RetrievalEvent(
                        event="relationship_discovered",
                        data={
                            "memory_id": str(g_item.memory_id),
                            "version_id": str(g_item.version_id),
                            "content": f"{g_item.subject} {g_item.predicate} {g_item.value}",
                            "retrieval_method": "graph",
                            "score": round(g_item.similarity, 4),
                            "node_path": path.node_path if path else [],
                            "relations": path.relations if path else [],
                            "description": path.description if path else "",
                            "item": g_item.model_dump(mode="json"),
                        },
                    )

                items = self._merge_unique_versions(
                    initial_items=items,
                    expanded_items=expanded_items,
                )

            # Emit conflict diagnostics for integrity warnings or disagreeing values
            for warn in integrity_warnings:
                yield RetrievalEvent(
                    event="conflict_detected",
                    data={"reason": warn, "memory_ids": []},
                )

            values_by_sp: dict[tuple[str, str], set[str]] = {}
            for item in items:
                key = (item.subject.lower(), item.predicate.lower())
                values_by_sp.setdefault(key, set()).add(item.value.lower())
            for (subj, pred), vals in values_by_sp.items():
                if len(vals) > 1:
                    conflicting_ids = [
                        str(i.memory_id)
                        for i in items
                        if i.subject.lower() == subj and i.predicate.lower() == pred
                    ]
                    yield RetrievalEvent(
                        event="conflict_detected",
                        data={
                            "reason": f"Multiple distinct values found for ({subj}, {pred}): {sorted(vals)}",
                            "memory_ids": conflicting_ids,
                        },
                    )

            trace_prov = getattr(self._graph_engine, "trace_provenance", None)
            for item in items:
                provenance: list[dict[str, Any]] = (
                    trace_prov(item.version_id) if callable(trace_prov) else []
                )
                yield RetrievalEvent(
                    event="evidence_selected",
                    data={
                        "memory_id": str(item.memory_id),
                        "version_id": str(item.version_id),
                        "content": f"{item.subject} {item.predicate} {item.value}",
                        "retrieval_method": item.retrieval_source,
                        "score": round(item.similarity, 4),
                        "provenance": provenance,
                    },
                )

            yield RetrievalEvent(
                event="retrieval_completed",
                data={
                    "total_items": len(items),
                    "graph_path_count": len(graph_paths),
                },
            )

            synthesized_answer: str | None = None
            if request.synthesize_answer and self._synthesizer is not None:
                yield RetrievalEvent(
                    event="answer_generation_started",
                    data={"evidence_count": len(items)},
                )
                synthesized_answer = self._synthesizer.synthesize_answer(
                    request.query,
                    items,
                )

            response = RetrieveResponse(
                query=request.query,
                include_historical=request.include_historical,
                as_of=request.as_of,
                items=items,
                graph_paths=graph_paths,
                integrity_warnings=integrity_warnings,
                synthesized_answer=synthesized_answer,
            )

            yield RetrievalEvent(
                event="answer_completed",
                data={
                    "synthesized_answer": synthesized_answer,
                    "cited_memory_ids": [str(i.memory_id) for i in items],
                    "response": response.model_dump(mode="json"),
                },
            )
        except Exception as exc:
            yield RetrievalEvent(
                event="retrieval_error",
                data={"error": str(exc)},
            )
