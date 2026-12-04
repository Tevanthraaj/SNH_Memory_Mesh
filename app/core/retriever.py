"""Semantic and temporal memory retrieval service."""

from typing import Protocol

from app.schemas.memory import RetrieveRequest, RetrieveResponse, RetrievedMemoryItem


class RetrievalEmbedder(Protocol):
    def embed_text(self, text: str) -> list[float]: ...


class RetrievalStore(Protocol):
    def search_memories(
        self,
        query_embedding: list[float],
        include_historical: bool = False,
        as_of: object = None,
        top_k: int = 8,
    ) -> list[RetrievedMemoryItem]: ...


class AnswerSynthesizer(Protocol):
    def synthesize_answer(self, query: str, items: list[RetrievedMemoryItem]) -> str: ...


class MemoryRetriever:
    """Retrieves current, historical, or point-in-time memories with optional grounded synthesis."""

    def __init__(
        self,
        store: RetrievalStore,
        embedder: RetrievalEmbedder,
        synthesizer: AnswerSynthesizer | None = None,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._synthesizer = synthesizer

    def retrieve(self, request: RetrieveRequest) -> RetrieveResponse:
        """Execute semantic + temporal search over stored memory versions."""
        query_vec = self._embedder.embed_text(request.query)
        items = self._store.search_memories(
            query_embedding=query_vec,
            include_historical=request.include_historical,
            as_of=request.as_of,
            top_k=request.top_k,
        )

        synthesized: str | None = None
        if request.synthesize_answer and self._synthesizer is not None:
            synthesized = self._synthesizer.synthesize_answer(request.query, items)

        return RetrieveResponse(
            query=request.query,
            include_historical=request.include_historical,
            as_of=request.as_of,
            items=items,
            synthesized_answer=synthesized,
        )

