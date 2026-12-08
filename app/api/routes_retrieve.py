"""Semantic and temporal memory retrieval routes (sync + SSE stream)."""

import json
import logging
from typing import Iterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.api.deps import get_retriever
from app.core.retriever import MemoryRetriever
from app.schemas.memory import RetrieveRequest, RetrieveResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["retrieve"])


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve_memories(
    payload: RetrieveRequest,
    retriever: MemoryRetriever = Depends(get_retriever),
) -> RetrieveResponse:
    """Retrieve current, historical, or point-in-time memories."""
    try:
        return retriever.retrieve(payload)
    except Exception as exc:
        logger.exception("Retrieval failed")
        raise HTTPException(status_code=500, detail="An internal error occurred during retrieval.") from exc


@router.post("/retrieve/stream")
def retrieve_memories_stream(
    payload: RetrieveRequest,
    retriever: MemoryRetriever = Depends(get_retriever),
) -> StreamingResponse:
    """Stream real-time retrieval, graph expansion, and synthesis events via Server-Sent Events."""

    def event_generator() -> Iterator[str]:
        for evt in retriever.retrieve_stream(payload):
            yield f"event: {evt.event}\ndata: {json.dumps(evt.data)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

