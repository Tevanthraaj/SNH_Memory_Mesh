"""Semantic and temporal memory retrieval route."""

import logging

from fastapi import APIRouter, Depends, HTTPException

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
        raise HTTPException(status_code=500, detail=f"Retrieval error: {exc}") from exc

