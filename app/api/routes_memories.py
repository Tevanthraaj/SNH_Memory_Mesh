"""Memory Explorer, Version History, and Groupings routes."""

from datetime import datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import get_graph_engine, get_repository
from app.core.graph_engine import MemoryGraphEngine
from app.db.repository import MemoryRepository
from app.schemas.memory import GraphSubgraphResponse, MemorySummary, MemoryVersionRecord

router = APIRouter(prefix="/api", tags=["memories"])


@router.get("/memories", response_model=list[MemorySummary])
def list_memories(
    limit: int = Query(default=100, ge=1, le=500),
    subject: str | None = Query(default=None),
    repo: MemoryRepository = Depends(get_repository),
) -> list[MemorySummary]:
    """List current accepted memories with their contexts and evidence counts."""
    return repo.list_current_memories(limit=limit, subject_filter=subject)


@router.get("/memories/{memory_id}/history", response_model=list[MemoryVersionRecord])
def get_memory_history(
    memory_id: UUID,
    repo: MemoryRepository = Depends(get_repository),
) -> list[MemoryVersionRecord]:
    """Return full version history (current + superseded) for a logical memory."""
    history = repo.get_memory_history(memory_id)
    if not history:
        raise HTTPException(status_code=404, detail=f"Memory {memory_id} not found.")
    return history


@router.get("/groups")
def list_groups(
    repo: MemoryRepository = Depends(get_repository),
) -> list[dict[str, Any]]:
    """List rich memory groupings without duplicating underlying atomic facts."""
    return repo.list_groups()


@router.get("/memories/{memory_id}/graph", response_model=GraphSubgraphResponse)
def get_memory_graph(
    memory_id: UUID,
    max_hops: int = Query(default=1, ge=1, le=3),
    include_historical: bool = Query(default=False),
    as_of: datetime | None = Query(default=None),
    graph_engine: MemoryGraphEngine = Depends(get_graph_engine),
) -> GraphSubgraphResponse:
    """Inspect connected memories, relationship paths, version chain, and provenance via NetworkX."""
    return graph_engine.inspect_memory_subgraph(
        memory_id=memory_id,
        max_hops=max_hops,
        include_historical=include_historical,
        as_of=as_of,
    )

