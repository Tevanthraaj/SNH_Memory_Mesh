"""Conflict Lab observations and manual review resolution routes."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import get_pipeline, get_repository
from app.core.pipeline import MemoryPipeline
from app.db.repository import MemoryRepository
from app.schemas.memory import ObservationRecord, ResolveConflictRequest

router = APIRouter(prefix="/api", tags=["conflicts"])


@router.get("/observations", response_model=list[ObservationRecord])
def list_observations(
    outcome: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    repo: MemoryRepository = Depends(get_repository),
) -> list[ObservationRecord]:
    """List observations (duplicates, updates, contextual differences, and pending conflicts)."""
    return repo.list_observations(outcome_filter=outcome, limit=limit)


@router.post("/observations/{observation_id}/resolve", response_model=ObservationRecord)
def resolve_observation(
    observation_id: UUID,
    payload: ResolveConflictRequest,
    pipeline: MemoryPipeline = Depends(get_pipeline),
) -> ObservationRecord:
    """Resolve a pending conflict or uncertain observation."""
    try:
        return pipeline.resolve_pending_observation(
            observation_id=observation_id,
            action=payload.action,
            review_note=payload.review_note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

