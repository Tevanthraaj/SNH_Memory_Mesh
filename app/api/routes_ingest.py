"""Ingestion API route."""

import logging

from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_pipeline
from app.core.pipeline import MemoryPipeline
from app.schemas.memory import IngestRequest, IngestResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["ingest"])


@router.post("/ingest", response_model=IngestResponse)
def ingest_memory(
    payload: IngestRequest,
    pipeline: MemoryPipeline = Depends(get_pipeline),
) -> IngestResponse:
    """Ingest natural-language input through extraction, comparison, resolution, and storage."""
    try:
        return pipeline.ingest(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail="An internal error occurred during ingestion.") from exc

