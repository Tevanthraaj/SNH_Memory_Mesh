"""FastAPI application factory for MemoryMesh."""

from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator

from fastapi import FastAPI

from app.api.routes_conflicts import router as conflicts_router
from app.api.routes_ingest import router as ingest_router
from app.api.routes_memories import router as memories_router
from app.api.routes_retrieve import router as retrieve_router
from app.config import configure_logging, get_settings
from app.core.embedder import LocalEmbedder
from app.core.extractor import GroqExtractor
from app.core.graph_engine import MemoryGraphEngine
from app.core.pipeline import MemoryPipeline
from app.core.retriever import MemoryRetriever
from app.db.connection import DatabaseManager
from app.db.repository import MemoryRepository

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)

    db = DatabaseManager(settings.database_url)
    if settings.database_url:
        db.open()
        db.run_migration()
    else:
        logger.warning("DATABASE_URL is not set; database operations will fail until configured.")

    embedder = LocalEmbedder(settings.embedding_model)
    embedder.warmup()

    extractor = GroqExtractor(settings)
    repo = MemoryRepository(db)
    graph_engine = MemoryGraphEngine(repo)
    pipeline = MemoryPipeline(
        repo=repo,
        extractor=extractor,
        embedder=embedder,
        settings=settings,
        graph_engine=graph_engine,
    )
    retriever = MemoryRetriever(store=repo, embedder=embedder, synthesizer=extractor, graph_engine=graph_engine)

    app.state.db = db
    app.state.repository = repo
    app.state.graph_engine = graph_engine
    app.state.pipeline = pipeline
    app.state.retriever = retriever

    try:
        yield
    finally:
        db.close()


def create_app(use_lifespan: bool = True) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="MemoryMesh API",
        description="Conflict-aware long-term memory management engine for AI applications and agents.",
        version="0.1.0",
        lifespan=_lifespan if use_lifespan else None,
    )

    @app.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(ingest_router)
    app.include_router(memories_router)
    app.include_router(conflicts_router)
    app.include_router(retrieve_router)
    return app


app = create_app()

