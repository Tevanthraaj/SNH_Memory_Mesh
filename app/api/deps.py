"""FastAPI dependency providers backed by app.state."""

from fastapi import Request

from app.core.graph_engine import MemoryGraphEngine
from app.core.pipeline import MemoryPipeline
from app.core.retriever import MemoryRetriever
from app.db.repository import MemoryRepository


def get_repository(request: Request) -> MemoryRepository:
    return request.app.state.repository


def get_pipeline(request: Request) -> MemoryPipeline:
    return request.app.state.pipeline


def get_retriever(request: Request) -> MemoryRetriever:
    return request.app.state.retriever


def get_graph_engine(request: Request) -> MemoryGraphEngine:
    return request.app.state.graph_engine

