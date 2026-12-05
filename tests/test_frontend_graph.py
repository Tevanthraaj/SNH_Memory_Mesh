"""Tests for frontend graph state fetching, mapping, rendering, and post-ingestion refresh."""

from fastapi.testclient import TestClient

from app.core.graph_engine import MemoryGraphEngine
from app.core.pipeline import MemoryPipeline
from app.core.retriever import MemoryRetriever
from app.main import create_app
from app.schemas.memory import ExtractedFact
from frontend.graph_view import (
    fetch_graph_state,
    map_graph_for_renderer,
    render_graph_html,
)
from tests.conftest import InMemoryRepository
from tests.test_api import _augment_repo_for_api
from tests.test_retriever import StubEmbedder, StubExtractor


def test_frontend_graph_empty_error_retry_and_populated_states() -> None:
    # 1. Empty state
    empty_state = fetch_graph_state(lambda path, params=None: {"nodes": [], "edges": [], "stats": {}})
    assert empty_state["status"] == "empty"

    # 2. Error state -> Retry succeeds
    attempts = {"n": 0}

    def flaky_get(path, params=None):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("503 Service Unavailable")
        return {
            "nodes": [
                {"id": "entity:a", "node_type": "entity", "label": "a", "metadata": {}},
                {"id": "memory:1", "node_type": "memory", "label": "a.uses", "metadata": {}},
            ],
            "edges": [
                {
                    "id": "e1",
                    "source": "entity:a",
                    "target": "memory:1",
                    "relation": "HAS_MEMORY",
                    "label": "HAS_MEMORY",
                    "metadata": {},
                },
                # Dangling edge should be filtered safely by mapper
                {
                    "id": "e_bad",
                    "source": "entity:a",
                    "target": "missing:999",
                    "relation": "RELATES_TO",
                    "label": "RELATES_TO",
                    "metadata": {},
                },
            ],
            "stats": {"node_count": 2, "edge_count": 1},
        }

    err_state = fetch_graph_state(flaky_get)
    assert err_state["status"] == "error"
    assert "503" in err_state["error"]

    retry_state = fetch_graph_state(flaky_get)
    assert retry_state["status"] == "populated"

    mapped = map_graph_for_renderer(retry_state["data"])
    assert len(mapped["nodes"]) == 2
    assert len(mapped["edges"]) == 1
    assert mapped["edges"][0]["id"] == "e1"

    html = render_graph_html(mapped)
    assert "Fit to View" in html
    assert "a.uses" in html


def test_frontend_graph_updates_immediately_after_ingestion() -> None:
    repo = _augment_repo_for_api(InMemoryRepository())
    stmt = "Payments Service uses PostgreSQL."
    extractor = StubExtractor(
        {stmt: [ExtractedFact(subject="Payments Service", predicate="uses", value="PostgreSQL", confidence=0.95)]}
    )
    embedder = StubEmbedder()
    graph_engine = MemoryGraphEngine(repo)
    app = create_app(use_lifespan=False)
    app.state.repository = repo
    app.state.graph_engine = graph_engine
    app.state.pipeline = MemoryPipeline(repo, extractor, embedder, graph_engine=graph_engine)
    app.state.retriever = MemoryRetriever(repo, embedder, extractor, graph_engine=graph_engine)
    client = TestClient(app)

    def client_get(path, params=None):
        resp = client.get(path, params=params)
        resp.raise_for_status()
        return resp.json()

    before = fetch_graph_state(client_get)
    assert before["status"] == "empty"

    ingest_resp = client.post("/api/ingest", json={"text": stmt})
    assert ingest_resp.status_code == 200

    after = fetch_graph_state(client_get)
    assert after["status"] == "populated"
    mapped = map_graph_for_renderer(after["data"])
    labels = {n["label"] for n in mapped["nodes"]}
    assert "payments_service" in labels
    assert "postgresql" in labels
