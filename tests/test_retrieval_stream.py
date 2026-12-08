"""Tests for real-time SSE retrieval streaming and interactive retrieval subgraph."""

import json

from fastapi.testclient import TestClient

from app.core.graph_engine import MemoryGraphEngine
from app.core.pipeline import MemoryPipeline
from app.core.retriever import MemoryRetriever
from app.main import create_app
from app.schemas.memory import ExtractedFact, RetrieveRequest
from frontend.retrieval_graph import build_retrieval_subgraph, render_retrieval_graph_html
from tests.conftest import InMemoryRepository
from tests.test_api import _augment_repo_for_api
from tests.test_retriever import StubEmbedder, StubExtractor


def _parse_sse(raw_text: str) -> list[dict]:
    events = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev = "message"
        data_str = "{}"
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_str = line[len("data:"):].strip()
        events.append({"event": ev, "data": json.loads(data_str)})
    return events


def test_sse_retrieval_stream_and_subgraph_progression() -> None:
    repo = _augment_repo_for_api(InMemoryRepository())
    s1 = "Portal depends on Auth Gateway."
    s2 = "Auth Gateway uses Redis Cluster."
    extractor = StubExtractor(
        {
            s1: [ExtractedFact(subject="Portal", predicate="depends_on", value="Auth Gateway", confidence=0.92)],
            s2: [ExtractedFact(subject="Auth Gateway", predicate="cache", value="Redis Cluster", confidence=0.94)],
        }
    )
    embedder = StubEmbedder()
    engine = MemoryGraphEngine(repo)
    app = create_app(use_lifespan=False)
    app.state.repository = repo
    app.state.graph_engine = engine
    app.state.pipeline = MemoryPipeline(repo, extractor, embedder, graph_engine=engine)
    app.state.retriever = MemoryRetriever(repo, embedder, extractor, graph_engine=engine)
    client = TestClient(app)

    client.post("/api/ingest", json={"text": s1, "source_label": "doc-portal"})
    client.post("/api/ingest", json={"text": s2, "source_label": "doc-auth"})

    resp = client.post(
        "/api/retrieve/stream",
        json={
            "query": "Portal depends on Auth Gateway",
            "top_k": 1,
            "use_graph_expansion": True,
            "graph_hops": 1,
            "synthesize_answer": True,
        },
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    events = _parse_sse(resp.text)
    event_names = [e["event"] for e in events]
    assert event_names[0] == "retrieval_started"
    assert "memory_retrieved" in event_names
    assert "graph_traversal_started" in event_names
    assert "relationship_discovered" in event_names
    assert "evidence_selected" in event_names
    assert "answer_generation_started" in event_names
    assert event_names[-1] == "answer_completed"

    # Incremental subgraph progression
    mid_subgraph = build_retrieval_subgraph("Portal depends on Auth Gateway", events[:3])
    assert any(n["state"] == "searching" for n in mid_subgraph["nodes"])
    assert any(n["state"] == "retrieved" for n in mid_subgraph["nodes"])

    full_subgraph = build_retrieval_subgraph("Portal depends on Auth Gateway", events)
    states = {n["state"] for n in full_subgraph["nodes"]}
    assert "evidence" in states
    assert any(n["node_type"] == "answer" for n in full_subgraph["nodes"])
    assert any(n["node_type"] == "source" for n in full_subgraph["nodes"])

    mem_node_id = next(n["id"] for n in full_subgraph["nodes"] if n["node_type"] == "memory")
    html = render_retrieval_graph_html(full_subgraph, highlight_node_id=mem_node_id)
    assert "Final Answer" in html
    assert mem_node_id in html


def test_retrieval_stream_error_event() -> None:
    class FailingEmbedder:
        def embed_text(self, text: str) -> list[float]:
            raise RuntimeError("Embedding model offline")

    repo = InMemoryRepository()
    retriever = MemoryRetriever(repo, FailingEmbedder())
    events = [e.model_dump() for e in retriever.retrieve_stream(RetrieveRequest(query="test"))]
    assert events[-1]["event"] == "retrieval_error"
    assert "Embedding model offline" in events[-1]["data"]["error"]

    sg = build_retrieval_subgraph("test", events)
    assert sg["nodes"][0]["state"] == "conflicting"
