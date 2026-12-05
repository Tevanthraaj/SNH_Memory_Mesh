"""FastAPI endpoint contract tests using TestClient and in-memory repository."""

from datetime import datetime, timezone

from fastapi.testclient import TestClient

from app.core.graph_engine import MemoryGraphEngine
from app.core.pipeline import MemoryPipeline
from app.core.retriever import MemoryRetriever
from app.main import create_app
from app.schemas.memory import ExtractedFact, MemorySummary, ObservationRecord, ResolutionOutcome
from tests.conftest import InMemoryRepository
from tests.test_retriever import StubEmbedder, StubExtractor


def _augment_repo_for_api(repo: InMemoryRepository) -> InMemoryRepository:
    """Attach list_current_memories, list_observations, get_observation, mark_observation_reviewed."""

    def list_current_memories(limit: int = 100, subject_filter: str | None = None) -> list[MemorySummary]:
        out: list[MemorySummary] = []
        for v in repo.versions.values():
            if v["status"] != "current":
                continue
            mem = repo.memories[v["memory_id"]]
            if subject_filter and subject_filter.lower() not in mem["subject_norm"]:
                continue
            out.append(
                MemorySummary(
                    memory_id=mem["id"],
                    canonical_key=mem["canonical_key"],
                    subject=v["subject"],
                    predicate=v["predicate"],
                    value=v["value"],
                    context=v["context"],
                    version_number=v["version_number"],
                    valid_from=v["valid_from"],
                    valid_to=v["valid_to"],
                    recorded_at=v["recorded_at"],
                    confidence=v["confidence"],
                    evidence_count=sum(1 for e in repo.evidence if e["version_id"] == v["id"]),
                    groups=[],
                )
            )
        return out[:limit]

    def list_observations(outcome_filter: str | None = None, limit: int = 100) -> list[ObservationRecord]:
        items = []
        for o in repo.observations.values():
            if outcome_filter and o["outcome"].value != outcome_filter:
                continue
            items.append(ObservationRecord(**o))
        return items[:limit]

    def get_observation(observation_id):
        o = repo.observations.get(observation_id)
        return ObservationRecord(**o) if o else None

    def get_observation_embedding(observation_id):
        o = repo.observations.get(observation_id)
        return o["embedding"] if o else None

    def mark_observation_reviewed(
        observation_id,
        new_outcome: ResolutionOutcome,
        target_memory_id,
        target_version_id,
        review_note: str,
    ) -> ObservationRecord:
        o = repo.observations[observation_id]
        o["outcome"] = new_outcome
        if target_memory_id is not None:
            o["target_memory_id"] = target_memory_id
        if target_version_id is not None:
            o["target_version_id"] = target_version_id
        o["reviewed_at"] = datetime.now(timezone.utc)
        o["review_note"] = review_note
        return ObservationRecord(**o)

    def list_groups():
        return [{"name": k, "member_count": len(v)} for k, v in repo.groups.items()]

    repo.list_current_memories = list_current_memories  # type: ignore[attr-defined]
    repo.list_observations = list_observations  # type: ignore[attr-defined]
    repo.get_observation = get_observation  # type: ignore[attr-defined]
    repo.get_observation_embedding = get_observation_embedding  # type: ignore[attr-defined]
    repo.mark_observation_reviewed = mark_observation_reviewed  # type: ignore[attr-defined]
    repo.list_groups = list_groups  # type: ignore[attr-defined]
    return repo


def test_api_ingest_explore_history_conflict_and_retrieve() -> None:
    repo = _augment_repo_for_api(InMemoryRepository())
    s1 = "Service Auth uses Redis for sessions."
    s2 = "Service Auth uses Memcached for sessions."
    extractor = StubExtractor(
        {
            s1: [ExtractedFact(subject="Service Auth", predicate="session_store", value="Redis", confidence=0.92)],
            s2: [ExtractedFact(subject="Service Auth", predicate="session_store", value="Memcached", confidence=0.80)],
        }
    )
    embedder = StubEmbedder()
    graph_engine = MemoryGraphEngine(repo)
    app = create_app(use_lifespan=False)
    app.state.repository = repo
    app.state.graph_engine = graph_engine
    app.state.pipeline = MemoryPipeline(repo, extractor, embedder, graph_engine=graph_engine)
    app.state.retriever = MemoryRetriever(repo, embedder, extractor, graph_engine=graph_engine)

    client = TestClient(app)

    assert client.get("/health").status_code == 200

    # Empty graph returns 200 with empty nodes & edges
    empty_graph = client.get("/api/graph")
    assert empty_graph.status_code == 200
    assert empty_graph.json()["nodes"] == []
    assert empty_graph.json()["edges"] == []

    # Ingest initial fact
    res1 = client.post("/api/ingest", json={"text": s1, "source_label": "arch-doc"})
    assert res1.status_code == 200
    mem_id = res1.json()["results"][0]["memory_id"]

    # Full graph automatically reflects newly ingested memory without restart
    pop_graph = client.get("/api/graph")
    assert pop_graph.status_code == 200
    assert pop_graph.json()["stats"]["node_count"] > 0
    assert pop_graph.json()["stats"]["edge_count"] > 0

    # Explorer lists it
    memories = client.get("/api/memories").json()
    assert len(memories) == 1
    assert memories[0]["value"] == "Redis"

    # Conflicting statement without update signal -> pending review
    res2 = client.post("/api/ingest", json={"text": s2, "source_label": "slack-msg", "reliability_weight": 0.70})
    assert res2.status_code == 200
    obs_id = res2.json()["results"][0]["observation_id"]
    assert res2.json()["results"][0]["outcome"] == "conflict_pending_review"

    # Resolve conflict manually as update
    resolve_res = client.post(
        f"/api/observations/{obs_id}/resolve",
        json={"action": "accept_as_update", "review_note": "Confirmed migration"},
    )
    assert resolve_res.status_code == 200
    assert resolve_res.json()["outcome"] == "resolved_accepted"

    # History now has 2 versions
    hist = client.get(f"/api/memories/{mem_id}/history").json()
    assert len(hist) == 2
    assert hist[0]["value"] == "Memcached"
    assert hist[0]["status"] == "current"
    assert hist[1]["value"] == "Redis"
    assert hist[1]["status"] == "superseded"

    # Retrieve current vs historical
    ret_cur = client.post("/api/retrieve", json={"query": "Service Auth session store", "include_historical": False}).json()
    assert len(ret_cur["items"]) == 1
    assert ret_cur["items"][0]["value"] == "Memcached"

    ret_hist = client.post("/api/retrieve", json={"query": "Service Auth session store", "include_historical": True}).json()
    assert len(ret_hist["items"]) == 2

    # NetworkX subgraph inspection endpoint
    graph_res = client.get(f"/api/memories/{mem_id}/graph?include_historical=true")
    assert graph_res.status_code == 200
    graph_data = graph_res.json()
    assert len(graph_data["version_chain"]) == 2
    assert len(graph_data["provenance"]) >= 1

