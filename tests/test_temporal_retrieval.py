"""Tests for strict temporal metadata propagation across retrieval, graph, synthesis, and API."""

from datetime import datetime, timezone

from fastapi.testclient import TestClient

from app.core.graph_engine import MemoryGraphEngine
from app.core.pipeline import MemoryPipeline
from app.core.retriever import MemoryRetriever
from app.main import create_app
from app.schemas.memory import (
    ExtractedFact,
    IngestRequest,
    ResolutionOutcome,
    RetrieveRequest,
    VersionStatus,
)
from tests.conftest import InMemoryRepository
from tests.test_api import _augment_repo_for_api
from tests.test_retriever import StubEmbedder, StubExtractor


def _dt(year: int, month: int, day: int = 1) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


def test_1_current_and_historical_fact(fake_repo: InMemoryRepository) -> None:
    s1 = "HelpDesk Pro initially used Python."
    s2 = "HelpDesk Pro replaced Python with Java."
    extractor = StubExtractor(
        {
            s1: [
                ExtractedFact(
                    subject="HelpDesk Pro",
                    predicate="backend_language",
                    value="Python",
                    valid_from=_dt(2026, 1, 1),
                    confidence=0.92,
                )
            ],
            s2: [
                ExtractedFact(
                    subject="HelpDesk Pro",
                    predicate="backend_language",
                    value="Java",
                    is_update_claim=True,
                    valid_from=_dt(2026, 3, 1),
                    confidence=0.95,
                )
            ],
        }
    )
    embedder = StubEmbedder()
    pipeline = MemoryPipeline(fake_repo, extractor, embedder)
    retriever = MemoryRetriever(fake_repo, embedder, extractor)

    pipeline.ingest(IngestRequest(text=s1))
    pipeline.ingest(IngestRequest(text=s2))

    cur = retriever.retrieve(RetrieveRequest(query="HelpDesk Pro backend", include_historical=False))
    assert len(cur.items) == 1
    assert cur.items[0].value == "Java"
    assert cur.items[0].status == VersionStatus.CURRENT
    assert cur.items[0].supersedes_version_id is not None

    hist = retriever.retrieve(RetrieveRequest(query="HelpDesk Pro backend", include_historical=True))
    assert len(hist.items) == 2
    by_val = {i.value: i for i in hist.items}
    assert by_val["Python"].status == VersionStatus.SUPERSEDED
    assert by_val["Python"].valid_from == _dt(2026, 1, 1)
    assert by_val["Python"].valid_to == _dt(2026, 3, 1)


def test_2_multiple_historical_versions_chronological(fake_repo: InMemoryRepository) -> None:
    stmts = [
        ("Python", _dt(2026, 1, 1), False),
        ("Java", _dt(2026, 3, 1), True),
        ("Node.js", _dt(2026, 6, 1), True),
        ("Go", _dt(2026, 9, 1), True),
    ]
    mapping = {
        f"Backend is {val}": [
            ExtractedFact(
                subject="HelpDesk Pro",
                predicate="backend_language",
                value=val,
                is_update_claim=is_upd,
                valid_from=vf,
                confidence=0.95,
            )
        ]
        for val, vf, is_upd in stmts
    }
    embedder = StubEmbedder()
    pipeline = MemoryPipeline(fake_repo, StubExtractor(mapping), embedder)
    retriever = MemoryRetriever(fake_repo, embedder)

    mem_id = None
    for val, _, _ in stmts:
        res = pipeline.ingest(IngestRequest(text=f"Backend is {val}"))
        mem_id = res.results[0].memory_id

    assert mem_id is not None
    history = fake_repo.get_memory_history(mem_id)
    assert [h.value for h in reversed(history)] == ["Python", "Java", "Node.js", "Go"]
    assert history[0].value == "Go"
    assert history[1].value == "Node.js"
    assert history[-1].value == "Python"

    ret = retriever.retrieve(RetrieveRequest(query="HelpDesk Pro backend", include_historical=True, synthesize_answer=False))
    assert len(ret.items) == 4
    ordered = sorted(ret.items, key=lambda i: i.version_number)
    assert [i.value for i in ordered] == ["Python", "Java", "Node.js", "Go"]
    assert all(i.decision_reason for i in ordered)


def test_3_point_in_time_half_open_retrieval(fake_repo: InMemoryRepository) -> None:
    stmts = [
        ("Python", _dt(2026, 1, 1), False),
        ("Java", _dt(2026, 3, 1), True),
        ("Node.js", _dt(2026, 6, 1), True),
    ]
    mapping = {
        f"Backend is {val}": [
            ExtractedFact(
                subject="HelpDesk Pro",
                predicate="backend_language",
                value=val,
                is_update_claim=is_upd,
                valid_from=vf,
                confidence=0.95,
            )
        ]
        for val, vf, is_upd in stmts
    }
    embedder = StubEmbedder()
    pipeline = MemoryPipeline(fake_repo, StubExtractor(mapping), embedder)
    retriever = MemoryRetriever(fake_repo, embedder)

    for val, _, _ in stmts:
        pipeline.ingest(IngestRequest(text=f"Backend is {val}"))
    for v in fake_repo.versions.values():
        v["recorded_at"] = _dt(2026, 1, 1)

    feb = retriever.retrieve(RetrieveRequest(query="HelpDesk Pro backend", as_of=_dt(2026, 2, 15), synthesize_answer=False))
    assert [i.value for i in feb.items] == ["Python"]

    mar_boundary = retriever.retrieve(RetrieveRequest(query="HelpDesk Pro backend", as_of=_dt(2026, 3, 1), synthesize_answer=False))
    assert [i.value for i in mar_boundary.items] == ["Java"]

    apr = retriever.retrieve(RetrieveRequest(query="HelpDesk Pro backend", as_of=_dt(2026, 4, 15), synthesize_answer=False))
    assert [i.value for i in apr.items] == ["Java"]

    jul = retriever.retrieve(RetrieveRequest(query="HelpDesk Pro backend", as_of=_dt(2026, 7, 15), synthesize_answer=False))
    assert [i.value for i in jul.items] == ["Node.js"]


def test_4_missing_timestamps_remain_null(fake_repo: InMemoryRepository) -> None:
    s1 = "HelpDesk Pro uses PostgreSQL."
    extractor = StubExtractor(
        {
            s1: [
                ExtractedFact(
                    subject="HelpDesk Pro",
                    predicate="database",
                    value="PostgreSQL",
                    valid_from=None,
                    valid_to=None,
                    confidence=0.92,
                )
            ]
        }
    )
    embedder = StubEmbedder()
    pipeline = MemoryPipeline(fake_repo, extractor, embedder)
    retriever = MemoryRetriever(fake_repo, embedder)

    pipeline.ingest(IngestRequest(text=s1))
    res = retriever.retrieve(RetrieveRequest(query="HelpDesk Pro database", synthesize_answer=False))
    assert len(res.items) == 1
    assert res.items[0].valid_from is None
    assert res.items[0].valid_to is None
    assert res.items[0].recorded_at is not None


def test_5_contradictory_claim_preserves_existing_and_provenance(fake_repo: InMemoryRepository) -> None:
    s1 = "HelpDesk Pro uses Node.js."
    s2 = "HelpDesk Pro uses Python."
    extractor = StubExtractor(
        {
            s1: [ExtractedFact(subject="HelpDesk Pro", predicate="backend_language", value="Node.js", confidence=0.92)],
            s2: [ExtractedFact(subject="HelpDesk Pro", predicate="backend_language", value="Python", is_update_claim=False, confidence=0.80)],
        }
    )
    embedder = StubEmbedder()
    pipeline = MemoryPipeline(fake_repo, extractor, embedder)

    r1 = pipeline.ingest(IngestRequest(text=s1, source_label="arch-doc"))
    r2 = pipeline.ingest(IngestRequest(text=s2, source_label="chat-note", reliability_weight=0.70))

    assert r2.results[0].outcome == ResolutionOutcome.CONFLICT_PENDING_REVIEW
    mem_id = r1.results[0].memory_id
    assert mem_id is not None
    history = fake_repo.get_memory_history(mem_id)
    assert len(history) == 1
    assert history[0].value == "Node.js"
    assert len(fake_repo.observations) == 2


def test_6_graph_expansion_preserves_temporal_and_deduplicates(fake_repo: InMemoryRepository) -> None:
    s1 = "Portal depends on HelpDesk Pro."
    s2 = "HelpDesk Pro initially used Python."
    s3 = "HelpDesk Pro replaced Python with Java."
    extractor = StubExtractor(
        {
            s1: [ExtractedFact(subject="Portal", predicate="depends_on", value="HelpDesk Pro", confidence=0.92)],
            s2: [ExtractedFact(subject="HelpDesk Pro", predicate="backend_language", value="Python", valid_from=_dt(2026, 1, 1), confidence=0.92)],
            s3: [ExtractedFact(subject="HelpDesk Pro", predicate="backend_language", value="Java", is_update_claim=True, valid_from=_dt(2026, 3, 1), confidence=0.95)],
        }
    )
    embedder = StubEmbedder()
    engine = MemoryGraphEngine(fake_repo)
    pipeline = MemoryPipeline(fake_repo, extractor, embedder, graph_engine=engine)
    retriever = MemoryRetriever(fake_repo, embedder, graph_engine=engine)

    pipeline.ingest(IngestRequest(text=s1))
    pipeline.ingest(IngestRequest(text=s2))
    pipeline.ingest(IngestRequest(text=s3))
    for v in fake_repo.versions.values():
        v["recorded_at"] = _dt(2026, 1, 1)
    engine.invalidate_cache()

    # Graph expansion with include_historical=True returns Python + Java with temporal fields and no duplicates
    res_hist = retriever.retrieve(
        RetrieveRequest(
            query="Portal depends on HelpDesk Pro",
            top_k=1,
            include_historical=True,
            use_graph_expansion=True,
            graph_hops=1,
            synthesize_answer=False,
        )
    )
    version_ids = [i.version_id for i in res_hist.items]
    assert len(version_ids) == len(set(version_ids))
    graph_items = {i.value: i for i in res_hist.items if i.retrieval_source == "graph"}
    assert "Python" in graph_items and "Java" in graph_items
    assert graph_items["Python"].valid_from == _dt(2026, 1, 1)
    assert graph_items["Python"].valid_to == _dt(2026, 3, 1)
    assert graph_items["Java"].supersedes_version_id == graph_items["Python"].version_id

    # Graph expansion with as_of=Feb 2026 excludes Java
    res_feb = retriever.retrieve(
        RetrieveRequest(
            query="Portal depends on HelpDesk Pro",
            top_k=1,
            include_historical=False,
            as_of=_dt(2026, 2, 15),
            use_graph_expansion=True,
            graph_hops=1,
            synthesize_answer=False,
        )
    )
    vals_feb = {i.value for i in res_feb.items}
    assert "Python" in vals_feb
    assert "Java" not in vals_feb


def test_7_api_serialization_temporal_fields() -> None:
    repo = _augment_repo_for_api(InMemoryRepository())
    s1 = "HelpDesk Pro initially used Python."
    s2 = "HelpDesk Pro replaced Python with Java."
    s3 = "HelpDesk Pro uses PostgreSQL."
    extractor = StubExtractor(
        {
            s1: [ExtractedFact(subject="HelpDesk Pro", predicate="backend_language", value="Python", valid_from=_dt(2026, 1, 1), confidence=0.92)],
            s2: [ExtractedFact(subject="HelpDesk Pro", predicate="backend_language", value="Java", is_update_claim=True, valid_from=_dt(2026, 3, 1), confidence=0.95)],
            s3: [ExtractedFact(subject="HelpDesk Pro", predicate="database", value="PostgreSQL", valid_from=None, valid_to=None, confidence=0.92)],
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

    client.post("/api/ingest", json={"text": s1})
    client.post("/api/ingest", json={"text": s2})
    client.post("/api/ingest", json={"text": s3})

    resp = client.post(
        "/api/retrieve",
        json={"query": "HelpDesk Pro", "include_historical": True, "synthesize_answer": False},
    )
    assert resp.status_code == 200
    items = resp.json()["items"]
    by_val = {i["value"]: i for i in items}

    assert by_val["Python"]["valid_from"] == "2026-01-01T00:00:00Z"
    assert by_val["Python"]["valid_to"] == "2026-03-01T00:00:00Z"
    assert by_val["Python"]["recorded_at"] is not None
    assert by_val["Python"]["status"] == "superseded"
    assert by_val["Java"]["supersedes_version_id"] == by_val["Python"]["version_id"]
    assert by_val["PostgreSQL"]["valid_from"] is None
    assert by_val["PostgreSQL"]["valid_to"] is None
