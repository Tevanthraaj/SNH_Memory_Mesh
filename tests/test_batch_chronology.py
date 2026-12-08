"""Regression tests for chronological batch processing and idempotent historical ingestion."""

from datetime import datetime, timezone

import pytest

from app.core.graph_engine import MemoryGraphEngine
from app.core.pipeline import MemoryPipeline
from app.core.retriever import MemoryRetriever
from app.schemas.memory import (
    ExtractedFact,
    IngestRequest,
    ResolutionOutcome,
    RetrieveRequest,
    VersionStatus,
)
from tests.conftest import InMemoryRepository
from tests.test_retriever import StubEmbedder, StubExtractor


def _dt(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


def test_chronological_and_reverse_order_batch_ingestion(fake_repo: InMemoryRepository) -> None:
    batch_text = (
        "Alex migrated from Java to Node.js on September 20, 2025. "
        "Alex migrated from Python to Java on June 20, 2025. "
        "Alex used Python for backend development from March 15, 2025."
    )
    # Intentionally supply facts in REVERSE chronological order!
    extractor = StubExtractor(
        {
            batch_text: [
                ExtractedFact(
                    subject="Alex",
                    predicate="programming_language",
                    value="Node.js",
                    context={"component": "backend"},
                    is_update_claim=True,
                    valid_from=_dt(2025, 9, 20),
                    confidence=0.95,
                ),
                ExtractedFact(
                    subject="Alex",
                    predicate="programming_language",
                    value="Java",
                    context={"component": "backend"},
                    is_update_claim=True,
                    valid_from=_dt(2025, 6, 20),
                    confidence=0.95,
                ),
                ExtractedFact(
                    subject="Alex",
                    predicate="programming_language",
                    value="Python",
                    context={"component": "backend"},
                    valid_from=_dt(2025, 3, 15),
                    confidence=0.93,
                ),
            ]
        }
    )

    embedder = StubEmbedder()
    engine = MemoryGraphEngine(fake_repo)
    pipeline = MemoryPipeline(fake_repo, extractor, embedder, graph_engine=engine)
    retriever = MemoryRetriever(fake_repo, embedder, graph_engine=engine)

    res = pipeline.ingest(IngestRequest(text=batch_text, source_label="batch-reverse"))
    assert [r.outcome for r in res.results] == [
        ResolutionOutcome.ACCEPTED_NEW,
        ResolutionOutcome.UPDATED,
        ResolutionOutcome.UPDATED,
    ]
    mem_id = res.results[0].memory_id
    assert mem_id is not None
    assert len(fake_repo.memories) == 1

    hist = fake_repo.get_memory_history(mem_id)
    assert [(h.version_number, h.value, h.status, h.valid_from, h.valid_to) for h in reversed(hist)] == [
        (1, "Python", VersionStatus.SUPERSEDED, _dt(2025, 3, 15), _dt(2025, 6, 20)),
        (2, "Java", VersionStatus.SUPERSEDED, _dt(2025, 6, 20), _dt(2025, 9, 20)),
        (3, "Node.js", VersionStatus.CURRENT, _dt(2025, 9, 20), None),
    ]

    cur = retriever.retrieve(
        RetrieveRequest(query="Alex programming language", include_historical=False, use_graph_expansion=False, synthesize_answer=False)
    )
    assert [i.value for i in cur.items] == ["Node.js"]


def test_idempotent_repeated_ingestion_and_historical_duplicate_provenance(
    fake_repo: InMemoryRepository,
) -> None:
    s_py = "Alex used Python for backend development from March 15, 2025."
    s_java = "Alex migrated from Python to Java on June 20, 2025."
    s_node = "Alex migrated from Java to Node.js on September 20, 2025."
    s_py_repeat = "Confirmed: Alex used Python for backend development from March 15, 2025."

    extractor = StubExtractor(
        {
            s_py: [
                ExtractedFact(
                    subject="Alex",
                    predicate="programming_language",
                    value="Python",
                    context={"component": "backend"},
                    valid_from=_dt(2025, 3, 15),
                    confidence=0.93,
                )
            ],
            s_java: [
                ExtractedFact(
                    subject="Alex",
                    predicate="programming_language",
                    value="Java",
                    context={"component": "backend"},
                    is_update_claim=True,
                    valid_from=_dt(2025, 6, 20),
                    confidence=0.95,
                )
            ],
            s_node: [
                ExtractedFact(
                    subject="Alex",
                    predicate="programming_language",
                    value="Node.js",
                    context={"component": "backend"},
                    is_update_claim=True,
                    valid_from=_dt(2025, 9, 20),
                    confidence=0.95,
                )
            ],
            s_py_repeat: [
                ExtractedFact(
                    subject="Alex",
                    predicate="programming_language",
                    value="Python",
                    context={"component": "backend"},
                    valid_from=_dt(2025, 3, 15),
                    confidence=0.92,
                )
            ],
        }
    )

    embedder = StubEmbedder()
    engine = MemoryGraphEngine(fake_repo)
    pipeline = MemoryPipeline(fake_repo, extractor, embedder, graph_engine=engine)

    r1 = pipeline.ingest(IngestRequest(text=s_py, source_label="src-1"))
    pipeline.ingest(IngestRequest(text=s_java, source_label="src-2"))
    pipeline.ingest(IngestRequest(text=s_node, source_label="src-3"))
    # Re-ingest Python & Node.js after Node.js is already current
    r_py_rep = pipeline.ingest(IngestRequest(text=s_py_repeat, source_label="src-py-repeat"))
    r_node_rep = pipeline.ingest(IngestRequest(text=s_node, source_label="src-node-repeat"))

    mem_id = r1.results[0].memory_id
    assert mem_id is not None
    assert r_py_rep.results[0].outcome == ResolutionOutcome.DUPLICATE
    assert r_node_rep.results[0].outcome == ResolutionOutcome.DUPLICATE

    hist = fake_repo.get_memory_history(mem_id)
    assert len(hist) == 3  # No v4 or v5 created!
    assert hist[0].value == "Node.js"
    assert hist[0].evidence_count == 2
    assert hist[2].value == "Python"
    assert hist[2].evidence_count == 2  # Provenance attached to v1 Python!
    assert len(engine.trace_provenance(hist[2].id)) == 2


def test_older_conflicting_observation_after_newer_queued_for_review(
    fake_repo: InMemoryRepository,
) -> None:
    s_node = "Alex migrated to Node.js on September 20, 2025."
    s_ruby = "Alex used Ruby on May 1, 2025."

    extractor = StubExtractor(
        {
            s_node: [
                ExtractedFact(
                    subject="Alex",
                    predicate="programming_language",
                    value="Node.js",
                    context={"component": "backend"},
                    valid_from=_dt(2025, 9, 20),
                    confidence=0.95,
                )
            ],
            s_ruby: [
                ExtractedFact(
                    subject="Alex",
                    predicate="programming_language",
                    value="Ruby",
                    context={"component": "backend"},
                    valid_from=_dt(2025, 5, 1),
                    confidence=0.90,
                )
            ],
        }
    )

    pipeline = MemoryPipeline(fake_repo, extractor, StubEmbedder())
    r1 = pipeline.ingest(IngestRequest(text=s_node))
    r2 = pipeline.ingest(IngestRequest(text=s_ruby))

    assert r2.results[0].outcome == ResolutionOutcome.CONFLICT_PENDING_REVIEW
    hist = fake_repo.get_memory_history(r1.results[0].memory_id)  # type: ignore[arg-type]
    assert len(hist) == 1
    assert hist[0].value == "Node.js"
