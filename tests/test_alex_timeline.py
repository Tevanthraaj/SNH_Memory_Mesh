"""Regression tests for temporal memory linking, predicate synonyms, and Alex timeline."""

from datetime import datetime, timezone

from app.core.extractor import _extract_explicit_date_fallback
from app.core.graph_engine import MemoryGraphEngine
from app.core.normalizer import normalize_predicate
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


def test_predicate_synonyms_and_non_merging() -> None:
    assert normalize_predicate("role") == "job_title"
    assert normalize_predicate("job_title") == "job_title"
    assert normalize_predicate("position") == "job_title"
    assert normalize_predicate("programming_language") == "programming_language"
    assert normalize_predicate("backend_language") == "programming_language"
    assert normalize_predicate("works_at") == "works_at"
    assert normalize_predicate("works_on") == "works_on"
    assert normalize_predicate("works_at") != normalize_predicate("works_on")


def test_explicit_date_fallback_and_missing_dates() -> None:
    assert _extract_explicit_date_fallback(
        "Alex used Python for backend development from March 15, 2025."
    ) == _dt(2025, 3, 15)
    assert _extract_explicit_date_fallback(
        "Alex migrated the backend from Python to Java on June 20, 2025."
    ) == _dt(2025, 6, 20)
    assert _extract_explicit_date_fallback("Alex likes dark mode.") is None
    assert _extract_explicit_date_fallback(
        "March 15, 2025\n\nAlex was using Python for backend development"
    ) == _dt(2025, 3, 15)


def test_alex_end_to_end_temporal_linking_and_queries(fake_repo: InMemoryRepository) -> None:
    s1_emp = "Alex joined TechCorp on January 10, 2025."
    s1_role = "Alex joined TechCorp as a Junior Developer on January 10, 2025."
    s2 = "Alex used Python for backend development from March 15, 2025."
    s3 = "Alex migrated the backend from Python to Java on June 20, 2025."
    s4 = "Alex became a Senior Developer on September 1, 2025."
    s5 = "Alex started working on HelpDesk Pro on December 1, 2025."
    s_dup = "Alex is currently a Senior Developer."
    s_other = "Backend runs on Linux."

    extractor = StubExtractor(
        {
            s1_emp: [
                ExtractedFact(
                    subject="Alex",
                    predicate="works_at",
                    value="TechCorp",
                    valid_from=_dt(2025, 1, 10),
                    confidence=0.92,
                )
            ],
            s1_role: [
                ExtractedFact(
                    subject="Alex",
                    predicate="role",
                    value="Junior Developer",
                    valid_from=_dt(2025, 1, 10),
                    confidence=0.92,
                )
            ],
            s2: [
                ExtractedFact(
                    subject="Alex",
                    predicate="programming_language",
                    value="Python",
                    context={"component": "backend"},
                    valid_from=_dt(2025, 3, 15),
                    confidence=0.93,
                )
            ],
            s3: [
                ExtractedFact(
                    subject="Alex",
                    predicate="backend_language",
                    value="Java",
                    context={"component": "backend"},
                    is_update_claim=True,
                    valid_from=_dt(2025, 6, 20),
                    confidence=0.95,
                )
            ],
            s4: [
                ExtractedFact(
                    subject="Alex",
                    predicate="job_title",
                    value="Senior Developer",
                    is_update_claim=True,
                    valid_from=_dt(2025, 9, 1),
                    confidence=0.95,
                )
            ],
            s5: [
                ExtractedFact(
                    subject="Alex",
                    predicate="works_on",
                    value="HelpDesk Pro",
                    valid_from=_dt(2025, 12, 1),
                    confidence=0.92,
                )
            ],
            s_dup: [
                ExtractedFact(
                    subject="Alex",
                    predicate="job_title",
                    value="Senior Developer",
                    confidence=0.90,
                )
            ],
            s_other: [
                ExtractedFact(
                    subject="Backend",
                    predicate="runs_on",
                    value="Linux",
                    confidence=0.90,
                )
            ],
        }
    )

    embedder = StubEmbedder()
    engine = MemoryGraphEngine(fake_repo)
    pipeline = MemoryPipeline(fake_repo, extractor, embedder, graph_engine=engine)
    retriever = MemoryRetriever(fake_repo, embedder, graph_engine=engine)

    pipeline.ingest(IngestRequest(text=s1_emp, source_label="hr-1"))
    r_role1 = pipeline.ingest(IngestRequest(text=s1_role, source_label="hr-2"))
    r_py = pipeline.ingest(IngestRequest(text=s2, source_label="eng-1"))
    r_java = pipeline.ingest(IngestRequest(text=s3, source_label="eng-2"))
    r_role2 = pipeline.ingest(IngestRequest(text=s4, source_label="hr-3"))
    pipeline.ingest(IngestRequest(text=s5, source_label="pm-1"))
    r_dup = pipeline.ingest(IngestRequest(text=s_dup, source_label="hr-4"))
    r_other = pipeline.ingest(IngestRequest(text=s_other, source_label="infra-1"))

    # Adjust recorded_at to initial ingestion date so 2025 as_of queries evaluate valid_from/valid_to
    for v in fake_repo.versions.values():
        v["recorded_at"] = _dt(2025, 1, 1)
    engine.invalidate_cache()

    # 1. Python -> Java temporal update under same memory_id
    lang_mid = r_py.results[0].memory_id
    assert lang_mid is not None
    assert r_java.results[0].outcome == ResolutionOutcome.UPDATED
    assert r_java.results[0].memory_id == lang_mid

    lang_hist = fake_repo.get_memory_history(lang_mid)
    assert len(lang_hist) == 2
    assert lang_hist[0].value == "Java"
    assert lang_hist[0].status == VersionStatus.CURRENT
    assert lang_hist[0].valid_from == _dt(2025, 6, 20)
    assert lang_hist[0].valid_to is None
    assert lang_hist[0].supersedes_version_id == lang_hist[1].id
    assert lang_hist[1].value == "Python"
    assert lang_hist[1].status == VersionStatus.SUPERSEDED
    assert lang_hist[1].valid_from == _dt(2025, 3, 15)
    assert lang_hist[1].valid_to == _dt(2025, 6, 20)

    # 2. role -> job_title synonym update (Junior Developer -> Senior Developer)
    role_mid = r_role1.results[0].memory_id
    assert role_mid is not None
    assert r_role2.results[0].outcome == ResolutionOutcome.UPDATED
    assert r_role2.results[0].memory_id == role_mid
    # Duplicate observation did not create v3
    assert r_dup.results[0].outcome == ResolutionOutcome.DUPLICATE
    role_hist = fake_repo.get_memory_history(role_mid)
    assert len(role_hist) == 2
    assert role_hist[0].value == "Senior Developer"
    assert role_hist[0].valid_from == _dt(2025, 9, 1)
    assert role_hist[0].evidence_count == 2
    assert role_hist[1].value == "Junior Developer"
    assert role_hist[1].valid_from == _dt(2025, 1, 10)
    assert role_hist[1].valid_to == _dt(2025, 9, 1)

    # 3. Different subject ("Backend") is not merged with "Alex"
    assert r_other.results[0].memory_id not in (lang_mid, role_mid)

    # 4. Point-in-time queries
    apr = retriever.retrieve(
        RetrieveRequest(query="Alex programming language", as_of=_dt(2025, 4, 1), use_graph_expansion=False, synthesize_answer=False)
    )
    assert any(i.value == "Python" for i in apr.items)
    assert all(i.value != "Java" for i in apr.items)

    jul = retriever.retrieve(
        RetrieveRequest(query="Alex programming language", as_of=_dt(2025, 7, 1), use_graph_expansion=False, synthesize_answer=False)
    )
    assert any(i.value == "Java" for i in jul.items)
    assert all(i.value != "Python" for i in jul.items)

    aug_role = retriever.retrieve(
        RetrieveRequest(query="Alex job title", as_of=_dt(2025, 8, 15), use_graph_expansion=False, synthesize_answer=False)
    )
    assert any(i.value == "Junior Developer" for i in aug_role.items)
    assert all(i.value != "Senior Developer" for i in aug_role.items)

    # Out-of-range past query (2024) returns no Alex facts
    past = retriever.retrieve(
        RetrieveRequest(query="Alex programming language", as_of=_dt(2024, 1, 1), use_graph_expansion=False, synthesize_answer=False)
    )
    assert past.items == []

    # 5. Provenance & NetworkX SUPERSEDES representation
    assert len(engine.trace_provenance(lang_hist[1].id)) == 1
    assert len(engine.trace_provenance(lang_hist[0].id)) == 1
    assert len(engine.trace_provenance(role_hist[0].id)) == 2
    full_graph = engine.export_graph(include_historical=True)
    assert full_graph.stats.edge_counts_by_relation.get("SUPERSEDED_BY", 0) == 2


def test_python_java_nodejs_3_version_chain_and_ended_fact_guard(fake_repo: InMemoryRepository) -> None:
    s1 = "March 15, 2025\n\nAlex was using Python for backend development"
    s2 = "June 20, 2025\n\nAlex migrated the backend from Python to Java."
    # Simulate the exact dual-fact extraction that caused the bug: Node.js + ended Java
    s3 = "September 20, 2025\n\nAlex migrated the backend from Java to Node.js."
    s4 = "Alex currently uses Node.js for backend development."

    extractor = StubExtractor(
        {
            s1: [
                ExtractedFact(
                    subject="Alex",
                    predicate="programming_language",
                    value="Python",
                    context={"component": "backend"},
                    valid_from=_dt(2025, 3, 15),
                    confidence=0.92,
                )
            ],
            s2: [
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
            s3: [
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
                    valid_from=None,
                    valid_to=_dt(2025, 9, 20),
                    confidence=0.95,
                ),
            ],
            s4: [
                ExtractedFact(
                    subject="Alex",
                    predicate="programming_language",
                    value="Node.js",
                    context={"component": "backend"},
                    confidence=0.92,
                )
            ],
        }
    )

    embedder = StubEmbedder()
    engine = MemoryGraphEngine(fake_repo)
    pipeline = MemoryPipeline(fake_repo, extractor, embedder, graph_engine=engine)
    retriever = MemoryRetriever(fake_repo, embedder, graph_engine=engine)

    r1 = pipeline.ingest(IngestRequest(text=s1, source_label="src-py"))
    pipeline.ingest(IngestRequest(text=s2, source_label="src-java"))
    r3 = pipeline.ingest(IngestRequest(text=s3, source_label="src-node"))
    r4 = pipeline.ingest(IngestRequest(text=s4, source_label="src-node-dup"))

    mem_id = r1.results[0].memory_id
    assert mem_id is not None

    # Node.js succeeded as UPDATED; ended Java fact matched historical v2 (DUPLICATE) without creating v4
    assert r3.results[0].outcome == ResolutionOutcome.UPDATED
    assert r3.results[1].outcome == ResolutionOutcome.DUPLICATE
    assert r4.results[0].outcome == ResolutionOutcome.DUPLICATE

    hist = fake_repo.get_memory_history(mem_id)
    assert len(hist) == 3
    assert [(h.value, h.status, h.valid_from, h.valid_to) for h in reversed(hist)] == [
        ("Python", VersionStatus.SUPERSEDED, _dt(2025, 3, 15), _dt(2025, 6, 20)),
        ("Java", VersionStatus.SUPERSEDED, _dt(2025, 6, 20), _dt(2025, 9, 20)),
        ("Node.js", VersionStatus.CURRENT, _dt(2025, 9, 20), None),
    ]
    assert hist[0].evidence_count == 2
    assert len(engine.trace_provenance(hist[2].id)) == 1
    assert len(engine.trace_provenance(hist[1].id)) == 2
    assert len(engine.trace_provenance(hist[0].id)) == 2

    for v in fake_repo.versions.values():
        v["recorded_at"] = _dt(2025, 1, 1)
    engine.invalidate_cache()

    # Boundary & point-in-time queries
    assert retriever.retrieve(RetrieveRequest(query="Alex backend", as_of=_dt(2025, 3, 14), use_graph_expansion=False, synthesize_answer=False)).items == []
    assert [i.value for i in retriever.retrieve(RetrieveRequest(query="Alex backend", as_of=_dt(2025, 3, 15), use_graph_expansion=False, synthesize_answer=False)).items] == ["Python"]
    assert [i.value for i in retriever.retrieve(RetrieveRequest(query="Alex backend", as_of=_dt(2025, 6, 19), use_graph_expansion=False, synthesize_answer=False)).items] == ["Python"]
    assert [i.value for i in retriever.retrieve(RetrieveRequest(query="Alex backend", as_of=_dt(2025, 6, 20), use_graph_expansion=False, synthesize_answer=False)).items] == ["Java"]
    assert [i.value for i in retriever.retrieve(RetrieveRequest(query="Alex backend", as_of=_dt(2025, 9, 19), use_graph_expansion=False, synthesize_answer=False)).items] == ["Java"]
    assert [i.value for i in retriever.retrieve(RetrieveRequest(query="Alex backend", as_of=_dt(2025, 9, 20), use_graph_expansion=False, synthesize_answer=False)).items] == ["Node.js"]
    assert [i.value for i in retriever.retrieve(RetrieveRequest(query="Alex backend", include_historical=False, use_graph_expansion=False, synthesize_answer=False)).items] == ["Node.js"]


def test_failed_version_transition_rolls_back_atomically(fake_repo: InMemoryRepository) -> None:
    import pytest

    s1 = "Alex uses Java."
    s2 = "Alex migrated to Node.js."
    extractor = StubExtractor(
        {
            s1: [ExtractedFact(subject="Alex", predicate="programming_language", value="Java", valid_from=_dt(2025, 6, 20), confidence=0.95)],
            s2: [ExtractedFact(subject="Alex", predicate="programming_language", value="Node.js", is_update_claim=True, valid_from=_dt(2025, 9, 20), confidence=0.95)],
        }
    )
    pipeline = MemoryPipeline(fake_repo, extractor, StubEmbedder())
    r1 = pipeline.ingest(IngestRequest(text=s1))
    mem_id = r1.results[0].memory_id
    assert mem_id is not None

    def failing_record_obs(*args, **kwargs):
        raise RuntimeError("Simulated failure during version transition")

    fake_repo.record_observation = failing_record_obs  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Simulated failure"):
        pipeline.ingest(IngestRequest(text=s2))

    # Java must remain current with valid_to=None (not prematurely closed!)
    hist = fake_repo.get_memory_history(mem_id)
    assert len(hist) == 1
    assert hist[0].value == "Java"
    assert hist[0].status == VersionStatus.CURRENT
    assert hist[0].valid_to is None

