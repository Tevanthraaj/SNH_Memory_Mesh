"""End-to-end pipeline and retrieval tests (covering Section 10 deliverable scenario)."""

from datetime import datetime, timezone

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
from tests.test_resolver_pipeline import _fake_embed


class StubEmbedder:
    def embed_text(self, text: str) -> list[float]:
        return _fake_embed(text)


class StubExtractor:
    """Deterministic stub mimicking Groq structured extraction for scenario testing."""

    def __init__(self, mapping: dict[str, list[ExtractedFact]]) -> None:
        self._mapping = mapping

    def extract_facts(self, text: str) -> list[ExtractedFact]:
        return self._mapping[text]

    def check_semantic_equivalence(self, fact: object, candidate: object) -> bool:
        return False

    def synthesize_answer(self, query: str, items: list) -> str:
        return f"Found {len(items)} memory record(s)."


def test_end_to_end_section_10_scenario(fake_repo: InMemoryRepository) -> None:
    s1 = "Acme Corp's primary database is PostgreSQL."
    s2 = "The main database used by Acme Corp is PostgreSQL."
    s3 = "As of July 2026, Acme Corp migrated its primary database to CockroachDB."
    s4 = "Someone said Acme Corp's primary database is MongoDB."

    extractor = StubExtractor(
        {
            s1: [
                ExtractedFact(
                    subject="Acme Corp",
                    predicate="primary_database",
                    value="PostgreSQL",
                    confidence=0.92,
                )
            ],
            s2: [
                ExtractedFact(
                    subject="Acme Corp",
                    predicate="primary_database",
                    value="PostgreSQL",
                    confidence=0.90,
                )
            ],
            s3: [
                ExtractedFact(
                    subject="Acme Corp",
                    predicate="primary_database",
                    value="CockroachDB",
                    is_update_claim=True,
                    valid_from=datetime(2026, 7, 1, tzinfo=timezone.utc),
                    confidence=0.95,
                )
            ],
            s4: [
                ExtractedFact(
                    subject="Acme Corp",
                    predicate="primary_database",
                    value="MongoDB",
                    is_update_claim=False,
                    confidence=0.72,
                )
            ],
        }
    )

    embedder = StubEmbedder()
    pipeline = MemoryPipeline(fake_repo, extractor, embedder)
    retriever = MemoryRetriever(fake_repo, embedder, extractor)

    # Step 1: Initial fact stored
    r1 = pipeline.ingest(IngestRequest(text=s1, source_label="doc-1"))
    assert r1.results[0].outcome == ResolutionOutcome.ACCEPTED_NEW
    mem_id = r1.results[0].memory_id
    assert mem_id is not None

    # Step 2: Paraphrased duplicate -> no new memory, no new version
    r2 = pipeline.ingest(IngestRequest(text=s2, source_label="doc-2"))
    assert r2.results[0].outcome == ResolutionOutcome.DUPLICATE
    assert r2.results[0].memory_id == mem_id
    assert len(fake_repo.memories) == 1
    assert len(fake_repo.get_memory_history(mem_id)) == 1

    # Step 3: Genuine update -> new version under same memory_id, v1 preserved
    r3 = pipeline.ingest(IngestRequest(text=s3, source_label="doc-3"))
    assert r3.results[0].outcome == ResolutionOutcome.UPDATED
    assert r3.results[0].memory_id == mem_id
    history = fake_repo.get_memory_history(mem_id)
    assert len(history) == 2
    assert history[0].value == "CockroachDB"
    assert history[0].status == VersionStatus.CURRENT
    assert history[1].value == "PostgreSQL"
    assert history[1].status == VersionStatus.SUPERSEDED

    # Step 4: Conflicting insufficiently supported statement -> queued for review, current preserved
    r4 = pipeline.ingest(IngestRequest(text=s4, source_label="rumor-1", reliability_weight=0.60))
    assert r4.results[0].outcome == ResolutionOutcome.CONFLICT_PENDING_REVIEW
    assert fake_repo.get_memory_history(mem_id)[0].value == "CockroachDB"

    # Step 5: Retrieve current-only vs historical-inclusive
    cur_res = retriever.retrieve(
        RetrieveRequest(query="What is Acme Corp primary database?", include_historical=False)
    )
    assert len(cur_res.items) == 1
    assert cur_res.items[0].value == "CockroachDB"
    assert cur_res.items[0].status == VersionStatus.CURRENT

    hist_res = retriever.retrieve(
        RetrieveRequest(query="What is Acme Corp primary database?", include_historical=True)
    )
    assert len(hist_res.items) == 2
    values = {item.value for item in hist_res.items}
    assert values == {"CockroachDB", "PostgreSQL"}

