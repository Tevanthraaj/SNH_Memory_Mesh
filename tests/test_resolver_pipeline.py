"""Tests for deterministic comparison and resolution logic."""

from datetime import datetime, timezone

from app.core.comparator import MemoryComparator
from app.core.normalizer import normalize_fact
from app.core.resolver import MemoryResolver
from app.schemas.memory import ExtractedFact, ResolutionOutcome, VersionStatus
from tests.conftest import InMemoryRepository


def _fake_embed(text: str) -> list[float]:
    """Deterministic character-trigram bag-of-vectors for fast unit testing."""
    dim = 32
    vec = [0.0] * dim
    s = text.lower()
    for i in range(max(1, len(s) - 2)):
        trigram = s[i : i + 3]
        idx = hash(trigram) % dim
        vec[idx] += 1.0
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec] if norm > 0 else vec


def test_duplicate_update_history_context_and_conflict_flow(fake_repo: InMemoryRepository) -> None:
    comparator = MemoryComparator(fake_repo)
    resolver = MemoryResolver()

    # 1. Initial fact -> ACCEPTED_NEW
    f1 = normalize_fact(
        ExtractedFact(
            subject="Dr. Maya Lin",
            predicate="works_at",
            value="CERN",
            confidence=0.92,
        )
    )
    e1 = _fake_embed(f1.canonical_text)
    s1 = fake_repo.create_source("user_input", "note-1", "Dr. Maya Lin works at CERN.", 0.85)
    d1 = resolver.resolve(f1, comparator.retrieve_candidates(f1, e1), 0.85)
    assert d1.outcome == ResolutionOutcome.ACCEPTED_NEW
    mem_id, v1_id = fake_repo.create_new_memory(f1, e1, s1, "Dr. Maya Lin works at CERN.", 0.85, d1.explanation)

    # 2. Same fact with different wording -> DUPLICATE (attaches evidence, no new version)
    f2 = normalize_fact(
        ExtractedFact(
            subject="Dr. Maya Lin",
            predicate="works at",
            value="cern",
            confidence=0.90,
        )
    )
    e2 = _fake_embed(f2.canonical_text)
    s2 = fake_repo.create_source("user_input", "note-2", "Maya Lin is employed at CERN.", 0.80)
    d2 = resolver.resolve(f2, comparator.retrieve_candidates(f2, e2), 0.80)
    assert d2.outcome == ResolutionOutcome.DUPLICATE
    assert d2.target_memory_id == mem_id
    assert d2.target_version_id == v1_id
    fake_repo.attach_evidence_to_version(v1_id, s2, "Maya Lin is employed at CERN.", 0.80)
    assert len(fake_repo.memories) == 1
    assert len(fake_repo.get_memory_history(mem_id)) == 1
    assert fake_repo.get_memory_history(mem_id)[0].evidence_count == 2

    # 3. Genuine update -> UPDATED (new version under same memory_id, v1 preserved as superseded)
    f3 = normalize_fact(
        ExtractedFact(
            subject="Dr. Maya Lin",
            predicate="works_at",
            value="Fermilab",
            is_update_claim=True,
            valid_from=datetime(2026, 6, 1, tzinfo=timezone.utc),
            confidence=0.94,
        )
    )
    e3 = _fake_embed(f3.canonical_text)
    s3 = fake_repo.create_source("user_input", "note-3", "Dr. Maya Lin moved to Fermilab in June 2026.", 0.85)
    d3 = resolver.resolve(f3, comparator.retrieve_candidates(f3, e3), 0.85)
    assert d3.outcome == ResolutionOutcome.UPDATED
    assert d3.target_memory_id == mem_id
    v2_id = fake_repo.create_new_version(mem_id, f3, e3, s3, "Dr. Maya Lin moved to Fermilab.", 0.85, d3.explanation)

    history = fake_repo.get_memory_history(mem_id)
    assert len(history) == 2
    assert history[0].version_number == 2
    assert history[0].status == VersionStatus.CURRENT
    assert history[0].value == "Fermilab"
    assert history[1].version_number == 1
    assert history[1].status == VersionStatus.SUPERSEDED
    assert history[1].value == "CERN"

    # 4. Contextual difference -> CONTEXTUAL_COEXISTENCE (new memory_id, both current)
    f4 = normalize_fact(
        ExtractedFact(
            subject="Dr. Maya Lin",
            predicate="works_at",
            value="ETH Zurich",
            context={"role": "visiting_professor"},
            confidence=0.90,
        )
    )
    e4 = _fake_embed(f4.canonical_text)
    s4 = fake_repo.create_source("user_input", "note-4", "As a visiting professor, Dr. Maya Lin works at ETH Zurich.", 0.85)
    d4 = resolver.resolve(f4, comparator.retrieve_candidates(f4, e4), 0.85)
    assert d4.outcome == ResolutionOutcome.CONTEXTUAL_COEXISTENCE
    ctx_mem_id, _ = fake_repo.create_new_memory(f4, e4, s4, "Visiting prof at ETH Zurich", 0.85, d4.explanation)
    assert ctx_mem_id != mem_id
    assert len(fake_repo.memories) == 2

    # 5. Conflicting, insufficiently supported statement -> CONFLICT_PENDING_REVIEW
    f5 = normalize_fact(
        ExtractedFact(
            subject="Dr. Maya Lin",
            predicate="works_at",
            value="NASA JPL",
            is_update_claim=False,
            confidence=0.80,
        )
    )
    e5 = _fake_embed(f5.canonical_text)
    d5 = resolver.resolve(f5, comparator.retrieve_candidates(f5, e5), source_reliability=0.70)
    assert d5.outcome == ResolutionOutcome.CONFLICT_PENDING_REVIEW
    assert d5.target_memory_id == mem_id
    assert d5.target_version_id == v2_id
    # Established current version remains Fermilab!
    assert fake_repo.get_memory_history(mem_id)[0].value == "Fermilab"


def test_uncertain_observation_queued_without_mutating_memory(fake_repo: InMemoryRepository) -> None:
    comparator = MemoryComparator(fake_repo)
    resolver = MemoryResolver()

    f_uncertain = normalize_fact(
        ExtractedFact(
            subject="Project Orion",
            predicate="launch_date",
            value="Q4 2026",
            uncertainty_markers=["maybe", "rumored"],
            confidence=0.45,
        )
    )
    emb = _fake_embed(f_uncertain.canonical_text)
    d = resolver.resolve(f_uncertain, comparator.retrieve_candidates(f_uncertain, emb), 0.80)
    assert d.outcome == ResolutionOutcome.UNCERTAIN_PENDING_REVIEW
    assert len(fake_repo.memories) == 0


def test_ingest_rolls_back_atomically_on_partial_failure(fake_repo: InMemoryRepository) -> None:
    import pytest
    from app.core.graph_engine import MemoryGraphEngine
    from app.core.pipeline import MemoryPipeline
    from app.schemas.memory import IngestRequest
    from tests.test_retriever import StubEmbedder, StubExtractor

    s1 = "Billing Service uses Stripe."
    extractor = StubExtractor(
        {s1: [ExtractedFact(subject="Billing Service", predicate="uses", value="Stripe", confidence=0.9)]}
    )
    engine = MemoryGraphEngine(fake_repo)
    invalidations = 0
    orig_invalidate = engine.invalidate_cache

    def track_invalidate() -> None:
        nonlocal invalidations
        invalidations += 1
        orig_invalidate()

    engine.invalidate_cache = track_invalidate  # type: ignore[method-assign]

    def failing_record_observation(*args, **kwargs):
        raise RuntimeError("Simulated DB failure after create_new_memory")

    fake_repo.record_observation = failing_record_observation  # type: ignore[method-assign]
    pipeline = MemoryPipeline(fake_repo, extractor, StubEmbedder(), graph_engine=engine)

    with pytest.raises(RuntimeError, match="Simulated DB failure"):
        pipeline.ingest(IngestRequest(text=s1))

    # Entire ingestion unit-of-work rolled back cleanly
    assert len(fake_repo.sources) == 0
    assert len(fake_repo.memories) == 0
    assert len(fake_repo.versions) == 0
    assert len(fake_repo.evidence) == 0
    assert invalidations == 0


def test_comparator_handles_merged_candidates_up_to_2x_limit(fake_repo: InMemoryRepository) -> None:
    from app.config import Settings

    settings = Settings(candidate_limit=2, candidate_similarity_threshold=0.0)
    comparator = MemoryComparator(fake_repo, settings=settings)

    s1 = fake_repo.create_source("doc", "d1", "raw", 0.9)
    # 2 contextual subject_predicate matches + 2 vector-only matches
    for idx, env in enumerate(["prod", "staging"]):
        f = normalize_fact(
            ExtractedFact(
                subject="Gateway",
                predicate="port",
                value=str(8000 + idx),
                context={"env": env},
                confidence=0.9,
            )
        )
        fake_repo.create_new_memory(f, _fake_embed(f.canonical_text), s1, "raw", 0.9, "new")

    for idx in range(2):
        f = normalize_fact(
            ExtractedFact(
                subject=f"Gateway Node {idx}",
                predicate="listen_port",
                value="9000",
                confidence=0.9,
            )
        )
        fake_repo.create_new_memory(f, _fake_embed(f.canonical_text), s1, "raw", 0.9, "new")

    query_fact = normalize_fact(
        ExtractedFact(subject="Gateway", predicate="port", value="8080", context={"env": "qa"}, confidence=0.9)
    )
    candidates = comparator.retrieve_candidates(query_fact, _fake_embed(query_fact.canonical_text))
    assert len(candidates) == 4  # 2 from key/sp + 2 from vector
    assert candidates[0].match_source == "subject_predicate"
    assert candidates[1].match_source == "subject_predicate"
    assert candidates[2].match_source == "vector"
    assert candidates[3].match_source == "vector"


def test_advisory_locks_acquired_in_sorted_order_before_candidate_retrieval(fake_repo: InMemoryRepository) -> None:
    from app.core.pipeline import MemoryPipeline
    from app.schemas.memory import IngestRequest
    from tests.test_retriever import StubEmbedder, StubExtractor

    text = "Service X uses Postgres in prod and SQLite in local."
    f_prod = ExtractedFact(subject="Service X", predicate="uses_db", value="Postgres", context={"env": "prod"}, confidence=0.9)
    f_local = ExtractedFact(subject="Service X", predicate="uses_db", value="SQLite", context={"env": "local"}, confidence=0.9)
    extractor = StubExtractor({text: [f_prod, f_local]})

    observed_lock_count_during_find = None
    orig_find = fake_repo.find_candidates

    def spy_find(*args, **kwargs):
        nonlocal observed_lock_count_during_find
        if observed_lock_count_during_find is None:
            observed_lock_count_during_find = len(fake_repo.acquired_locks)
        return orig_find(*args, **kwargs)

    fake_repo.find_candidates = spy_find  # type: ignore[method-assign]
    pipeline = MemoryPipeline(fake_repo, extractor, StubEmbedder())
    pipeline.ingest(IngestRequest(text=text))

    k_prod = normalize_fact(f_prod).canonical_key
    k_local = normalize_fact(f_local).canonical_key
    assert k_prod != k_local  # Different contexts use distinct advisory lock keys
    assert observed_lock_count_during_find == 2  # Both locks acquired BEFORE candidate retrieval
    assert fake_repo.acquired_locks == sorted([k_prod, k_local])


def test_confidence_80_threshold_and_simultaneous_same_intent_conflict(fake_repo: InMemoryRepository) -> None:
    comparator = MemoryComparator(fake_repo)
    resolver = MemoryResolver()

    # Confidence 0.79 (< 0.80) -> requires review
    f_low = normalize_fact(
        ExtractedFact(subject="Service Y", predicate="region", value="us-east-1", confidence=0.79)
    )
    d_low = resolver.resolve(f_low, comparator.retrieve_candidates(f_low, _fake_embed(f_low.canonical_text)))
    assert d_low.outcome == ResolutionOutcome.UNCERTAIN_PENDING_REVIEW

    # Confidence 0.80 (>= 0.80) -> accepted without review
    f_ok = normalize_fact(
        ExtractedFact(
            subject="Service Y",
            predicate="region",
            value="us-east-1",
            valid_from=datetime(2026, 5, 1, tzinfo=timezone.utc),
            confidence=0.80,
        )
    )
    e_ok = _fake_embed(f_ok.canonical_text)
    d_ok = resolver.resolve(f_ok, comparator.retrieve_candidates(f_ok, e_ok))
    assert d_ok.outcome == ResolutionOutcome.ACCEPTED_NEW
    s1 = fake_repo.create_source("api", "s1", "Service Y region is us-east-1", 0.85)
    fake_repo.create_new_memory(f_ok, e_ok, s1, "Service Y region is us-east-1", 0.85, d_ok.explanation)

    # Simultaneous different record for the same intent (same valid_from), even with confidence >= 0.80 -> requires review
    f_sim = normalize_fact(
        ExtractedFact(
            subject="Service Y",
            predicate="region",
            value="eu-west-1",
            is_update_claim=True,
            valid_from=datetime(2026, 5, 1, tzinfo=timezone.utc),
            confidence=0.95,
        )
    )
    d_sim = resolver.resolve(f_sim, comparator.retrieve_candidates(f_sim, _fake_embed(f_sim.canonical_text)))
    assert d_sim.outcome == ResolutionOutcome.CONFLICT_PENDING_REVIEW
    assert d_sim.comparison_details["conflict_reason"] == "simultaneous_conflicting_records"




