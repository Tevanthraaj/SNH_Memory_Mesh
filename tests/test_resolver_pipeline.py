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

