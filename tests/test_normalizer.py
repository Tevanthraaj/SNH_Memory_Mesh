"""Tests for deterministic normalization and canonical context hashing."""

from app.core.normalizer import normalize_context, normalize_fact, normalize_predicate
from app.schemas.memory import ExtractedFact


def test_predicate_normalization() -> None:
    assert normalize_predicate("Works At") == "works_at"
    assert normalize_predicate("primary-database") == "primary_database"
    assert normalize_predicate("  lives   in  ") == "lives_in"


def test_context_normalization_ignores_empty_and_unknown() -> None:
    ctx1, h1 = normalize_context({"Environment": "Production", "region": "unknown", "note": ""})
    ctx2, h2 = normalize_context({"environment": "production"})
    assert ctx1 == {"environment": "production"}
    assert ctx1 == ctx2
    assert h1 == h2


def test_empty_context_hash_is_consistent() -> None:
    c1, h1 = normalize_context(None)
    c2, h2 = normalize_context({})
    c3, h3 = normalize_context({"scope": "N/A"})
    assert c1 == c2 == c3 == {}
    assert h1 == h2 == h3


def test_normalize_fact_produces_stable_canonical_key() -> None:
    f1 = normalize_fact(
        ExtractedFact(
            subject="Project Atlas",
            predicate="uses database",
            value="PostgreSQL",
            context={"Env": "Prod"},
        )
    )
    f2 = normalize_fact(
        ExtractedFact(
            subject="  project   atlas ",
            predicate="uses_database",
            value="postgresql",
            context={"env": "prod"},
        )
    )
    assert f1.canonical_key == f2.canonical_key
    assert f1.value_norm == f2.value_norm

