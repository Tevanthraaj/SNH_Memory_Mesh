"""Tests for NetworkX-based graph processing and graph-assisted retrieval."""

from datetime import datetime, timezone
from uuid import uuid4

from app.core.graph_engine import MemoryGraphEngine
from app.core.normalizer import normalize_fact
from app.core.retriever import MemoryRetriever
from app.schemas.memory import (
    ExtractedFact,
    RetrieveRequest,
    VersionStatus,
)
from tests.conftest import InMemoryRepository
from tests.test_resolver_pipeline import _fake_embed
from tests.test_retriever import StubEmbedder


def _seed_connected_repo(repo: InMemoryRepository) -> dict[str, object]:
    """Populate repository with multi-entity, contextual, versioned, and multi-source memories."""
    s1 = repo.create_source("document", "arch-v1", "Order Service uses Payment API.", 0.85)
    s2 = repo.create_source("document", "arch-v2", "Payment API uses Stripe.", 0.90)
    s3 = repo.create_source("audit", "sec-audit", "Confirmed Payment API uses Stripe.", 0.95)
    s4 = repo.create_source("document", "migration", "Payment API migrated to Adyen.", 0.95)
    s5 = repo.create_source("document", "local-cfg", "In local dev, Order Service uses Mock API.", 0.85)

    # M1: Order Service -> Payment API (current)
    f1 = normalize_fact(ExtractedFact(subject="Order Service", predicate="depends_on", value="Payment API", confidence=0.9))
    m1_id, m1_v1 = repo.create_new_memory(f1, _fake_embed(f1.canonical_text), s1, "Order Service uses Payment API.", 0.85, "new")

    # M2: Payment API -> Stripe (v1) -> Adyen (v2)
    f2_v1 = normalize_fact(
        ExtractedFact(
            subject="Payment API",
            predicate="payment_provider",
            value="Stripe",
            valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc),
            confidence=0.9,
        )
    )
    m2_id, m2_v1 = repo.create_new_memory(f2_v1, _fake_embed(f2_v1.canonical_text), s2, "Payment API uses Stripe.", 0.90, "new")
    repo.attach_evidence_to_version(m2_v1, s3, "Confirmed Payment API uses Stripe.", 0.95)

    f2_v2 = normalize_fact(
        ExtractedFact(
            subject="Payment API",
            predicate="payment_provider",
            value="Adyen",
            is_update_claim=True,
            valid_from=datetime(2026, 6, 1, tzinfo=timezone.utc),
            confidence=0.95,
        )
    )
    m2_v2 = repo.create_new_version(m2_id, f2_v2, _fake_embed(f2_v2.canonical_text), s4, "Payment API migrated to Adyen.", 0.95, "update")

    # M3: Contextual variant of Order Service depends_on in local dev
    f3 = normalize_fact(
        ExtractedFact(
            subject="Order Service",
            predicate="depends_on",
            value="Mock API",
            context={"environment": "local"},
            confidence=0.88,
        )
    )
    m3_id, m3_v1 = repo.create_new_memory(f3, _fake_embed(f3.canonical_text), s5, "Local Order Service uses Mock API.", 0.85, "contextual")

    return {
        "m1_id": m1_id,
        "m1_v1": m1_v1,
        "m2_id": m2_id,
        "m2_v1": m2_v1,
        "m2_v2": m2_v2,
        "m3_id": m3_id,
        "m3_v1": m3_v1,
    }


def test_entity_relationship_and_connected_memory_traversal(fake_repo: InMemoryRepository) -> None:
    ids = _seed_connected_repo(fake_repo)
    engine = MemoryGraphEngine(fake_repo)

    # Multi-hop entity traversal from Order Service -> Payment API -> Adyen
    items = engine.traverse_entity("order service", max_hops=2, include_historical=False)
    mem_ids = {item.memory_id for item in items}
    assert ids["m1_id"] in mem_ids
    assert ids["m2_id"] in mem_ids
    # Current-only mode must NOT return superseded Stripe v1
    values = {item.value for item in items}
    assert "Adyen" in values
    assert "Stripe" not in values


def test_connected_memories_and_contextual_groups(fake_repo: InMemoryRepository) -> None:
    ids = _seed_connected_repo(fake_repo)
    engine = MemoryGraphEngine(fake_repo)

    connected, paths = engine.find_connected_memories([ids["m1_id"]], max_hops=1, include_historical=False)  # type: ignore[list-item]
    connected_mids = {c.memory_id for c in connected}
    assert ids["m2_id"] in connected_mids
    assert ids["m3_id"] in connected_mids
    assert len(paths) >= 2

    # Contextual group lookup for Order Service returns contextual sibling
    ctx_items = engine.get_contextual_group_memories(ids["m1_id"])  # type: ignore[arg-type]
    assert any(item.memory_id == ids["m3_id"] and item.value == "Mock API" for item in ctx_items)


def test_version_history_and_provenance_traversal(fake_repo: InMemoryRepository) -> None:
    ids = _seed_connected_repo(fake_repo)
    engine = MemoryGraphEngine(fake_repo)

    # SUPERSEDES chain
    chain = engine.trace_version_history(ids["m2_id"])  # type: ignore[arg-type]
    assert len(chain) == 2
    assert chain[0]["version_number"] == 2
    assert chain[0]["value"] == "Adyen"
    assert chain[0]["status"] == "current"
    assert chain[1]["version_number"] == 1
    assert chain[1]["value"] == "Stripe"
    assert chain[1]["status"] == "superseded"

    # SUPPORTS provenance traversal for m2_v1 (has 2 sources: s2 + s3)
    prov = engine.trace_provenance(ids["m2_v1"])  # type: ignore[arg-type]
    assert len(prov) == 2
    labels = {p["source_label"] for p in prov}
    assert labels == {"arch-v2", "sec-audit"}


def test_current_vs_historical_and_as_of_filtering(fake_repo: InMemoryRepository) -> None:
    ids = _seed_connected_repo(fake_repo)
    engine = MemoryGraphEngine(fake_repo)

    # Historical traversal includes superseded Stripe
    hist_items = engine.traverse_entity("payment api", max_hops=1, include_historical=True)
    assert {i.value for i in hist_items} == {"Adyen", "Stripe"}

    # Current-only traversal excludes superseded Stripe
    cur_items = engine.traverse_entity("payment api", max_hops=1, include_historical=False)
    assert {i.value for i in cur_items} == {"Adyen"}

    # Retracted version is never returned (invalidate cache after direct repo mutation)
    fake_repo.versions[ids["m2_v2"]]["status"] = VersionStatus.RETRACTED.value  # type: ignore[index]
    engine.invalidate_cache()
    after_retract = engine.traverse_entity("payment api", max_hops=1, include_historical=True)
    assert all(i.value != "Adyen" for i in after_retract)


def test_graph_assisted_retrieval(fake_repo: InMemoryRepository) -> None:
    ids = _seed_connected_repo(fake_repo)
    engine = MemoryGraphEngine(fake_repo)
    retriever = MemoryRetriever(fake_repo, StubEmbedder(), graph_engine=engine)

    # Limit vector seed to top_k=1 (Order Service -> Payment API), then expand via NetworkX
    res = retriever.retrieve(
        RetrieveRequest(
            query="Order Service depends on Payment API",
            top_k=1,
            use_graph_expansion=True,
            graph_hops=1,
            synthesize_answer=False,
        )
    )
    retrieved_mids = {item.memory_id for item in res.items}
    assert ids["m1_id"] in retrieved_mids
    assert ids["m2_id"] in retrieved_mids
    assert any(item.retrieval_source == "graph" for item in res.items)
    assert len(res.graph_paths) >= 1


def test_empty_graph_and_missing_ids(fake_repo: InMemoryRepository) -> None:
    engine = MemoryGraphEngine(fake_repo)
    missing_id = uuid4()

    assert engine.traverse_entity("nonexistent entity") == []
    assert engine.find_connected_memories([missing_id]) == ([], [])
    assert engine.get_contextual_group_memories(missing_id) == []
    assert engine.trace_version_history(missing_id) == []
    assert engine.trace_provenance(missing_id) == []


def test_graph_caching_and_post_commit_invalidation(fake_repo: InMemoryRepository) -> None:
    from app.core.pipeline import MemoryPipeline
    from app.schemas.memory import IngestRequest
    from tests.test_retriever import StubExtractor

    s1 = "Service A uses Postgres."
    s2 = "Service A uses MySQL."  # conflicting without update signal
    s3 = "Service A migrated to CockroachDB."  # genuine update

    extractor = StubExtractor(
        {
            s1: [ExtractedFact(subject="Service A", predicate="uses_db", value="Postgres", confidence=0.92)],
            s2: [ExtractedFact(subject="Service A", predicate="uses_db", value="MySQL", is_update_claim=False, confidence=0.80)],
            s3: [ExtractedFact(subject="Service A", predicate="uses_db", value="CockroachDB", is_update_claim=True, confidence=0.95)],
        }
    )

    load_calls = 0
    orig_load = fake_repo.load_graph_snapshot

    def counting_load():
        nonlocal load_calls
        load_calls += 1
        return orig_load()

    fake_repo.load_graph_snapshot = counting_load  # type: ignore[method-assign]
    engine = MemoryGraphEngine(fake_repo)
    pipeline = MemoryPipeline(fake_repo, extractor, StubEmbedder(), graph_engine=engine)

    pipeline.ingest(IngestRequest(text=s1))
    assert len(engine.traverse_entity("service a")) == 1
    assert len(engine.traverse_entity("service a")) == 1
    assert load_calls == 1  # Second read served from cache

    # Pending conflict must NOT invalidate cache
    pipeline.ingest(IngestRequest(text=s2, reliability_weight=0.70))
    assert len(engine.traverse_entity("service a")) == 1
    assert load_calls == 1

    # Genuine update commits and invalidates cache -> outdated Postgres RELATES_TO replaced
    pipeline.ingest(IngestRequest(text=s3))
    items = engine.traverse_entity("service a", include_historical=False)
    assert load_calls == 2
    assert [i.value for i in items] == ["CockroachDB"]


def test_point_in_time_half_open_and_overlap_warning(fake_repo: InMemoryRepository) -> None:
    s1 = fake_repo.create_source("doc", "d1", "v1", 0.9)
    s2 = fake_repo.create_source("doc", "d2", "v2", 0.9)
    f1 = normalize_fact(
        ExtractedFact(
            subject="Alpha",
            predicate="status",
            value="Beta",
            valid_from=datetime(2026, 1, 1, tzinfo=timezone.utc),
            valid_to=datetime(2026, 6, 1, tzinfo=timezone.utc),
            confidence=0.9,
        )
    )
    mid, _ = fake_repo.create_new_memory(f1, _fake_embed(f1.canonical_text), s1, "v1", 0.9, "init")
    # Simulate overlapping v2 starting 2026-03-01 before v1 valid_to 2026-06-01
    f2 = normalize_fact(
        ExtractedFact(
            subject="Alpha",
            predicate="status",
            value="GA",
            is_update_claim=True,
            valid_from=datetime(2026, 3, 1, tzinfo=timezone.utc),
            confidence=0.95,
        )
    )
    fake_repo.create_new_version(
        mid, f2, _fake_embed(f2.canonical_text), s2, "v2", 0.95, "overlap", close_previous_valid_to=False
    )
    # Make recorded_at in the past so as_of sees both
    for v in fake_repo.versions.values():
        v["recorded_at"] = datetime(2026, 1, 1, tzinfo=timezone.utc)

    engine = MemoryGraphEngine(fake_repo)
    # At 2026-04-01 both intervals overlap -> warning flagged, authoritative v2 ("GA") returned
    items = engine.traverse_entity("alpha", include_historical=False, as_of=datetime(2026, 4, 1, tzinfo=timezone.utc))
    assert len(items) == 1
    assert items[0].value == "GA"
    assert len(engine.last_integrity_warnings) == 1

    # At exact valid_to (2026-06-01), half-open [valid_from, valid_to) excludes v1 -> no overlap
    items_jun = engine.traverse_entity("alpha", include_historical=False, as_of=datetime(2026, 6, 1, tzinfo=timezone.utc))
    assert len(items_jun) == 1
    assert items_jun[0].value == "GA"
    assert engine.last_integrity_warnings == []


def test_provenance_multiedge_and_cycle_safety(fake_repo: InMemoryRepository) -> None:
    src = fake_repo.create_source("doc", "multi-excerpt-doc", "raw", 0.9)
    f_a = normalize_fact(ExtractedFact(subject="Node A", predicate="links_to", value="Node B", confidence=0.9))
    f_b = normalize_fact(ExtractedFact(subject="Node B", predicate="links_to", value="Node A", confidence=0.9))

    m_a, v_a = fake_repo.create_new_memory(f_a, _fake_embed(f_a.canonical_text), src, "excerpt 1", 0.85, "new")
    fake_repo.attach_evidence_to_version(v_a, src, "excerpt 2", 0.95)
    fake_repo.create_new_memory(f_b, _fake_embed(f_b.canonical_text), src, "cycle", 0.90, "new")

    engine = MemoryGraphEngine(fake_repo)
    # Both provenance edges from the same source are preserved without overwriting
    prov = engine.trace_provenance(v_a)
    assert len(prov) == 2
    assert {p["excerpt"] for p in prov} == {"excerpt 1", "excerpt 2"}

    # Cycle Node A -> Node B -> Node A terminates cleanly without duplicate memories
    items = engine.traverse_entity("node a", max_hops=3)
    assert len(items) == 2
    connected, _ = engine.find_connected_memories([m_a], max_hops=3)
    assert len(connected) == 1


def test_export_graph_empty_and_populated(fake_repo: InMemoryRepository) -> None:
    engine = MemoryGraphEngine(fake_repo)

    empty_res = engine.export_graph()
    assert empty_res.nodes == []
    assert empty_res.edges == []
    assert empty_res.stats.node_count == 0
    assert empty_res.stats.edge_count == 0

    _seed_connected_repo(fake_repo)
    engine.invalidate_cache()
    pop_res = engine.export_graph(include_historical=True)
    assert pop_res.stats.node_count == len(pop_res.nodes) > 0
    assert pop_res.stats.edge_count == len(pop_res.edges) > 0
    assert {"entity", "memory", "version", "group", "source"} <= set(
        pop_res.stats.node_counts_by_type.keys()
    )
    assert {"HAS_MEMORY", "HAS_VERSION", "RELATES_TO", "HAS_VALUE_ENTITY", "IN_GROUP", "SUPERSEDED_BY", "SUPPORTS"} <= set(
        pop_res.stats.edge_counts_by_relation.keys()
    )
    # Ensure JSON serialization succeeds cleanly
    dumped = pop_res.model_dump_json()
    assert "Adyen" in dumped


def test_four_version_chronological_lineage_v1_to_v4(fake_repo: InMemoryRepository) -> None:
    s_src = fake_repo.create_source("doc", "timeline-doc", "Alex stack history", 0.95)
    vals = [
        ("Python", datetime(2025, 3, 15, tzinfo=timezone.utc)),
        ("Java", datetime(2025, 6, 20, tzinfo=timezone.utc)),
        ("Node.js", datetime(2025, 9, 20, tzinfo=timezone.utc)),
        ("Go", datetime(2025, 12, 1, tzinfo=timezone.utc)),
    ]
    f1 = normalize_fact(
        ExtractedFact(
            subject="Alex",
            predicate="programming_language",
            value=vals[0][0],
            context={"component": "backend"},
            valid_from=vals[0][1],
            confidence=0.95,
        )
    )
    mem_id, v1_id = fake_repo.create_new_memory(f1, _fake_embed(f1.canonical_text), s_src, "Python", 0.95, "init")
    ver_ids = [v1_id]
    for val, vf in vals[1:]:
        fn = normalize_fact(
            ExtractedFact(
                subject="Alex",
                predicate="programming_language",
                value=val,
                context={"component": "backend"},
                is_update_claim=True,
                valid_from=vf,
                confidence=0.95,
            )
        )
        ver_ids.append(
            fake_repo.create_new_version(mem_id, fn, _fake_embed(fn.canonical_text), s_src, val, 0.95, f"to {val}")
        )

    # Separate logical memory that must NOT share version edges with mem_id
    f_other = normalize_fact(ExtractedFact(subject="Alex", predicate="job_title", value="Senior Dev", confidence=0.95))
    other_mid, other_vid = fake_repo.create_new_memory(
        f_other, _fake_embed(f_other.canonical_text), s_src, "Senior Dev", 0.95, "init"
    )

    engine = MemoryGraphEngine(fake_repo)
    exported = engine.export_graph(include_historical=True)

    ver_nodes = {n.id: n for n in exported.nodes if n.node_type == "version" and n.metadata.get("memory_id") == str(mem_id)}
    assert len(ver_nodes) == 4

    for idx, vid in enumerate(ver_ids, start=1):
        node = ver_nodes[f"version:{vid}"]
        assert node.metadata["version_number"] == idx
        assert node.metadata["value"] == vals[idx - 1][0]
        assert len(node.metadata["provenance"]) == 1
        if idx < 4:
            assert node.metadata["status"] == "superseded"
            assert node.metadata["valid_to"] is not None
        else:
            assert node.metadata["status"] == "current"
            assert "[current]" in node.label
            assert node.metadata["valid_to"] is None

    lineage_edges = [e for e in exported.edges if e.relation == "SUPERSEDED_BY"]
    assert len(lineage_edges) == 3
    edge_pairs = {(e.source, e.target) for e in lineage_edges}
    assert edge_pairs == {
        (f"version:{ver_ids[0]}", f"version:{ver_ids[1]}"),
        (f"version:{ver_ids[1]}", f"version:{ver_ids[2]}"),
        (f"version:{ver_ids[2]}", f"version:{ver_ids[3]}"),
    }
    # No shortcut V1 -> V4 and no cross-memory version edges
    assert (f"version:{ver_ids[0]}", f"version:{ver_ids[3]}") not in edge_pairs
    assert all(e.metadata.get("memory_id") == str(mem_id) for e in lineage_edges)
    assert f"version:{other_vid}" not in {e.source for e in lineage_edges} | {e.target for e in lineage_edges}
    assert str(other_mid) != str(mem_id)



