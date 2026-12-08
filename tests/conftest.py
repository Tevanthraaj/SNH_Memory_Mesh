"""Shared test fixtures and in-memory repository double."""

from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import math
from typing import Any, Iterator
from uuid import NAMESPACE_DNS, UUID, uuid4, uuid5

import pytest

from app.schemas.memory import (
    CandidateMatch,
    GraphSnapshot,
    GraphSnapshotEvidence,
    GraphSnapshotGroup,
    GraphSnapshotMemory,
    GraphSnapshotVersion,
    MemorySummary,
    MemoryVersionRecord,
    NormalizedFact,
    ObservationRecord,
    ResolutionOutcome,
    RetrievedMemoryItem,
    VersionStatus,
)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


class InMemoryRepository:
    """Deterministic in-memory repository implementing MemoryRepository contracts for unit tests."""

    def __init__(self) -> None:
        self.sources: dict[UUID, dict[str, Any]] = {}
        self.memories: dict[UUID, dict[str, Any]] = {}
        self.versions: dict[UUID, dict[str, Any]] = {}
        self.evidence: list[dict[str, Any]] = []
        self.observations: dict[UUID, dict[str, Any]] = {}
        self.groups: dict[str, set[UUID]] = {}
        self.acquired_locks: list[str] = []

    def acquire_fact_lock(self, canonical_key: str) -> None:
        self.acquired_locks.append(canonical_key)

    @contextmanager
    def transaction(self) -> Iterator["InMemoryRepository"]:
        snapshot = (
            copy.deepcopy(self.sources),
            copy.deepcopy(self.memories),
            copy.deepcopy(self.versions),
            copy.deepcopy(self.evidence),
            copy.deepcopy(self.observations),
            copy.deepcopy(self.groups),
        )
        try:
            yield self
        except Exception:
            (
                self.sources,
                self.memories,
                self.versions,
                self.evidence,
                self.observations,
                self.groups,
            ) = snapshot
            raise

    def create_source(
        self,
        source_type: str,
        source_label: str,
        raw_input: str,
        reliability_weight: float,
        metadata: dict[str, Any] | None = None,
    ) -> UUID:
        sid = uuid4()
        self.sources[sid] = {
            "id": sid,
            "source_type": source_type,
            "source_label": source_label,
            "raw_input": raw_input,
            "reliability_weight": reliability_weight,
            "metadata": metadata or {},
        }
        return sid

    def find_candidates(
        self,
        canonical_key: str,
        subject_norm: str,
        predicate_norm: str,
        embedding: list[float],
        similarity_threshold: float,
        limit: int = 10,
    ) -> list[CandidateMatch]:
        key_matches: list[CandidateMatch] = []
        vec_matches: list[CandidateMatch] = []

        for ver in self.versions.values():
            if ver["status"] != VersionStatus.CURRENT.value:
                continue
            mem = self.memories[ver["memory_id"]]
            sim = cosine_similarity(embedding, ver["embedding"])
            cand_kwargs = dict(
                memory_id=mem["id"],
                version_id=ver["id"],
                version_number=ver["version_number"],
                canonical_key=mem["canonical_key"],
                subject=ver["subject"],
                predicate=ver["predicate"],
                value=ver["value"],
                subject_norm=mem["subject_norm"],
                predicate_norm=mem["predicate_norm"],
                value_norm=ver["value_norm"],
                context=ver["context"],
                context_hash=mem["context_hash"],
                valid_from=ver["valid_from"],
                valid_to=ver["valid_to"],
                recorded_at=ver["recorded_at"],
                confidence=ver["confidence"],
                similarity=sim,
            )
            if mem["canonical_key"] == canonical_key:
                key_matches.append(CandidateMatch(**cand_kwargs, match_source="exact_key"))
            elif mem["subject_norm"] == subject_norm and mem["predicate_norm"] == predicate_norm:
                key_matches.append(CandidateMatch(**cand_kwargs, match_source="subject_predicate"))
            elif sim >= similarity_threshold:
                vec_matches.append(CandidateMatch(**cand_kwargs, match_source="vector"))

        key_matches.sort(key=lambda c: (c.match_source != "exact_key", -c.similarity))
        vec_matches.sort(key=lambda c: -c.similarity)

        merged: dict[UUID, CandidateMatch] = {}
        for c in key_matches[:limit]:
            merged[c.version_id] = c
        for c in vec_matches[:limit]:
            if c.version_id not in merged:
                merged[c.version_id] = c
        return list(merged.values())

    def create_new_memory(
        self,
        fact: NormalizedFact,
        embedding: list[float],
        source_id: UUID,
        excerpt: str,
        support_strength: float,
        decision_reason: str,
    ) -> tuple[UUID, UUID]:
        mid = uuid4()
        now = datetime.now(timezone.utc)
        self.memories[mid] = {
            "id": mid,
            "subject_norm": fact.subject_norm,
            "predicate_norm": fact.predicate_norm,
            "context_hash": fact.context_hash,
            "context": fact.context,
            "canonical_key": fact.canonical_key,
            "created_at": now,
            "updated_at": now,
        }
        vid = uuid4()
        self.versions[vid] = {
            "id": vid,
            "memory_id": mid,
            "version_number": 1,
            "subject": fact.subject,
            "predicate": fact.predicate,
            "value": fact.value,
            "value_norm": fact.value_norm,
            "context": fact.context,
            "valid_from": fact.valid_from,
            "valid_to": fact.valid_to,
            "recorded_at": now,
            "confidence": fact.confidence,
            "status": VersionStatus.CURRENT.value,
            "embedding": embedding,
            "supersedes_version_id": None,
            "decision_reason": decision_reason,
        }
        self.evidence.append(
            {
                "id": uuid4(),
                "version_id": vid,
                "source_id": source_id,
                "excerpt": excerpt,
                "support_strength": support_strength,
            }
        )
        self.groups.setdefault(f"entity:{fact.subject_norm}", set()).add(mid)
        self.groups.setdefault(f"topic:{fact.subject_norm}:{fact.predicate_norm}", set()).add(mid)
        return mid, vid

    def attach_evidence_to_version(
        self,
        version_id: UUID,
        source_id: UUID,
        excerpt: str,
        support_strength: float,
    ) -> None:
        self.evidence.append(
            {
                "id": uuid4(),
                "version_id": version_id,
                "source_id": source_id,
                "excerpt": excerpt,
                "support_strength": support_strength,
            }
        )

    def create_new_version(
        self,
        memory_id: UUID,
        fact: NormalizedFact,
        embedding: list[float],
        source_id: UUID,
        excerpt: str,
        support_strength: float,
        decision_reason: str,
        close_previous_valid_to: bool = True,
    ) -> UUID:
        current = next(
            (
                v
                for v in self.versions.values()
                if v["memory_id"] == memory_id and v["status"] == VersionStatus.CURRENT.value
            ),
            None,
        )
        assert current is not None
        now = datetime.now(timezone.utc)
        current["status"] = VersionStatus.SUPERSEDED.value
        if close_previous_valid_to and current["valid_to"] is None:
            current["valid_to"] = fact.valid_from or now

        vid = uuid4()
        self.versions[vid] = {
            "id": vid,
            "memory_id": memory_id,
            "version_number": current["version_number"] + 1,
            "subject": fact.subject,
            "predicate": fact.predicate,
            "value": fact.value,
            "value_norm": fact.value_norm,
            "context": fact.context,
            "valid_from": fact.valid_from,
            "valid_to": fact.valid_to,
            "recorded_at": now,
            "confidence": fact.confidence,
            "status": VersionStatus.CURRENT.value,
            "embedding": embedding,
            "supersedes_version_id": current["id"],
            "decision_reason": decision_reason,
        }
        self.evidence.append(
            {
                "id": uuid4(),
                "version_id": vid,
                "source_id": source_id,
                "excerpt": excerpt,
                "support_strength": support_strength,
            }
        )
        return vid

    def record_observation(
        self,
        source_id: UUID,
        raw_statement: str,
        fact: NormalizedFact,
        embedding: list[float],
        outcome: ResolutionOutcome,
        target_memory_id: UUID | None,
        target_version_id: UUID | None,
        explanation: str,
        comparison_details: dict[str, Any],
    ) -> UUID:
        oid = uuid4()
        self.observations[oid] = {
            "id": oid,
            "source_id": source_id,
            "raw_statement": raw_statement,
            "subject_norm": fact.subject_norm,
            "predicate_norm": fact.predicate_norm,
            "value_norm": fact.value_norm,
            "extracted_payload": fact.model_dump(mode="json"),
            "valid_from": fact.valid_from,
            "valid_to": fact.valid_to,
            "observed_at": datetime.now(timezone.utc),
            "extraction_confidence": fact.confidence,
            "embedding": embedding,
            "outcome": outcome,
            "target_memory_id": target_memory_id,
            "target_version_id": target_version_id,
            "explanation": explanation,
            "comparison_details": comparison_details,
            "reviewed_at": None,
            "review_note": None,
        }
        return oid

    def get_memory_history(self, memory_id: UUID) -> list[MemoryVersionRecord]:
        vers = [v for v in self.versions.values() if v["memory_id"] == memory_id]
        vers.sort(key=lambda v: v["version_number"], reverse=True)
        return [
            MemoryVersionRecord(
                id=v["id"],
                memory_id=v["memory_id"],
                version_number=v["version_number"],
                subject=v["subject"],
                predicate=v["predicate"],
                value=v["value"],
                context=v["context"],
                valid_from=v["valid_from"],
                valid_to=v["valid_to"],
                recorded_at=v["recorded_at"],
                confidence=v["confidence"],
                status=VersionStatus(v["status"]),
                supersedes_version_id=v["supersedes_version_id"],
                decision_reason=v["decision_reason"],
                evidence_count=sum(1 for e in self.evidence if e["version_id"] == v["id"]),
            )
            for v in vers
        ]

    def search_memories(
        self,
        query_embedding: list[float],
        include_historical: bool = False,
        as_of: datetime | None = None,
        top_k: int = 8,
    ) -> list[RetrievedMemoryItem]:
        items: list[RetrievedMemoryItem] = []
        for v in self.versions.values():
            if v["status"] == VersionStatus.RETRACTED.value:
                continue
            if as_of is not None:
                if v["recorded_at"] > as_of:
                    continue
                if v["valid_from"] is not None and v["valid_from"] > as_of:
                    continue
                if v["valid_to"] is not None and v["valid_to"] <= as_of:
                    continue
            elif not include_historical and v["status"] != VersionStatus.CURRENT.value:
                continue

            sim = cosine_similarity(query_embedding, v["embedding"])
            items.append(
                RetrievedMemoryItem(
                    memory_id=v["memory_id"],
                    version_id=v["id"],
                    version_number=v["version_number"],
                    status=VersionStatus(v["status"]),
                    subject=v["subject"],
                    predicate=v["predicate"],
                    value=v["value"],
                    context=v["context"],
                    valid_from=v["valid_from"],
                    valid_to=v["valid_to"],
                    recorded_at=v["recorded_at"],
                    confidence=v["confidence"],
                    similarity=sim,
                    evidence_count=sum(1 for e in self.evidence if e["version_id"] == v["id"]),
                    supersedes_version_id=v["supersedes_version_id"],
                    decision_reason=v["decision_reason"],
                )
            )
        items.sort(key=lambda i: i.similarity, reverse=True)
        return items[:top_k]

    def load_graph_snapshot(self) -> GraphSnapshot:
        memories = [
            GraphSnapshotMemory(
                memory_id=m["id"],
                canonical_key=m["canonical_key"],
                subject_norm=m["subject_norm"],
                predicate_norm=m["predicate_norm"],
                context=m["context"],
            )
            for m in self.memories.values()
        ]
        versions = [
            GraphSnapshotVersion(
                version_id=v["id"],
                memory_id=v["memory_id"],
                version_number=v["version_number"],
                subject=v["subject"],
                predicate=v["predicate"],
                value=v["value"],
                value_norm=v["value_norm"],
                context=v["context"],
                valid_from=v["valid_from"],
                valid_to=v["valid_to"],
                recorded_at=v["recorded_at"],
                confidence=v["confidence"],
                status=VersionStatus(v["status"]),
                supersedes_version_id=v["supersedes_version_id"],
                decision_reason=v["decision_reason"],
            )
            for v in self.versions.values()
        ]
        groups: list[GraphSnapshotGroup] = []
        for gname, mem_ids in self.groups.items():
            gid = uuid5(NAMESPACE_DNS, gname)
            gtype = gname.split(":", 1)[0] if ":" in gname else "topic"
            for mid in mem_ids:
                groups.append(
                    GraphSnapshotGroup(
                        group_id=gid,
                        name=gname,
                        group_type=gtype,
                        description=gname,
                        memory_id=mid,
                    )
                )
        evidence: list[GraphSnapshotEvidence] = []
        for e in self.evidence:
            src = self.sources[e["source_id"]]
            evidence.append(
                GraphSnapshotEvidence(
                    evidence_id=e["id"],
                    source_id=src["id"],
                    source_type=src["source_type"],
                    source_label=src["source_label"],
                    reliability_weight=src["reliability_weight"],
                    version_id=e["version_id"],
                    excerpt=e["excerpt"],
                    support_strength=e["support_strength"],
                )
            )
        return GraphSnapshot(
            memories=memories,
            versions=versions,
            groups=groups,
            evidence=evidence,
        )


@pytest.fixture
def fake_repo() -> InMemoryRepository:
    return InMemoryRepository()

