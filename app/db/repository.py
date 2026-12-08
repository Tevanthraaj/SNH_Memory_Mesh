"""Transactional PostgreSQL + pgvector repository for MemoryMesh."""

from contextlib import contextmanager
from datetime import datetime
import json
import logging
from typing import Any, Iterator
from uuid import UUID

from pgvector import Vector
import psycopg
from psycopg.rows import dict_row

from app.db.connection import DatabaseManager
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

logger = logging.getLogger(__name__)


class MemoryRepository:
    """Single source of truth persistence layer backed by Supabase PostgreSQL."""

    def __init__(
        self,
        db: DatabaseManager,
        bound_conn: psycopg.Connection | None = None,
    ) -> None:
        self._db = db
        self._bound_conn = bound_conn

    @contextmanager
    def transaction(self) -> Iterator["MemoryRepository"]:
        """Yield a transaction-scoped repository sharing one PostgreSQL connection."""
        if self._bound_conn is not None:
            yield self
            return
        with self._db.connection() as conn:
            with conn.transaction():
                yield MemoryRepository(self._db, bound_conn=conn)

    @contextmanager
    def _tx(self) -> Iterator[psycopg.Connection]:
        """Start a standalone transaction or a nested savepoint on the bound connection."""
        if self._bound_conn is not None:
            with self._bound_conn.transaction():
                yield self._bound_conn
            return
        with self._db.connection() as conn:
            with conn.transaction():
                yield conn

    @contextmanager
    def _read_conn(self) -> Iterator[psycopg.Connection]:
        """Use the transaction-bound connection if scoped, else acquire from the pool."""
        if self._bound_conn is not None:
            yield self._bound_conn
            return
        with self._db.connection() as conn:
            yield conn

    def acquire_fact_lock(self, canonical_key: str) -> None:
        """Acquire a PostgreSQL transaction-level advisory lock scoped to a logical fact's canonical_key."""
        if self._bound_conn is None:
            raise RuntimeError("acquire_fact_lock must be called inside a repository transaction.")
        lock_id = int.from_bytes(bytes.fromhex(canonical_key[:16]), byteorder="big", signed=True)
        self._bound_conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_id,))

    def create_source(
        self,
        source_type: str,
        source_label: str,
        raw_input: str,
        reliability_weight: float,
        metadata: dict[str, Any] | None = None,
    ) -> UUID:
        """Persist an incoming source record."""
        with self._tx() as conn:
            row = conn.execute(
                """
                INSERT INTO sources (source_type, source_label, raw_input, reliability_weight, metadata)
                VALUES (%s, %s, %s, %s, %s::jsonb)
                RETURNING id
                """,
                (
                    source_type,
                    source_label,
                    raw_input,
                    reliability_weight,
                    json.dumps(metadata or {}),
                ),
            ).fetchone()
            assert row is not None
            return row[0]

    def find_candidates(
        self,
        canonical_key: str,
        subject_norm: str,
        predicate_norm: str,
        embedding: list[float],
        similarity_threshold: float,
        limit: int = 10,
    ) -> list[CandidateMatch]:
        """Retrieve candidate current memory versions via exact key, subject+predicate, and pgvector."""
        vec = Vector(embedding)
        candidates_by_version: dict[UUID, CandidateMatch] = {}

        with self._read_conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                # 1. Exact key + same subject/predicate matches
                cur.execute(
                    """
                    SELECT
                        m.id AS memory_id,
                        mv.id AS version_id,
                        mv.version_number,
                        m.canonical_key,
                        mv.subject,
                        mv.predicate,
                        mv.value,
                        mv.value_norm,
                        m.subject_norm,
                        m.predicate_norm,
                        mv.context,
                        m.context_hash,
                        mv.valid_from,
                        mv.valid_to,
                        mv.recorded_at,
                        mv.confidence,
                        1 - (mv.embedding <=> %s::vector) AS similarity,
                        CASE
                            WHEN m.canonical_key = %s THEN 'exact_key'
                            ELSE 'subject_predicate'
                        END AS match_source
                    FROM memories m
                    JOIN memory_versions mv ON mv.memory_id = m.id
                    WHERE mv.status = 'current'
                      AND (
                          m.canonical_key = %s
                          OR (m.subject_norm = %s AND m.predicate_norm = %s)
                      )
                    ORDER BY (m.canonical_key = %s) DESC, mv.recorded_at DESC
                    LIMIT %s
                    """,
                    (
                        vec,
                        canonical_key,
                        canonical_key,
                        subject_norm,
                        predicate_norm,
                        canonical_key,
                        limit,
                    ),
                )
                for row in cur.fetchall():
                    sim = max(0.0, min(1.0, float(row["similarity"])))
                    candidates_by_version[row["version_id"]] = CandidateMatch(
                        memory_id=row["memory_id"],
                        version_id=row["version_id"],
                        version_number=row["version_number"],
                        canonical_key=row["canonical_key"],
                        subject=row["subject"],
                        predicate=row["predicate"],
                        value=row["value"],
                        subject_norm=row["subject_norm"],
                        predicate_norm=row["predicate_norm"],
                        value_norm=row["value_norm"],
                        context=row["context"] or {},
                        context_hash=row["context_hash"],
                        valid_from=row["valid_from"],
                        valid_to=row["valid_to"],
                        recorded_at=row["recorded_at"],
                        confidence=float(row["confidence"]),
                        similarity=sim,
                        match_source=row["match_source"],
                    )

                # 2. Semantic vector search over current versions
                cur.execute(
                    """
                    SELECT
                        m.id AS memory_id,
                        mv.id AS version_id,
                        mv.version_number,
                        m.canonical_key,
                        mv.subject,
                        mv.predicate,
                        mv.value,
                        mv.value_norm,
                        m.subject_norm,
                        m.predicate_norm,
                        mv.context,
                        m.context_hash,
                        mv.valid_from,
                        mv.valid_to,
                        mv.recorded_at,
                        mv.confidence,
                        1 - (mv.embedding <=> %s::vector) AS similarity
                    FROM memory_versions mv
                    JOIN memories m ON m.id = mv.memory_id
                    WHERE mv.status = 'current'
                      AND (1 - (mv.embedding <=> %s::vector)) >= %s
                    ORDER BY mv.embedding <=> %s::vector ASC
                    LIMIT %s
                    """,
                    (vec, vec, similarity_threshold, vec, limit),
                )
                for row in cur.fetchall():
                    if row["version_id"] in candidates_by_version:
                        continue
                    sim = max(0.0, min(1.0, float(row["similarity"])))
                    candidates_by_version[row["version_id"]] = CandidateMatch(
                        memory_id=row["memory_id"],
                        version_id=row["version_id"],
                        version_number=row["version_number"],
                        canonical_key=row["canonical_key"],
                        subject=row["subject"],
                        predicate=row["predicate"],
                        value=row["value"],
                        subject_norm=row["subject_norm"],
                        predicate_norm=row["predicate_norm"],
                        value_norm=row["value_norm"],
                        context=row["context"] or {},
                        context_hash=row["context_hash"],
                        valid_from=row["valid_from"],
                        valid_to=row["valid_to"],
                        recorded_at=row["recorded_at"],
                        confidence=float(row["confidence"]),
                        similarity=sim,
                        match_source="vector",
                    )

        return list(candidates_by_version.values())

    def _ensure_default_groups(self, conn: psycopg.Connection, memory_id: UUID, fact: NormalizedFact) -> None:
        """Link memory to entity and topic groupings without duplicating fact data."""
        groups = [
            (f"entity:{fact.subject_norm}", "entity", f"All memories about {fact.subject}"),
            (
                f"topic:{fact.subject_norm}:{fact.predicate_norm}",
                "topic",
                f"Contextual variants for {fact.subject} / {fact.predicate}",
            ),
        ]
        for group_name, group_type, desc in groups:
            row = conn.execute(
                """
                INSERT INTO memory_groups (name, group_type, description)
                VALUES (%s, %s, %s)
                ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name
                RETURNING id
                """,
                (group_name, group_type, desc),
            ).fetchone()
            assert row is not None
            group_id = row[0]
            conn.execute(
                """
                INSERT INTO memory_group_items (group_id, memory_id)
                VALUES (%s, %s)
                ON CONFLICT (group_id, memory_id) DO NOTHING
                """,
                (group_id, memory_id),
            )

    def create_new_memory(
        self,
        fact: NormalizedFact,
        embedding: list[float],
        source_id: UUID,
        excerpt: str,
        support_strength: float,
        decision_reason: str,
    ) -> tuple[UUID, UUID]:
        """Create a new logical memory, its version 1, provenance, and group links."""
        vec = Vector(embedding)
        ctx_json = json.dumps(fact.context)
        with self._tx() as conn:
            mem_row = conn.execute(
                """
                INSERT INTO memories (subject_norm, predicate_norm, context_hash, context, canonical_key)
                VALUES (%s, %s, %s, %s::jsonb, %s)
                RETURNING id
                """,
                (
                    fact.subject_norm,
                    fact.predicate_norm,
                    fact.context_hash,
                    ctx_json,
                    fact.canonical_key,
                ),
            ).fetchone()
            assert mem_row is not None
            memory_id = mem_row[0]

            ver_row = conn.execute(
                """
                INSERT INTO memory_versions (
                    memory_id, version_number, subject, predicate, value, value_norm,
                    context, valid_from, valid_to, confidence, status, embedding,
                    supersedes_version_id, decision_reason
                )
                VALUES (%s, 1, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, 'current', %s::vector, NULL, %s)
                RETURNING id
                """,
                (
                    memory_id,
                    fact.subject,
                    fact.predicate,
                    fact.value,
                    fact.value_norm,
                    ctx_json,
                    fact.valid_from,
                    fact.valid_to,
                    fact.confidence,
                    vec,
                    decision_reason,
                ),
            ).fetchone()
            assert ver_row is not None
            version_id = ver_row[0]

            conn.execute(
                """
                INSERT INTO version_evidence (version_id, source_id, excerpt, support_strength)
                VALUES (%s, %s, %s, %s)
                """,
                (version_id, source_id, excerpt, support_strength),
            )
            self._ensure_default_groups(conn, memory_id, fact)
            return memory_id, version_id

    def attach_evidence_to_version(
        self,
        version_id: UUID,
        source_id: UUID,
        excerpt: str,
        support_strength: float,
    ) -> None:
        """Attach additional provenance/evidence to an existing version on duplicate detection."""
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO version_evidence (version_id, source_id, excerpt, support_strength)
                VALUES (%s, %s, %s, %s)
                """,
                (version_id, source_id, excerpt, support_strength),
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
        """Supersede the current version and insert version_number + 1 under the same memory_id."""
        vec = Vector(embedding)
        ctx_json = json.dumps(fact.context)
        with self._tx() as conn:
            prev_row = conn.execute(
                """
                SELECT id, version_number, valid_to
                FROM memory_versions
                WHERE memory_id = %s AND status = 'current'
                FOR UPDATE
                """,
                (memory_id,),
            ).fetchone()
            if prev_row is None:
                raise ValueError(f"No current version found for memory_id={memory_id}")

            prev_version_id, prev_version_num, prev_valid_to = prev_row
            next_valid_to = prev_valid_to
            if close_previous_valid_to and prev_valid_to is None:
                next_valid_to = fact.valid_from or datetime.now().astimezone()

            conn.execute(
                """
                UPDATE memory_versions
                SET status = 'superseded',
                    valid_to = %s
                WHERE id = %s
                """,
                (next_valid_to, prev_version_id),
            )

            new_ver_row = conn.execute(
                """
                INSERT INTO memory_versions (
                    memory_id, version_number, subject, predicate, value, value_norm,
                    context, valid_from, valid_to, confidence, status, embedding,
                    supersedes_version_id, decision_reason
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, 'current', %s::vector, %s, %s)
                RETURNING id
                """,
                (
                    memory_id,
                    prev_version_num + 1,
                    fact.subject,
                    fact.predicate,
                    fact.value,
                    fact.value_norm,
                    ctx_json,
                    fact.valid_from,
                    fact.valid_to,
                    fact.confidence,
                    vec,
                    prev_version_id,
                    decision_reason,
                ),
            ).fetchone()
            assert new_ver_row is not None
            new_version_id = new_ver_row[0]

            conn.execute(
                """
                INSERT INTO version_evidence (version_id, source_id, excerpt, support_strength)
                VALUES (%s, %s, %s, %s)
                """,
                (new_version_id, source_id, excerpt, support_strength),
            )
            conn.execute(
                "UPDATE memories SET updated_at = now() WHERE id = %s",
                (memory_id,),
            )
            return new_version_id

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
        """Persist an observation record for auditability and Conflict Lab review."""
        vec = Vector(embedding)
        with self._tx() as conn:
            row = conn.execute(
                """
                INSERT INTO observations (
                    source_id, raw_statement, subject_norm, predicate_norm, value_norm,
                    extracted_payload, valid_from, valid_to, extraction_confidence,
                    embedding, outcome, target_memory_id, target_version_id,
                    explanation, comparison_details
                )
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s::vector, %s, %s, %s, %s, %s::jsonb)
                RETURNING id
                """,
                (
                    source_id,
                    raw_statement,
                    fact.subject_norm,
                    fact.predicate_norm,
                    fact.value_norm,
                    fact.model_dump_json(),
                    fact.valid_from,
                    fact.valid_to,
                    fact.confidence,
                    vec,
                    outcome.value,
                    target_memory_id,
                    target_version_id,
                    explanation,
                    json.dumps(comparison_details),
                ),
            ).fetchone()
            assert row is not None
            return row[0]

    def list_current_memories(
        self,
        limit: int = 100,
        subject_filter: str | None = None,
    ) -> list[MemorySummary]:
        """List current accepted memories with evidence counts and group names."""
        with self._db.connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                params: list[Any] = []
                where_extra = ""
                if subject_filter:
                    where_extra = "AND m.subject_norm ILIKE %s"
                    params.append(f"%{subject_filter.strip().lower()}%")
                params.append(limit)

                cur.execute(
                    f"""
                    SELECT
                        m.id AS memory_id,
                        m.canonical_key,
                        mv.subject,
                        mv.predicate,
                        mv.value,
                        mv.context,
                        mv.version_number,
                        mv.valid_from,
                        mv.valid_to,
                        mv.recorded_at,
                        mv.confidence,
                        COUNT(DISTINCT ve.id) AS evidence_count,
                        COALESCE(ARRAY_AGG(DISTINCT mg.name) FILTER (WHERE mg.name IS NOT NULL), '{{}}') AS groups
                    FROM memories m
                    JOIN memory_versions mv ON mv.memory_id = m.id AND mv.status = 'current'
                    LEFT JOIN version_evidence ve ON ve.version_id = mv.id
                    LEFT JOIN memory_group_items mgi ON mgi.memory_id = m.id
                    LEFT JOIN memory_groups mg ON mg.id = mgi.group_id
                    WHERE 1=1 {where_extra}
                    GROUP BY m.id, mv.id
                    ORDER BY mv.recorded_at DESC
                    LIMIT %s
                    """,
                    params,
                )
                return [
                    MemorySummary(
                        memory_id=r["memory_id"],
                        canonical_key=r["canonical_key"],
                        subject=r["subject"],
                        predicate=r["predicate"],
                        value=r["value"],
                        context=r["context"] or {},
                        version_number=r["version_number"],
                        valid_from=r["valid_from"],
                        valid_to=r["valid_to"],
                        recorded_at=r["recorded_at"],
                        confidence=float(r["confidence"]),
                        evidence_count=int(r["evidence_count"]),
                        groups=list(r["groups"] or []),
                    )
                    for r in cur.fetchall()
                ]

    def get_memory_history(self, memory_id: UUID) -> list[MemoryVersionRecord]:
        """Return all versions (current and superseded) for a logical memory."""
        with self._read_conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    """
                    SELECT
                        mv.id,
                        mv.memory_id,
                        mv.version_number,
                        mv.subject,
                        mv.predicate,
                        mv.value,
                        mv.context,
                        mv.valid_from,
                        mv.valid_to,
                        mv.recorded_at,
                        mv.confidence,
                        mv.status,
                        mv.supersedes_version_id,
                        mv.decision_reason,
                        COUNT(ve.id) AS evidence_count
                    FROM memory_versions mv
                    LEFT JOIN version_evidence ve ON ve.version_id = mv.id
                    WHERE mv.memory_id = %s
                    GROUP BY mv.id
                    ORDER BY mv.version_number DESC
                    """,
                    (memory_id,),
                )
                return [
                    MemoryVersionRecord(
                        id=r["id"],
                        memory_id=r["memory_id"],
                        version_number=r["version_number"],
                        subject=r["subject"],
                        predicate=r["predicate"],
                        value=r["value"],
                        context=r["context"] or {},
                        valid_from=r["valid_from"],
                        valid_to=r["valid_to"],
                        recorded_at=r["recorded_at"],
                        confidence=float(r["confidence"]),
                        status=VersionStatus(r["status"]),
                        supersedes_version_id=r["supersedes_version_id"],
                        decision_reason=r["decision_reason"],
                        evidence_count=int(r["evidence_count"]),
                    )
                    for r in cur.fetchall()
                ]

    def list_observations(
        self,
        outcome_filter: str | None = None,
        limit: int = 100,
    ) -> list[ObservationRecord]:
        """List observations for the Conflict Lab."""
        with self._db.connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                params: list[Any] = []
                where_clause = ""
                if outcome_filter:
                    where_clause = "WHERE outcome = %s"
                    params.append(outcome_filter)
                params.append(limit)
                cur.execute(
                    f"""
                    SELECT
                        id, source_id, raw_statement, subject_norm, predicate_norm, value_norm,
                        extracted_payload, valid_from, valid_to, observed_at,
                        extraction_confidence, outcome, target_memory_id, target_version_id,
                        explanation, comparison_details, reviewed_at, review_note
                    FROM observations
                    {where_clause}
                    ORDER BY observed_at DESC
                    LIMIT %s
                    """,
                    params,
                )
                return [self._row_to_observation(r) for r in cur.fetchall()]

    def get_observation(self, observation_id: UUID) -> ObservationRecord | None:
        """Fetch an observation, locking its row when inside a transaction."""

        # A transaction-bound repository locks the row until its transaction ends.
        lock_clause = "FOR UPDATE" if self._bound_conn is not None else ""

        with self._read_conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    f"""
                    SELECT
                        id, source_id, raw_statement, subject_norm, predicate_norm, value_norm,
                        extracted_payload, valid_from, valid_to, observed_at,
                        extraction_confidence, outcome, target_memory_id, target_version_id,
                        explanation, comparison_details, reviewed_at, review_note
                    FROM observations
                    WHERE id = %s
                    {lock_clause}
                    """,
                    (observation_id,),
                )
                row = cur.fetchone()
                return self._row_to_observation(row) if row else None

    def get_observation_embedding(self, observation_id: UUID) -> list[float] | None:
        """Fetch an observation embedding using the active transaction connection."""

        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT embedding FROM observations WHERE id = %s",
                (observation_id,),
            ).fetchone()

            if row is None or row[0] is None:
                return None

            vec = row[0]
            if hasattr(vec, "to_list"):
                return [float(x) for x in vec.to_list()]
            return [float(x) for x in vec]

    def mark_observation_reviewed(
        self,
        observation_id: UUID,
        new_outcome: ResolutionOutcome,
        target_memory_id: UUID | None,
        target_version_id: UUID | None,
        review_note: str,
    ) -> ObservationRecord:
        """Update an observation only if it is still pending review."""

        with self._tx() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    """
                    UPDATE observations
                    SET outcome = %s,
                        target_memory_id = COALESCE(%s, target_memory_id),
                        target_version_id = COALESCE(%s, target_version_id),
                        reviewed_at = now(),
                        review_note = %s
                    WHERE id = %s
                      AND outcome IN (
                          'conflict_pending_review',
                          'uncertain_pending_review'
                      )
                    RETURNING
                        id, source_id, raw_statement, subject_norm, predicate_norm, value_norm,
                        extracted_payload, valid_from, valid_to, observed_at,
                        extraction_confidence, outcome, target_memory_id, target_version_id,
                        explanation, comparison_details, reviewed_at, review_note
                    """,
                    (
                        new_outcome.value,
                        target_memory_id,
                        target_version_id,
                        review_note,
                        observation_id,
                    ),
                )

                row = cur.fetchone()

                if row is None:
                    raise ValueError(
                        f"Observation {observation_id} was not found "
                        "or is no longer pending review."
                    )

                return self._row_to_observation(row)

    def search_memories(
        self,
        query_embedding: list[float],
        include_historical: bool = False,
        as_of: datetime | None = None,
        top_k: int = 8,
    ) -> list[RetrievedMemoryItem]:
        """Semantic + temporal retrieval across current or historical memory versions."""
        vec = Vector(query_embedding)
        filters = ["mv.status != 'retracted'"]
        params: list[Any] = [vec]

        if as_of is not None:
            filters.append("mv.recorded_at <= %s")
            params.append(as_of)
            filters.append("(mv.valid_from IS NULL OR mv.valid_from <= %s)")
            params.append(as_of)
            filters.append("(mv.valid_to IS NULL OR mv.valid_to > %s)")
            params.append(as_of)
        elif not include_historical:
            filters.append("mv.status = 'current'")

        params.extend([vec, top_k])
        where_sql = " AND ".join(filters)

        with self._db.connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    f"""
                    SELECT
                        mv.memory_id,
                        mv.id AS version_id,
                        mv.version_number,
                        mv.status,
                        mv.subject,
                        mv.predicate,
                        mv.value,
                        mv.context,
                        mv.valid_from,
                        mv.valid_to,
                        mv.recorded_at,
                        mv.confidence,
                        mv.supersedes_version_id,
                        mv.decision_reason,
                        1 - (mv.embedding <=> %s::vector) AS similarity,
                        COUNT(ve.id) AS evidence_count
                    FROM memory_versions mv
                    LEFT JOIN version_evidence ve ON ve.version_id = mv.id
                    WHERE {where_sql}
                    GROUP BY mv.id
                    ORDER BY mv.embedding <=> %s::vector ASC
                    LIMIT %s
                    """,
                    params,
                )
                return [
                    RetrievedMemoryItem(
                        memory_id=r["memory_id"],
                        version_id=r["version_id"],
                        version_number=r["version_number"],
                        status=VersionStatus(r["status"]),
                        subject=r["subject"],
                        predicate=r["predicate"],
                        value=r["value"],
                        context=r["context"] or {},
                        valid_from=r["valid_from"],
                        valid_to=r["valid_to"],
                        recorded_at=r["recorded_at"],
                        confidence=float(r["confidence"]),
                        similarity=max(0.0, min(1.0, float(r["similarity"]))),
                        evidence_count=int(r["evidence_count"]),
                        supersedes_version_id=r["supersedes_version_id"],
                        decision_reason=r["decision_reason"],
                    )
                    for r in cur.fetchall()
                ]

    def list_groups(self) -> list[dict[str, Any]]:
        """List rich memory groupings and their member counts."""
        with self._db.connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    """
                    SELECT
                        mg.id,
                        mg.name,
                        mg.group_type,
                        mg.description,
                        COUNT(mgi.memory_id) AS member_count,
                        mg.created_at
                    FROM memory_groups mg
                    LEFT JOIN memory_group_items mgi ON mgi.group_id = mg.id
                    GROUP BY mg.id
                    ORDER BY member_count DESC, mg.name ASC
                    """
                )
                return list(cur.fetchall())

    def load_graph_snapshot(self) -> GraphSnapshot:
        """Load persisted memories, versions, groups, and provenance for NetworkX graph construction."""
        with self._db.connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    """
                    SELECT id AS memory_id, canonical_key, subject_norm, predicate_norm, context
                    FROM memories
                    """
                )
                memories = [
                    GraphSnapshotMemory(
                        memory_id=r["memory_id"],
                        canonical_key=r["canonical_key"],
                        subject_norm=r["subject_norm"],
                        predicate_norm=r["predicate_norm"],
                        context=r["context"] or {},
                    )
                    for r in cur.fetchall()
                ]

                cur.execute(
                    """
                    SELECT
                        id AS version_id, memory_id, version_number, subject, predicate,
                        value, value_norm, context, valid_from, valid_to, recorded_at,
                        confidence, status, supersedes_version_id, decision_reason
                    FROM memory_versions
                    """
                )
                versions = [
                    GraphSnapshotVersion(
                        version_id=r["version_id"],
                        memory_id=r["memory_id"],
                        version_number=r["version_number"],
                        subject=r["subject"],
                        predicate=r["predicate"],
                        value=r["value"],
                        value_norm=r["value_norm"],
                        context=r["context"] or {},
                        valid_from=r["valid_from"],
                        valid_to=r["valid_to"],
                        recorded_at=r["recorded_at"],
                        confidence=float(r["confidence"]),
                        status=VersionStatus(r["status"]),
                        supersedes_version_id=r["supersedes_version_id"],
                        decision_reason=r["decision_reason"] or "",
                    )
                    for r in cur.fetchall()
                ]

                cur.execute(
                    """
                    SELECT mg.id AS group_id, mg.name, mg.group_type, mg.description, mgi.memory_id
                    FROM memory_groups mg
                    JOIN memory_group_items mgi ON mgi.group_id = mg.id
                    """
                )
                groups = [
                    GraphSnapshotGroup(
                        group_id=r["group_id"],
                        name=r["name"],
                        group_type=r["group_type"],
                        description=r["description"] or "",
                        memory_id=r["memory_id"],
                    )
                    for r in cur.fetchall()
                ]

                cur.execute(
                    """
                    SELECT
                        ve.id AS evidence_id,
                        s.id AS source_id, s.source_type, s.source_label, s.reliability_weight,
                        ve.version_id, ve.excerpt, ve.support_strength
                    FROM version_evidence ve
                    JOIN sources s ON s.id = ve.source_id
                    """
                )
                evidence = [
                    GraphSnapshotEvidence(
                        evidence_id=r["evidence_id"],
                        source_id=r["source_id"],
                        source_type=r["source_type"],
                        source_label=r["source_label"],
                        reliability_weight=float(r["reliability_weight"]),
                        version_id=r["version_id"],
                        excerpt=r["excerpt"] or "",
                        support_strength=float(r["support_strength"]),
                    )
                    for r in cur.fetchall()
                ]

        return GraphSnapshot(
            memories=memories,
            versions=versions,
            groups=groups,
            evidence=evidence,
        )

    @staticmethod
    def _row_to_observation(r: dict[str, Any]) -> ObservationRecord:
        return ObservationRecord(
            id=r["id"],
            source_id=r["source_id"],
            raw_statement=r["raw_statement"],
            subject_norm=r["subject_norm"],
            predicate_norm=r["predicate_norm"],
            value_norm=r["value_norm"],
            extracted_payload=r["extracted_payload"] or {},
            valid_from=r["valid_from"],
            valid_to=r["valid_to"],
            observed_at=r["observed_at"],
            extraction_confidence=float(r["extraction_confidence"]),
            outcome=ResolutionOutcome(r["outcome"]),
            target_memory_id=r["target_memory_id"],
            target_version_id=r["target_version_id"],
            explanation=r["explanation"],
            comparison_details=r["comparison_details"] or {},
            reviewed_at=r["reviewed_at"],
            review_note=r["review_note"],
        )

