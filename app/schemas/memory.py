"""Domain and API schemas for MemoryMesh."""

from datetime import datetime
from enum import Enum
import re
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class ResolutionOutcome(str, Enum):
    """Possible outcomes from the deterministic memory resolution engine."""

    ACCEPTED_NEW = "accepted_new"
    DUPLICATE = "duplicate"
    UPDATED = "updated"
    CONTEXTUAL_COEXISTENCE = "contextual_coexistence"
    CONFLICT_PENDING_REVIEW = "conflict_pending_review"
    UNCERTAIN_PENDING_REVIEW = "uncertain_pending_review"
    REJECTED = "rejected"
    RESOLVED_ACCEPTED = "resolved_accepted"


class VersionStatus(str, Enum):
    """Lifecycle status of a memory version."""

    CURRENT = "current"
    SUPERSEDED = "superseded"
    RETRACTED = "retracted"


class ExtractedFact(BaseModel):
    """Structured atomic fact extracted from natural language."""

    subject: str = Field(..., min_length=1)
    predicate: str = Field(..., min_length=1)
    value: str = Field(..., min_length=1)
    context: dict[str, Any] = Field(default_factory=dict)
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    is_update_claim: bool = False
    uncertainty_markers: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    reasoning: str = ""

    @field_validator("valid_from", "valid_to", mode="before")
    @classmethod
    def _coerce_partial_iso_date(cls, value: Any) -> Any:
        if isinstance(value, str):
            s = value.strip()
            if re.fullmatch(r"\d{4}", s):
                return f"{s}-01-01T00:00:00Z"
            if re.fullmatch(r"\d{4}-\d{2}", s):
                return f"{s}-01T00:00:00Z"
        return value


class NormalizedFact(BaseModel):
    """Normalized representation of an extracted fact ready for comparison."""

    subject: str
    predicate: str
    value: str
    subject_norm: str
    predicate_norm: str
    value_norm: str
    context: dict[str, Any] = Field(default_factory=dict)
    context_hash: str
    canonical_key: str
    canonical_text: str
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    is_update_claim: bool = False
    uncertainty_markers: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""


class CandidateMatch(BaseModel):
    """Existing current memory version retrieved as a comparison candidate."""

    memory_id: UUID
    version_id: UUID
    version_number: int
    canonical_key: str
    subject: str
    predicate: str
    value: str
    subject_norm: str
    predicate_norm: str
    value_norm: str
    context: dict[str, Any] = Field(default_factory=dict)
    context_hash: str
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    recorded_at: datetime
    confidence: float
    similarity: float = Field(ge=0.0, le=1.0)
    match_source: str = "vector"  # "exact_key", "subject_predicate", or "vector"


class ResolutionDecision(BaseModel):
    """Deterministic decision produced by the resolver."""

    outcome: ResolutionOutcome
    explanation: str
    target_memory_id: UUID | None = None
    target_version_id: UUID | None = None
    comparison_details: dict[str, Any] = Field(default_factory=dict)
    close_previous_valid_to: bool = False


class IngestRequest(BaseModel):
    """API request to ingest natural-language information."""

    text: str = Field(..., min_length=1, description="Natural-language statement to process")
    source_type: str = Field(default="user_input", description="Origin type of the statement")
    source_label: str = Field(default="manual", description="Human-readable source identifier")
    reliability_weight: float = Field(default=0.80, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class FactIngestionResult(BaseModel):
    """Per-fact result returned after ingestion."""

    observation_id: UUID
    memory_id: UUID | None = None
    version_id: UUID | None = None
    outcome: ResolutionOutcome
    explanation: str
    fact: NormalizedFact
    comparison_details: dict[str, Any] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    """API response for an ingestion call."""

    source_id: UUID
    raw_input: str
    results: list[FactIngestionResult]


class MemoryVersionRecord(BaseModel):
    """Stored version record returned by API/repository."""

    id: UUID
    memory_id: UUID
    version_number: int
    subject: str
    predicate: str
    value: str
    context: dict[str, Any] = Field(default_factory=dict)
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    recorded_at: datetime
    confidence: float
    status: VersionStatus
    supersedes_version_id: UUID | None = None
    decision_reason: str = ""
    decision_reason: str
    evidence_count: int = 0


class MemorySummary(BaseModel):
    """Current view of a logical memory."""

    memory_id: UUID
    canonical_key: str
    subject: str
    predicate: str
    value: str
    context: dict[str, Any] = Field(default_factory=dict)
    version_number: int
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    recorded_at: datetime
    confidence: float
    evidence_count: int = 0
    groups: list[str] = Field(default_factory=list)


class ObservationRecord(BaseModel):
    """Stored observation / conflict lab item."""

    id: UUID
    source_id: UUID
    raw_statement: str
    subject_norm: str
    predicate_norm: str
    value_norm: str
    extracted_payload: dict[str, Any]
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    observed_at: datetime
    extraction_confidence: float
    outcome: ResolutionOutcome
    target_memory_id: UUID | None = None
    target_version_id: UUID | None = None
    explanation: str
    comparison_details: dict[str, Any] = Field(default_factory=dict)
    reviewed_at: datetime | None = None
    review_note: str | None = None


class ResolveConflictRequest(BaseModel):
    """Request to manually resolve a pending observation."""

    action: str = Field(..., pattern="^(accept_as_update|accept_as_new|reject)$")
    review_note: str = Field(default="")


class GraphSnapshotMemory(BaseModel):
    """Logical memory node data loaded from PostgreSQL."""

    memory_id: UUID
    canonical_key: str
    subject_norm: str
    predicate_norm: str
    context: dict[str, Any] = Field(default_factory=dict)


class GraphSnapshotVersion(BaseModel):
    """Memory version node data loaded from PostgreSQL."""

    version_id: UUID
    memory_id: UUID
    version_number: int
    subject: str
    predicate: str
    value: str
    value_norm: str
    context: dict[str, Any] = Field(default_factory=dict)
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    recorded_at: datetime
    confidence: float
    status: VersionStatus
    supersedes_version_id: UUID | None = None
    decision_reason: str = ""


class GraphSnapshotGroup(BaseModel):
    """Memory group membership loaded from PostgreSQL."""

    group_id: UUID
    name: str
    group_type: str
    description: str = ""
    memory_id: UUID


class GraphSnapshotEvidence(BaseModel):
    """Provenance link between a source and a memory version."""

    evidence_id: UUID | None = None
    source_id: UUID
    source_type: str
    source_label: str
    reliability_weight: float
    version_id: UUID
    excerpt: str = ""
    support_strength: float


class GraphSnapshot(BaseModel):
    """Complete derived snapshot from PostgreSQL for NetworkX graph construction."""

    memories: list[GraphSnapshotMemory] = Field(default_factory=list)
    versions: list[GraphSnapshotVersion] = Field(default_factory=list)
    groups: list[GraphSnapshotGroup] = Field(default_factory=list)
    evidence: list[GraphSnapshotEvidence] = Field(default_factory=list)


class GraphPath(BaseModel):
    """Human-readable relationship path discovered by NetworkX traversal."""

    target_memory_id: UUID
    relations: list[str] = Field(default_factory=list)
    node_path: list[str] = Field(default_factory=list)
    description: str


class GraphSubgraphResponse(BaseModel):
    """Structured graph inspection response for a memory or entity."""

    root_id: str
    include_historical: bool = False
    as_of: datetime | None = None
    connected_memories: list["RetrievedMemoryItem"] = Field(default_factory=list)
    paths: list[GraphPath] = Field(default_factory=list)
    provenance: list[dict[str, Any]] = Field(default_factory=list)
    version_chain: list[dict[str, Any]] = Field(default_factory=list)
    integrity_warnings: list[str] = Field(default_factory=list)


class GraphNodeRecord(BaseModel):
    """JSON-serializable node representation for frontend graph visualization."""

    id: str
    node_type: str
    label: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphEdgeRecord(BaseModel):
    """JSON-serializable edge representation for frontend graph visualization."""

    id: str
    source: str
    target: str
    relation: str
    label: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphStats(BaseModel):
    """Summary statistics for a rendered graph."""

    node_count: int = 0
    edge_count: int = 0
    node_counts_by_type: dict[str, int] = Field(default_factory=dict)
    edge_counts_by_relation: dict[str, int] = Field(default_factory=dict)


class FullGraphResponse(BaseModel):
    """Complete derived knowledge graph response for visualization."""

    nodes: list[GraphNodeRecord] = Field(default_factory=list)
    edges: list[GraphEdgeRecord] = Field(default_factory=list)
    stats: GraphStats = Field(default_factory=GraphStats)
    include_historical: bool = False
    as_of: datetime | None = None
    integrity_warnings: list[str] = Field(default_factory=list)


class RetrieveRequest(BaseModel):
    """Query request for semantic and temporal memory retrieval."""

    query: str = Field(..., min_length=1)
    include_historical: bool = False
    as_of: datetime | None = None
    top_k: int = Field(default=8, ge=1, le=50)
    synthesize_answer: bool = True
    use_graph_expansion: bool = True
    graph_hops: int = Field(default=1, ge=1, le=3)


class RetrievedMemoryItem(BaseModel):
    """Single retrieved memory version with relevance score."""

    memory_id: UUID
    version_id: UUID
    version_number: int
    status: VersionStatus
    subject: str
    predicate: str
    value: str
    context: dict[str, Any] = Field(default_factory=dict)
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    recorded_at: datetime
    confidence: float
    similarity: float
    evidence_count: int = 0
    retrieval_source: str = "vector"  # "vector" or "graph"
    supersedes_version_id: UUID | None = None
    decision_reason: str = ""


class RetrieveResponse(BaseModel):
    """Retrieval response with matched memories and optional grounded synthesis."""

    query: str
    include_historical: bool
    as_of: datetime | None = None
    items: list[RetrievedMemoryItem]
    graph_paths: list[GraphPath] = Field(default_factory=list)
    integrity_warnings: list[str] = Field(default_factory=list)
    synthesized_answer: str | None = None


class RetrievalEvent(BaseModel):
    """Structured real-time event emitted during retrieval and answer synthesis."""

    event: str
    data: dict[str, Any] = Field(default_factory=dict)

