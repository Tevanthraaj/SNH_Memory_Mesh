
"""Derived NetworkX graph-processing engine for MemoryMesh."""

from collections import defaultdict, deque
from datetime import datetime, timezone
import logging
import re
from threading import RLock
from typing import Any, Protocol
from uuid import UUID
from app.core.normalizer import normalize_predicate

import networkx as nx

from app.schemas.memory import (
    FullGraphResponse,
    GraphEdgeRecord,
    GraphNodeRecord,
    GraphPath,
    GraphSnapshot,
    GraphSnapshotVersion,
    GraphStats,
    GraphSubgraphResponse,
    RetrievedMemoryItem,
    VersionStatus,
)

logger = logging.getLogger(__name__)


class GraphStore(Protocol):
    """Read-only repository interface for loading graph snapshots."""

    def load_graph_snapshot(self) -> GraphSnapshot: ...


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_entity_key(value: str) -> str:
    """Use the same canonical text normalization as memory ingestion."""
    return normalize_predicate(value)


def _is_version_visible(
    version: GraphSnapshotVersion,
    include_historical: bool,
    as_of: datetime | None,
) -> bool:
    """Evaluate status and half-open [valid_from, valid_to) temporal validity."""
    if version.status == VersionStatus.RETRACTED:
        return False

    if as_of is not None:
        as_of_utc = _ensure_utc(as_of)
        recorded_at_utc = _ensure_utc(version.recorded_at)
        valid_from_utc = _ensure_utc(version.valid_from)
        valid_to_utc = _ensure_utc(version.valid_to)

        if as_of_utc is None or recorded_at_utc is None:
            return False

        if recorded_at_utc > as_of_utc:
            return False

        if valid_from_utc is not None and valid_from_utc > as_of_utc:
            return False

        if valid_to_utc is not None and as_of_utc >= valid_to_utc:
            return False

        # For point-in-time queries, temporal validity takes precedence over
        # the version's current database status. Status can change later.
        return True

    if not include_historical:
        return version.status == VersionStatus.CURRENT

    return True


def _select_eligible_versions(
    versions: list[GraphSnapshotVersion],
    include_historical: bool,
    as_of: datetime | None,
) -> tuple[dict[UUID, GraphSnapshotVersion], list[str]]:
    """Filter versions and detect overlapping point-in-time validity intervals."""
    warnings: list[str] = []

    candidates = [
        version
        for version in versions
        if _is_version_visible(
            version,
            include_historical=include_historical,
            as_of=as_of,
        )
    ]

    if as_of is None:
        return {version.version_id: version for version in candidates}, warnings

    by_memory: dict[UUID, list[GraphSnapshotVersion]] = defaultdict(list)

    for version in candidates:
        by_memory[version.memory_id].append(version)

    eligible: dict[UUID, GraphSnapshotVersion] = {}

    for memory_id, memory_versions in by_memory.items():
        if len(memory_versions) > 1:
            message = (
                f"Overlapping validity intervals detected for "
                f"memory_id={memory_id} at as_of={as_of.isoformat()} "
                f"across {len(memory_versions)} versions."
            )
            logger.warning(message)
            warnings.append(message)

            if not include_historical:
                # When a point-in-time query expects one authoritative version,
                # choose deterministically if the stored intervals overlap.
                authoritative = max(
                    memory_versions,
                    key=lambda version: (
                        version.version_number,
                        _ensure_utc(version.recorded_at)
                        or datetime.min.replace(tzinfo=timezone.utc),
                    ),
                )
                eligible[authoritative.version_id] = authoritative
                continue

        for version in memory_versions:
            eligible[version.version_id] = version

    return eligible, warnings


class MemoryGraphEngine:
    """Construct, cache, and traverse a derived NetworkX MultiDiGraph."""

    def __init__(
        self,
        store: GraphStore,
        max_visited_nodes: int = 500,
        max_results: int = 50,
    ) -> None:
        if max_visited_nodes < 1:
            raise ValueError("max_visited_nodes must be at least 1.")
        if max_results < 1:
            raise ValueError("max_results must be at least 1.")

        self._store = store
        self._max_visited_nodes = max_visited_nodes
        self._max_results = max_results

        self._lock = RLock()
        self._cached_snapshot: GraphSnapshot | None = None
        self._cached_graphs: dict[bool, nx.MultiDiGraph] = {}
        self._cached_warnings: dict[bool, list[str]] = {}
        self._last_integrity_warnings: list[str] = []

    def invalidate_cache(self) -> None:
        """Invalidate cached snapshot and graphs after committed database writes."""
        with self._lock:
            self._cached_snapshot = None
            self._cached_graphs.clear()
            self._cached_warnings.clear()
            self._last_integrity_warnings = []

    @property
    def last_integrity_warnings(self) -> list[str]:
        """Return warnings from the most recent graph build or cache retrieval."""
        with self._lock:
            return list(self._last_integrity_warnings)

    def _get_snapshot(self) -> GraphSnapshot:
        with self._lock:
            if self._cached_snapshot is None:
                snapshot = self._store.load_graph_snapshot()
                self._cached_snapshot = snapshot
                logger.info(
                    "Loaded graph snapshot: memories=%d versions=%d groups=%d evidence=%d",
                    len(snapshot.memories),
                    len(snapshot.versions),
                    len(snapshot.groups),
                    len(snapshot.evidence),
                )
            return self._cached_snapshot

    def build_graph(
        self,
        snapshot: GraphSnapshot | None = None,
        include_historical: bool = False,
        as_of: datetime | None = None,
    ) -> nx.MultiDiGraph:
        """Build or return a graph respecting temporal and status filters."""

        # Only the default snapshot-based graphs are cached.
        # Point-in-time queries may produce different graphs for each timestamp.
        if snapshot is None and as_of is None:
            with self._lock:
                cached_graph = self._cached_graphs.get(include_historical)

                if cached_graph is not None:
                    self._last_integrity_warnings = list(
                        self._cached_warnings.get(include_historical, [])
                    )
                    return cached_graph

        graph_snapshot = snapshot or self._get_snapshot()
        graph = nx.MultiDiGraph()

        evidence_counts: dict[UUID, int] = {}
        evidence_by_version: dict[UUID, list[dict[str, Any]]] = defaultdict(list)

        for evidence in graph_snapshot.evidence:
            evidence_counts[evidence.version_id] = (
                evidence_counts.get(evidence.version_id, 0) + 1
            )
            evidence_by_version[evidence.version_id].append(
                {
                    "evidence_id": str(evidence.evidence_id) if evidence.evidence_id else None,
                    "source_id": str(evidence.source_id),
                    "source_type": evidence.source_type,
                    "source_label": evidence.source_label,
                    "reliability_weight": evidence.reliability_weight,
                    "excerpt": evidence.excerpt,
                    "support_strength": evidence.support_strength,
                }
            )

        # 1. Memories and subject entities.
        memory_lookup = {
            memory.memory_id: memory
            for memory in graph_snapshot.memories
        }

        for memory in graph_snapshot.memories:
            memory_node = f"memory:{memory.memory_id}"
            subject_node = f"entity:{memory.subject_norm}"

            graph.add_node(
                memory_node,
                node_type="memory",
                memory_id=str(memory.memory_id),
                canonical_key=memory.canonical_key,
                subject_norm=memory.subject_norm,
                predicate_norm=memory.predicate_norm,
                context=memory.context,
            )

            if subject_node not in graph:
                graph.add_node(
                    subject_node,
                    node_type="entity",
                    label=memory.subject_norm,
                )

            graph.add_edge(
                subject_node,
                memory_node,
                relation="HAS_MEMORY",
                predicate_norm=memory.predicate_norm,
            )

        # 2. Groups and memberships.
        for group in graph_snapshot.groups:
            group_node = f"group:{group.group_id}"
            memory_node = f"memory:{group.memory_id}"

            if group_node not in graph:
                graph.add_node(
                    group_node,
                    node_type="group",
                    group_id=str(group.group_id),
                    name=group.name,
                    group_type=group.group_type,
                    description=group.description,
                )

            if memory_node in graph:
                graph.add_edge(
                    memory_node,
                    group_node,
                    relation="IN_GROUP",
                    group_name=group.name,
                )

        # 3. Eligible versions and their relationships.
        visible_versions, warnings = _select_eligible_versions(
            graph_snapshot.versions,
            include_historical=include_historical,
            as_of=as_of,
        )

        with self._lock:
            self._last_integrity_warnings = list(warnings)

        for version in visible_versions.values():
            memory_node = f"memory:{version.memory_id}"
            version_node = f"version:{version.version_id}"
            evidence_count = evidence_counts.get(version.version_id, 0)

            graph.add_node(
                version_node,
                node_type="version",
                version_id=str(version.version_id),
                memory_id=str(version.memory_id),
                version_number=version.version_number,
                subject=version.subject,
                predicate=version.predicate,
                value=version.value,
                value_norm=version.value_norm,
                context=version.context,
                valid_from=version.valid_from,
                valid_to=version.valid_to,
                recorded_at=version.recorded_at,
                confidence=version.confidence,
                status=version.status.value,
                evidence_count=evidence_count,
                supersedes_version_id=(
                    str(version.supersedes_version_id)
                    if version.supersedes_version_id
                    else None
                ),
                decision_reason=version.decision_reason,
                provenance=evidence_by_version.get(version.version_id, []),
            )

            if memory_node in graph:
                graph.add_edge(
                    memory_node,
                    version_node,
                    relation="HAS_VERSION",
                    version_number=version.version_number,
                    status=version.status.value,
                )

            memory_metadata = memory_lookup.get(version.memory_id)

            if memory_metadata is not None and version.value_norm:
                subject_node = f"entity:{memory_metadata.subject_norm}"
                value_node = f"entity:{_normalize_entity_key(version.value_norm)}"

                if value_node not in graph:
                    graph.add_node(
                        value_node,
                        node_type="entity",
                        label=version.value_norm,
                    )

                graph.add_edge(
                    subject_node,
                    value_node,
                    relation="RELATES_TO",
                    predicate=version.predicate,
                    predicate_norm=memory_metadata.predicate_norm,
                    memory_id=str(version.memory_id),
                    version_id=str(version.version_id),
                    status=version.status.value,
                )

                if memory_node in graph:
                    graph.add_edge(
                        memory_node,
                        value_node,
                        relation="HAS_VALUE_ENTITY",
                        status=version.status.value,
                    )

        # 4. Chronological version transition edges (older -> newer).
        for version_id, version in visible_versions.items():
            superseded_id = version.supersedes_version_id

            if (
                superseded_id
                and superseded_id in visible_versions
                and visible_versions[superseded_id].memory_id == version.memory_id
            ):
                graph.add_edge(
                    f"version:{superseded_id}",
                    f"version:{version_id}",
                    relation="SUPERSEDED_BY",
                    memory_id=str(version.memory_id),
                    from_version=visible_versions[superseded_id].version_number,
                    to_version=version.version_number,
                )

        # 5. Provenance edges.
        for index, evidence in enumerate(graph_snapshot.evidence):
            if evidence.version_id not in visible_versions:
                continue

            source_node = f"source:{evidence.source_id}"

            if source_node not in graph:
                graph.add_node(
                    source_node,
                    node_type="source",
                    source_id=str(evidence.source_id),
                    source_type=evidence.source_type,
                    source_label=evidence.source_label,
                    reliability_weight=evidence.reliability_weight,
                )

            edge_key = (
                str(evidence.evidence_id)
                if evidence.evidence_id
                else f"{evidence.source_id}:{index}"
            )

            graph.add_edge(
                source_node,
                f"version:{evidence.version_id}",
                key=edge_key,
                relation="SUPPORTS",
                evidence_id=edge_key,
                excerpt=evidence.excerpt,
                support_strength=evidence.support_strength,
            )

        # Store both graph and its integrity warnings together.
        if snapshot is None and as_of is None:
            with self._lock:
                self._cached_graphs[include_historical] = graph
                self._cached_warnings[include_historical] = list(warnings)

        return graph

    def _version_node_to_item(
        self,
        graph: nx.MultiDiGraph,
        version_node: str,
        similarity: float = 0.0,
        retrieval_source: str = "graph",
    ) -> RetrievedMemoryItem:
        attributes = graph.nodes[version_node]

        return RetrievedMemoryItem(
            memory_id=UUID(attributes["memory_id"]),
            version_id=UUID(attributes["version_id"]),
            version_number=attributes["version_number"],
            status=VersionStatus(attributes["status"]),
            subject=attributes["subject"],
            predicate=attributes["predicate"],
            value=attributes["value"],
            context=attributes.get("context", {}),
            valid_from=attributes.get("valid_from"),
            valid_to=attributes.get("valid_to"),
            recorded_at=attributes["recorded_at"],
            confidence=attributes["confidence"],
            similarity=similarity,
            evidence_count=attributes.get("evidence_count", 0),
            retrieval_source=retrieval_source,
            supersedes_version_id=(
                UUID(attributes["supersedes_version_id"])
                if attributes.get("supersedes_version_id")
                else None
            ),
            decision_reason=attributes.get("decision_reason", ""),
        )

    def _visible_versions_for_memory(
        self,
        graph: nx.MultiDiGraph,
        memory_node: str,
    ) -> list[str]:
        if memory_node not in graph:
            return []

        version_nodes = [
            target
            for _, target, data in graph.out_edges(memory_node, data=True)
            if data.get("relation") == "HAS_VERSION"
        ]

        version_nodes.sort(
            key=lambda node: graph.nodes[node]["version_number"],
            reverse=True,
        )

        return version_nodes

    def traverse_entity(
        self,
        subject_norm: str,
        max_hops: int = 2,
        include_historical: bool = False,
        as_of: datetime | None = None,
    ) -> list[RetrievedMemoryItem]:
        """Traverse entity relationships up to a bounded number of hops."""
        clamped_hops = max(0, min(3, max_hops))
        graph = self.build_graph(
            include_historical=include_historical,
            as_of=as_of,
        )

        normalized_subject = _normalize_entity_key(subject_norm)
        start_node = f"entity:{normalized_subject}"

        if start_node not in graph:
            return []

        visited_entities: set[str] = {start_node}
        queue: deque[tuple[str, int]] = deque([(start_node, 0)])
        discovered_memories: set[str] = set()

        while queue and len(visited_entities) < self._max_visited_nodes:
            entity_node, depth = queue.popleft()

            for _, neighbor, data in graph.out_edges(entity_node, data=True):
                relation = data.get("relation")

                if relation == "HAS_MEMORY":
                    discovered_memories.add(neighbor)

                elif (
                    relation == "RELATES_TO"
                    and depth < clamped_hops
                    and neighbor not in visited_entities
                ):
                    visited_entities.add(neighbor)
                    queue.append((neighbor, depth + 1))

        items: list[RetrievedMemoryItem] = []

        for memory_node in discovered_memories:
            for version_node in self._visible_versions_for_memory(
                graph,
                memory_node,
            ):
                items.append(
                    self._version_node_to_item(
                        graph,
                        version_node,
                        similarity=0.5,
                    )
                )

                if len(items) >= self._max_results:
                    return items

        return items

    def find_connected_memories(
        self,
        seed_memory_ids: list[UUID],
        max_hops: int = 1,
        include_historical: bool = False,
        as_of: datetime | None = None,
    ) -> tuple[list[RetrievedMemoryItem], list[GraphPath]]:
        """Find memories connected through shared entities, values, or groups."""
        if not seed_memory_ids:
            return [], []

        clamped_hops = max(1, min(3, max_hops))

        graph = self.build_graph(
            include_historical=include_historical,
            as_of=as_of,
        )

        seed_nodes = {
            f"memory:{memory_id}"
            for memory_id in seed_memory_ids
            if f"memory:{memory_id}" in graph
        }

        if not seed_nodes:
            return [], []

        allowed_relations = {
            "HAS_MEMORY",
            "HAS_VALUE_ENTITY",
            "IN_GROUP",
            "RELATES_TO",
        }

        max_node_steps = clamped_hops * 3        
        visited: set[str] = set(seed_nodes)

        queue: deque[tuple[str, int, list[str], list[str]]] = deque(
            (seed, 0, [seed], [])
            for seed in seed_nodes
        )

        discovered_paths: dict[UUID, GraphPath] = {}

        while (
            queue
            and len(visited) < self._max_visited_nodes
            and len(discovered_paths) < self._max_results
        ):
            current, depth, node_path, relation_path = queue.popleft()

            if depth >= max_node_steps:
                continue

            neighbors: list[tuple[str, str]] = []

            for _, target, data in graph.out_edges(current, data=True):
                relation = data.get("relation")

                if relation in allowed_relations:
                    neighbors.append((target, relation))

            for source, _, data in graph.in_edges(current, data=True):
                relation = data.get("relation")

                if relation in allowed_relations:
                    neighbors.append((source, f"<-{relation}"))

            for neighbor, relation in neighbors:
                if neighbor in visited:
                    continue

                visited.add(neighbor)

                new_nodes = [*node_path, neighbor]
                new_relations = [*relation_path, relation]

                if neighbor.startswith("memory:") and neighbor not in seed_nodes:
                    target_memory_id = UUID(
                        graph.nodes[neighbor]["memory_id"]
                    )

                    if target_memory_id not in discovered_paths:
                        discovered_paths[target_memory_id] = GraphPath(
                            target_memory_id=target_memory_id,
                            relations=new_relations,
                            node_path=new_nodes,
                            description=" -> ".join(new_nodes),
                        )

                queue.append(
                    (
                        neighbor,
                        depth + 1,
                        new_nodes,
                        new_relations,
                    )
                )

        items: list[RetrievedMemoryItem] = []

        for target_memory_id in discovered_paths:
            memory_node = f"memory:{target_memory_id}"

            for version_node in self._visible_versions_for_memory(
                graph,
                memory_node,
            ):
                items.append(
                    self._version_node_to_item(
                        graph,
                        version_node,
                        similarity=0.0,
                    )
                )

                if len(items) >= self._max_results:
                    return items, list(discovered_paths.values())

        return items, list(discovered_paths.values())

    def get_contextual_group_memories(
        self,
        memory_id: UUID,
        include_historical: bool = False,
        as_of: datetime | None = None,
    ) -> list[RetrievedMemoryItem]:
        """Return memories sharing a contextual group with the given memory."""
        graph = self.build_graph(
            include_historical=include_historical,
            as_of=as_of,
        )

        memory_node = f"memory:{memory_id}"

        if memory_node not in graph:
            return []

        group_nodes = [
            target
            for _, target, data in graph.out_edges(memory_node, data=True)
            if data.get("relation") == "IN_GROUP"
        ]

        related_memory_nodes: set[str] = set()

        for group_node in group_nodes:
            for source, _, data in graph.in_edges(group_node, data=True):
                if (
                    data.get("relation") == "IN_GROUP"
                    and source != memory_node
                ):
                    related_memory_nodes.add(source)

        items: list[RetrievedMemoryItem] = []

        for related_memory_node in related_memory_nodes:
            for version_node in self._visible_versions_for_memory(
                graph,
                related_memory_node,
            ):
                items.append(
                    self._version_node_to_item(
                        graph,
                        version_node,
                        similarity=0.5,
                    )
                )

                if len(items) >= self._max_results:
                    return items

        return items

    def trace_version_history(
        self,
        memory_id: UUID,
    ) -> list[dict[str, Any]]:
        """Trace SUPERSEDES edges from the newest version back to v1."""
        graph = self.build_graph(include_historical=True)
        version_nodes = self._visible_versions_for_memory(
            graph,
            f"memory:{memory_id}",
        )

        if not version_nodes:
            return []

        chain: list[dict[str, Any]] = []
        seen: set[str] = set()
        current: str | None = version_nodes[0]

        while current is not None and current not in seen:
            seen.add(current)
            attributes = graph.nodes[current]

            chain.append(
                {
                    "version_id": attributes["version_id"],
                    "version_number": attributes["version_number"],
                    "value": attributes["value"],
                    "status": attributes["status"],
                    "valid_from": attributes.get("valid_from"),
                    "valid_to": attributes.get("valid_to"),
                    "recorded_at": attributes["recorded_at"],
                }
            )

            prev_version = next(
                (
                    source
                    for source, _, data in graph.in_edges(current, data=True)
                    if data.get("relation") == "SUPERSEDED_BY"
                ),
                None,
            )

            current = prev_version

        # Include any versions not connected by a valid SUPERSEDES chain.
        for version_node in version_nodes:
            if version_node in seen:
                continue

            attributes = graph.nodes[version_node]

            chain.append(
                {
                    "version_id": attributes["version_id"],
                    "version_number": attributes["version_number"],
                    "value": attributes["value"],
                    "status": attributes["status"],
                    "valid_from": attributes.get("valid_from"),
                    "valid_to": attributes.get("valid_to"),
                    "recorded_at": attributes["recorded_at"],
                }
            )

        return chain

    def trace_provenance(
        self,
        version_id: UUID,
    ) -> list[dict[str, Any]]:
        """Trace incoming SUPPORTS edges from a version to its sources."""
        graph = self.build_graph(include_historical=True)
        version_node = f"version:{version_id}"

        if version_node not in graph:
            return []

        provenance: list[dict[str, Any]] = []

        for source_node, _, data in graph.in_edges(version_node, data=True):
            if data.get("relation") != "SUPPORTS":
                continue

            source_attributes = graph.nodes[source_node]

            provenance.append(
                {
                    "evidence_id": data.get("evidence_id"),
                    "source_id": source_attributes["source_id"],
                    "source_type": source_attributes["source_type"],
                    "source_label": source_attributes["source_label"],
                    "reliability_weight": source_attributes["reliability_weight"],
                    "excerpt": data.get("excerpt", ""),
                    "support_strength": data.get("support_strength", 0.0),
                }
            )

        return provenance


    def inspect_memory_subgraph(
        self,
        memory_id: UUID,
        max_hops: int = 1,
        include_historical: bool = False,
        as_of: datetime | None = None,
    ) -> GraphSubgraphResponse:
        """Return connected memories, paths, history, provenance, and warnings."""
        connected, paths = self.find_connected_memories(
            [memory_id],
            max_hops=max_hops,
            include_historical=include_historical,
            as_of=as_of,
        )

        # Capture warnings immediately. The history and provenance methods
        # build their own historical graph and must not overwrite this result.
        warnings = self.last_integrity_warnings

        version_chain = self.trace_version_history(memory_id)

        provenance: list[dict[str, Any]] = []

        if version_chain:
            latest_version_id = UUID(version_chain[0]["version_id"])
            provenance = self.trace_provenance(latest_version_id)

        return GraphSubgraphResponse(
            root_id=str(memory_id),
            include_historical=include_historical,
            as_of=as_of,
            connected_memories=connected,
            paths=paths,
            provenance=provenance,
            version_chain=version_chain,
            integrity_warnings=warnings,
        )

    @staticmethod
    def _serialize_metadata(raw: dict[str, Any]) -> dict[str, Any]:
        serialized: dict[str, Any] = {}
        for k, v in raw.items():
            if isinstance(v, datetime):
                serialized[k] = v.isoformat()
            elif isinstance(v, UUID):
                serialized[k] = str(v)
            else:
                serialized[k] = v
        return serialized

    @staticmethod
    def _node_label(node_id: str, attrs: dict[str, Any]) -> str:
        node_type = attrs.get("node_type", "")
        if node_type == "entity":
            return str(attrs.get("label") or node_id)
        if node_type == "memory":
            return f"{attrs.get('subject_norm', '')}.{attrs.get('predicate_norm', '')}".strip(".") or node_id
        if node_type == "version":
            base = f"v{attrs.get('version_number', '?')}: {attrs.get('value', '')}"
            return f"{base} [current]" if attrs.get("status") == "current" else base
        if node_type == "group":
            return str(attrs.get("name") or node_id)
        if node_type == "source":
            return str(attrs.get("source_label") or node_id)
        return node_id

    def export_graph(
        self,
        include_historical: bool = False,
        as_of: datetime | None = None,
        refresh: bool = False,
    ) -> FullGraphResponse:
        """Export the derived NetworkX graph into a JSON-serializable response."""
        if refresh:
            self.invalidate_cache()

        graph = self.build_graph(include_historical=include_historical, as_of=as_of)
        warnings = self.last_integrity_warnings

        nodes: list[GraphNodeRecord] = []
        node_counts: dict[str, int] = {}
        for node_id, attrs in graph.nodes(data=True):
            node_type = str(attrs.get("node_type", "unknown"))
            node_counts[node_type] = node_counts.get(node_type, 0) + 1
            meta = self._serialize_metadata(
                {k: v for k, v in attrs.items() if k != "node_type"}
            )
            nodes.append(
                GraphNodeRecord(
                    id=str(node_id),
                    node_type=node_type,
                    label=self._node_label(str(node_id), attrs),
                    metadata=meta,
                )
            )

        edges: list[GraphEdgeRecord] = []
        edge_counts: dict[str, int] = {}
        for idx, (src, tgt, key, data) in enumerate(graph.edges(keys=True, data=True)):
            relation = str(data.get("relation", "RELATED_TO"))
            edge_counts[relation] = edge_counts.get(relation, 0) + 1
            edge_label = str(data.get("predicate") or relation)
            meta = self._serialize_metadata(
                {k: v for k, v in data.items() if k != "relation"}
            )
            edges.append(
                GraphEdgeRecord(
                    id=f"{src}->{tgt}:{relation}:{key}:{idx}",
                    source=str(src),
                    target=str(tgt),
                    relation=relation,
                    label=edge_label,
                    metadata=meta,
                )
            )

        return FullGraphResponse(
            nodes=nodes,
            edges=edges,
            stats=GraphStats(
                node_count=len(nodes),
                edge_count=len(edges),
                node_counts_by_type=node_counts,
                edge_counts_by_relation=edge_counts,
            ),
            include_historical=include_historical,
            as_of=as_of,
            integrity_warnings=warnings,
        )
