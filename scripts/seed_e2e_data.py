"""Idempotent E2E dummy data seeder for MemoryMesh (MEMORYMESH_E2E_TEST_2026).

Ingests ~40 synthetic statements through MemoryPipeline.ingest() so every memory,
version, evidence, group, observation, and pgvector embedding is created by the
real application pipeline.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import configure_logging, get_settings
from app.core.embedder import LocalEmbedder
from app.core.extractor import GroqExtractor
from app.core.graph_engine import MemoryGraphEngine
from app.core.pipeline import MemoryPipeline
from app.db.connection import DatabaseManager
from app.db.repository import MemoryRepository
from app.schemas.memory import IngestRequest

TEST_NAMESPACE = "MEMORYMESH_E2E_TEST_2026"

# 40 synthetic statements covering all required categories & conflict scenarios
SEED_STATEMENTS: list[dict] = [
    # 1. Personal & Education (fictional profiles)
    {"id": "01", "text": "Elena Vance lives in Seattle.", "type": "user_input", "rel": 0.85},
    {"id": "02", "text": "Elena Vance earned a PhD in Computer Science from MIT in 2022.", "type": "document", "rel": 0.90},
    {"id": "03", "text": "Marcus Chen is a Staff Distributed Systems Engineer based in Toronto.", "type": "user_input", "rel": 0.85},
    {"id": "04", "text": "Marcus Chen graduated from University of Waterloo with a BSc in Software Engineering.", "type": "document", "rel": 0.90},
    {"id": "05", "text": "Priya Nair speaks English, Tamil, and German.", "type": "user_input", "rel": 0.85},
    {"id": "06", "text": "Priya Nair holds an MSc in Data Science from ETH Zurich.", "type": "document", "rel": 0.90},

    # 2. Technical Knowledge & Programming Preferences
    {"id": "07", "text": "Elena Vance prefers Python for rapid backend prototyping.", "type": "user_input", "rel": 0.85},
    {"id": "08", "text": "Elena Vance uses Rust for high-throughput networking services.", "type": "user_input", "rel": 0.85},
    {"id": "09", "text": "Marcus Chen prefers Go for microservice orchestration.", "type": "user_input", "rel": 0.85},
    {"id": "10", "text": "Priya Nair uses PyTorch for embedding model fine-tuning.", "type": "user_input", "rel": 0.85},
    {"id": "11", "text": "FastAPI uses Pydantic for request and response schema validation.", "type": "document", "rel": 0.92},
    {"id": "12", "text": "pgvector supports HNSW indexes for approximate nearest neighbor search.", "type": "document", "rel": 0.92},
    {"id": "13", "text": "NetworkX is an in-memory Python library for graph traversal.", "type": "document", "rel": 0.92},
    {"id": "14", "text": "PostgreSQL supports partial unique indexes for enforcing single active row constraints.", "type": "document", "rel": 0.92},

    # 3. Projects & Multi-Hop Entity Relationships
    {"id": "15", "text": "Elena Vance leads Project Helios.", "type": "document", "rel": 0.90},
    {"id": "16", "text": "Project Helios depends on Auth Gateway.", "type": "document", "rel": 0.90},
    {"id": "17", "text": "Auth Gateway uses Redis Cluster for session caching.", "type": "document", "rel": 0.90},
    {"id": "18", "text": "Redis Cluster runs on AWS ElastiCache.", "type": "document", "rel": 0.90},
    {"id": "19", "text": "Marcus Chen leads Project Nova.", "type": "document", "rel": 0.90},
    {"id": "20", "text": "Project Nova uses Vector Engine for semantic search.", "type": "document", "rel": 0.90},
    {"id": "21", "text": "Vector Engine is backed by pgvector.", "type": "document", "rel": 0.90},
    {"id": "22", "text": "Priya Nair collaborates on Project Nova.", "type": "document", "rel": 0.90},

    # 4. Contextual Coexistence (same subject+predicate, distinct contexts)
    {"id": "23", "text": "In production, Project Helios uses PostgreSQL as its primary database.", "type": "document", "rel": 0.92},
    {"id": "24", "text": "In local development, Project Helios uses SQLite as its primary database.", "type": "document", "rel": 0.90},
    {"id": "25", "text": "In staging, Auth Gateway uses a single-node Redis instance for session caching.", "type": "document", "rel": 0.90},
    {"id": "26", "text": "For European customers, Project Nova deploys to Frankfurt.", "type": "document", "rel": 0.90},

    # 5. Paraphrased Duplicates & Multi-Source Provenance
    {"id": "27", "text": "Elena Vance currently resides in Seattle.", "type": "agent_observation", "rel": 0.80},
    {"id": "28", "text": "Confirmed in architecture review: Project Helios depends on Auth Gateway.", "type": "document", "rel": 0.95},
    {"id": "29", "text": "Elena Vance is the lead of Project Helios.", "type": "api_event", "rel": 0.88},

    # 6. Genuine Updates & Multi-Version Chains (v1 -> v2 -> v3)
    {"id": "30", "text": "Project Helios uses Python 3.11 as its runtime.", "type": "document", "rel": 0.90},
    {"id": "31", "text": "As of January 2026, Project Helios upgraded its runtime to Python 3.12.", "type": "document", "rel": 0.92},
    {"id": "32", "text": "As of October 2026, Project Helios migrated its runtime to Python 3.13.", "type": "document", "rel": 0.95},
    {"id": "33", "text": "As of September 2026, Elena Vance moved to Zurich.", "type": "user_input", "rel": 0.90},
    {"id": "34", "text": "In 2026, Project Nova switched its vector backend from pgvector to Qdrant? No, Project Nova now uses Supabase pgvector v0.8.", "type": "document", "rel": 0.92},

    # 7. Contradictions & Uncertain Observations (Conflict Lab)
    {"id": "35", "text": "Someone mentioned Elena Vance lives in Berlin.", "type": "user_input", "rel": 0.65},
    {"id": "36", "text": "Unverified rumor: Project Helios might have switched to MongoDB in production.", "type": "agent_observation", "rel": 0.45},
    {"id": "37", "text": "I heard Marcus Chen possibly moved to Austin.", "type": "user_input", "rel": 0.50},
    {"id": "38", "text": "Auth Gateway uses Memcached for session caching.", "type": "user_input", "rel": 0.70},
]


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    db = DatabaseManager(settings.database_url)
    db.open()
    db.run_migration()

    embedder = LocalEmbedder(settings.embedding_model)
    embedder.warmup()
    extractor = GroqExtractor(settings)
    repo = MemoryRepository(db)
    graph_engine = MemoryGraphEngine(repo)
    pipeline = MemoryPipeline(
        repo=repo,
        extractor=extractor,
        embedder=embedder,
        settings=settings,
        graph_engine=graph_engine,
    )

    ingested = 0
    skipped = 0
    failures = 0
    latencies: list[float] = []

    try:
        for item in SEED_STATEMENTS:
            label = f"{TEST_NAMESPACE}:{item['id']}"
            with db.connection() as conn:
                existing = conn.execute(
                    "SELECT id FROM sources WHERE source_label = %s",
                    (label,),
                ).fetchone()
            if existing is not None:
                skipped += 1
                continue

            t0 = time.perf_counter()
            try:
                res = pipeline.ingest(
                    IngestRequest(
                        text=item["text"],
                        source_type=item["type"],
                        source_label=label,
                        reliability_weight=item["rel"],
                        metadata={
                            "test_namespace": TEST_NAMESPACE,
                            "seed_id": item["id"],
                        },
                    )
                )
                dt = time.perf_counter() - t0
                latencies.append(dt)
                ingested += 1
                outcomes = [r.outcome.value for r in res.results]
                print(f"[{item['id']}] {dt:.2f}s -> {outcomes} | {item['text'][:55]}")
            except Exception as exc:
                failures += 1
                print(f"[{item['id']}] FAILED: {exc}")
            time.sleep(0.25)

        print("\n=== SEED SUMMARY ===")
        print(f"Ingested: {ingested} | Skipped (already present): {skipped} | Failures: {failures}")
        if latencies:
            print(
                f"Ingestion latency: avg={sum(latencies)/len(latencies):.2f}s, "
                f"min={min(latencies):.2f}s, max={max(latencies):.2f}s"
            )
    finally:
        db.close()


if __name__ == "__main__":
    main()
