# MemoryMesh: Conflict-Aware Long-Term AI Memory

**A deterministic, versioned, and graph-assisted long-term memory engine for AI applications and agents.**

MemoryMesh transforms unstructured natural-language statements into normalized atomic claims, detects duplicates, genuine temporal updates, contextual variants, and contradictions, persists immutable versioned records in Supabase PostgreSQL + `pgvector`, and serves evidence-backed, graph-expanded retrieval through FastAPI and an interactive Streamlit dashboard.

---

## 1. Project Overview

Long-term memory in LLM applications often breaks down when facts evolve over time, apply only to specific environments, or contradict earlier statements. Naive vector stores append duplicate chunks or overwrite old facts silently without provenance, leaving agents unable to distinguish between a bug fix, a migration, a context-specific rule, and an outright contradiction.

MemoryMesh solves this by separating **language interpretation** (Groq-hosted LLM extraction and grounded synthesis) from **deterministic memory resolution** (Python normalization, similarity scoring, temporal ordering, and PostgreSQL ACID transactions) and **relational graph traversal** (NetworkX derived from PostgreSQL).

---

## 2. Problem Statement

Conventional AI memory pipelines suffer from four core failure modes:

1. **Silent Overwrites & Lost History:** Updating a fact (e.g., migrating from Python to Java to Node.js) destroys previous state instead of maintaining an auditable timeline (`valid_from` / `valid_to` and `supersedes_version_id`).
2. **False Contradictions Across Contexts:** Storing `"Project Helios uses PostgreSQL 16"` in `production` and `"Project Helios uses SQLite"` in `local_development` triggers false conflicts when context is ignored.
3. **Unchecked Contradictions:** Accepting conflicting claims without confidence thresholds or human/agent review corrupts downstream answers.
4. **Opaque Retrieval:** Standard RAG returns flat text snippets without version lineage, supporting source evidence, or entity-to-entity relationship paths.

---

## 3. Our Solution

MemoryMesh introduces a layered, conflict-aware memory architecture:

- **PostgreSQL + `pgvector` as Single Source of Truth:** All logical memories, immutable versions, sources, evidence links, observations, and groupings live in relational tables with `vector(384)` HNSW indexing.
- **Deterministic Conflict & Temporal Resolver:** Classifies every incoming claim into `accepted_new`, `duplicate`, `updated`, `contextual_coexistence`, `conflict_pending_review`, or `uncertain_pending_review` using explicit rules (`app/core/resolver.py`).
- **Context-Aware Identity:** Logical memories are keyed by `(subject_norm, predicate_norm, context_hash)` so different scopes (such as `production` vs. `local_development`) coexist cleanly.
- **Derived NetworkX Knowledge Graph:** Builds an in-memory multi-directed graph (`nx.MultiDiGraph`) from PostgreSQL to support multi-hop entity traversal, version lineage (`V1 → V2 → V3`), and provenance inspection.
- **Real-Time Observable Retrieval:** Streams live Server-Sent Events (`POST /api/retrieve/stream`) so the dashboard can visualize query embedding, vector search, graph expansion, and grounded answer synthesis as they happen.

---

## 4. Key Features

- **Memory Graph:** Interactive NetworkX-backed knowledge graph with version lineage chains (`supersedes_version_id`), entity relationships, provenance links, and real-time retrieval subgraph visualization.
- **Contradiction Detection:** Flags conflicting values for the same `(subject, predicate, context)` when no valid update/transition cue or newer effective date is present, queuing them in the Conflict Resolution lab without mutating active memory.
- **Temporal Reasoning:** Tracks half-open real-world validity intervals (`valid_from`, `valid_to`), supports point-in-time queries (`as_of`), prevents older or ended facts from overwriting newer active versions, and preserves full historical chains (`include_historical=True`).
- **Provenance Tracking:** Links every `memory_version` to its `sources` through `version_evidence` with `support_strength` and `excerpt`, attaching new evidence to existing versions on duplicate observations rather than duplicating facts.
- **Context-Aware Retrieval:** Combines `pgvector` cosine similarity search (`<=>`) with configurable multi-hop NetworkX graph expansion (`graph_hops` 1–3) and strict grounded LLM synthesis.
- **Conflict Resolution:** Provides `/api/observations` and `/api/observations/{observation_id}/resolve` (`reject`, `accept_as_update`, `accept_as_new`) to resolve pending conflicts or uncertain claims atomically.

---

## 5. System Architecture

```mermaid
flowchart LR
    User["User / Client"] --> UI["Streamlit Dashboard<br/>(frontend/dashboard.py)"]
    UI -->|"HTTP JSON / SSE"| API["FastAPI Backend<br/>(app/main.py, app/api/*)"]

    subgraph Core["Memory Processing Engine (app/core/*)"]
        direction TB
        Extract["Information Extraction<br/>GroqExtractor (openai/gpt-oss-120b)"]
        Norm["Canonical Normalization<br/>(normalizer.py)"]
        Embed["Embedding Generation<br/>LocalEmbedder (all-MiniLM-L6-v2, 384-d, CPU)"]
        Comp["Candidate Lookup<br/>(comparator.py)"]
        Resolve["Conflict & Temporal Resolution<br/>(resolver.py)"]
        Extract --> Norm --> Embed --> Comp --> Resolve
    end

    API -->|"POST /api/ingest"| Extract
    Resolve -->|"ACID Transaction"| DB[("Supabase PostgreSQL<br/>+ pgvector HNSW")]
    DB -->|"Invalidate & Rebuild Snapshot"| Graph["NetworkX Graph Engine<br/>(nx.MultiDiGraph)"]

    API -->|"POST /api/retrieve & /stream"| Ret["Context-Aware Retriever<br/>(retriever.py)"]
    Ret --> Embed
    Ret -->|"Cosine Search (<=>)"| DB
    Ret -->|"Multi-hop Traversal"| Graph
    Ret -->|"Grounded Synthesis"| Extract
    Ret -->|"Items, Graph Paths & Evidence"| API
    API --> UI
```

---

## 6. Technology Stack

| Component | Technology | Verified Role in MemoryMesh |
|---|---|---|
| **Language** | Python (`3.13.15` verified) | Core engine, API, dashboard, and benchmark suite |
| **Backend API** | FastAPI (`>=0.115.0`) + Uvicorn | REST endpoints, lifespan initialization, SSE streaming (`app/main.py`, `app/api/*`) |
| **Frontend UI** | Streamlit (`>=1.39.0`) | Pure HTTP dashboard client with Chat/Ingest Manual & API modes, Graph & Conflict views (`frontend/*`) |
| **Database** | Supabase PostgreSQL (`psycopg` + `psycopg-pool`) | ACID storage, partial unique current-version index, advisory locking (`app/db/*`) |
| **Vector Search** | `pgvector` (`>=0.3.6`) | `vector(384)` columns with HNSW `vector_cosine_ops` index and `<=>` cosine distance |
| **Graph Engine** | NetworkX (`>=3.3`) | Derived `MultiDiGraph` for entity relationships, version lineage, and multi-hop expansion (`app/core/graph_engine.py`) |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`) | Local normalized `384`-dimensional embeddings (`app/core/embedder.py`) |
| **LLM Inference** | Groq API (`groq>=0.11.0`, `openai/gpt-oss-120b`) | Structured fact extraction, borderline equivalence tie-breaking, and grounded answer synthesis (`app/core/extractor.py`) |
| **Validation & Config** | Pydantic (`>=2.9.0`), `pydantic-settings`, `python-dotenv` | Request/response schemas (`app/schemas/memory.py`) and `.env` configuration (`app/config.py`) |
| **Testing** | Pytest (`>=8.3.0`) + HTTPX (`>=0.27.2`) | Unit, integration, temporal, graph, SSE streaming, and Streamlit `AppTest` suite (`tests/*`) |

---

## 7. How It Works

1. **Memory Ingestion Workflow (`MemoryPipeline.ingest` in `app/core/pipeline.py`):** Accepts an `IngestRequest`, persists a `sources` provenance record, and processes each extracted claim inside a PostgreSQL transaction with sorted advisory locks to prevent concurrent race conditions.
2. **Information Extraction (`GroqExtractor.extract_facts` in `app/core/extractor.py`):** Prompts Groq (`openai/gpt-oss-120b`, `temperature=0.0`, JSON mode) to decompose natural-language text into atomic `(subject, predicate, value, context, valid_from, valid_to, is_update_claim, uncertainty_markers, confidence)` claims, with an explicit calendar-date fallback parser.
3. **Embedding Generation (`LocalEmbedder.embed_text` in `app/core/embedder.py`):** Normalizes each claim (`normalizer.py`) and generates a unit-normalized `384`-dimensional embedding using `sentence-transformers/all-MiniLM-L6-v2` (`normalize_embeddings=True`).
4. **Conflict Detection & Resolution (`MemoryComparator` & `MemoryResolver`):** Queries exact `canonical_key`, `(subject_norm, predicate_norm)` matches, and `pgvector` semantic candidates (`candidate_similarity_threshold=0.55`). Applies deterministic rules (`low_confidence_threshold=0.80`, `duplicate_similarity_threshold=0.90`, `borderline_similarity_threshold=0.78`) with an optional Groq equivalence tie-breaker for borderline matches.
5. **Memory Versioning (`MemoryRepository` in `app/db/repository.py`):** New facts create `memories` + `v1` in `memory_versions`. Genuine updates mark the prior `current` version as `superseded`, set `valid_to`, and insert a new `current` version linked via `supersedes_version_id`. Duplicate claims attach `version_evidence` without creating redundant versions.
6. **Graph Construction (`MemoryGraphEngine` in `app/core/graph_engine.py`):** Loads the PostgreSQL snapshot into a cached `nx.MultiDiGraph` containing entity, memory, version, source, and group nodes/edges. Cache is invalidated automatically after any mutating transaction commits.
7. **Context-Aware Retrieval (`MemoryRetriever.retrieve` & `retrieve_stream` in `app/core/retriever.py`):** Embeds the query, executes `pgvector` `<=>` similarity search with `current` / `include_historical` / `as_of` temporal filtering, expands across connected memories via NetworkX (`graph_hops` 1–3), and synthesizes an answer strictly from retrieved records.

---

## 8. Database Architecture

Defined in [`db/migrations/001_init.sql`](db/migrations/001_init.sql) and applied automatically on FastAPI startup:

| Table | Purpose | Key Columns & Constraints |
|---|---|---|
| `memories` | Logical memory identity | `id`, `subject_norm`, `predicate_norm`, `context_hash`, `context` (`JSONB`), `canonical_key` (`UNIQUE`) |
| `memory_versions` | Immutable fact versions | `memory_id` (FK), `version_number`, `value`, `valid_from`, `valid_to`, `recorded_at`, `status` (`current`/`superseded`/`retracted`), `embedding vector(384)`, `supersedes_version_id`, partial unique index `uq_memory_single_current_version` (`WHERE status = 'current'`) |
| `sources` | Provenance origin records | `id`, `source_type`, `source_label`, `raw_input`, `reliability_weight`, `metadata` (`JSONB`) |
| `version_evidence` | Many-to-many evidence links | `version_id` (FK), `source_id` (FK), `excerpt`, `support_strength` |
| `observations` | Audit log & Conflict Lab queue | `source_id` (FK), `raw_statement`, `extraction_confidence`, `embedding vector(384)`, `outcome`, `target_memory_id`, `target_version_id`, `explanation`, `comparison_details`, `reviewed_at` |
| `memory_groups` | Thematic groupings | `id`, `name` (`UNIQUE`), `group_type`, `description`, `metadata` |
| `memory_group_items` | Group membership | `(group_id, memory_id)` composite PK |

**Vector Index & Distance Operator (verified in `db/migrations/001_init.sql` and live Supabase `pg_indexes`):**
- Index: `CREATE INDEX idx_memory_versions_embedding ON memory_versions USING hnsw (embedding vector_cosine_ops);`
- Operator: `<=>` (cosine distance), ordered `ORDER BY mv.embedding <=> %s::vector ASC`, projected as `1 - (mv.embedding <=> %s::vector) AS similarity`.

---

## 9. Project Structure

```text
SNH_Memory_Mesh/
├── app/
│   ├── api/
│   │   ├── deps.py                  # FastAPI dependency providers
│   │   ├── routes_conflicts.py      # /api/observations & resolution endpoints
│   │   ├── routes_ingest.py         # POST /api/ingest
│   │   ├── routes_memories.py       # /api/memories, /api/groups, /api/graph
│   │   └── routes_retrieve.py       # POST /api/retrieve & /api/retrieve/stream (SSE)
│   ├── core/
│   │   ├── comparator.py            # Candidate matching & similarity thresholds
│   │   ├── embedder.py              # Local SentenceTransformer (all-MiniLM-L6-v2)
│   │   ├── extractor.py             # Groq LLM extraction, tie-breaker, synthesis
│   │   ├── graph_engine.py          # NetworkX MultiDiGraph & lineage export
│   │   ├── normalizer.py            # Canonical key & context hashing
│   │   ├── pipeline.py              # End-to-end ingestion & review resolution
│   │   ├── resolver.py              # Deterministic conflict & temporal rules
│   │   └── retriever.py             # Semantic + graph + SSE retrieval service
│   ├── db/
│   │   ├── connection.py            # psycopg ConnectionPool & pgvector registration
│   │   └── repository.py            # SQL queries, advisory locks, vector search
│   ├── schemas/
│   │   └── memory.py                # Pydantic v2 request/response/domain models
│   ├── config.py                    # pydantic-settings configuration
│   └── main.py                      # FastAPI app factory & lifespan
├── benchmarks/
│   ├── run_benchmarks.py            # End-to-end & isolated Scenario C runner
│   └── telemetry.py                 # Groq token tracker, latency stats, resource sampler
├── benchmark_results/               # Timestamped benchmark outputs & latest pointer
├── db/migrations/001_init.sql       # Idempotent PostgreSQL + pgvector schema
├── frontend/
│   ├── api_client.py                # HTTP & SSE client for FastAPI
│   ├── api_docs_view.py             # API mode schema docs, cURL/Python snippets & tester
│   ├── dashboard.py                 # Streamlit multi-page application
│   ├── graph_view.py                # Knowledge graph HTML/vis.js renderer
│   ├── retrieval_graph.py           # Real-time retrieval subgraph builder & renderer
│   └── styles.py                    # Dark SaaS theme tokens & CSS
├── scripts/
│   └── seed_e2e_data.py             # Sample end-to-end dataset seeder
├── tests/                           # Pytest suite (48 tests)
├── README.md
└── requirements.txt
```

---

## 10. Installation and Setup

### Prerequisites
- Python 3.11+ (verified on Python `3.13.15`)
- A Supabase (or PostgreSQL 15+) database with the `vector` (`pgvector`) and `pgcrypto` extensions enabled
- A Groq API key

### Setup Steps

1. **Clone the repository:**
   ```powershell
   git clone <your-repository-url>
   cd SNH_Memory_Mesh
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Create a `.env` file in the project root with your credentials (see `app/config.py`):
   ```env
   DATABASE_URL=postgresql://<user>:<password>@<host>:<port>/<db>?sslmode=require
   GROQ_API_KEY=<your-groq-api-key>
   GROQ_MODEL=openai/gpt-oss-120b
   EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
   API_BASE_URL=http://127.0.0.1:8000
   LOG_LEVEL=INFO
   ```

5. **Database setup:**
   `db/migrations/001_init.sql` runs automatically during FastAPI startup (`_lifespan` in `app/main.py`). Ensure your PostgreSQL user has permission to run `CREATE EXTENSION IF NOT EXISTS vector;` and `CREATE TABLE IF NOT EXISTS ...`.

---

## 11. Running the Application

1. **Start the FastAPI backend** (terminal 1):
   ```powershell
   .\.venv\Scripts\uvicorn.exe app.main:app --reload
   ```

2. **Start the Streamlit dashboard** (terminal 2):
   ```powershell
   .\.venv\Scripts\streamlit.exe run frontend/dashboard.py
   ```

---

## 12. API Documentation

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health check (`{"status": "ok"}`) |
| `POST` | `/api/ingest` | Extract facts, embed, resolve conflicts/updates, and persist versions |
| `POST` | `/api/retrieve` | Semantic + temporal + graph-expanded retrieval with optional synthesis |
| `POST` | `/api/retrieve/stream` | Server-Sent Events (`text/event-stream`) streaming live retrieval stages |
| `GET` | `/api/memories` | List current accepted logical memories (`limit`, `subject` filters) |
| `GET` | `/api/memories/{memory_id}/history` | Full chronological version history (`current` + `superseded`) |
| `GET` | `/api/memories/{memory_id}/graph` | NetworkX subgraph, version lineage, and provenance for one memory |
| `GET` | `/api/groups` | List rich memory groupings |
| `GET` | `/api/graph` | Export full derived NetworkX knowledge graph (`include_historical`, `as_of`, `refresh`) |
| `GET` | `/api/observations` | List ingested observations (`outcome` filter, `limit`) |
| `POST` | `/api/observations/{observation_id}/resolve` | Resolve pending conflict/uncertain observation (`reject`, `accept_as_update`, `accept_as_new`) |

### Example: `POST /api/ingest`
```json
{
  "text": "Alex migrated the backend from Java to Node.js on 2025-09-20.",
  "source_type": "user_input",
  "source_label": "api-client",
  "reliability_weight": 0.85,
  "metadata": {}
}
```

### Example: `POST /api/retrieve`
```json
{
  "query": "What programming language does Alex use for backend?",
  "include_historical": false,
  "as_of": null,
  "top_k": 8,
  "synthesize_answer": true,
  "use_graph_expansion": true,
  "graph_hops": 1
}
```

---

## 13. Dashboard Overview

`frontend/dashboard.py` provides seven pages backed strictly by HTTP calls to FastAPI (`frontend/api_client.py`):

- **Dashboard:** System status, memory/observation metrics, and recent activity.
- **Ask Memory:** Workspace with primary **Ask Memory** and **Ingest Knowledge** cards and a compact **Manual / API** segmented control for both workflows—supporting live SSE retrieval with real-time subgraph visualization in Manual mode, and interactive FastAPI schema/cURL/Python/JSON docs + live tester in API mode.
- **Memory Explorer:** Browse active memories, contexts, and version histories.
- **Knowledge Graph:** Interactive network visualization showing entity links and `V1 → V2 → V3` version lineage.
- **Timeline:** Chronological view of temporal validity (`valid_from` / `valid_to`).
- **Conflict Resolution:** Review queue for `conflict_pending_review` and `uncertain_pending_review` observations.
- **Settings:** Runtime configuration and backend connectivity diagnostics.

---

## 14. Testing and Validation

Run the full Pytest suite:
```powershell
.\.venv\Scripts\pytest.exe -v
```

**Verified Test Suite Result:** `48 passed in 31.39s` (exit code `0`), covering:
- Temporal linking, 3-version and 4-version chains (`test_alex_timeline.py`, `test_graph_engine.py`)
- Batch chronology & idempotency (`test_batch_chronology.py`)
- Normalization & resolver thresholds (`test_normalizer.py`, `test_resolver_pipeline.py`)
- Temporal & graph-assisted retrieval (`test_retriever.py`, `test_temporal_retrieval.py`)
- FastAPI endpoints & SSE streaming (`test_api.py`, `test_retrieval_stream.py`)
- Streamlit dashboard & graph UI `AppTest` (`test_api_docs_view.py`, `test_frontend_graph.py`)
- Benchmark telemetry & token accounting (`test_benchmark_telemetry.py`)

---

## 15. Benchmarking

The repository includes an isolated benchmark runner (`benchmarks/run_benchmarks.py`) that measures cold-start, warm-up, steady-state latency (`time.perf_counter()`), provider-reported Groq token usage (`GroqUsageTracker`), CPU/RAM/GPU utilization (`ResourceSampler`), and live `pgvector` index configuration.

### Measured Results (`benchmark_results/20261208_142945/`)
Full end-to-end run against Groq Cloud (`openai/gpt-oss-120b`) and Supabase PostgreSQL (`all-MiniLM-L6-v2` on `cpu`, `384` dims):

| Scenario | Samples | Mean (ms) | P50 (ms) | P95 (ms, approx) | Outcomes | Groq Total Tokens |
|---|---|---|---|---|---|---|
| **Cold-start** (clean subprocess) | 1 | `11323.491` | — | — | `accepted_new`, 5 items | Separate subprocess |
| **Scenario A — Initial Ingestion** | 9 (`1` DB `OperationalError` on `A_07`) | `22106.73` | `24199.397` | `45625.659` | `9 accepted_new`, `1 error` | `44,939` (`74` calls, incl. warm-up) |
| **Scenario B — Contradictory Ingestion** | 10 | `12548.938` | `10458.09` | `36850.884` | `9 conflict_pending_review`, `1 accepted_new` | `23,608` (`30` calls, incl. warm-up) |
| **Scenario C — Retrieval + Synthesis** | 10 | `17947.356` | `20285.861` | `22454.063` | `9 retrieved`, `1 not_found` | `null` (`10` calls w/ usage; `C_10` hit Groq `429` TPD limit) |

- **System Resources (`860` samples @ `0.5s`):** System CPU mean `11.38%` (max `89.32%`), System RAM used mean `12.45 GB / 15.42 GB`, GPU (`NVIDIA GeForce RTX 3050 Laptop GPU`) utilization `0.07%` mean (embeddings ran on CPU; Groq inference ran remotely).
- **Isolated Scenario C Runs (`--scenario c --reps 10`):** Run `20261208_145101` verified `C_warmup` (`2883.1 ms`, `2,846` tokens) and process RSS (`580.38 MiB` mean, `582.71 MiB` peak) before aborting cleanly on `C_01` due to Groq's 200,000 TPD daily token quota (`HTTP 429`).

To re-run benchmarks:
```powershell
.\.venv\Scripts\python.exe benchmarks/run_benchmarks.py
# Or isolated Scenario C only:
.\.venv\Scripts\python.exe benchmarks/run_benchmarks.py --scenario c --reps 10
```

---

## 16. Demonstration Workflow

In **Ask Memory → Ingest Knowledge (Manual)** or via `POST /api/ingest`, test all five core behaviors in sequence:

1. **Initial Fact:** `"Alex used Python for backend development from March 15, 2025."` → `accepted_new` (`v1`).
2. **Duplicate Observation:** Re-submit the same statement → `duplicate` (attaches provenance to `v1` without creating `v2`).
3. **Genuine Temporal Update:** `"Alex migrated the backend from Python to Java on June 20, 2025."` → `updated` (`v1` superseded with `valid_to=2025-06-20`, `v2` becomes `current`).
4. **Contextual Coexistence:** `"Alex uses TypeScript for frontend development."` → `contextual_coexistence` (distinct `context_hash` preserves both backend and frontend facts).
5. **Contradiction & Retrieval:** Submit `"Alex uses Ruby for backend development."` (no transition cue) → `conflict_pending_review`. Query `"What programming language does Alex use for backend?"` in **Ask Memory (Chat)** to inspect the grounded answer, evidence cards, and live retrieval subgraph, then resolve the pending conflict in **Conflict Resolution**.

---

## 17. Security and Configuration

- Secrets (`DATABASE_URL`, `GROQ_API_KEY`) are loaded solely on the backend via `pydantic-settings` from `.env` (`app/config.py`) and never exposed to the Streamlit frontend.
- Ensure `.env` is excluded from version control (`.gitignore`) and never commit API keys or database connection strings.
- All benchmark outputs sanitize inputs and omit credentials.

---

## 18. Current Limitations

- **External API Quota & Latency:** Fact extraction and answer synthesis depend on Groq Cloud (`openai/gpt-oss-120b`) rate/daily token limits (e.g., 200,000 TPD on the tested tier) and remote network latency.
- **CPU Embeddings in Default Environment:** With a CPU-only `torch` build (`2.15.0+cpu`), `all-MiniLM-L6-v2` runs on CPU rather than CUDA even on machines with an NVIDIA GPU.
- **No Built-in Auth/Multi-Tenancy Layer:** FastAPI endpoints currently assume single-tenant or trusted-network deployment.

---

## 19. Future Improvements

- Add API key / JWT authentication and per-tenant namespace isolation.
- Support CUDA-enabled PyTorch for local GPU embedding acceleration and optional local LLM fallback when cloud quotas are reached.
- Add automated scheduled conflict-triage policies and batch import connectors.

---

## 20. Team / Hackathon Information

- **Event:** SNH'26 Hackathon Submission
- **Project:** MemoryMesh — Conflict-Aware Long-Term AI Memory
- **Team / Authors:** *[Add team name, member names, and roles before final submission]*

---

## 21. License

No `LICENSE` file is currently present in this repository. *[Add an open-source license such as MIT or Apache-2.0 if intended for public distribution.]*
