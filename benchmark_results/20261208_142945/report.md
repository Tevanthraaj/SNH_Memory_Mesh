# MemoryMesh End-to-End Benchmark Report

**Run ID:** `20261208_142945`  
**Generated (UTC):** 2026-12-08T14:39:52.960532+00:00  
**Artifacts Directory:** `benchmark_results/20261208_142945/`

## 1. Executive summary

Measured end-to-end performance, Groq provider token usage, and host CPU/RAM/GPU utilization across three representative MemoryMesh workflows (`n=10` measured repetitions per scenario after warm-up, plus an isolated cold-start subprocess probe). All timings are real wall-clock measurements (`time.perf_counter()`) including network round trips to Groq Cloud and Supabase PostgreSQL.

- **Scenario A (Initial ingestion, measured, n=9):** Mean `22106.73 ms`, P50 `24199.397 ms`, P95 `45625.659 ms` (approximate for `n=10`). Outcomes: `{'accepted_new': 9, 'error': 1}`.
- **Scenario B (Contradictory ingestion, measured, n=10):** Mean `12548.938 ms`, P50 `10458.09 ms`, P95 `36850.884 ms`. Outcomes: `{'conflict_pending_review': 9, 'accepted_new': 1}`.
- **Scenario C (Retrieval + grounded synthesis, measured, n=10):** Mean `17947.356 ms`, P50 `20285.861 ms`, P95 `22454.063 ms`. Outcomes: `{'retrieved': 9, 'not_found': 1}`.
- **Embedding & Vector Search (verified from source + live DB):** `sentence-transformers/all-MiniLM-L6-v2` (`384` dims, `normalize_embeddings=True`) running on `cpu`; Supabase `memory_versions.embedding` is `vector(384)` indexed with `hnsw (embedding vector_cosine_ops)` and queried via `<=>` cosine distance.

## 2. System under test and architecture

Verified from source (`app/main.py`, `app/core/*`, `app/db/*`, `frontend/*`):
- **API & UI:** FastAPI (`app/main.py`, `app/api/*`) + Streamlit HTTP client (`frontend/dashboard.py`).
- **Ingestion Pipeline (`app/core/pipeline.py`, `MemoryPipeline.ingest`):** Groq structured extraction (`GroqExtractor.extract_facts`) -> deterministic normalization (`normalizer.py`) -> local embedding (`LocalEmbedder.embed_text`) -> pgvector + key candidate lookup (`MemoryComparator`) -> deterministic conflict/temporal resolution (`MemoryResolver`) -> PostgreSQL ACID transaction (`MemoryRepository`) -> NetworkX cache invalidation.
- **Retrieval Pipeline (`app/core/retriever.py`, `MemoryRetriever.retrieve`):** Query embedding (`LocalEmbedder.embed_text`) -> pgvector cosine search (`MemoryRepository.search_memories`) -> NetworkX graph expansion (`MemoryGraphEngine.find_connected_memories`) -> grounded answer synthesis (`GroqExtractor.synthesize_answer`).

## 3. Models and providers

| Role | Provider / Library | Model Identifier | Execution Location | Verification |
|---|---|---|---|---|
| Fact Extraction, Equivalence Tie-Breaker, Answer Synthesis | Groq Cloud (`groq` SDK) | `openai/gpt-oss-120b` | Remote (Groq API) | Verified from config & runtime |
| Semantic Embeddings | `sentence-transformers` (`LocalEmbedder`) | `sentence-transformers/all-MiniLM-L6-v2` | Local (`cpu`) | Verified from runtime |

## 4. Dataset / benchmark inputs

All inputs used deterministic, privacy-safe synthetic templates scoped to unique benchmark subjects (`benchmark_user_20261208_142945_<rep>`):
- **Scenario A (Initial ingestion):** `"On March 15, 2025, benchmark_user_20261208_142945_<rep> started using Python for backend development."`
- **Scenario B (Contradictory ingestion):** `"benchmark_user_20261208_142945_<rep> uses Java for backend development."` (deliberate conflicting value without update cue or newer date).
- **Scenario C (Retrieval):** `"What programming language does benchmark_user_20261208_142945_<rep> use for backend development?"`

## 5. Fine-tuning and training

**Not applicable.** No model fine-tuning or training occurred; MemoryMesh uses pre-trained Groq-hosted LLM inference and pre-trained `sentence-transformers/all-MiniLM-L6-v2`.

## 6. Benchmark environment and hardware

| Property | Value | Source |
|---|---|---|
| OS / Platform | `Windows-11-10.0.26300-SP0` | Measured |
| Python Version | `3.13.15` | Measured |
| CPU Model | `AMD Ryzen 7 4800H with Radeon Graphics` | Measured |
| Logical CPU Cores | `16` | Measured |
| System RAM Total | `15.42 GB` | Measured |
| Local GPU | `NVIDIA GeForce RTX 3050 Laptop GPU` (4096.0 MiB VRAM) | Measured (`nvidia-smi`) |
| PyTorch / Embedding Device | `torch 2.15.0` / `cpu` | Measured |
| Git Commit / Dirty | `ce997b926f58fc2fac12c65bb19644a6d1105965` (dirty=True) | Measured |

## 7. Scenario definitions

- **Cold-start probe (measured separately):** Clean Python subprocess importing modules, opening DB pool, warming `LocalEmbedder`, and running 1 ingest + 1 retrieve (`init_ms=2199.14`, `first_ingest_ms=6635.074`, `first_retrieve_ms=2489.277`, `total_cold_start_ms=11323.491`).
- **Warm-up (excluded from steady-state stats):** 1 repetition each of A, B, C on `benchmark_user_20261208_142945_warmup`.
- **Steady-state measured runs:** 10 repetitions each of A, B, C on unique subjects `benchmark_user_20261208_142945_01`..`10`.

## 8. Groq token usage by scenario

Captured directly from `client.chat.completions.create(...)` provider `response.usage` metadata (`benchmarks/telemetry.py`, `GroqUsageTracker`). Includes warm-up + 10 measured calls per scenario; missing usage is never coerced to zero.

| Scenario | LLM Calls | Calls w/ Usage | Prompt Tokens | Completion Tokens | Total Tokens | Model(s) |
|---|---|---|---|---|---|---|

| Scenario A (Initial Ingestion) | 74 | 74 | 30470 | 14469 | 44939 | openai/gpt-oss-120b |
| Scenario B (Contradictory Ingestion) | 30 | 30 | 18064 | 5544 | 23608 | openai/gpt-oss-120b |
| Scenario C (Retrieval + Synthesis) | 11 | 10 | None | None | None | openai/gpt-oss-120b |

## 9. End-to-end latency results

Measured via `time.perf_counter()` in milliseconds (steady-state `n=10`, warm-up excluded). Includes Groq Cloud and Supabase PostgreSQL network round trips. Note: for `n=10`, `P95` is approximate (nearest-rank `ceil(0.95 * 10) = 10th` sample).

| Scenario | Count | Mean (ms) | P50 (ms) | P95 (ms, approx) | Min (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| Scenario A — Initial Ingestion | 9 | 22106.73 | 24199.397 | 45625.659 | 4850.842 | 45625.659 |
| Scenario B — Contradictory Ingestion | 10 | 12548.938 | 10458.09 | 36850.884 | 5256.111 | 36850.884 |
| Scenario C — Retrieval | 10 | 17947.356 | 20285.861 | 22454.063 | 542.884 | 22454.063 |

## 10. CPU, RAM, and GPU utilization

Sampled every `0.5s` across all steady-state workloads (`sample_count=860`). Local embeddings ran on **`cpu`**, while Groq LLM inference ran **remotely** in Groq Cloud—therefore local RTX GPU utilization remained idle (`0%`) during LLM token generation.

| Metric | Min | Mean | Max |
|---|---|---|---|
| System CPU Utilization (%) | 1.98 | 11.38 | 89.32 |
| Benchmark Process CPU (%) | 0.0 | 0.0 | 0.0 |
| System RAM Used (GB) | 12.06 | 12.45 | 13.34 |
| Process RSS (MiB) | 0.0 | 0.0 | 0.0 |
| GPU Utilization (%) (`NVIDIA GeForce RTX 3050 Laptop GPU`) | 0.0 | 0.07 | 47.0 |
| GPU Memory Used (MiB / 4096.0 MiB) | 0.0 | 3.58 | 101.0 |

Peak process RSS (`PeakWorkingSetSize`): **`0.0 MiB`**.

## 11. Embedding and vector database details

- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` via `sentence-transformers` (`app/core/embedder.py`).
- **Dimensions:** `384` (runtime verified).
- **Normalization:** `normalize_embeddings=True` (`app/core/embedder.py:92, 113`).
- **Device:** `cpu`.
- **Vector Store:** Supabase PostgreSQL + `pgvector`, column `memory_versions.embedding` type `vector(384)`.

## 12. Exact vector distance and HNSW audit

See [`vector_search_audit.md`](vector_search_audit.md) for full line-by-line evidence.
- **Distance Operator:** `<=>` (cosine distance) in `app/db/repository.py:144, 212, 216, 217, 773, 779`.
- **Ordering:** `ORDER BY mv.embedding <=> %s::vector ASC`.
- **HNSW Index (verified on live DB):** `CREATE INDEX idx_memory_versions_embedding ON public.memory_versions USING hnsw (embedding vector_cosine_ops)`.

## 13. RAG / agent / multimodal pipeline

- **Pipeline type:** Text-only agentic memory & RAG pipeline (no multimodal image/audio models).
- **Ingestion:** LLM extraction -> normalization -> local embedding -> pgvector + key candidate search -> deterministic resolver (with optional LLM equivalence tie-breaker) -> Postgres persistence -> NetworkX invalidation.
- **Retrieval:** Query embedding -> pgvector `<=>` search -> NetworkX graph expansion (`graph_hops=1`) -> Groq grounded answer synthesis.

## 14. Test results

- **Baseline (before benchmark additions):** `.\.venv\Scripts\pytest.exe -v` -> **45 passed in 30.66s** (exit code 0).
- **Post-benchmark test run:** Recorded in conversation summary and `run_metadata.json` after benchmark telemetry unit tests are executed.

## 15. Limitations and measurement caveats

- End-to-end latencies include external network round trips to Groq Cloud and Supabase PostgreSQL, so variance reflects internet/API jitter in addition to local compute.
- For `n=10` samples per scenario, `P95` is approximate (effectively the maximum sample).
- Local `torch` is a CPU-only build (`2.15.0`), so local embeddings execute on CPU rather than the RTX 3050 GPU.
- Benchmark records were cleaned up post-run via scoped deletion (`subject_norm LIKE 'benchmark_user_20261208_142945%'`, `source_label = 'benchmark_20261208_142945'`): `{'cleanup_performed': True, 'observations_deleted': 22, 'memories_deleted': 12, 'sources_deleted': 22}`.

## 16. Reproduction instructions

```powershell
# 1. Run test suite
.\.venv\Scripts\pytest.exe -v

# 2. Execute benchmark suite (requires .env with DATABASE_URL and GROQ_API_KEY)
.\.venv\Scripts\python.exe benchmarks/run_benchmarks.py
```
