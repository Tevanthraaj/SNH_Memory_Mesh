# MemoryMesh Vector Search & Embedding Audit

**Run ID:** `20261208_145731`  
**Generated:** 2026-12-08T14:57:52.857652+00:00

## 1. Embedding Model & Runtime Verification

- **Model name (verified from source & config):** `sentence-transformers/all-MiniLM-L6-v2` (`app/config.py:20`, `app/core/embedder.py:23-28`)
- **Library:** `sentence-transformers` (`LocalEmbedder` in `app/core/embedder.py:9, 19-53`)
- **Embedding dimension:** `384` (verified at runtime via `model.get_embedding_dimension()` and `EXPECTED_EMBEDDING_DIMENSION = 384` in `app/core/embedder.py:16`)
- **Normalization behavior:** `normalize_embeddings=True` passed to `model.encode(...)` in both `embed_text` (`app/core/embedder.py:90-94`) and `embed_batch` (`app/core/embedder.py:111-115`).
- **Runtime device:** `cpu` (verified at runtime from `SentenceTransformer.device`; `torch` is CPU build `2.15.0`).

## 2. pgvector Column Type & HNSW Index

- **Schema definition (`db/migrations/001_init.sql:37, 51-52, 91`):**
  - `memory_versions.embedding`: `vector(384) NOT NULL`
  - `observations.embedding`: `vector(384) NOT NULL`
  - HNSW index: `CREATE INDEX IF NOT EXISTS idx_memory_versions_embedding ON memory_versions USING hnsw (embedding vector_cosine_ops);`
- **Live Supabase verification (`pg_indexes` & `pg_attribute`):**
  - Verified live: `True`
  - Column type (`memory_versions.embedding`): `vector(384)`
- `idx_memory_versions_embedding`: `CREATE INDEX idx_memory_versions_embedding ON public.memory_versions USING hnsw (embedding vector_cosine_ops)`
- `idx_memory_versions_status`: `CREATE INDEX idx_memory_versions_status ON public.memory_versions USING btree (status)`
- `idx_observations_observed_at`: `CREATE INDEX idx_observations_observed_at ON public.observations USING btree (observed_at DESC)`
- `idx_observations_outcome`: `CREATE INDEX idx_observations_outcome ON public.observations USING btree (outcome)`
- `memory_versions_pkey`: `CREATE UNIQUE INDEX memory_versions_pkey ON public.memory_versions USING btree (id)`
- `observations_pkey`: `CREATE UNIQUE INDEX observations_pkey ON public.observations USING btree (id)`
- `uq_memory_single_current_version`: `CREATE UNIQUE INDEX uq_memory_single_current_version ON public.memory_versions USING btree (memory_id) WHERE (status = 'current'::text)`
- `uq_memory_version_number`: `CREATE UNIQUE INDEX uq_memory_version_number ON public.memory_versions USING btree (memory_id, version_number)`

## 3. Executed SQL Distance Operator & Ordering

- **Distance operator:** `<=>` (pgvector cosine distance)
- **Operator class:** `vector_cosine_ops`
- **Retrieval query (`app/db/repository.py:729-783`, `MemoryRepository.search_memories`):**
  - Similarity projection: `1 - (mv.embedding <=> %s::vector) AS similarity` (`app/db/repository.py:773`)
  - Ordering: `ORDER BY mv.embedding <=> %s::vector ASC` (`app/db/repository.py:779`)
  - Filtering: `mv.status != 'retracted'`, plus either `mv.status = 'current'` (when `as_of is None` and `not include_historical`) or half-open temporal bounds `(mv.valid_from IS NULL OR mv.valid_from <= %s) AND (mv.valid_to IS NULL OR mv.valid_to > %s)` and `mv.recorded_at <= %s` (`app/db/repository.py:738-750`).
- **Candidate comparison query (`app/db/repository.py:193-220`, `MemoryRepository.find_candidate_memories`):**
  - Similarity projection: `1 - (mv.embedding <=> %s::vector) AS similarity` (`app/db/repository.py:212`)
  - Threshold filter: `AND (1 - (mv.embedding <=> %s::vector)) >= %s` (`app/db/repository.py:216`)
  - Ordering: `ORDER BY mv.embedding <=> %s::vector ASC` (`app/db/repository.py:217`)
