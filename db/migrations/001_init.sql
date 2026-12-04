-- MemoryMesh Initial Schema (Supabase PostgreSQL + pgvector)
-- Idempotent migration script

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Logical Memory Identity (scoped by normalized subject, predicate, and context_hash)
CREATE TABLE IF NOT EXISTS memories (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    subject_norm TEXT NOT NULL,
    predicate_norm TEXT NOT NULL,
    context_hash TEXT NOT NULL,
    context JSONB NOT NULL DEFAULT '{}'::jsonb,
    canonical_key TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_memories_subject_predicate
    ON memories (subject_norm, predicate_norm);

-- 2. Immutable Memory Versions
CREATE TABLE IF NOT EXISTS memory_versions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    memory_id UUID NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    version_number INTEGER NOT NULL CHECK (version_number >= 1),
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    value TEXT NOT NULL,
    value_norm TEXT NOT NULL,
    context JSONB NOT NULL DEFAULT '{}'::jsonb,
    valid_from TIMESTAMPTZ NULL,
    valid_to TIMESTAMPTZ NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    confidence DOUBLE PRECISION NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    status TEXT NOT NULL CHECK (status IN ('current', 'superseded', 'retracted')),
    embedding vector(384) NOT NULL,
    supersedes_version_id UUID NULL REFERENCES memory_versions(id),
    decision_reason TEXT NOT NULL,
    CONSTRAINT uq_memory_version_number UNIQUE (memory_id, version_number)
);

-- Enforce at most one active 'current' version per logical memory
CREATE UNIQUE INDEX IF NOT EXISTS uq_memory_single_current_version
    ON memory_versions (memory_id)
    WHERE status = 'current';

CREATE INDEX IF NOT EXISTS idx_memory_versions_status
    ON memory_versions (status);

CREATE INDEX IF NOT EXISTS idx_memory_versions_embedding
    ON memory_versions USING hnsw (embedding vector_cosine_ops);

-- 3. Provenance Sources
CREATE TABLE IF NOT EXISTS sources (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_type TEXT NOT NULL,
    source_label TEXT NOT NULL,
    raw_input TEXT NOT NULL,
    reliability_weight DOUBLE PRECISION NOT NULL DEFAULT 0.80 CHECK (reliability_weight >= 0.0 AND reliability_weight <= 1.0),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 4. Version Evidence (many-to-many provenance links without duplicating versions)
CREATE TABLE IF NOT EXISTS version_evidence (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    version_id UUID NOT NULL REFERENCES memory_versions(id) ON DELETE CASCADE,
    source_id UUID NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    excerpt TEXT NOT NULL DEFAULT '',
    support_strength DOUBLE PRECISION NOT NULL DEFAULT 0.80 CHECK (support_strength >= 0.0 AND support_strength <= 1.0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_version_evidence_version_id
    ON version_evidence (version_id);

-- 5. Observations & Conflict Lab Log
CREATE TABLE IF NOT EXISTS observations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id UUID NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    raw_statement TEXT NOT NULL,
    subject_norm TEXT NOT NULL,
    predicate_norm TEXT NOT NULL,
    value_norm TEXT NOT NULL,
    extracted_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    valid_from TIMESTAMPTZ NULL,
    valid_to TIMESTAMPTZ NULL,
    observed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    extraction_confidence DOUBLE PRECISION NOT NULL CHECK (extraction_confidence >= 0.0 AND extraction_confidence <= 1.0),
    embedding vector(384) NOT NULL,
    outcome TEXT NOT NULL CHECK (
        outcome IN (
            'accepted_new',
            'duplicate',
            'updated',
            'contextual_coexistence',
            'conflict_pending_review',
            'uncertain_pending_review',
            'rejected',
            'resolved_accepted'
        )
    ),
    target_memory_id UUID NULL REFERENCES memories(id) ON DELETE SET NULL,
    target_version_id UUID NULL REFERENCES memory_versions(id) ON DELETE SET NULL,
    explanation TEXT NOT NULL,
    comparison_details JSONB NOT NULL DEFAULT '{}'::jsonb,
    reviewed_at TIMESTAMPTZ NULL,
    review_note TEXT NULL
);

CREATE INDEX IF NOT EXISTS idx_observations_outcome
    ON observations (outcome);

CREATE INDEX IF NOT EXISTS idx_observations_observed_at
    ON observations (observed_at DESC);

-- 6. Rich Memory Groupings (without duplicating atomic facts)
CREATE TABLE IF NOT EXISTS memory_groups (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL UNIQUE,
    group_type TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS memory_group_items (
    group_id UUID NOT NULL REFERENCES memory_groups(id) ON DELETE CASCADE,
    memory_id UUID NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    added_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (group_id, memory_id)
);

