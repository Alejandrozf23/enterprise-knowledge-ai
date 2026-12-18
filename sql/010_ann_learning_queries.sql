\echo === P9.4 ANN INDEX LAB ===

BEGIN;

\timing on

SET LOCAL statement_timeout = '300s';

-- Retrieve a query vector into a psql variable.

SELECT embedding::text AS q
FROM pgvector_lab.queries
WHERE id = 1
    \gset

-- 1. Exact search baseline.

    \echo === EXACT SEARCH ===

EXPLAIN (ANALYZE, BUFFERS)
SELECT
    id,
    embedding <=> :'q'::vector AS distance
FROM pgvector_lab.vectors
ORDER BY distance
    LIMIT 10;

CREATE TEMP TABLE exact_results AS
SELECT id
FROM pgvector_lab.vectors
ORDER BY embedding <=> :'q'::vector
LIMIT 10;

-- 2. HNSW index.

\echo === HNSW BUILD ===

CREATE INDEX vectors_embedding_hnsw_idx
    ON pgvector_lab.vectors
    USING hnsw (
    embedding vector_cosine_ops
    )
    WITH (
    m = 16,
    ef_construction = 64
    );

SELECT pg_size_pretty(
               pg_relation_size('pgvector_lab.vectors_embedding_hnsw_idx')
       ) AS hnsw_size;

SET LOCAL hnsw.ef_search = 40;

\echo === HNSW SEARCH ===

EXPLAIN (ANALYZE, BUFFERS)
SELECT id
FROM pgvector_lab.vectors
ORDER BY embedding <=> :'q'::vector
LIMIT 10;

CREATE TEMP TABLE hnsw_results AS
SELECT id
FROM pgvector_lab.vectors
ORDER BY embedding <=> :'q'::vector
LIMIT 10;

SELECT
    COUNT(*) / 10.0 AS hnsw_recall_at_10
FROM exact_results
         JOIN hnsw_results USING (id);

DROP INDEX pgvector_lab.vectors_embedding_hnsw_idx;

-- 3. IVFFlat index.

\echo === IVFFLAT BUILD ===

CREATE INDEX vectors_embedding_ivfflat_idx
    ON pgvector_lab.vectors
    USING ivfflat (
    embedding vector_cosine_ops
    )
    WITH (lists = 20);

SELECT pg_size_pretty(
               pg_relation_size('pgvector_lab.vectors_embedding_ivfflat_idx')
       ) AS ivfflat_size;

SET LOCAL ivfflat.probes = 4;

\echo === IVFFLAT SEARCH ===

EXPLAIN (ANALYZE, BUFFERS)
SELECT id
FROM pgvector_lab.vectors
ORDER BY embedding <=> :'q'::vector
LIMIT 10;

CREATE TEMP TABLE ivfflat_results AS
SELECT id
FROM pgvector_lab.vectors
ORDER BY embedding <=> :'q'::vector
LIMIT 10;

SELECT
    COUNT(*) / 10.0 AS ivfflat_recall_at_10
FROM exact_results
         JOIN ivfflat_results USING (id);

ROLLBACK;

\timing off