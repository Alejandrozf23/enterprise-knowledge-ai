\set ON_ERROR_STOP on
\pset pager off

BEGIN;

CREATE TEMP TABLE fts_lab (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    search_vector TSVECTOR
        GENERATED ALWAYS AS (
            to_tsvector('english', content)
        ) STORED
);

INSERT INTO fts_lab (id, content)
VALUES
    ('D1', 'Amazon S3 stores objects in buckets.'),
    ('D2', 'IAM manages access permissions.'),
    ('D3', 'AWS Lambda executes functions.'),
    ('D4', 'Lambda requires s3:PutObject permission.'),
    ('D5', 'AWS Budgets monitors cloud costs.'),
    ('D6', 'The s3:GetObject permission allows reading objects.');

CREATE INDEX fts_lab_gin
    ON fts_lab
    USING GIN (search_vector);

ANALYZE fts_lab;

\echo === STORED SEARCH VECTORS ===

SELECT id, search_vector
FROM fts_lab
ORDER BY id;

\echo === STEMMING ===

SELECT id, content
FROM fts_lab
WHERE search_vector @@
    plainto_tsquery('english', 'function')
ORDER BY id;

\echo === TECHNICAL IDENTIFIER ===

SELECT id, content
FROM fts_lab
WHERE search_vector @@
    plainto_tsquery('english', 's3:PutObject')
ORDER BY id;

\echo === NATIVE RANKING ===

WITH query AS (
    SELECT websearch_to_tsquery(
        'english',
        'Lambda OR permissions'
    ) AS value
)
SELECT
    d.id,
    d.content,
    ts_rank(d.search_vector, q.value) AS rank,
    ts_rank_cd(d.search_vector, q.value) AS rank_cd
FROM fts_lab d
         CROSS JOIN query q
WHERE d.search_vector @@ q.value
ORDER BY rank DESC, d.id;

\echo === NATURAL QUERY PLAN ===

EXPLAIN (ANALYZE, BUFFERS)
SELECT id
FROM fts_lab
WHERE search_vector @@
    plainto_tsquery('english', 'Lambda');

\echo === DIAGNOSTIC INDEX PLAN ===

SET LOCAL enable_seqscan = off;

EXPLAIN (ANALYZE, BUFFERS)
SELECT id
FROM fts_lab
WHERE search_vector @@
    plainto_tsquery('english', 'Lambda');

ROLLBACK;

\echo FTS LAB COMPLETED