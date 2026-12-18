BEGIN;

CREATE SCHEMA pgvector_lab;

CREATE TABLE pgvector_lab.vectors (
                                 id INTEGER PRIMARY KEY,
                                 embedding VECTOR(384) NOT NULL,
                                 CHECK (vector_norm(embedding) > 0)
);

CREATE TABLE pgvector_lab.queries (
                                 id INTEGER PRIMARY KEY,
                                 embedding VECTOR(384) NOT NULL
);

SELECT setseed(0.42);

INSERT INTO pgvector_lab.vectors (
    id,
    embedding
)
SELECT
    i,
    ARRAY(
        SELECT
            (
                random() * 2 - 1
                + i * 0.0
                + j * 0.0
            )::real
        FROM generate_series(1, 384) AS dims(j)
        ORDER BY j
    )::vector
FROM generate_series(1, 20000) AS rows(i);

SELECT setseed(0.73);

INSERT INTO pgvector_lab.queries (
    id,
    embedding
)
SELECT
    i,
    ARRAY(
        SELECT
            (
                random() * 2 - 1
                + i * 0.0
                + j * 0.0
            )::real
        FROM generate_series(1, 384) AS dims(j)
        ORDER BY j
    )::vector
FROM generate_series(1, 30) AS rows(i);

ANALYZE pgvector_lab.vectors;
ANALYZE pgvector_lab.queries;

COMMIT;

SELECT
    COUNT(*) AS total_vectors,
    MIN(vector_dims(embedding)) AS min_dimensions,
    MAX(vector_dims(embedding)) AS max_dimensions
FROM pgvector_lab.vectors;

SELECT COUNT(*) AS total_queries
FROM pgvector_lab.queries;

SELECT pg_size_pretty(
               pg_total_relation_size('pgvector_lab.vectors')
       ) AS dataset_size;