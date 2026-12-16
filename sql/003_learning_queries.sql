SELECT *
FROM documents
ORDER BY title ASC;

SELECT *
FROM embedding_models
WHERE dimensions > 400;

SELECT COUNT(*) AS total_chunks
FROM chunks;

SELECT
    d.title AS document_title,
    c.content AS chunk_content
FROM documents d
         INNER JOIN chunks c ON d.document_id = c.document_id;

SELECT AVG(dimensions) AS promedio_dimensiones
FROM embedding_models;

SELECT
    d.document_id,
    d.title,
    COUNT(c.chunk_id) AS cantidad_chunks
FROM documents d
         LEFT JOIN chunks c ON d.document_id = c.document_id
GROUP BY d.document_id, d.title;

BEGIN;

UPDATE documents
SET title = 'Amazon S3 (Título Temporal)'
WHERE document_id = 'demo-s3';
ROLLBACK;

INSERT INTO chunks (chunk_id, document_id, chunk_index, content, word_count)
VALUES ('demo-inexistente-0', 'doc-no-existe', 0, 'Contenido de prueba.', 3);