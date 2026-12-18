BEGIN;

INSERT INTO public.embedding_models (
    model_id,
    provider,
    dimensions,
    normalized
)
VALUES (
           'demo-vector-3',
           'synthetic',
           3,
           TRUE
       );

INSERT INTO public.embeddings (
    chunk_id,
    model_id,
    dimensions,
    embedding
)
VALUES
    (
        'demo-s3-0',
        'demo-vector-3',
        3,
        '[1,0,0]'::vector
    ),
    (
        'demo-lambda-0',
        'demo-vector-3',
        3,
        '[0.6,0.8,0]'::vector
    ),
    (
        'demo-iam-0',
        'demo-vector-3',
        3,
        '[0,1,0]'::vector
    );

SELECT
    d.title,
    e.chunk_id,
    e.embedding <=> '[1,0,0]'::vector
        AS cosine_distance,

    1 - (
        e.embedding <=> '[1,0,0]'::vector
    ) AS cosine_similarity

FROM public.embeddings AS e

    INNER JOIN public.chunks AS c
ON e.chunk_id = c.chunk_id

    INNER JOIN public.documents AS d
    ON c.document_id = d.document_id

WHERE e.model_id = 'demo-vector-3'

ORDER BY cosine_distance ASC, e.chunk_id

    LIMIT 3;

ROLLBACK;