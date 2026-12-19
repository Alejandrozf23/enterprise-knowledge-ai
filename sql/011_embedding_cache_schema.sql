BEGIN;
CREATE TABLE public.embedding_cache (
    scope TEXT NOT NULL CHECK (length(btrim(scope)) > 0),
    model_id TEXT NOT NULL CHECK (length(btrim(model_id)) > 0),
    dimensions INTEGER NOT NULL CHECK (dimensions > 0),
    content_hash TEXT NOT NULL CHECK (content_hash ~ '^[0-9a-f]{64}$'),
    status TEXT NOT NULL CHECK (status IN ('PENDING','READY','FAILED')),
    owner UUID,
    generation BIGINT NOT NULL CHECK (generation BETWEEN 1 AND 3),
    lease_until TIMESTAMPTZ,
    retry_after TIMESTAMPTZ,
    embedding VECTOR,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (scope, model_id, dimensions, content_hash),
    CONSTRAINT cache_state_check CHECK (
        (status = 'PENDING' AND owner IS NOT NULL AND lease_until IS NOT NULL
            AND retry_after IS NULL AND embedding IS NULL)
        OR (status = 'READY' AND owner IS NULL AND lease_until IS NULL
            AND retry_after IS NULL AND embedding IS NOT NULL)
        OR (status = 'FAILED' AND owner IS NULL AND lease_until IS NULL
            AND retry_after IS NOT NULL AND embedding IS NULL)
    ),
    CONSTRAINT cache_vector_check CHECK (
        embedding IS NULL OR (vector_dims(embedding) = dimensions AND vector_norm(embedding) > 0)
    )
);
-- Trusted application role, not an authorization boundary between tenants.
GRANT SELECT, INSERT, UPDATE ON public.embedding_cache TO eka_app;
COMMIT;
