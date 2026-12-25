BEGIN;

ALTER TABLE public.chunks
    ADD COLUMN IF NOT EXISTS search_vector TSVECTOR
    GENERATED ALWAYS AS (
    to_tsvector('english', content)
    ) STORED;

CREATE INDEX IF NOT EXISTS chunks_search_vector_gin
    ON public.chunks
    USING GIN (search_vector);

COMMIT;