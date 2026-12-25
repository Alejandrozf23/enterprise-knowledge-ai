BEGIN;

DO $$
BEGIN

    IF NOT EXISTS (
        SELECT 1
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'chunks'
          AND column_name = 'search_vector'
          AND is_generated = 'ALWAYS'
          AND udt_name = 'tsvector'
    ) THEN
        RAISE EXCEPTION 'Generated search vector missing';
END IF;

    RAISE NOTICE 'PASS: generated search vector';

    IF NOT EXISTS (
        SELECT 1
        FROM pg_indexes
        WHERE schemaname = 'public'
          AND tablename = 'chunks'
          AND indexname = 'chunks_search_vector_gin'
          AND indexdef LIKE '%USING gin (search_vector)%'
    ) THEN
        RAISE EXCEPTION 'GIN index missing';
END IF;

    RAISE NOTICE 'PASS: GIN index';

    IF EXISTS (
        SELECT 1
        FROM public.chunks
        WHERE search_vector IS DISTINCT FROM
            to_tsvector('english', content)
    ) THEN
        RAISE EXCEPTION 'Inconsistent search vectors';
END IF;

    RAISE NOTICE 'PASS: search vector consistency';

    IF NOT has_column_privilege(
        'eka_app',
        'public.chunks',
        'search_vector',
        'SELECT'
    ) THEN
        RAISE EXCEPTION 'Application role cannot read search vector';
END IF;

    RAISE NOTICE 'PASS: application read permission';

    IF NOT (
        to_tsvector('english', 'Lambda executes functions')
        @@ plainto_tsquery('english', 'function')
    ) THEN
        RAISE EXCEPTION 'Stemming validation failed';
END IF;

    RAISE NOTICE 'PASS: stemming';

END
$$;

ROLLBACK;