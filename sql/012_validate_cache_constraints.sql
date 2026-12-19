BEGIN;
DO $$
DECLARE s text := 'p95-constraint-' || txid_current()::text;
BEGIN
    INSERT INTO public.embedding_cache (scope, model_id, dimensions, content_hash, status, generation, embedding)
    VALUES (s,'fake',3,repeat('a',64),'READY',1,'[1,0,0]');
    BEGIN
        INSERT INTO public.embedding_cache (scope, model_id, dimensions, content_hash, status, generation, embedding)
        VALUES (s,'fake',3,repeat('a',64),'READY',1,'[1,0,0]');
        RAISE EXCEPTION 'expected unique violation';
    EXCEPTION WHEN unique_violation THEN RAISE NOTICE 'PASS: cache identity'; END;
    BEGIN
        INSERT INTO public.embedding_cache (scope, model_id, dimensions, content_hash, status, generation)
        VALUES (s,'fake',3,repeat('b',64),'READY',1);
        RAISE EXCEPTION 'expected check violation';
    EXCEPTION WHEN check_violation THEN RAISE NOTICE 'PASS: state consistency'; END;
    BEGIN
        INSERT INTO public.embedding_cache (scope, model_id, dimensions, content_hash, status, generation, embedding)
        VALUES (s,'fake',3,repeat('c',64),'READY',1,'[1,0]');
        RAISE EXCEPTION 'expected check violation';
    EXCEPTION WHEN check_violation THEN RAISE NOTICE 'PASS: vector dimensions'; END;
    BEGIN
        INSERT INTO public.embedding_cache (scope, model_id, dimensions, content_hash, status, generation, embedding)
        VALUES (s,'fake',3,repeat('d',64),'READY',1,'[0,0,0]');
        RAISE EXCEPTION 'expected check violation';
    EXCEPTION WHEN check_violation THEN RAISE NOTICE 'PASS: nonzero vector'; END;
    BEGIN
        INSERT INTO public.embedding_cache (scope, model_id, dimensions, content_hash, status, generation, embedding)
        VALUES (s,'fake',3,'invalid','READY',1,'[1,0,0]');
        RAISE EXCEPTION 'expected check violation';
    EXCEPTION WHEN check_violation THEN RAISE NOTICE 'PASS: digest format'; END;
    BEGIN
        INSERT INTO public.embedding_cache (scope, model_id, dimensions, content_hash, status, generation, embedding)
        VALUES (s,'fake',3,repeat('e',64),'READY',4,'[1,0,0]');
        RAISE EXCEPTION 'expected check violation';
    EXCEPTION WHEN check_violation THEN RAISE NOTICE 'PASS: generation limit'; END;
END $$;
ROLLBACK;
