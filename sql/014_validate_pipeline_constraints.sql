BEGIN;
DO $$
DECLARE aid TEXT := repeat('a',64); rid UUID := '00000000-0000-0000-0000-000000000096';
BEGIN
    BEGIN
        INSERT INTO public.artifacts(artifact_id,source_bucket,source_key,schema_version) VALUES ('bad','demo','incoming/demo.json',1);
        RAISE EXCEPTION 'expected digest rejection';
    EXCEPTION WHEN check_violation THEN RAISE NOTICE 'PASS: artifact digest'; END;
    INSERT INTO public.artifacts(artifact_id,source_bucket,source_key,schema_version) VALUES (aid,'demo','incoming/demo.json',1);
    BEGIN
        INSERT INTO public.artifact_documents VALUES (aid,'nonexistent-p96-doc');
        RAISE EXCEPTION 'expected foreign key rejection';
    EXCEPTION WHEN foreign_key_violation THEN RAISE NOTICE 'PASS: lineage foreign key'; END;
    INSERT INTO public.pipeline_runs(run_id,artifact_id,model_id,dimensions) VALUES (rid,aid,'test',3);
    BEGIN
        UPDATE public.pipeline_runs SET status='COMPLETED' WHERE run_id=rid;
        RAISE EXCEPTION 'expected state rejection';
    EXCEPTION WHEN check_violation THEN RAISE NOTICE 'PASS: terminal state consistency'; END;
    BEGIN
        INSERT INTO public.pipeline_runs(run_id,artifact_id,model_id,dimensions) VALUES (rid,aid,'test',3);
        RAISE EXCEPTION 'expected duplicate rejection';
    EXCEPTION WHEN unique_violation THEN RAISE NOTICE 'PASS: run identity'; END;
    BEGIN
        UPDATE public.pipeline_runs SET status='FAILED',finished_at=clock_timestamp() WHERE run_id=rid;
        RAISE EXCEPTION 'expected failure metadata rejection';
    EXCEPTION WHEN check_violation THEN RAISE NOTICE 'PASS: failed state metadata'; END;
END $$;
ROLLBACK;
