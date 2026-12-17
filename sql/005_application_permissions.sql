BEGIN;
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'eka_app') THEN
        CREATE ROLE eka_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
    END IF;
END $$;
GRANT CONNECT ON DATABASE eka TO eka_app;
GRANT USAGE ON SCHEMA public TO eka_app;
GRANT SELECT, INSERT ON public.documents, public.chunks, public.embedding_models TO eka_app;
COMMIT;
-- Set the login password interactively with psql: \password eka_app
