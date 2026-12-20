BEGIN;
CREATE TABLE public.artifacts (
    artifact_id TEXT PRIMARY KEY CHECK (artifact_id ~ '^[0-9a-f]{64}$'),
    source_bucket TEXT NOT NULL CHECK (length(source_bucket)>0),
    source_key TEXT NOT NULL CHECK (length(source_key)>0),
    schema_version INTEGER NOT NULL CHECK (schema_version=1),
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE public.artifact_documents (
    artifact_id TEXT NOT NULL REFERENCES public.artifacts(artifact_id),
    document_id TEXT NOT NULL REFERENCES public.documents(document_id),
    PRIMARY KEY (artifact_id,document_id)
);
CREATE INDEX artifact_documents_document_idx ON public.artifact_documents(document_id);
CREATE TABLE public.pipeline_runs (
    run_id UUID PRIMARY KEY,
    artifact_id TEXT NOT NULL REFERENCES public.artifacts(artifact_id),
    model_id TEXT NOT NULL CHECK (length(btrim(model_id))>0),
    dimensions INTEGER NOT NULL CHECK (dimensions>0),
    status TEXT NOT NULL DEFAULT 'RUNNING' CHECK (status IN ('RUNNING','COMPLETED','FAILED')),
    started_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    finished_at TIMESTAMPTZ,
    failed_stage TEXT,
    error_type TEXT,
    durations_ms JSONB NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(durations_ms)='object'),
    CONSTRAINT pipeline_run_state CHECK (
        (status='RUNNING' AND finished_at IS NULL AND failed_stage IS NULL AND error_type IS NULL)
        OR (status='COMPLETED' AND finished_at IS NOT NULL AND failed_stage IS NULL AND error_type IS NULL)
        OR (status='FAILED' AND finished_at IS NOT NULL AND failed_stage IS NOT NULL AND error_type IS NOT NULL)
    )
);
CREATE INDEX pipeline_runs_artifact_idx ON public.pipeline_runs(artifact_id,model_id);
GRANT SELECT, INSERT ON public.artifacts, public.artifact_documents, public.pipeline_runs TO eka_app;
GRANT UPDATE (status,finished_at,failed_stage,error_type,durations_ms) ON public.pipeline_runs TO eka_app;
COMMIT;
