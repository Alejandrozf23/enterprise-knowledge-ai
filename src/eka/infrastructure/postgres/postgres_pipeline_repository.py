import json
from eka.persistence.document_repository import PersistenceConflict


class PostgresPipelineRepository:
    def __init__(self, connection_factory):
        self._connect = connection_factory

    def start(self, run_id, artifact_id, artifact, model):
        source = artifact['source']
        row = (source['bucket'], source['key'], artifact['schema_version'])
        with self._connect() as conn:
            with conn.transaction():
                # Detect existing catalog conflicts before inference.
                existing = conn.execute('SELECT provider,dimensions,normalized FROM public.embedding_models WHERE model_id=%s', (model.model_id,)).fetchone()
                if existing is not None and existing != (model.provider, model.dimensions, model.normalized):
                    raise PersistenceConflict('model metadata conflict')
                conn.execute('''INSERT INTO public.artifacts(artifact_id,source_bucket,source_key,schema_version)
                    VALUES (%s,%s,%s,%s) ON CONFLICT (artifact_id) DO NOTHING''', (artifact_id,*row))
                if conn.execute('SELECT source_bucket,source_key,schema_version FROM public.artifacts WHERE artifact_id=%s', (artifact_id,)).fetchone() != row:
                    raise PersistenceConflict('artifact metadata conflict')
                conn.execute('''INSERT INTO public.pipeline_runs(run_id,artifact_id,model_id,dimensions)
                    VALUES (%s,%s,%s,%s)''', (run_id,artifact_id,model.model_id,model.dimensions))

    def link_documents(self, artifact_id, document_ids):
        with self._connect() as conn:
            with conn.transaction():
                for did in sorted(set(document_ids)):
                    conn.execute('''INSERT INTO public.artifact_documents(artifact_id,document_id)
                        VALUES (%s,%s) ON CONFLICT DO NOTHING''', (artifact_id,did))

    def finish(self, run_id, *, status, failed_stage, error_type, durations):
        if status not in ('COMPLETED','FAILED'):
            raise ValueError('invalid terminal state')
        with self._connect() as conn:
            with conn.transaction():
                result = conn.execute('''UPDATE public.pipeline_runs SET status=%s, failed_stage=%s,
                    error_type=%s, durations_ms=%s::jsonb, finished_at=clock_timestamp()
                    WHERE run_id=%s AND status='RUNNING' ''', (status,failed_stage,error_type,json.dumps(durations,allow_nan=False),run_id))
                if result.rowcount != 1:
                    raise PersistenceConflict('run not in RUNNING state')
