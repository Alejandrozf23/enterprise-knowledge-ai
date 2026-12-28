from eka.persistence.document_repository import PersistenceConflict
from eka.embeddings.embedding_repository import SearchHit, validate_top_k


class PostgresEmbeddingRepository:
    def __init__(self, connection_factory):
        self._connect = connection_factory

    @staticmethod
    def _check_model(cursor, model):
        cursor.execute('SELECT provider, dimensions, normalized FROM public.embedding_models WHERE model_id=%s', (model.model_id,))
        row = cursor.fetchone()
        if row is None:
            raise ValueError('unknown model')
        if row != (model.provider, model.dimensions, model.normalized):
            raise PersistenceConflict('model metadata conflict')

    def save(self, model, records):
        from pgvector import Vector
        from pgvector.psycopg import register_vector
        rows = []
        for record in records:
            if (record.model_id, record.dimensions) != (model.model_id, model.dimensions):
                raise ValueError('record/model mismatch')
            rows.append((record, model.vector(record.embedding)))
        with self._connect() as conn:
            with conn.transaction():
                register_vector(conn)
                with conn.cursor() as cur:
                    cur.execute('''INSERT INTO public.embedding_models (model_id,provider,dimensions,normalized)
                        VALUES (%s,%s,%s,%s) ON CONFLICT (model_id) DO NOTHING''',
                        (model.model_id, model.provider, model.dimensions, model.normalized))
                    self._check_model(cur, model)
                    for record, values in sorted(rows, key=lambda row: row[0].chunk_id):
                        cur.execute('SELECT document_id FROM public.chunks WHERE chunk_id=%s', (record.chunk_id,))
                        if cur.fetchone() != (record.document_id,):
                            raise PersistenceConflict('chunk/document mismatch')
                        cur.execute('''INSERT INTO public.embeddings (chunk_id,model_id,dimensions,embedding)
                            VALUES (%s,%s,%s,%s) ON CONFLICT (chunk_id,model_id) DO NOTHING''',
                            (record.chunk_id, model.model_id, model.dimensions, Vector(list(values))))
                        cur.execute('''SELECT dimensions, embedding FROM public.embeddings
                            WHERE chunk_id=%s AND model_id=%s''', (record.chunk_id, model.model_id))
                        stored = cur.fetchone()
                        if stored is None or stored[0] != model.dimensions or tuple(stored[1].to_list()) != values:
                            raise PersistenceConflict('embedding identity conflict')

    def search(self, model, query_vector, top_k=5, *, chunk_ids=None):
        validate_top_k(top_k)
        values = model.vector(query_vector)
        from pgvector import Vector
        from pgvector.psycopg import register_vector
        # MATERIALIZED isolates mixed dimensions before distance evaluation.
        # Optional fixture filter makes the benchmark independent of other data.
        ids = None if chunk_ids is None else list(chunk_ids)
        sql = '''WITH candidates AS MATERIALIZED (
            SELECT chunk_id, embedding FROM public.embeddings
            WHERE model_id=%s AND dimensions=%s
              AND (%s::text[] IS NULL OR chunk_id=ANY(%s::text[]))
        )
        SELECT c.chunk_id, c.document_id, d.title, c.content,
               candidates.embedding <=> %s AS distance
        FROM candidates JOIN public.chunks c USING (chunk_id)
        JOIN public.documents d ON d.document_id=c.document_id
        ORDER BY distance ASC, c.chunk_id ASC LIMIT %s'''
        with self._connect() as conn:
            with conn.transaction():
                register_vector(conn)
                with conn.cursor() as cur:
                    self._check_model(cur, model)
                    cur.execute(sql, (model.model_id, model.dimensions, ids, ids, Vector(list(values)), top_k))
                    return [SearchHit(*row[:4], 1.0-row[4]) for row in cur.fetchall()]
