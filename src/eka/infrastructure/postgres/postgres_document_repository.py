from eka.persistence.document_persistence_service import artifact_rows
from eka.persistence.document_repository import PersistenceConflict


class PostgresDocumentRepository:
    def __init__(self, connection_factory):
        self._connect = connection_factory

    def save_artifact(self, artifact):
        documents, chunks = artifact_rows(artifact)
        # Factory must return a fresh, idle psycopg connection.
        with self._connect() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    for row in sorted(documents):
                        cursor.execute('''INSERT INTO public.documents (document_id,title,content)
                            VALUES (%s,%s,%s) ON CONFLICT (document_id) DO NOTHING''', row)
                        cursor.execute('''SELECT document_id,title,content FROM public.documents
                            WHERE document_id=%s''', (row[0],))
                        if cursor.fetchone() != row:
                            raise PersistenceConflict('Document identity conflict')
                    for row in sorted(chunks):
                        cursor.execute('''INSERT INTO public.chunks
                            (chunk_id,document_id,chunk_index,content,word_count)
                            VALUES (%s,%s,%s,%s,%s) ON CONFLICT (chunk_id) DO NOTHING''', row)
                        cursor.execute('''SELECT chunk_id,document_id,chunk_index,content,word_count
                            FROM public.chunks WHERE chunk_id=%s''', (row[0],))
                        if cursor.fetchone() != row:
                            raise PersistenceConflict('Chunk identity conflict')
