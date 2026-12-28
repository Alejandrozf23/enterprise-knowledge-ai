from eka.embeddings.embedding_models import EmbeddingRecord
from eka.embeddings.embedding_provider import EmbeddingProvider


def embed_artifact(artifact: dict, provider: EmbeddingProvider, *, batch_size: int = 32) -> list[EmbeddingRecord]:
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError('batch_size must be a positive integer')
    if type(artifact.get('schema_version')) is not int or artifact['schema_version'] != 1:
        raise ValueError('unsupported artifact schema')
    model_id, dimensions = provider.model_id, provider.dimensions
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError('invalid model_id')
    if type(dimensions) is not int or dimensions <= 0:
        raise ValueError('invalid dimensions')
    chunks = []
    for document in artifact['documents']:
        document_id = document['document_id']
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError('invalid document_id')
        for chunk in document['chunks']:
            text, chunk_id = chunk['content'], chunk['chunk_id']
            if not isinstance(text, str) or not text.strip():
                raise ValueError('chunk text must not be empty')
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError('invalid chunk_id')
            chunks.append((document_id, chunk_id, text))
    records = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start+batch_size]
        vectors = provider.embed([item[2] for item in batch])
        if len(vectors) != len(batch):
            raise ValueError('provider returned wrong vector count')
        for (document_id, chunk_id, _), vector in zip(batch, vectors, strict=True):
            records.append(EmbeddingRecord(document_id, chunk_id, model_id, dimensions, vector))
    return records
