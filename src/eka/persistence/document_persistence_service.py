from eka.persistence.document_repository import DocumentRepository
from eka.documents.document_models import NormalizedDocument
from eka.documents.document_identity import build_document_id, build_chunk_id
from eka.documents.document_chunking import build_chunks


def artifact_rows(artifact):
    if type(artifact.get('schema_version')) is not int or artifact['schema_version'] != 1:
        raise ValueError('Unsupported artifact schema')
    if artifact.get('chunking') != {'strategy': 'fixed', 'chunk_size': 100, 'overlap': 20}:
        raise ValueError('Unsupported chunking configuration')
    documents, chunks = [], []
    for item in artifact['documents']:
        doc = NormalizedDocument(item['title'], item['content'], item['word_count'])
        doc_id = build_document_id(doc)
        if item['document_id'] != doc_id:
            raise ValueError('Invalid document identity')
        expected = build_chunks(doc, chunk_size=100, overlap=20)
        actual = item['chunks']
        if len(actual) != len(expected):
            raise ValueError('Invalid chunk count')
        documents.append((doc_id, doc.title, doc.content))
        for chunk, exp in zip(actual, expected, strict=True):
            if any(chunk.get(k) != v for k, v in exp.items()) or type(chunk.get('chunk_index')) is not int or type(chunk.get('word_count')) is not int:
                raise ValueError('Invalid chunk data')
            chunk_id = build_chunk_id(doc_id, exp['chunk_index'], exp['content'])
            if chunk['chunk_id'] != chunk_id:
                raise ValueError('Invalid chunk identity')
            chunks.append((chunk_id, doc_id, exp['chunk_index'], exp['content'], exp['word_count']))
    return documents, chunks


def persist_artifact(artifact: dict, repository: DocumentRepository) -> None:
    repository.save_artifact(artifact)
