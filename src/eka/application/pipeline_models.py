import hashlib
import json
from eka.documents.document_identity import build_output_key
from eka.persistence.document_persistence_service import artifact_rows


def validate_artifact(artifact):
    if not isinstance(artifact, dict):
        raise TypeError('artifact must be a dict')
    documents, chunks = artifact_rows(artifact)
    source = artifact['source']
    build_output_key(source['bucket'], source['key'])
    stats = artifact['stats']
    if any(type(stats[k]) is not int or stats[k] < 0 for k in ('total', 'unique', 'duplicates')):
        raise ValueError('invalid statistics')
    if stats['total'] != stats['unique'] + stats['duplicates'] or stats['unique'] != len(documents):
        raise ValueError('inconsistent statistics')
    if len({r[0] for r in documents}) != len(documents):
        raise ValueError('duplicate document identities')
    if any(not r[3].strip() for r in chunks):
        raise ValueError('empty chunk')
    body = json.dumps(artifact, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(body).hexdigest(), documents, chunks
