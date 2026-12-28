"""Deterministic identities for normalized documents and chunks."""
import hashlib
import json

from eka.documents.document_models import NormalizedDocument


def _digest(value):
    canonical = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_document_id(document):
    if not isinstance(document, NormalizedDocument):
        raise TypeError("document must be NormalizedDocument")
    return _digest({"title": document.title, "content": document.content})


def build_chunk_id(document_id, chunk_index, content):
    if not isinstance(document_id, str) or not isinstance(content, str):
        raise TypeError("document_id and content must be strings")
    if type(chunk_index) is not int:
        raise TypeError("chunk_index must be int")
    if chunk_index < 0:
        raise ValueError("chunk_index must be nonnegative")
    return _digest({"document_id": document_id,
                    "chunk_index": chunk_index, "content": content})


def build_output_key(bucket, key):
    if not isinstance(bucket, str) or not isinstance(key, str):
        raise TypeError("bucket and key must be strings")
    if not bucket or not key.startswith("incoming/") or not key.endswith((".json", ".jsonl")):
        raise ValueError("invalid ingestion source")
    return f"processed/{_digest({'bucket': bucket, 'key': key})}.json"
