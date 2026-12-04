"""Build and persist versioned ingestion artifacts."""
import json

from document_chunking import build_chunks
from document_identity import build_chunk_id, build_document_id, build_output_key
from document_models import NormalizedDocument


def build_persisted_batch(bucket, key, report):
    documents = []
    for item in report["documents"]:
        document = NormalizedDocument(
            title=item["title"], content=item["content"],
            word_count=item["word_count"],
        )
        document_id = build_document_id(document)
        chunks = build_chunks(document, chunk_size=100, overlap=20)
        documents.append({
            **document.to_dict(),
            "document_id": document_id,
            "chunks": [
                {**chunk, "chunk_id": build_chunk_id(
                    document_id, chunk["chunk_index"], chunk["content"]
                )}
                for chunk in chunks
            ],
        })
    return {
        "schema_version": 1,
        "source": {"bucket": bucket, "key": key},
        "chunking": {"strategy": "fixed", "chunk_size": 100, "overlap": 20},
        "stats": dict(report["stats"]),
        "documents": documents,
    }


def persist_s3_batch(s3_client, bucket, key, report):
    output_key = build_output_key(bucket, key)
    payload = build_persisted_batch(bucket, key, report)
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")
    s3_client.put_object(Bucket=bucket, Key=output_key, Body=body,
                         ContentType="application/json", ServerSideEncryption="AES256")
    return output_key
