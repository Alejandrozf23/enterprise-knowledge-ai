"""Build and persist versioned ingestion artifacts."""
import json
import hashlib
import random
import time

from botocore.exceptions import ClientError

from eka.documents.document_chunking import build_chunks
from eka.documents.document_identity import build_chunk_id, build_document_id, build_output_key
from eka.documents.document_models import NormalizedDocument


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


def build_immutable_artifact(bucket, key, report):
    # Reuse existing source validation; the legacy output key is not used.
    build_output_key(bucket, key)
    payload = build_persisted_batch(bucket, key, report)
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(body).hexdigest()
    return f"processed/v2/{digest}.json", body


def persist_immutable_batch(s3_client, bucket, key, report, *,
                            sleep=time.sleep, jitter=random.uniform):
    output_key, body = build_immutable_artifact(bucket, key, report)
    for attempt in range(3):
        try:
            s3_client.put_object(
                Bucket=bucket, Key=output_key, Body=body,
                ContentType="application/json", ServerSideEncryption="AES256",
                IfNoneMatch="*",
            )
            return output_key, "written"
        except ClientError as error:
            status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            code = error.response.get("Error", {}).get("Code")
            if status == 412 and code in ("PreconditionFailed", "412"):
                return output_key, "already_exists"
            if status != 409 or code not in ("ConditionalRequestConflict", "409") or attempt == 2:
                raise
            sleep(jitter(0, 0.1 * 2 ** attempt))
