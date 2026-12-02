import json

document = {
    "title": "RAG",
    "content": "Retrieval augmented generation",
    "word_count": 3,
}

serialized = json.dumps(document, ensure_ascii=False)
payload = serialized.encode("utf-8")
restored = json.loads(payload.decode("utf-8"))