from math import isfinite


def rerank_documents(
    document_ids,
    retrieval_scores,
    reranker_scores,
    *,
    top_k=5,
):
    if type(top_k) is not int:
        raise TypeError("top_k must be an integer, not a boolean")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if not (
        len(document_ids) == len(retrieval_scores) == len(reranker_scores)
    ):
        raise ValueError("All input sequences must have the same length")

    ranked = []
    seen = set()

    for original_rank, (document_id, retrieval_score, reranker_score) in enumerate(
        zip(document_ids, retrieval_scores, reranker_scores, strict=True),
        start=1,
    ):
        if document_id in seen:
            raise ValueError("Duplicate document ID")
        seen.add(document_id)

        for score in (retrieval_score, reranker_score):
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise TypeError("Scores must be numeric, not boolean")
            if isinstance(score, float) and not isfinite(score):
                raise ValueError("Scores must be finite")

        ranked.append({
            "document_id": document_id,
            "retrieval_score": retrieval_score,
            "reranker_score": reranker_score,
            "original_rank": original_rank,
        })

    ranked.sort(
        key=lambda item: (-item["reranker_score"], item["original_rank"])
    )
    return ranked[:top_k]