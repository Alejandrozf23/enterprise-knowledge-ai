from eka.context.context_models import ContextBundle


def context_metrics(bundle: ContextBundle, relevant_ids: set[str],
                    candidate_ids: set[str]) -> dict:
    """Chunk coverage proxy, not claim-level semantic context recall."""
    selected = {s.chunk_id for e in bundle.evidence for s in e.sources}
    relevant_candidates = relevant_ids & candidate_ids
    return {
        "context_precision": sum(any(s.chunk_id in relevant_ids for s in e.sources)
                                 for e in bundle.evidence) / len(bundle.evidence) if bundle.evidence else 0.0,
        "context_recall": len(selected & relevant_ids) / len(relevant_ids) if relevant_ids else None,
        "evidence_retention": len(selected & relevant_candidates) / len(relevant_candidates) if relevant_candidates else None,
        "budget_utilization": bundle.token_count / bundle.token_budget if bundle.token_budget else 0.0,
        "duplicate_rate": bundle.duplicate_count / bundle.candidate_count if bundle.candidate_count else 0.0,
        "budget_overflow": bundle.token_count > bundle.token_budget,
    }
