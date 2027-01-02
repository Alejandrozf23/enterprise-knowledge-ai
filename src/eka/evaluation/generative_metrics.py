"""Undefined denominators remain None, not artificial perfect scores."""
from eka.evaluation.generative_models import Relation


def ratio(n, d):
    return n / d if d else None


def claim_metrics(assessments):
    rows = tuple(assessments)
    n = len(rows)
    cited = sum(len(r.claim.citations) for r in rows)
    valid = sum(len(r.valid_citations) for r in rows)
    correct = sum(len(r.correct_citations) for r in rows)
    return dict(claim_count=n, citation_count=cited,
                faithfulness=ratio(sum(r.relation == Relation.ENTAILMENT for r in rows), n),
                contradiction_rate=ratio(sum(r.relation == Relation.CONTRADICTION for r in rows), n),
                neutral_rate=ratio(sum(r.relation == Relation.NEUTRAL for r in rows), n),
                citation_validity=ratio(valid, cited), citation_correctness=ratio(correct, cited),
                citation_completeness=ratio(sum(bool(r.correct_citations) for r in rows), n))


def binary_metrics(tp, fp, fn, tn):
    for n in (tp, fp, fn, tn):
        if type(n) is not int or n < 0:
            raise ValueError('counts must be nonnegative integers')
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=ratio(tp+tn, tp+fp+fn+tn),
                precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn),
                f1=ratio(2*tp,2*tp+fp+fn), fpr=ratio(fp,fp+tn))


def abstention_metrics(rows):
    """Rows: (answerable, answered, correct); correctness is independently annotated."""
    rows = tuple(rows)
    for a, b, c in rows:
        if any(type(v) is not bool for v in (a,b,c)) or (c and not (a and b)):
            raise ValueError('invalid answerability observation')
    answerable = sum(a for a,b,c in rows)
    answered = sum(b for a,b,c in rows)
    return dict(query_count=len(rows), coverage=ratio(answered,len(rows)),
                correct_abstention_rate=ratio(sum(not a and not b for a,b,c in rows),len(rows)-answerable),
                false_abstention_rate=ratio(sum(a and not b for a,b,c in rows),answerable),
                selective_risk=ratio(sum(b and not c for a,b,c in rows),answered))
