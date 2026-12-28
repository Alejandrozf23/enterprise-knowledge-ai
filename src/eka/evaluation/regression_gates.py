"""Explicit quality policy, not a security certification."""


def quality_gate(baseline, candidate, tolerances):
    if not tolerances:
        raise ValueError('explicit policy required')
    failures = []
    for metric, tolerance in tolerances.items():
        if isinstance(tolerance,bool) or not isinstance(tolerance,(int,float)) or not 0 <= tolerance <= 1:
            raise ValueError('invalid tolerance')
        old, new = baseline[metric], candidate[metric]
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not 0 <= v <= 1 for v in (old,new)):
            raise ValueError('invalid quality metric')
        if old-new > tolerance+1e-12:
            failures.append(metric)
    return dict(passed=not failures, failures=failures)
