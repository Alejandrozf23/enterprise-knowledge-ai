"""Explicit absolute metric gates; missing/undefined evidence fails closed."""
from math import isfinite


def generative_gate(metrics, *, minimums=None, maximums=None):
    minimums, maximums = minimums or {}, maximums or {}
    if not minimums and not maximums:
        raise ValueError('explicit policy required')
    failures = []
    for limits, lower in ((minimums, True), (maximums, False)):
        for name, limit in limits.items():
            if type(limit) not in (int,float) or not isfinite(limit) or not 0 <= limit <= 1:
                raise ValueError('invalid threshold')
            value = metrics.get(name)
            if (type(value) not in (int,float) or not isfinite(value) or not 0 <= value <= 1
                    or (value < limit if lower else value > limit)):
                failures.append(name)
    return dict(passed=not failures, failures=sorted(set(failures)))
