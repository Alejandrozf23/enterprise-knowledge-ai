import math


def recall_at_k(exact_ids, approximate_ids, k):
    if type(k) is not int:
        raise TypeError("k must be an integer, not a boolean")
    if k <= 0:
        raise ValueError("k must be positive")
    if len(exact_ids) < k:
        raise ValueError("The exact ranking must contain at least k identifiers")

    exact_top = exact_ids[:k]
    approximate_top = approximate_ids[:k]

    exact_set = set(exact_top)
    approximate_set = set(approximate_top)

    if len(exact_set) != len(exact_top):
        raise ValueError("The exact top-k results contain duplicate identifiers")
    if len(approximate_set) != len(approximate_top):
        raise ValueError("The approximate top-k results contain duplicate identifiers")

    return len(exact_set & approximate_set) / k


def _validate_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, not a boolean")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def percentile(values, p):
    if len(values) == 0:
        raise ValueError("values must not be empty")

    _validate_number(p, "p")
    if not 0 < p <= 100:
        raise ValueError("p must be greater than 0 and at most 100")

    for value in values:
        _validate_number(value, "Each value")
        if value < 0:
            raise ValueError("Each value must be non-negative")

    ordered_values = sorted(values)
    rank = max(1, math.ceil((p / 100) * len(ordered_values)))

    return ordered_values[rank - 1]


def speedup(baseline_ms, optimized_ms):
    _validate_number(baseline_ms, "baseline_ms")
    _validate_number(optimized_ms, "optimized_ms")

    if baseline_ms <= 0 or optimized_ms <= 0:
        raise ValueError("Both times must be strictly positive")

    return baseline_ms / optimized_ms