import math
from collections.abc import Iterable


def _positive_integer(value: int, name: str) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer, not a boolean")
    if value <= 0:
        raise ValueError(f"{name} must be strictly positive")


def _identifier(value: str, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must not be empty")


def validate_fusion_config(
    retrievers: Iterable[str],
    *,
    k: int,
    weights: dict[str, float] | None,
    top_k: int,
) -> dict[str, float]:
    """Return a defensive copy of validated weights, including zero weights."""
    _positive_integer(k, "k")
    _positive_integer(top_k, "top_k")
    try:
        float(k)
    except OverflowError as exc:
        raise ValueError("k outside floating-point range") from exc

    names = tuple(retrievers)
    for name in names:
        _identifier(name, "Retriever name")

    if weights is None:
        return {name: 1.0 for name in names}
    if not isinstance(weights, dict):
        raise TypeError("weights must be a dictionary")

    effective = {}
    for name, weight in weights.items():
        _identifier(name, "Weight key")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise TypeError("Weights must be int or float, not booleans")
        try:
            value = float(weight)
        except OverflowError as exc:
            raise ValueError("Weight outside floating-point range") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError("Weights must be finite and non-negative")
        effective[name] = value

    if effective.keys() != set(names):
        raise ValueError("weights and rankings must have identical keys")
    if names and not any(effective.values()):
        raise ValueError("At least one retriever must have a positive weight")
    return effective


def reciprocal_rank_fusion(
    rankings: dict[str, list[str] | tuple[str, ...]],
    *,
    k: int = 60,
    weights: dict[str, float] | None = None,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Fuse one-based ranks, preserving identities and ignoring raw scores.

    Missing candidates contribute nothing. Zero-weight rankings are validated
    but contribute no candidates. Duplicate IDs within a ranking are invalid.
    Scores are unrounded; ties are ordered by ascending identifier.
    """
    if not isinstance(rankings, dict):
        raise TypeError("rankings must be a dictionary")

    effective_weights = validate_fusion_config(
        rankings, k=k, weights=weights, top_k=top_k
    )

    # Preserve the original implementation's validate-before-accumulate rule.
    for retriever, ranking in rankings.items():
        if not isinstance(ranking, (list, tuple)):
            raise TypeError("Each ranking must be a list or tuple")
        seen = set()
        for identifier in ranking:
            _identifier(identifier, "Candidate ID")
            if identifier in seen:
                raise ValueError(
                    f"Duplicate candidate ID in ranking {retriever!r}: {identifier!r}"
                )
            seen.add(identifier)

    contributions: dict[str, list[float]] = {}
    try:
        for retriever, ranking in rankings.items():
            weight = effective_weights[retriever]
            if weight == 0:
                continue
            for rank, identifier in enumerate(ranking, start=1):
                contributions.setdefault(identifier, []).append(weight / (k + rank))

        hits = [
            (identifier, math.fsum(values))
            for identifier, values in contributions.items()
        ]
    except OverflowError as exc:
        raise ValueError("RRF score outside floating-point range") from exc

    if not all(math.isfinite(score) for _, score in hits):
        raise ValueError("RRF scores must be finite")
    return sorted(hits, key=lambda hit: (-hit[1], hit[0]))[:top_k]
