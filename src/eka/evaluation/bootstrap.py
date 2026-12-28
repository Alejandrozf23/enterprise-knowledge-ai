"""Paired percentile bootstrap; optionally resample whole query families."""
import math
import random
from statistics import mean


def paired_differences(baseline, candidate):
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError('query identities must match and be nonempty')
    for scores in (baseline, candidate):
        for v in scores.values():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise TypeError('numeric scores required')
            if not 0 <= v <= 1:
                raise ValueError('scores must be finite in [0, 1]')
    return {q: candidate[q]-baseline[q] for q in sorted(baseline)}


def percentile(values, probability):
    if not values or not 0 <= probability <= 1:
        raise ValueError('invalid percentile')
    ordered = sorted(values)
    position = (len(ordered)-1)*probability
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (position-lo)*(ordered[hi]-ordered[lo])


def paired_bootstrap(baseline, candidate, *, families=None, samples=10000, seed=42):
    if type(samples) is not int or samples < 1 or type(seed) is not int:
        raise ValueError('positive integer samples and integer seed required')
    delta = paired_differences(baseline, candidate)
    if families is not None and families.keys() != delta.keys():
        raise ValueError('family identities must match')
    groups = {}
    for q, value in delta.items():
        group = q if families is None else families[q]
        groups.setdefault(group, []).append(value)
    units = [groups[g] for g in sorted(groups)]
    rng = random.Random(seed)
    replicates = [mean(v for unit in rng.choices(units, k=len(units)) for v in unit)
                  for _ in range(samples)]
    return dict(mean_delta=mean(delta.values()), ci_lower=percentile(replicates,.025),
                ci_upper=percentile(replicates,.975), samples=samples, seed=seed,
                confidence_level=.95, unit_count=len(units),
                unit='family' if families is not None else 'query')
