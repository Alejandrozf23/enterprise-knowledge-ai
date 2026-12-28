from math import isclose
from .bootstrap import paired_differences, paired_bootstrap


def compare(baseline, candidate, *, families=None, samples=10000, seed=42):
    delta = paired_differences(baseline, candidate)
    ties = sum(isclose(v, 0, rel_tol=0, abs_tol=1e-12) for v in delta.values())
    wins = sum(v > 1e-12 for v in delta.values())
    return dict(wins=wins, ties=ties, losses=len(delta)-wins-ties,
                per_query=delta, **paired_bootstrap(baseline, candidate,
                    families=families, samples=samples, seed=seed))
