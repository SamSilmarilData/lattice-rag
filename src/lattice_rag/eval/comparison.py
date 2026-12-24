"""Comparing two sets of per-Sample scores query by query, with the uncertainty (#71 §11).

Pure arithmetic: the caller says which queries changed. The gate uses it for a run against its
baseline; any set of queries works, so a Slice does too.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Collection, Iterable, Mapping, Sequence

from lattice_rag.api.dtos import MetricDifference


def query_difference(baseline: Sequence[float], candidate: Sequence[float]) -> float:
    """How much a changed query moved: the candidate's mean score minus the baseline's."""
    return statistics.fmean(candidate) - statistics.fmean(baseline)


def sample_noise(draws: Iterable[Sequence[float]]) -> float:
    """The standard deviation of one query's score between Samples, from each query's scores."""
    # The mean of the variances, not of the deviations: it is what a standard error adds up
    return math.sqrt(statistics.fmean(statistics.variance(d) for d in draws))


def mean_difference(
    queries: Iterable[str],
    baseline: Mapping[str, Sequence[float]],
    candidate: Mapping[str, Sequence[float]],
    changed: Collection[str],
    noise: float,
) -> MetricDifference | None:
    """The mean difference of one metric over ``queries``, unrounded.

    ``baseline`` and ``candidate`` hold each query's scores, one per Sample. A query outside
    ``changed`` counts as exactly 0, whatever its scores, and adds no uncertainty. ``noise`` is
    the standard deviation of one query's score between Samples. A query that either side did not
    judge is left out; ``None`` when that leaves none.
    """
    judged = [q for q in queries if baseline.get(q) and candidate.get(q)]
    if not judged:
        return None
    moved = [q for q in judged if q in changed]
    n = len(judged)
    variance = sum(1 / len(baseline[q]) + 1 / len(candidate[q]) for q in moved)
    return MetricDifference(
        mean=math.fsum(query_difference(baseline[q], candidate[q]) for q in moved) / n,
        standard_error=noise * math.sqrt(variance) / n,
        queries=n,
        changed=len(moved),
    )
