"""The mean difference of one metric between two sets of Samples, and its standard error (#80).

Every expected number is worked out by hand from the formula in #71 §11:
``SE = s x sqrt(sum over changed queries (1/k_baseline + 1/k_candidate)) / n``.
"""

from __future__ import annotations

import pytest

from lattice_rag.eval.comparison import mean_difference

NOISE = 0.1
BASELINE = {"a": [0.8, 0.6], "b": [0.5, 0.5], "c": [0.9, 0.7], "d": [1.0, 1.0]}


def test_a_run_that_changed_nothing_differs_by_exactly_zero():
    """Sample 0 of a query differs from its mean over both Samples, and still counts as 0."""
    replayed = {q: draws[:1] for q, draws in BASELINE.items()}

    found = mean_difference(BASELINE, BASELINE, replayed, set(), NOISE)

    assert found is not None
    assert (found.mean, found.standard_error) == (0.0, 0.0)
    assert (found.queries, found.changed) == (4, 0)


def test_only_changed_queries_move_the_mean_and_its_error():
    """a: 0.9 - 0.7 = +0.2. b: mean(0.2, 0.4, 0.6) - 0.5 = -0.1. So 0.1 over 4 queries.
    SE: 0.1 x sqrt((1/2 + 1/1) + (1/2 + 1/3)) / 4 = 0.1 x 1.527525 / 4."""
    candidate = {"a": [0.9], "b": [0.2, 0.4, 0.6], "c": [0.0], "d": [0.0]}

    found = mean_difference(BASELINE, BASELINE, candidate, {"a", "b"}, NOISE)

    assert found is not None
    assert found.mean == pytest.approx(0.025)
    assert found.standard_error == pytest.approx(0.0381881)
    assert (found.queries, found.changed) == (4, 2)


def test_every_query_changed():
    """Each is 0.1 lower than its mean. SE: 0.1 x sqrt(4 x 1.5) / 4 = 0.1 x 2.449490 / 4."""
    candidate = {"a": [0.6], "b": [0.4], "c": [0.7], "d": [0.9]}

    found = mean_difference(BASELINE, BASELINE, candidate, set(BASELINE), NOISE)

    assert found is not None
    assert found.mean == pytest.approx(-0.1)
    assert found.standard_error == pytest.approx(0.0612372)
    assert (found.queries, found.changed) == (4, 4)


def test_only_the_given_queries_judged_on_both_sides_count():
    """As for a Slice (a, b, c), where b was not judged this time and c never was. Only a is
    left: -0.2 over 1 query, SE 0.1 x sqrt(1.5) = 0.1224745."""
    baseline = {"a": [0.8, 0.6], "b": [0.5, 0.5], "d": [1.0, 1.0]}
    candidate = {"a": [0.5], "c": [0.9], "d": [0.0]}

    found = mean_difference(["a", "b", "c"], baseline, candidate, {"a", "b", "c", "d"}, NOISE)

    assert found is not None
    assert found.mean == pytest.approx(-0.2)
    assert found.standard_error == pytest.approx(0.1224745)
    assert (found.queries, found.changed) == (1, 1)


def test_no_judged_query_has_no_difference():
    assert mean_difference(["a"], BASELINE, {}, {"a"}, NOISE) is None
