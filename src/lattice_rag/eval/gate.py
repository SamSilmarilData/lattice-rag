"""Live Tier gate rules: the metrics, which Slices they apply to, and the baseline file.

The baseline file (``eval_baseline.json``) holds the measured mean of each metric and
every threshold the gate applies, so the gate's rules are visible in one place:

```
{ "version": "3.0.0", "updated_at": str, "total_queries": int,
  "pinned_model": str,                               # the Pinned Eval Model, as an LLM_POOL
                                                     # member (provider:model)
  "metrics": {"faithfulness": float, ...},          # measured means; a metric absent here
                                                     # is reported but not regression-checked
  "gate_thresholds": {
     "max_regression_delta": float,                  # allowed drop of any mean vs "metrics"
     "min_query_floor": float,                       # no judged metric of a Known-Good Query
                                                     # below this; others are Known-Weak
     "route_accuracy_floor": float,                  # optional; ADVISORY, reported, never gates
     "pass_thresholds": {"faithfulness": float, "context_precision": float,
                         "answer_relevance": float, "answer_correctness": float}},
  "known_good": [str, ...],                          # Gold Set ids that cleared the floor in
                                                     # both Samples
  "known_good_exclusions": {id: reason},             # optional; taken off known_good by hand,
                                                     # and kept off by every command
  "notes": [str, ...],                               # one line per accepted change (#85)
  "sampled": {                                       # see SampledMeasurement
     "recording": {"file": str, "sha256": str,
                   "published": {"tag": str, "asset": str, "sha256": str}},  # once published
     "gold_set_version": str, "gold_set_sha256": str,
     "queries": {id: {metric: [float, float]}},      # one score per Sample
     "requests": {kernel_class: {id: {...}}},        # see QueryRequests
     "noise": {metric: float}, "tolerance_rule": str,
     "pinned_model": str, "routes": [str, ...],      # what it was measured with
     "route_accuracy_samples": [float, ...], "route_accuracy": float | null}}
```

``lattice-rag measure-baseline`` writes all of it from two Samples (``eval/measurement.py``),
and ``accept-baseline`` replaces the results of the queries a deliberate change affected,
except the floors, the per-query pass thresholds and ``known_good_exclusions``, which are set by
hand.
``known_good`` lets the gate fail on new failures rather than on every hard query.

A run is compared with a version 3 file query by query (:func:`apply_gate`). Version 2 files
still load and keep their old rule, which compares means. They hold ``measurement`` (three runs'
means) instead of ``sampled``, ``known_good`` may be absent (then any query below the floor
fails), and so may ``pinned_model`` (then it is the default Model Pool's first member).
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import msgspec
import structlog

from lattice_rag.api.dtos import (
    BaselineComparison,
    EvalQueryError,
    EvalQueryResult,
    EvalRunResponse,
    FloorRule,
    MetricDifference,
    Misroute,
)
from lattice_rag.config import parse_model_spec
from lattice_rag.eval.comparison import mean_difference, query_difference
from lattice_rag.eval.gold_set import GoldQuery
from lattice_rag.token_usage import TokenUsage, merge_usage, total_usage
from lattice_rag.vocabulary import answered_by

logger = structlog.get_logger(__name__)

METRICS: Final = ("faithfulness", "context_precision", "answer_relevance", "answer_correctness")

# Metrics that compare against retrieved evidence mean nothing when the Gold Set says
# there is no evidence to retrieve. Chitchat never retrieves, so it is judged on the
# reply alone; an unanswerable query has no Gold Passages, so context precision has
# no target, but the answer must still be faithful (no invented facts) and correct
# (a refusal that matches the reference answer). A correct refusal does not address the
# question asked, so answer relevance would fail it; it is reported as not judged (n/a).
_SLICE_METRICS: Final[dict[str, tuple[str, ...]]] = {
    "chitchat": ("answer_relevance", "answer_correctness"),
    "unanswerable": ("faithfulness", "answer_correctness"),
}


def metrics_for_slice(slice_name: str) -> tuple[str, ...]:
    """Return the metrics the Live Tier judges for a Gold Set Slice."""
    return _SLICE_METRICS.get(slice_name, METRICS)


class BaselineError(ValueError):
    """The baseline file is missing a threshold or is malformed."""


class PassThresholds(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Minimum score per metric for a single query to pass."""

    faithfulness: float
    context_precision: float
    answer_relevance: float
    answer_correctness: float


class GateThresholds(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Run-level gate rules."""

    max_regression_delta: float
    min_query_floor: float
    pass_thresholds: PassThresholds
    # Advisory per ADR-0002: reported next to Route Accuracy, never fails the gate
    route_accuracy_floor: float | None = None


class Measurement(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Repeated Live Tier runs behind a version 2 baseline. Nothing writes these any more."""

    runs: list[dict[str, float]]  # per-run means, one dict per run, in run order
    means: dict[str, float]
    stdev: dict[str, float]  # sample standard deviation of the run means
    tolerance: float
    tolerance_rule: str = ""
    measured_at: str = ""
    notes: str = ""
    route_accuracy_runs: list[float] = []  # advisory: recorded, never part of the tolerance
    route_accuracy: float | None = None  # mean of route_accuracy_runs


class PublishedAsset(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """The GitHub release asset that holds a baseline's recording, compressed."""

    tag: str
    asset: str
    sha256: str  # of the compressed file


class RecordingRef(msgspec.Struct, frozen=True, forbid_unknown_fields=True, omit_defaults=True):
    """The Eval Recording a baseline was measured from; once published, the trimmed copy that a
    fetch gives back."""

    file: str  # its name, without the folder it was in
    sha256: str
    published: PublishedAsset | None = None


class QueryRequests(msgspec.Struct, frozen=True, forbid_unknown_fields=True, omit_defaults=True):
    """What one Kernel Class's Samples sent for one query, by Eval Recording key: a later run
    that sent the same did not change the query."""

    # The generation request of each Sample, in order; None where no model answered (chitchat,
    # which Jev can choose in one Sample and not in the next)
    generation: list[str | None]
    # The judge's request of each Sample, as many as ``generation``. It holds the context, the
    # answer, the reference answer and the questions
    judgments: list[str]
    # The Route and Noul decisions behind each Sample's prompt, as many lists as ``judgments``;
    # an empty one where none was needed (pure small talk)
    decisions: list[list[str]]
    # Metric -> this class's own score in each Sample. Only for a class added later, and only
    # where it sent something else than the measured class; ``None``: the measured scores hold
    scores: dict[str, list[float]] | None = None


class SampledMeasurement(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """What a version 3 baseline was measured from: two Samples of one Live Tier run."""

    recording: RecordingRef
    gold_set_version: str
    gold_set_sha256: str
    # Gold Set id -> metric -> its score in each Sample, in order: as many scores as Samples
    queries: dict[str, dict[str, list[float]]]
    # Kernel Class -> Gold Set id -> what was sent for it. The first class is the measured one and
    # holds every query. Another loses those a change accepted since then affected (#85)
    requests: dict[str, dict[str, QueryRequests]]
    # Metric -> standard deviation of one query's score between Samples, at the last full measure
    noise: dict[str, float]
    tolerance_rule: str
    # The baseline's ``pinned_model`` and the Route set of the time. The first can be edited
    # and the second is code; once either differs, only a full re-measure gives a baseline
    pinned_model: str
    routes: list[str]
    route_accuracy_samples: list[float] = []  # advisory: never part of the tolerance
    route_accuracy: float | None = None

    def measured_label(self) -> str:
        """The model it was measured with, as reports name it (``provider:model``).

        Raises:
            BaselineError: ``pinned_model`` is malformed.
        """
        return _model_label(self.pinned_model)

    def missing(self, kernel_class: str | None) -> set[str]:
        """The queries without an entry on ``kernel_class``: all of them where the baseline does
        not cover it, and elsewhere those affected by a change accepted since it was added."""
        return self.queries.keys() - self.requests.get(kernel_class or "", {}).keys()

    def prompts(self, kernel_class: str) -> dict[str, str]:
        """The generation request key of each query a model answered in Sample 0 on
        ``kernel_class``."""
        sent = self.requests[kernel_class]
        return {q: key for q, r in sent.items() if (key := r.generation[0]) is not None}

    def scores(self, kernel_class: str) -> dict[str, dict[str, list[float]]]:
        """Each query's scores per metric and Sample, as they are on ``kernel_class``."""
        sent = self.requests[kernel_class]
        return {q: sent[q].scores or measured for q, measured in self.queries.items() if q in sent}


def _model_label(spec: str) -> str:
    try:
        return parse_model_spec(spec).label
    except ValueError as e:
        raise BaselineError(f"Invalid pinned_model in the baseline: {e}") from e


class Baseline(msgspec.Struct, frozen=True):
    """The measured baseline and the gate's thresholds."""

    version: str
    gate_thresholds: GateThresholds
    metrics: dict[str, float] = {}
    # Version 2 only
    measurement: Measurement | None = None
    # Version 3 only
    sampled: SampledMeasurement | None = None
    # Known-Good Queries: Gold Set ids that cleared the floor in every baseline run or Sample.
    # None (absent) keeps the legacy rule: any query below the floor fails.
    known_good: list[str] | None = None
    # Gold Set id -> why a person took the query off Known-Good. It stays off, whatever it scores,
    # until a person removes the entry
    known_good_exclusions: dict[str, str] = {}
    # The Pinned Eval Model every Live Tier answer comes from, as an LLM_POOL member
    # (``provider:model[@thinking]``). None: the default Model Pool's first member.
    pinned_model: str | None = None
    # Which changes were accepted since the last full measure, and why if the gate failed
    notes: list[str] = []

    def pinned_label(self) -> str | None:
        """The Pinned Eval Model as reports name it (``provider:model``), if there is one.

        Raises:
            BaselineError: ``pinned_model`` is malformed.
        """
        return None if self.pinned_model is None else _model_label(self.pinned_model)


def load_baseline(path: str | Path) -> Baseline:
    """Load and validate a version 2 or 3 baseline file; every threshold is required."""
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"Evaluation baseline not found at: {file}")
    try:
        baseline = msgspec.json.decode(file.read_bytes(), type=Baseline)
    except msgspec.DecodeError as e:
        raise BaselineError(f"Invalid baseline {file}: {e}") from e
    unknown = sorted(set(baseline.metrics) - set(METRICS))
    if unknown:
        raise BaselineError(f"Invalid baseline {file}: unknown metrics {unknown}")
    major = baseline.version.split(".")[0]
    if major not in {"2", "3"}:
        raise BaselineError(f"Invalid baseline {file}: unsupported version {baseline.version!r}")
    if major == "3":
        needed = ("sampled", "known_good", "pinned_model")
        missing = [name for name in needed if getattr(baseline, name) is None]
        if missing:
            raise BaselineError(f"Invalid baseline {file}: version 3 needs {', '.join(missing)}")
    excluded = baseline.known_good_exclusions.keys()
    if both := sorted(excluded & set(baseline.known_good or ())):
        raise BaselineError(
            f"Invalid baseline {file}: {', '.join(both)} is in both known_good and "
            "known_good_exclusions"
        )
    if baseline.sampled and (unmeasured := sorted(excluded - baseline.sampled.queries.keys())):
        raise BaselineError(
            f"Invalid baseline {file}: known_good_exclusions names {', '.join(unmeasured)}, which "
            "it does not measure"
        )
    for kernel, sent in (baseline.sampled.requests if baseline.sampled else {}).items():
        for q, r in sent.items():
            if not r.judgments or {len(r.generation), len(r.decisions)} != {len(r.judgments)}:
                raise BaselineError(
                    f"Invalid baseline {file}: {q} on {kernel} needs one generation and one "
                    "decisions entry per judgment"
                )
    baseline.pinned_label()  # refuses a malformed one before a run pays for anything
    return baseline


def judged_scores(result: EvalQueryResult) -> dict[str, float]:
    """Return the metrics that were actually judged for a query, by name."""
    scores = {m: getattr(result, m) for m in METRICS}
    return {m: v for m, v in scores.items() if v is not None}


def format_metric(value: float | None, digits: int = 4) -> str:
    """Format a metric for reports, showing ``n/a`` when it was not judged."""
    return "n/a" if value is None else f"{value:.{digits}f}"


def query_passes(result: EvalQueryResult, thresholds: PassThresholds) -> bool:
    """A query passes when it was judged and every judged metric meets its threshold."""
    if result.error is not None:
        return False
    scores = judged_scores(result)
    if not scores:
        return False
    return all(score >= getattr(thresholds, m) for m, score in scores.items())


DEFAULT_PASS_THRESHOLDS: Final = PassThresholds(
    faithfulness=0.70, context_precision=0.65, answer_relevance=0.70, answer_correctness=0.70
)


# Failures that leave a query without an answer from any model
NOT_ANSWERS: Final = frozenset({EvalQueryError.PROVIDER_DEGRADED, EvalQueryError.NO_ANSWER_TEXT})


def comparability(
    results: Sequence[EvalQueryResult],
    baseline: Baseline,
    *,
    kernel_class: str | None,
    gold_set: str | None,
) -> BaselineComparison:
    """Whether the baseline's scores say anything about ``results``.

    ``gold_set`` is the content hash of the Gold Set the run used. A version 2 baseline records
    neither that nor a Kernel Class, so only its model is checked. A version 3 baseline whose
    ``pinned_model`` was edited since it was measured covers no run: its scores are still the old
    model's.
    """
    sampled = baseline.sampled
    if sampled is not None and baseline.pinned_model != sampled.pinned_model:
        return BaselineComparison.OTHER_MODEL
    pinned = baseline.pinned_label()
    answered = {answered_by(r.provider, r.model) for r in results if r.error not in NOT_ANSWERS}
    if pinned is not None and answered - {pinned, None}:
        return BaselineComparison.OTHER_MODEL
    if sampled is not None and gold_set != sampled.gold_set_sha256:
        return BaselineComparison.OTHER_GOLD_SET
    if sampled is not None and kernel_class not in sampled.requests:
        return BaselineComparison.UNKNOWN_KERNEL_CLASS
    if sampled is not None and sampled.missing(kernel_class):
        return BaselineComparison.PARTIAL_KERNEL_CLASS
    return BaselineComparison.VALID


def is_changed(result: EvalQueryResult, recorded: QueryRequests | None) -> bool:
    """Whether the query sent anything the baseline did not record for it.

    A generation key names its Sample, so a further Sample always counts as changed: it is
    another draw. A result without keys (no Eval Recording) cannot show it is unchanged.
    """
    if recorded is None or result.judgment_key is None:
        return True
    sent = (result.generation_key, result.judgment_key)
    return sent not in zip(recorded.generation, recorded.judgments, strict=True)


def _below_floor(draws: Sequence[EvalQueryResult], floor: float) -> bool:
    """Whether some metric's median over a query's Samples is below the floor. A redraw that
    failed leaves the median unknown, so the query does not clear it."""
    if any(d.error is not None for d in draws):
        return True
    scores = [judged_scores(d) for d in draws]
    return any(statistics.median(s[m] for s in scores if m in s) < floor for m in scores[0])


def _known_good(baseline: Baseline, kernel_class: str | None) -> set[str]:
    """The Known-Good Queries on ``kernel_class``: a class whose own Sample of a query missed
    the floor does not hold it to the measured class's result."""
    known_good = set(baseline.known_good or ())
    sampled = baseline.sampled
    if sampled is None or kernel_class not in sampled.requests:
        return known_good
    floor = baseline.gate_thresholds.min_query_floor
    return known_good - {
        q
        for q, sent in sampled.requests[kernel_class].items()
        if any(s < floor for draws in (sent.scores or {}).values() for s in draws)
    }


def queries_to_redraw(
    results: Sequence[EvalQueryResult], baseline: Baseline, kernel_class: str | None
) -> list[str]:
    """The Known-Good Queries that changed and fell below the floor in one Sample.

    Each gets two more Samples before it can fail the gate. Only for a run that is comparable
    with a version 3 baseline (:func:`comparability`).
    """
    sampled = baseline.sampled
    if sampled is None or kernel_class not in sampled.requests:
        return []
    known_good = _known_good(baseline, kernel_class)
    recorded = sampled.requests[kernel_class]
    floor = baseline.gate_thresholds.min_query_floor
    return [
        r.query_id
        for r in results
        if r.query_id in known_good
        and r.error is None
        and _below_floor([r], floor)
        and is_changed(r, recorded.get(r.query_id))
    ]


@dataclass(frozen=True)
class _Compared:
    """A run compared query by query with a version 3 baseline."""

    results: list[EvalQueryResult]  # each marked with whether and how it differs
    differences: dict[str, MetricDifference]


def _compare(
    results: Sequence[EvalQueryResult],
    draws: Mapping[str, Sequence[EvalQueryResult]],
    sampled: SampledMeasurement,
    kernel_class: str,
) -> _Compared:
    """Compare each judged query with the baseline's scores on the same Kernel Class.

    ``draws`` holds the Samples behind each judged query: its own, and any redraws.
    """
    recorded = sampled.requests[kernel_class]
    baseline = sampled.scores(kernel_class)
    scores = {
        q: [judged_scores(d) for d in query_draws if d.error is None]
        for q, query_draws in draws.items()
    }
    changed = {q for q, (own, *_) in draws.items() if is_changed(own, recorded.get(q))}
    differences: dict[str, MetricDifference] = {}
    per_query: dict[str, dict[str, float]] = {q: {} for q in draws}
    for metric in METRICS:
        before = {q: s[metric] for q, s in baseline.items() if metric in s}
        now = {q: [s[metric] for s in ss if metric in s] for q, ss in scores.items()}
        found = mean_difference(draws, before, now, changed, sampled.noise.get(metric, 0.0))
        if found is None:
            continue
        differences[metric] = msgspec.structs.replace(
            found, mean=round(found.mean, 4), standard_error=round(found.standard_error, 4)
        )
        for q in draws:
            if before.get(q) and now[q]:
                moved = query_difference(before[q], now[q]) if q in changed else 0.0
                per_query[q][metric] = round(moved, 4)
    marked = [
        msgspec.structs.replace(
            r,
            changed=q in changed,
            differences=per_query[q],
            sample_count=len(scores[q]),
        )
        if (q := _label(r)) in draws
        else r
        for r in results
    ]
    return _Compared(marked, differences)


def apply_gate(
    queries: list[GoldQuery],
    results: list[EvalQueryResult],
    baseline: Baseline,
    *,
    partial: bool = False,
    kernel_class: str | None = None,
    gold_set: str | None = None,
    redraws: Sequence[EvalQueryResult] = (),
) -> EvalRunResponse:
    """Apply the baseline file's gate rules to per-query results.

    The gate fails when any query failed (pipeline or judge error, or still degraded
    after its retry), when a metric regressed by more than ``max_regression_delta``, or when a
    query below ``min_query_floor`` (any judged metric) is a Known-Good Query. Below-floor
    queries outside ``known_good`` are reported as Known-Weak and do not fail. Route Accuracy
    is reported alongside and never gates (ADR-0002). ``results[i]`` is the result of
    ``queries[i]``. A ``partial`` run is not comparable with the baseline, so it gets no
    verdict and no regression delta.

    Against a version 3 baseline a metric regresses by its mean difference, in which a query
    that sent nothing new counts as exactly 0. ``redraws`` holds the two further Samples of each
    of :func:`queries_to_redraw`: they count in its difference, and the floor applies to the
    median of the three. A run that is not comparable (:func:`comparability`, from
    ``kernel_class`` and the ``gold_set`` hash) gets no verdict, unless a query failed.

    A version 2 baseline keeps its own rules: a metric regresses by its mean against the
    baseline's mean, one without a baseline mean is not checked, and without ``known_good`` any
    query below the floor fails.
    """
    rules = baseline.gate_thresholds
    judged = [r for r in results if r.error is None]
    failed = len(results) - len(judged)
    comparison = comparability(results, baseline, kernel_class=kernel_class, gold_set=gold_set)
    comparable = baseline.sampled is None or comparison is BaselineComparison.VALID

    means: dict[str, float | None] = {}
    for metric in METRICS:
        values = [v for r in judged if (v := judged_scores(r).get(metric)) is not None]
        means[metric] = round(sum(values) / len(values), 4) if values else None

    draws = {_label(r): [r, *(d for d in redraws if d.query_id == r.query_id)] for r in judged}
    metric_differences: dict[str, MetricDifference] = {}
    if baseline.sampled is None:
        deltas = {
            m: round(mean - baseline.metrics[m], 4)
            for m, mean in means.items()
            if mean is not None and m in baseline.metrics
        }
    else:
        if comparable and kernel_class is not None:
            compared = _compare(results, draws, baseline.sampled, kernel_class)
            results, metric_differences = compared.results, compared.differences
        deltas = {m: d.mean for m, d in metric_differences.items()}
    regression_passed = all(d >= -rules.max_regression_delta for d in deltas.values())

    below_floor = [_label(r) for r in judged if _below_floor([r], rules.min_query_floor)]
    if baseline.known_good is None:
        floor_rule = FloorRule.ANY_QUERY
        floor_failures = below_floor
        known_weak: list[str] = []
    else:
        floor_rule = FloorRule.KNOWN_GOOD
        known_good = _known_good(baseline, kernel_class)
        floor_failures = [
            q
            for q in below_floor
            if q in known_good and _below_floor(draws[q], rules.min_query_floor)
        ]
        known_weak = [q for q in below_floor if q not in known_good]
    floor_passed = not floor_failures
    passed_gate: bool | None = failed == 0 and regression_passed and floor_passed
    if partial or (not comparable and failed == 0):
        passed_gate = None
    min_delta = None if partial or not comparable else min(deltas.values(), default=0.0)

    logger.info(
        "eval_suite_completed",
        total_queries=len(results),
        failed_queries=failed,
        **{f"mean_{m}": v for m, v in means.items()},
        **{f"delta_{m}": d for m, d in deltas.items()},
        passed_gate=passed_gate,
        comparison=comparison,
        floor_rule=floor_rule,
        floor_failures=len(floor_failures),
        known_weak=len(known_weak),
        redraws=len(redraws),
    )

    drawn = [*results, *redraws]
    usage_by_model = merge_usage(r.usage_by_model for r in drawn)
    return EvalRunResponse(
        total_queries=len(results),
        passed_gate=passed_gate,
        partial=partial,
        regression_delta=min_delta,
        mean_faithfulness=means["faithfulness"],
        mean_context_precision=means["context_precision"],
        mean_answer_relevance=means["answer_relevance"],
        mean_answer_correctness=means["answer_correctness"],
        failed_queries=failed,
        results=results,
        route_accuracy_floor=rules.route_accuracy_floor,
        **_route_accuracy(queries, results),
        **_graph_recall(queries, results),
        answers_by_model=model_mix(drawn),
        usage_by_model=usage_by_model,
        total_usage=total_usage(usage_by_model) or _nothing_spent(drawn),
        saved_usage=saved_usage(drawn),
        floor_rule=floor_rule,
        floor_failures=floor_failures,
        known_weak=known_weak,
        kernel_class=kernel_class,
        gold_set_sha256=gold_set,
        comparison=comparison,
        metric_differences={} if partial else metric_differences,
        redraws=list(redraws),
    )


def _label(result: EvalQueryResult) -> str:
    """A result's Gold Set id; the query text only for results recorded without one."""
    return result.query_id or result.query


def _route_accuracy(queries: list[GoldQuery], results: list[EvalQueryResult]) -> dict[str, Any]:
    """Route Accuracy fields over the scored queries.

    A query is scored when it is outside the chitchat Slice (routed deterministically, never
    by Jev), its pipeline ran, and Jev chose the Route. Pipeline errors and unverified
    fallback routes are counted instead, so an outage cannot read as accurate routing.
    """
    routed = [(q, r) for q, r in zip(queries, results, strict=True) if q.slice != "chitchat"]
    errored = sum(r.chosen_route is None for _, r in routed)
    ran = [(q, r) for q, r in routed if r.chosen_route is not None]
    scored = [(q, r) for q, r in ran if r.route_verified]

    by_slice: dict[str, list[bool]] = {}
    for q, r in scored:
        by_slice.setdefault(q.slice, []).append(r.chosen_route == q.expected_route)
    hits = sum(ok for oks in by_slice.values() for ok in oks)
    return {
        "route_accuracy": round(hits / len(scored), 4) if scored else None,
        "route_accuracy_by_slice": {s: round(sum(o) / len(o), 4) for s, o in by_slice.items()},
        "route_accuracy_scored": len(scored),
        "route_accuracy_unverified": len(ran) - len(scored),
        "route_accuracy_errored": errored,
        "misroutes": [
            Misroute(
                query_id=q.id,
                slice=q.slice,
                chosen_route=r.chosen_route,
                expected_route=q.expected_route,
            )
            for q, r in scored
            if r.chosen_route is not None and r.chosen_route != q.expected_route
        ],
    }


def _graph_recall(queries: list[GoldQuery], results: list[EvalQueryResult]) -> dict[str, Any]:
    """Graph Recall fields: per-query means, overall and per Slice. Advisory, never gates."""
    by_slice: dict[str, list[float]] = {}
    for q, r in zip(queries, results, strict=True):
        if r.graph_recall is not None:
            by_slice.setdefault(q.slice, []).append(r.graph_recall)
    scored = [v for vs in by_slice.values() for v in vs]
    return {
        "graph_recall": round(sum(scored) / len(scored), 4) if scored else None,
        "graph_recall_by_slice": {s: round(sum(v) / len(v), 4) for s, v in by_slice.items()},
        "graph_recall_scored": len(scored),
    }


def model_mix(results: list[EvalQueryResult]) -> dict[str, int]:
    """Answers per model (see :func:`lattice_rag.vocabulary.answered_by`), most answers first."""
    counts = Counter(who for r in results if (who := answered_by(r.provider, r.model)) is not None)
    return dict(counts.most_common())


def saved_usage(results: list[EvalQueryResult]) -> TokenUsage | None:
    """The tokens replayed answers cost when recorded; ``None`` when nothing was replayed or
    no replayed answer had reported usage."""
    saved = [r.saved_usage for r in results if r.saved_usage is not None]
    return sum(saved, TokenUsage()) if saved else None


def _nothing_spent(results: list[EvalQueryResult]) -> TokenUsage | None:
    """Zero tokens when every query was replayed or needed no model (chitchat); ``None``, for
    unknown, when a call may have been made that reported no usage."""
    if any(r.replayed for r in results) and all(
        r.replayed or (r.error is None and r.model is None) for r in results
    ):
        return TokenUsage(prompt=0, completion=0, total=0)
    return None
