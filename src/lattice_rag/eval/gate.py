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
  "sampled": {                                       # see SampledMeasurement
     "recording": {"file": str, "sha256": str},
     "gold_set_version": str, "gold_set_sha256": str,
     "queries": {id: {metric: [float, float]}},      # one score per Sample
     "requests": {kernel_class: {id: {...}}},        # see QueryRequests
     "noise": {metric: float}, "tolerance_rule": str,
     "route_accuracy_samples": [float, ...], "route_accuracy": float | null}}
```

``lattice-rag measure-baseline`` writes all of it from two Samples (``eval/measurement.py``)
except the floors and the per-query pass thresholds, which are policy and are set by hand.
``known_good`` lets the gate fail on new failures rather than on every hard query.

Version 2 files still load, and both versions gate by the same rules until #80. They hold
``measurement`` (three runs' means) instead of ``sampled``, ``known_good`` may be absent (then
any query below the floor fails), and so may ``pinned_model`` (then it is the default Model
Pool's first member).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Final

import msgspec
import structlog

from lattice_rag.api.dtos import EvalQueryResult, EvalRunResponse, FloorRule, Misroute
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


class RecordingRef(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """The Eval Recording a baseline was measured from."""

    file: str  # its name, without the folder it was in
    sha256: str


class QueryRequests(msgspec.Struct, frozen=True, forbid_unknown_fields=True, omit_defaults=True):
    """What one Kernel Class's Samples sent for one query, by Eval Recording key: a later run
    that sent the same did not change the query."""

    # The generation request of each Sample, in order; empty when no model answers (chitchat)
    generation: list[str] = []
    # The judge's request of each Sample. It holds the context, the answer, the reference
    # answer and the questions
    judgments: list[str] = []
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
    # Kernel Class -> Gold Set id -> what was sent for it. The first class is the measured one
    requests: dict[str, dict[str, QueryRequests]]
    # Metric -> standard deviation of one query's score between Samples
    noise: dict[str, float]
    tolerance_rule: str
    route_accuracy_samples: list[float] = []  # advisory: never part of the tolerance
    route_accuracy: float | None = None

    def prompts(self, kernel_class: str) -> dict[str, str]:
        """Each generated query's Sample 0 request key on ``kernel_class``."""
        sent = self.requests[kernel_class]
        return {q: r.generation[0] for q, r in sent.items() if r.generation}

    def scores(self, kernel_class: str) -> dict[str, dict[str, list[float]]]:
        """Each query's scores per metric and Sample, as they are on ``kernel_class``."""
        sent = self.requests[kernel_class]
        return {q: sent[q].scores or measured for q, measured in self.queries.items() if q in sent}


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
    # The Pinned Eval Model every Live Tier answer comes from, as an LLM_POOL member
    # (``provider:model[@thinking]``). None: the default Model Pool's first member.
    pinned_model: str | None = None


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


def apply_gate(
    queries: list[GoldQuery],
    results: list[EvalQueryResult],
    baseline: Baseline,
    *,
    partial: bool = False,
) -> EvalRunResponse:
    """Apply the baseline file's gate rules to per-query results.

    The gate fails when any query failed (pipeline or judge error, or still degraded
    after its retry), when a mean drops more than ``max_regression_delta`` below its
    baseline, or when a query below ``min_query_floor`` (any judged metric) is a
    Known-Good Query. Below-floor queries outside ``known_good`` are reported as
    Known-Weak and do not fail. A baseline without ``known_good`` applies the legacy
    rule: any query below the floor fails. A metric without a baseline mean is
    reported but not regression-checked. Route Accuracy is reported alongside and never
    gates (ADR-0002). ``results[i]`` is the result of ``queries[i]``. A ``partial`` run is not
    comparable with the baseline, so it gets no verdict and no regression delta.
    """
    rules = baseline.gate_thresholds
    judged = [r for r in results if r.error is None]
    failed = len(results) - len(judged)

    means: dict[str, float | None] = {}
    for metric in METRICS:
        values = [v for r in judged if (v := judged_scores(r).get(metric)) is not None]
        means[metric] = round(sum(values) / len(values), 4) if values else None

    deltas = {
        m: round(mean - baseline.metrics[m], 4)
        for m, mean in means.items()
        if mean is not None and m in baseline.metrics
    }
    regression_passed = all(d >= -rules.max_regression_delta for d in deltas.values())
    below_floor = [
        r for r in judged if any(s < rules.min_query_floor for s in judged_scores(r).values())
    ]
    if baseline.known_good is None:
        floor_rule = FloorRule.ANY_QUERY
        floor_failures = [_label(r) for r in below_floor]
        known_weak: list[str] = []
    else:
        floor_rule = FloorRule.KNOWN_GOOD
        known_good = set(baseline.known_good)
        floor_failures = [_label(r) for r in below_floor if r.query_id in known_good]
        known_weak = [_label(r) for r in below_floor if r.query_id not in known_good]
    floor_passed = not floor_failures
    passed_gate = None if partial else failed == 0 and regression_passed and floor_passed
    min_delta = None if partial else min(deltas.values(), default=0.0)

    logger.info(
        "eval_suite_completed",
        total_queries=len(results),
        failed_queries=failed,
        **{f"mean_{m}": v for m, v in means.items()},
        **{f"delta_{m}": d for m, d in deltas.items()},
        passed_gate=passed_gate,
        floor_rule=floor_rule,
        floor_failures=len(floor_failures),
        known_weak=len(known_weak),
    )

    usage_by_model = merge_usage(r.usage_by_model for r in results)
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
        answers_by_model=model_mix(results),
        usage_by_model=usage_by_model,
        total_usage=total_usage(usage_by_model) or _nothing_spent(results),
        saved_usage=saved_usage(results),
        floor_rule=floor_rule,
        floor_failures=floor_failures,
        known_weak=known_weak,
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
