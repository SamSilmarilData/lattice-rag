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
     "prompts": {kernel_class: {id: str}},           # Sample 0's generation request keys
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

from pathlib import Path
from typing import Final

import msgspec

from lattice_rag.api.dtos import EvalQueryResult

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


class SampledMeasurement(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """What a version 3 baseline was measured from: two Samples of one Live Tier run."""

    recording: RecordingRef
    gold_set_version: str
    gold_set_sha256: str
    # Gold Set id -> metric -> its score in each Sample, in order: as many scores as Samples
    queries: dict[str, dict[str, list[float]]]
    # Kernel Class -> Gold Set id -> Sample 0's generation request, by its Eval Recording key.
    # Queries no model answers (chitchat) have none
    prompts: dict[str, dict[str, str]]
    # Metric -> standard deviation of one query's score between Samples
    noise: dict[str, float]
    tolerance_rule: str
    route_accuracy_samples: list[float] = []  # advisory: never part of the tolerance
    route_accuracy: float | None = None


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
