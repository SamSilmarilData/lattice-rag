"""Measuring a version 3 baseline from two Samples of one Live Tier run (#79), and accepting a
deliberate change into it (#85).

``lattice-rag eval --samples 2 --output run.json`` draws the Samples and ``lattice-rag
measure-baseline run.json`` turns them into a baseline that says what it measured: the Pinned
Eval Model, the Eval Recording, each query's scores and prompt, and each metric's noise.
``lattice-rag accept-baseline run.json`` takes the same kind of run after a change and replaces
only the results of the queries the change affected.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Final, get_args

import msgspec

from lattice_rag.api.dtos import EvalCompletion, EvalRunResponse
from lattice_rag.eval.arms import setting_differences, shipped_arm
from lattice_rag.eval.comparison import sample_noise
from lattice_rag.eval.files import staged
from lattice_rag.eval.gate import (
    METRICS,
    Baseline,
    BaselineError,
    QueryRequests,
    RecordingRef,
    SampledMeasurement,
    apply_gate,
    judged_scores,
    load_baseline,
    queries_to_redraw,
)
from lattice_rag.eval.gold_set import GoldSet, gold_set_sha256
from lattice_rag.eval.ledger import (
    DecisionLedger,
    LedgerEntry,
    decisions_used,
    ledger_beside,
    load_ledger_of,
)
from lattice_rag.eval.recording import EvalRecording, lines_of
from lattice_rag.vocabulary import Route

BASELINE_VERSION: Final = "3.0.0"
BASELINE_SAMPLES: Final = 2
MIN_TOLERANCE: Final = 0.01
ROUTES: Final[tuple[str, ...]] = get_args(Route)
TOLERANCE_RULE: Final = (
    "max_regression_delta = 2 x the standard error of a mean difference when every query is "
    "redrawn with one candidate Sample, sd x sqrt((1/2 + 1/1) / n), for the metric where it is "
    "largest, rounded up to 0.01 (minimum 0.01); sd = root mean square over the n judged queries "
    "of the per-query sample standard deviation between the two Samples"
)


def read_reports(path: Path) -> list[EvalRunResponse]:
    """The reports in an ``eval --output`` file: one, or a list with one per Sample."""
    try:
        reports = msgspec.json.decode(
            path.read_bytes(), type=EvalRunResponse | list[EvalRunResponse]
        )
    except msgspec.DecodeError as e:
        raise BaselineError(f"{path} is not an `eval --output` report: {e}") from e
    return reports if isinstance(reports, list) else [reports]


def measure_baseline(
    path: Path,
    reports: Sequence[EvalRunResponse],
    recording_path: Path,
    gold_set: GoldSet,
    measured_at: str,
) -> Baseline:
    """Rewrite the baseline file at ``path`` as a version 3 one measured from ``reports``, and
    the Decision Ledger beside it with the decisions of Sample 0.

    The floor, the per-query pass thresholds and the exclusions from Known-Good are set by hand
    and stay as they are.

    Raises:
        BaselineError: The reports are not two complete Samples of all of ``gold_set`` from the
            baseline's model, ``recording_path`` does not hold their answers, or an exclusion
            names a query that ``gold_set`` lacks. The file is left as it was.
    """
    baseline = load_baseline(path)
    model, kernel, judged = _whole_samples(baseline, reports, gold_set)
    recording = _recording_behind(recording_path, reports)
    requests = _requests(reports)

    queries = _per_query(judged)
    if gone := sorted(baseline.known_good_exclusions.keys() - queries.keys()):
        raise BaselineError(
            f"known_good_exclusions names {', '.join(gone)}, which this Gold Set lacks: remove it "
            f"from {path} and run this again."
        )
    summary = _summarize(queries)
    accuracies, accuracy = _route_accuracy(reports)
    pinned = baseline.pinned_model or model
    sampled = SampledMeasurement(
        recording=recording,
        gold_set_version=gold_set.version,
        gold_set_sha256=gold_set_sha256(gold_set),
        queries=queries,
        requests={kernel: requests},
        noise=summary.noise,
        tolerance_rule=TOLERANCE_RULE,
        pinned_model=pinned,
        routes=list(ROUTES),
        route_accuracy_samples=accuracies,
        route_accuracy=accuracy,
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("measurement", None)
    data.pop("notes", None)  # they are about results that are replaced here
    data |= {
        "version": next_version(baseline),
        "updated_at": measured_at,
        "total_queries": len(queries),
        "pinned_model": pinned,
        "metrics": summary.means,
        "known_good": [q for q, scores in queries.items() if _is_known_good(q, scores, baseline)],
        "sampled": msgspec.to_builtins(sampled),
    }
    data["gate_thresholds"]["max_regression_delta"] = summary.tolerance
    return write_baseline(path, data, _decisions(requests, recording_path))


def add_kernel_class(
    path: Path, reports: Sequence[EvalRunResponse], recording_path: Path
) -> tuple[Baseline, str]:
    """Add what the Kernel Class ``reports`` ran on sent to a version 3 baseline. A class that an
    accepted change left without some queries is replaced as a whole, never filled in: its other
    entries can hold scores that today's scoring code would not give.

    The measured scores, noise and tolerance stay. A query for which this class sent something
    else than the measured class keeps its own Sample 0 scores beside its requests, so later runs
    on this class are never compared with another class's result. The recording reference moves to
    ``recording_path``, which must be the measured recording with only new entries added. The
    Decision Ledger gets the decisions only this class needed.

    Returns:
        The new baseline and the class added.

    Raises:
        BaselineError: The baseline is not version 3 or already covers the class, its Decision
            Ledger is missing or malformed, or the run is not a complete Sample 0 of its queries
            from its model. The files are left as they were.
    """
    baseline = load_baseline(path)
    sampled = baseline.sampled
    if sampled is None:
        raise BaselineError(f"{path} is no version 3 baseline: measure one first.")
    if not reports or reports[0].sample != 0:
        raise BaselineError("A Kernel Class is added from Sample 0, which this report lacks.")
    report = reports[0]
    _refuse_another_basis(baseline, sampled, [report], report.gold_set_sha256)
    _refuse_unless_whole(report)
    _pinned_label(baseline, [report])
    _refuse_other_settings(baseline, [report])
    kernel = _kernel_class([report])
    if kernel in sampled.requests and not sampled.missing(kernel):
        raise BaselineError(f"The baseline already covers Kernel Class {kernel}.")
    recording = _recording_behind(recording_path, [report])
    requests = _added_requests(report, next(iter(sampled.requests.values())))
    _refuse_unless_continued(recording_path, sampled.recording)
    # The run's answers win over filled ones; those of the measured classes are the same
    ledger = _decisions(requests, recording_path) | DecisionLedger.load(ledger_beside(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["version"] = next_version(baseline)
    data["sampled"]["requests"][kernel] = msgspec.to_builtins(requests)
    data["sampled"]["recording"] = msgspec.to_builtins(recording)
    return write_baseline(path, data, ledger), kernel


@dataclass(frozen=True)
class Accepted:
    """What :func:`accept_change` changed."""

    baseline: Baseline
    queries: list[str]  # the affected ones, whose results were replaced
    # Every other Kernel Class, with how many queries it still has results for
    other_classes: dict[str, int]


def accept_change(
    path: Path,
    reports: Sequence[EvalRunResponse],
    recording_path: Path,
    gold_set: GoldSet,
    accepted_at: str,
    reason: str | None = None,
) -> Accepted:
    """Replace the results of the queries that ``reports`` sent something new for.

    ``reports`` are what :func:`measure_baseline` takes: two complete Samples of all of
    ``gold_set``, made on a copy of the baseline's recording. So they replay every other query,
    whose entries stay as they are. A query is affected when a generation request, a judge
    request, or a Route or Noul decision of either Sample differs from the recorded one.

    The means and Route Accuracy follow from the new results. The noise and the tolerance stay
    those of the last full measure, so an accepted change does not loosen the gate it is judged
    by. Every other Kernel Class loses its entries for the affected queries, as what it sends for
    them is not known any more, and gets no verdict until it is added again. Its other entries
    still say truly what it sent. The replaced decisions stay in the Decision Ledger until
    :func:`prune_ledger`.

    Raises:
        BaselineError: The run is not such a run (or its recording not such a copy), or changed
            nothing, the model, Gold Set or Route
            set is not the measured one, or the gate fails and there is no ``reason``. The files
            are left as they were.
    """
    baseline = load_baseline(path)
    sampled = baseline.sampled
    if sampled is None:
        raise BaselineError(f"{path} is no version 3 baseline: measure one first.")
    _refuse_another_basis(baseline, sampled, reports, gold_set_sha256(gold_set))
    _, kernel, judged = _whole_samples(baseline, reports, gold_set)
    measured_class = next(iter(sampled.requests))
    if kernel != measured_class:
        raise BaselineError(
            f"The baseline was measured on Kernel Class {measured_class}, and this run is from "
            f"{kernel}: make the run on {measured_class}, or measure a new baseline here."
        )
    scores = _per_query(judged)
    if set(scores) != set(sampled.queries):
        raise BaselineError("This run does not cover the baseline's queries.")
    recording = _recording_behind(recording_path, reports)
    _refuse_unless_continued(recording_path, sampled.recording)
    requests = _requests(reports)
    recorded = sampled.requests[kernel]
    affected = [q for q in sampled.queries if requests[q] != recorded[q]]
    if not affected:
        raise BaselineError(
            "Every query sent what the baseline recorded, so there is nothing to accept."
        )
    _refuse_moved(sampled, scores, requests, recorded)
    load_ledger_of(path, baseline)  # refuses one that is not this baseline's
    failures = _gate_failures(baseline, reports, gold_set, kernel)
    reason = (reason or "").strip()
    if failures and not reason:
        raise BaselineError(
            f"The gate fails for this run ({'; '.join(failures)}). To accept it all the same, say "
            "why with --reason."
        )

    data = json.loads(path.read_text(encoding="utf-8"))
    updated = data["sampled"]
    for q in affected:
        updated["queries"][q] = scores[q]
        updated["requests"][kernel][q] = msgspec.to_builtins(requests[q])
    others = {k: sent for k, sent in updated["requests"].items() if k != kernel}
    for sent in others.values():
        for q in affected:
            sent.pop(q, None)
    # One with nothing left would read as covered, with every query drifted
    updated["requests"] = {kernel: updated["requests"][kernel]} | {
        k: sent for k, sent in others.items() if sent
    }
    updated["recording"] = msgspec.to_builtins(recording)
    updated["route_accuracy_samples"], updated["route_accuracy"] = _route_accuracy(reports)
    known_good = set(baseline.known_good or ())
    note = f"{accepted_at}: accepted {len(affected)} of {len(scores)} queries"
    note += f" ({', '.join(affected)}) on {kernel}."
    note += f" No longer covered: {', '.join(others)}." if others else ""
    note += f" The gate failed ({'; '.join(failures)})." if failures else ""
    note += f" Reason: {reason}" if reason else ""
    data |= {
        "version": next_version(baseline),
        "updated_at": accepted_at,
        "metrics": _summarize(updated["queries"]).means,
        "known_good": [
            q
            for q in sampled.queries
            if (_is_known_good(q, scores[q], baseline) if q in affected else q in known_good)
        ],
        "notes": [*baseline.notes, note],
    }
    # An affected query's new answer wins over a leftover one to the same request
    ledger = _decisions({q: requests[q] for q in affected}, recording_path)
    ledger |= DecisionLedger.load(ledger_beside(path))
    return Accepted(
        write_baseline(path, data, ledger), affected, {k: len(sent) for k, sent in others.items()}
    )


def prune_ledger(path: Path) -> list[LedgerEntry]:
    """Remove the decisions that no Kernel Class of the baseline at ``path`` uses from the
    Decision Ledger beside it, filled ones included, and return them.

    Raises:
        BaselineError: The baseline is not version 3, or the ledger is missing or malformed or
            lacks a decision the baseline used. The files are left as they were.
    """
    baseline = load_baseline(path)
    if baseline.sampled is None:
        raise BaselineError(f"{path} is no version 3 baseline, so no Decision Ledger is its own.")
    load_ledger_of(path, baseline)  # refuses one that is not this baseline's
    held, needed = DecisionLedger.load(ledger_beside(path)), decisions_used(baseline)
    removed = [e for e in held.entries() if e.key not in needed]
    if removed:
        used = DecisionLedger(e for e in held.entries() if e.key in needed)
        write_baseline(path, json.loads(path.read_text(encoding="utf-8")), used)
    return removed


def _refuse_another_basis(
    baseline: Baseline,
    sampled: SampledMeasurement,
    reports: Sequence[EvalRunResponse],
    gold_set: str | None,
) -> None:
    """Refuse a run beside which no recorded result stands (ADR-0007): the kept ones would be of
    another model, Gold Set or Route set. ``gold_set`` is the run's, by its content hash."""
    changed = []
    if baseline.pinned_model != sampled.pinned_model:
        changed.append(
            f"it was measured with {sampled.pinned_model}, and now pins {baseline.pinned_model}"
        )
    # An arm that named its model changed nothing: _pinned_label says how to run it instead
    ran = {r.pinned_model for r in reports if r.arm is None or not r.arm.model_named}
    if other := sorted(m or "the Model Pool" for m in ran - {baseline.pinned_label()}):
        changed.append(f"it pins {baseline.pinned_label()}, and {', '.join(other)} answered")
    if gold_set != sampled.gold_set_sha256:
        changed.append("the Gold Set is not the one it was measured on")
    if set(ROUTES) != set(sampled.routes):
        changed.append(f"the Routes were {', '.join(sampled.routes)} and are {', '.join(ROUTES)}")
    if changed:
        raise BaselineError(
            f"This run cannot go into the baseline: {'; '.join(changed)}. A full re-measure "
            "is needed: `lattice-rag eval --samples 2`, then `lattice-rag measure-baseline`."
        )


def _refuse_moved(
    sampled: SampledMeasurement,
    scores: Mapping[str, Mapping[str, Sequence[float]]],
    requests: Mapping[str, QueryRequests],
    recorded: Mapping[str, QueryRequests],
) -> None:
    """Refuse a run in which the same answers to the same requests scored otherwise. The gate
    counts such a query as unchanged, and the kept scores would not be those of this code."""
    moved = [
        q
        for q, sent in requests.items()
        if (sent.generation, sent.judgments) == (recorded[q].generation, recorded[q].judgments)
        and scores[q] != sampled.queries[q]
    ]
    if moved:
        raise BaselineError(
            f"{', '.join(moved)} sent what the baseline recorded and scored differently: the "
            "scoring of recorded judgments has changed. A full re-measure is needed; it replays "
            "what is recorded."
        )


def _gate_failures(
    baseline: Baseline, reports: Sequence[EvalRunResponse], gold_set: GoldSet, kernel: str
) -> list[str]:
    """Why each Sample fails ``baseline``'s gate, if it does. The gate is applied here again: a
    report's own verdict can be of another baseline file, or of one edited since."""
    by_id = {q.id: q for q in gold_set.queries}
    failures = []
    for report in reports:
        redrawn = {r.query_id for r in report.redraws}
        if redrawn != set(queries_to_redraw(report.results, baseline, kernel)):
            raise BaselineError(
                f"Sample {report.sample} was gated on another baseline: other Known-Good Queries "
                "were redrawn than this one asks for. Make the run again with this --baseline; "
                "recorded calls replay."
            )
        gated = apply_gate(
            [by_id[r.query_id or ""] for r in report.results],
            report.results,
            baseline,
            kernel_class=kernel,
            gold_set=report.gold_set_sha256,
            redraws=report.redraws,
        )
        if gated.passed_gate:
            continue
        tolerance = baseline.gate_thresholds.max_regression_delta
        why = [
            f"{metric} {d.mean:+.4f} with a tolerance of {tolerance}"
            for metric, d in gated.metric_differences.items()
            if d.mean < -tolerance
        ]
        if gated.floor_failures:
            why.append(f"below the floor: {', '.join(gated.floor_failures)}")
        failures.append(f"Sample {report.sample}: {', '.join(why)}")
    return failures


def _route_accuracy(reports: Sequence[EvalRunResponse]) -> tuple[list[float], float | None]:
    """Route Accuracy of each Sample that has one, and their mean."""
    accuracies = [r.route_accuracy for r in reports if r.route_accuracy is not None]
    return accuracies, round(statistics.fmean(accuracies), 4) if accuracies else None


def _decisions(requests: Mapping[str, QueryRequests], recording_path: Path) -> DecisionLedger:
    recording = EvalRecording(recording_path, may_call=frozenset())
    return DecisionLedger.of_sample_0(requests, recording)


def next_version(baseline: Baseline) -> str:
    """The version of the baseline that is about to replace ``baseline``.

    A published recording's tag names its baseline's version, so what follows a published
    baseline gets the next minor version. One that was never published is simply replaced.
    """
    sampled = baseline.sampled
    if sampled is None:
        return BASELINE_VERSION
    if sampled.recording.published is None:
        return baseline.version
    major, minor = baseline.version.split("-")[0].split(".")[:2]
    return f"{major}.{int(minor) + 1}.0"


def write_baseline(path: Path, data: dict[str, object], ledger: DecisionLedger) -> Baseline:
    """Write the baseline file at ``path`` and the Decision Ledger beside it: both or neither.

    They belong together, and a mismatch cannot always be seen: another recording can hold
    other answers to the same requests.

    Raises:
        BaselineError: One of them cannot be written. Both are as they were.
    """
    target, ledger_file = path.resolve(), ledger_beside(path).resolve()
    unchanged = "nothing was changed"
    for file in (target, ledger_file):
        if file.exists() and not os.access(file, os.W_OK):
            raise BaselineError(f"{file} cannot be written; {unchanged}.")
    content = (json.dumps(data, indent=2) + "\n").encode()
    try:
        # Everything is on disk, the way back included, before the first file changes
        old = staged(ledger_file.read_bytes(), ledger_file) if ledger_file.exists() else None
        with (
            staged(content, target) as new_baseline,
            staged(ledger.encoded(), ledger_file) as new_ledger,
            old or nullcontext() as old_ledger,
        ):
            os.replace(new_ledger, ledger_file)
            try:
                os.replace(new_baseline, target)
            except OSError:
                if old_ledger is None:
                    ledger_file.unlink()
                else:
                    os.replace(old_ledger, ledger_file)
                raise
    except OSError as e:
        raise BaselineError(f"Cannot write {target} and its ledger ({e}); {unchanged}.") from e
    return load_baseline(path)


@dataclass(frozen=True)
class _Summary:
    """The statistics of a baseline: mean and noise per metric, and the tolerance."""

    means: dict[str, float]
    noise: dict[str, float]
    tolerance: float


def _summarize(queries: Mapping[str, Mapping[str, Sequence[float]]]) -> _Summary:
    """Derive the statistics from each query's scores per metric and Sample (``TOLERANCE_RULE``)."""
    per_query = 1 / BASELINE_SAMPLES + 1  # one candidate Sample
    means: dict[str, float] = {}
    noise: dict[str, float] = {}
    widest = 0.0
    for metric in METRICS:
        draws = [scores[metric] for scores in queries.values() if metric in scores]
        if not draws:
            continue
        sd = sample_noise(draws)
        means[metric] = round(statistics.fmean(s for d in draws for s in d), 4)
        noise[metric] = round(sd, 4)
        widest = max(widest, 2 * sd * math.sqrt(per_query / len(draws)))
    # The inner round drops floating-point dust that would push a whole hundredth up by one
    tolerance = max(MIN_TOLERANCE, math.ceil(round(widest * 100, 6)) / 100)
    return _Summary(means, noise, tolerance)


def _whole_samples(
    baseline: Baseline, reports: Sequence[EvalRunResponse], gold_set: GoldSet
) -> tuple[str, str, list[dict[str, dict[str, float]]]]:
    """Refuse anything but Samples 0 and 1 of all of ``gold_set``, complete, from one model and
    on one Kernel Class.

    Returns:
        The model, the Kernel Class and, per Sample, each query's scores.
    """
    drawn = [r.sample for r in reports]
    if drawn != list(range(BASELINE_SAMPLES)):
        raise BaselineError(
            f"A baseline is measured from Samples 0 and 1 of one run, and this report holds "
            f"{', '.join(map(str, drawn)) or 'none'}. Draw them with `lattice-rag eval "
            f"--samples {BASELINE_SAMPLES} --output <file>`: recorded Samples are replayed."
        )
    for report in reports:
        _refuse_unless_whole(report)
    model = _pinned_label(baseline, reports)
    _refuse_other_settings(baseline, reports)
    kernel = _kernel_class(reports)
    judged = [{r.query_id or "": judged_scores(r) for r in report.results} for report in reports]
    first, second = judged
    if {q: set(s) for q, s in first.items()} != {q: set(s) for q, s in second.items()}:
        raise BaselineError("The two Samples cover different queries or metrics.")
    used = gold_set_sha256(gold_set)
    if any(r.gold_set_sha256 != used for r in reports):
        raise BaselineError(
            "This run used another Gold Set than the one given here: a different --dataset, or "
            "the file was edited since."
        )
    return model, kernel, judged


def _per_query(
    judged: Sequence[Mapping[str, Mapping[str, float]]],
) -> dict[str, dict[str, list[float]]]:
    """Each query's scores per metric, one per Sample, in Gold Set order."""
    first = judged[0]
    return {q: {m: [scores[q][m] for scores in judged] for m in first[q]} for q in first}


def _is_known_good(q: str, scores: Mapping[str, Sequence[float]], baseline: Baseline) -> bool:
    """Whether every metric is at or above the floor in every Sample, and nobody took the query
    off Known-Good."""
    floor = baseline.gate_thresholds.min_query_floor
    return q not in baseline.known_good_exclusions and all(
        s >= floor for draws in scores.values() for s in draws
    )


def _refuse_unless_whole(report: EvalRunResponse) -> None:
    """Refuse a Sample that lacks a result or a score for some Gold Set query."""
    name = f"Sample {report.sample}"
    if report.partial:
        raise BaselineError(
            f"{name} is partial: it covers only the queries its run was limited to. "
            "A baseline needs the whole Gold Set."
        )
    if report.completion != EvalCompletion.COMPLETE:
        raise BaselineError(
            f"{name} is incomplete ({report.completion}): it lacks results for "
            f"{len(report.not_reached)} of its queries. Run the same command again to finish it."
        )
    failed = [f"{r.query_id} ({r.error})" for r in report.results if not judged_scores(r)]
    if failed or not report.results:
        raise BaselineError(
            f"{name} is incomplete: no scores for {', '.join(failed) or 'any query'}. Run the "
            "same command again: failures are not recorded, so only those queries are redrawn."
        )
    unverified = [r.query_id or "" for r in report.results if r.unverified]
    if unverified:
        raise BaselineError(
            f"{name} is incomplete: Jev could not decide the Route or Chunks of "
            f"{', '.join(unverified)}. Run the same command again to ask it again."
        )


def _pinned_label(baseline: Baseline, reports: Sequence[EvalRunResponse]) -> str:
    """The one model every answer came from, which is the one the baseline pins if it pins any."""
    if any(r.arm is not None and r.arm.model_named for r in reports):
        raise BaselineError(
            "This run is an Experiment Arm that named its model with --model, which never becomes "
            "the baseline's. Run it again without --model."
        )
    pinned = {r.pinned_model for r in reports}
    model = next(iter(pinned))
    if model is None or len(pinned) > 1 or any(set(r.answers_by_model) - {model} for r in reports):
        answered = {who for r in reports for who in r.answers_by_model}
        raise BaselineError(
            "A baseline needs every answer from one Pinned Eval Model; these came from "
            f"{', '.join(sorted(answered)) or 'none'}."
        )
    expected = baseline.pinned_label()
    if expected is not None and expected != model:
        raise BaselineError(f"The baseline pins {expected}, but {model} answered.")
    return model


def _refuse_other_settings(baseline: Baseline, reports: Sequence[EvalRunResponse]) -> None:
    """Refuse an Experiment Arm: a baseline describes what the code does by default. The default is
    the code's, as the environment can hold the very override the run was made with."""
    for report in reports:
        if report.arm is None:
            raise BaselineError(
                f"Sample {report.sample} does not say which settings it ran with. Make it again "
                "with `lattice-rag eval --output`; recorded calls replay."
            )
        shipped = shipped_arm(report.arm.model, baseline.pinned_model)
        if changed := setting_differences(report.arm, shipped):
            raise BaselineError(
                f"Sample {report.sample} was made with settings other than the shipped defaults, "
                f"which a baseline describes: {', '.join(changed)}, each as (this run, default). "
                "Run it again without those options and environment variables. To adopt one, "
                "change its default in the code first."
            )


def _kernel_class(reports: Sequence[EvalRunResponse]) -> str:
    kernels = {r.kernel_class for r in reports}
    kernel = next(iter(kernels))
    if kernel is None or len(kernels) > 1:
        raise BaselineError(
            "The prompts belong to one Kernel Class, and this run names "
            f"{', '.join(sorted(k or 'an unknown one' for k in kernels))}."
        )
    return kernel


def _requests(reports: Sequence[EvalRunResponse]) -> dict[str, QueryRequests]:
    """What each query sent, one entry per report. ``reports`` name every judgment
    (:func:`_recording_behind`)."""
    sent: dict[str, QueryRequests] = {}
    for report in reports:
        for r in report.results:
            query = sent.setdefault(
                r.query_id or "", QueryRequests(generation=[], judgments=[], decisions=[])
            )
            if r.judgment_key is not None:
                query.generation.append(r.generation_key)
                query.judgments.append(r.judgment_key)
                query.decisions.append(r.decision_keys)
    return sent


def _added_requests(
    report: EvalRunResponse, measured: Mapping[str, QueryRequests]
) -> dict[str, QueryRequests]:
    """What an added class sent in Sample 0. Where it sent what the measured class did, the same
    Samples stand behind it; elsewhere its own scores do. Its Sample 0 decisions are always its
    own: Noul can keep the same Chunks of other candidates."""
    added = _requests([report])
    for r in report.results:
        q = r.query_id or ""
        own, first = added[q], measured.get(q)
        if first and (own.generation, own.judgments) == (first.generation[:1], first.judgments[:1]):
            added[q] = msgspec.structs.replace(
                first, decisions=[*own.decisions, *first.decisions[1:]]
            )
        else:
            scores = {m: [s] for m, s in judged_scores(r).items()}
            added[q] = msgspec.structs.replace(own, scores=scores)
    return added


def _refuse_unless_continued(path: Path, measured: RecordingRef) -> None:
    """Refuse a recording that is not the baseline's with entries only added. In any other, the
    queries nothing changed for could have been answered again."""
    if lines_of(path, measured.sha256) is None:
        how = "" if measured.published is None else " (`lattice-rag fetch-recording`)"
        raise BaselineError(
            f"The Eval Recording {path} does not start with the baseline's ({measured.file}). "
            f"Make the run on a copy of that file{how}."
        )


def _recording_behind(path: Path, reports: Sequence[EvalRunResponse]) -> RecordingRef:
    """A reference to the recording at ``path``, once it is known to hold what ``reports`` scored.

    A generation key says only what was asked, and another recording can hold another answer to
    it. The judge's request holds the answer itself, so its key ties the scores to this file.
    """
    keys: list[str] = []
    for report in reports:
        unnamed = [
            r.query_id or ""
            for r in report.results
            if r.judgment_key is None
            # A model answers only once Jev has chosen the Route
            or (r.model is not None and (r.generation_key is None or not r.decision_keys))
        ]
        if unnamed:
            raise BaselineError(
                f"Sample {report.sample} names no recorded request for {', '.join(unnamed)}: it "
                "was made without an Eval Recording, or before reports named them."
            )
        keys += [
            k
            for r in report.results
            for k in (r.generation_key, r.judgment_key, *r.decision_keys)
            if k
        ]
    try:
        recording = EvalRecording(path, may_call=frozenset())
    except ValueError as e:
        raise BaselineError(str(e)) from e
    missing = sum(recording.lookup(key) is None for key in keys)
    if missing:
        raise BaselineError(
            f"The Eval Recording {path} lacks {missing} of the {len(keys)} answers, "
            "decisions and judgments this baseline needs: name the run's own file with --recording."
        )
    if twice := recording.contradicted.intersection(keys):
        raise BaselineError(
            f"The Eval Recording {path} answers the same request twice, differently, for "
            f"{len(twice)} of the requests of this run, and only the first answer is ever "
            "replayed. Do not join recordings: make the run on a copy of one."
        )
    return RecordingRef(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
