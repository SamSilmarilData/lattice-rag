"""Comparing two Experiment Arms per Slice and metric, with the uncertainty (#86, #71 §11).

An arm is what one ``lattice-rag eval --output`` run wrote: a report per Sample, naming the
model and settings it ran with. Comparing two makes no calls. The noise and the tolerance come
from a version 3 baseline.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import msgspec

from lattice_rag.api.dtos import (
    EvalCompletion,
    EvalQueryResult,
    EvalRunResponse,
    ExperimentArm,
    MetricDifference,
)
from lattice_rag.config import AppConfig, ModelSpec
from lattice_rag.eval.comparison import mean_difference
from lattice_rag.eval.gate import METRICS, Baseline, judged_scores, metrics_for_slice
from lattice_rag.eval.gold_set import GoldSet, gold_set_sha256
from lattice_rag.eval.pinned_model import named_eval_model
from lattice_rag.eval.triage_gate import judge_fingerprint
from lattice_rag.security import SecretStr

# The AppConfig fields that can change a score, by the variable that sets them. The model is
# apart (ExperimentArm.model)
SETTINGS: Final[Mapping[str, str]] = {
    "graph_context_in_prompt": "GRAPH_CONTEXT_IN_PROMPT",
    "guardrail_skip_rerank_score": "GUARDRAIL_SKIP_RERANK_SCORE",
    "guardrail_massive_context_threshold": "GUARDRAIL_MASSIVE_CONTEXT_THRESHOLD",
    "guardrail_skip_massive_context": "GUARDRAIL_SKIP_MASSIVE_CONTEXT",
    "llm_max_tokens": "LLM_MAX_TOKENS",
    "embed_model": "EMBED_MODEL",
    "reranker_model": "RERANKER_MODEL",
    "reranker_onnx_repo": "RERANKER_ONNX_REPO",
    "reranker_onnx_revision": "RERANKER_ONNX_REVISION",
    "jev_model": "TYPESAFE_DEFAULT_MODEL",
}
FORCE_HOPS: Final = "--force-hops"
JUDGE: Final = "judge questions"


class ArmsNotComparableError(ValueError):
    """The two arms differ in something that would make their difference meaningless."""


class ArmVerdict(StrEnum):
    """What a difference between two arms means, once its uncertainty is known."""

    BETTER = "better"
    WORSE = "worse"
    NO_DIFFERENCE = "no meaningful difference"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class ArmRow:
    """One metric on one Slice: the second arm's mean minus the first's."""

    slice: str
    metric: str
    # Both None when no query of the Slice has a score in both arms
    difference: MetricDifference | None
    verdict: ArmVerdict | None
    # The Slice's queries without a score in both arms (failed, or a veto left out)
    left_out: int = 0


@dataclass(frozen=True)
class ArmComparison:
    """Two arms compared per Slice and metric."""

    arms: tuple[ExperimentArm, ExperimentArm]
    samples: tuple[int, int]
    rows: list[ArmRow]
    tolerance: float
    # The model the noise was measured on
    pinned_model: str
    # Per arm: the draws whose faithfulness a Noul veto zeroed, that Jev could not check, and
    # that failed, each as its query id and Sample
    vetoed: tuple[list[str], list[str]]
    unverified: tuple[list[str], list[str]]
    failed: tuple[list[str], list[str]]
    vetoes_excluded: bool

    @property
    def inconclusive(self) -> bool:
        return any(row.verdict is ArmVerdict.INCONCLUSIVE for row in self.rows)


def experiment_arm(
    config: AppConfig, model: ModelSpec, *, model_named: bool, force_hops: int | None
) -> ExperimentArm:
    """What a run with ``config`` is configured with; ``config`` holds the run's overrides."""
    settings = {name: str(getattr(config, field)) for field, name in SETTINGS.items()}
    settings[FORCE_HOPS] = str(force_hops or "per Route")
    settings[JUDGE] = judge_fingerprint()
    return ExperimentArm(model.label, model.thinking, model_named, settings)


def shipped_arm(model: str, pinned: str | None) -> ExperimentArm:
    """The arm a run of ``model`` (as ``provider:model``) is with the code's own defaults, whatever
    the environment sets. ``pinned`` is the baseline's ``pinned_model``, which can state a
    thinking setting."""
    none = SecretStr("")
    defaults = AppConfig(typesafe_api_key=none, groq_api_key=none, gemini_api_key=none)
    spec = named_eval_model(pinned or model, {})
    return experiment_arm(defaults, spec, model_named=False, force_hops=None)


def verdict_of(difference: MetricDifference, tolerance: float) -> ArmVerdict:
    """Better or worse when the difference exceeds both the tolerance and two standard errors; no
    meaningful difference when the whole range of two standard errors around it lies inside the
    tolerance; otherwise inconclusive."""
    size = abs(difference.mean)
    margin = 2 * difference.standard_error
    if size > tolerance and size > margin:
        return ArmVerdict.BETTER if difference.mean > 0 else ArmVerdict.WORSE
    # Rounded, as 0.01 + 0.02 is a little more than 0.03 in floating point
    if round(size + margin, 6) <= tolerance:
        return ArmVerdict.NO_DIFFERENCE
    return ArmVerdict.INCONCLUSIVE


def setting_differences(first: ExperimentArm, second: ExperimentArm) -> list[str]:
    """Each setting but the model in which the arms differ, with both values. The thinking
    setting counts only between two arms of one model: another model has its own."""
    a, b = first.settings, second.settings
    names = [*a, *(name for name in b if name not in a)]
    differ = [
        f"{name} ({a.get(name, 'unknown')}, {b.get(name, 'unknown')})"
        for name in names
        if a.get(name) != b.get(name)
    ]
    if first.model == second.model and first.thinking != second.thinking:
        differ.append(f"thinking ({first.thinking}, {second.thinking})")
    return differ


def refuse_unless_alike(
    arm: ExperimentArm | None,
    kernel_class: str | None,
    gold_set: str | None,
    other: EvalRunResponse,
) -> None:
    """Refuse a run whose conditions make it incomparable with ``other``, before it is paid for.

    ``gold_set`` is the content hash of the Gold Set the run uses.

    Raises:
        ArmsNotComparableError: Another Gold Set, Kernel Class or judge, or another model and one
            more setting.
    """
    if arm is None or other.arm is None:
        raise ArmsNotComparableError(
            "An arm's report does not say which settings it ran with: it is from Eval Jobs or an "
            "older version. Make it again with `lattice-rag eval --output`; recorded calls replay."
        )
    if gold_set is None or gold_set != other.gold_set_sha256:
        raise ArmsNotComparableError("The arms used different versions of the Gold Set.")
    if kernel_class is None or kernel_class != other.kernel_class:
        raise ArmsNotComparableError(
            "The arms ran on different Kernel Classes, which rank Chunks differently: "
            f"{kernel_class or 'unknown'} and {other.kernel_class or 'unknown'}."
        )
    if arm.settings.get(JUDGE) != other.arm.settings.get(JUDGE):
        raise ArmsNotComparableError(
            "The arms were scored by different judges: the judge's questions or its veto threshold "
            "changed between them. Make both reports again with the same code."
        )
    if arm.model != other.arm.model and (extra := setting_differences(arm, other.arm)):
        raise ArmsNotComparableError(
            f"Arms of two models ({arm.model} and {other.arm.model}) can be compared only when "
            f"nothing else differs. These also differ in {', '.join(extra)}."
        )


def differing_queries(own: EvalRunResponse, other: EvalRunResponse) -> set[str]:
    """The queries whose requests differ between two arms in Sample 0: only these can gain from
    a further Sample.

    ``own`` may lack results, as a plan's report does; such a query counts as differing.

    Raises:
        ArmsNotComparableError: See :func:`refuse_unless_alike`; or the arms cover different
            queries, or are of two models and did not ask them the same.
    """
    _refuse_unless_finished([other])
    _refuse_unless_comparable([own], [other])
    mine, theirs = _by_id(own), _by_id(other)
    return {q for q in _covered(own) if _differs(mine.get(q), theirs.get(q))}


def compare_arms(
    first: Sequence[EvalRunResponse],
    second: Sequence[EvalRunResponse],
    baseline: Baseline,
    gold_set: GoldSet,
    *,
    exclude_vetoed: bool = False,
) -> ArmComparison:
    """Compare the second arm with the first, query by query, on every Slice and metric.

    A query that sent the same in every Sample both arms drew counts as exactly 0. The gate's
    redraws are left out: only low scores are redrawn, which would favour the arm that has them.
    ``exclude_vetoed`` drops each faithfulness score that a Noul veto zeroed (ADR-0005).

    Raises:
        ArmsNotComparableError: See :func:`differing_queries`; or a report is unfinished, or the
            baseline or ``gold_set`` is not the one the arms need.
    """
    sampled = baseline.sampled
    if sampled is None:
        raise ArmsNotComparableError(
            "The noise comes from a version 3 baseline, and this one is version "
            f"{baseline.version}: measure one with `lattice-rag measure-baseline` first."
        )
    for reports in (first, second):
        _refuse_unless_finished(reports)
    _refuse_unless_comparable(first, second)
    used = gold_set_sha256(gold_set)
    if used != first[0].gold_set_sha256:
        raise ArmsNotComparableError("The arms used another Gold Set than the one given here.")
    if used != sampled.gold_set_sha256:
        raise ArmsNotComparableError("The baseline's noise was measured on another Gold Set.")

    covered = _covered(first[0])
    slices: dict[str, list[str]] = {}
    for query in gold_set.queries:
        if query.id in covered:
            slices.setdefault(query.slice, []).append(query.id)
    changed = covered - _unchanged(first, second)
    scores = {m: tuple(_scores(arm, m, exclude_vetoed) for arm in (first, second)) for m in METRICS}
    tolerance = baseline.gate_thresholds.max_regression_delta
    rows: list[ArmRow] = []
    for name, queries in slices.items():
        for metric in METRICS:
            before, after = scores[metric]
            found = mean_difference(queries, before, after, changed, sampled.noise.get(metric, 0.0))
            if found is None:
                if metric in metrics_for_slice(name):
                    rows.append(ArmRow(name, metric, None, None, len(queries)))
                continue
            if metric not in sampled.noise:
                raise ArmsNotComparableError(f"The baseline has no noise figure for {metric}.")
            # Judged as it is shown, so a reader can check the verdict from the row
            shown = msgspec.structs.replace(
                found, mean=round(found.mean, 4), standard_error=round(found.standard_error, 4)
            )
            left_out = len(queries) - shown.queries
            rows.append(ArmRow(name, metric, shown, verdict_of(shown, tolerance), left_out))
    assert first[0].arm is not None and second[0].arm is not None, "checked above"
    return ArmComparison(
        arms=(first[0].arm, second[0].arm),
        samples=(len(first), len(second)),
        rows=rows,
        tolerance=tolerance,
        pinned_model=sampled.measured_label(),
        vetoed=(_draws(first, "faithfulness_vetoed"), _draws(second, "faithfulness_vetoed")),
        unverified=(_draws(first, "unverified"), _draws(second, "unverified")),
        failed=(_draws(first, "error"), _draws(second, "error")),
        vetoes_excluded=exclude_vetoed,
    )


def _refuse_unless_finished(reports: Sequence[EvalRunResponse]) -> None:
    drawn = [r.sample for r in reports]
    if not drawn or drawn != list(range(len(drawn))):
        raise ArmsNotComparableError(
            "An arm needs its Samples in order from Sample 0, and a report holds "
            f"{', '.join(map(str, drawn)) or 'none'}."
        )
    first = reports[0]
    for report in reports:
        if (report.arm, report.kernel_class, report.gold_set_sha256) != (
            first.arm,
            first.kernel_class,
            first.gold_set_sha256,
        ):
            raise ArmsNotComparableError(
                f"Sample {report.sample} of an arm ran with another model, setting, Kernel Class or "
                "Gold Set than its Sample 0. An arm is one `lattice-rag eval` run."
            )
        if report.arm and (others := set(report.answers_by_model) - {report.arm.model}):
            raise ArmsNotComparableError(
                f"Sample {report.sample} of an arm of {report.arm.model} holds answers from "
                f"{', '.join(sorted(others))}. Every answer must come from the arm's model."
            )
        if report.completion is not EvalCompletion.COMPLETE:
            raise ArmsNotComparableError(
                f"Sample {report.sample} of an arm is incomplete ({report.completion}). Run the "
                "same command again to finish it: recorded calls replay."
            )


def _refuse_unless_comparable(
    first: Sequence[EvalRunResponse], second: Sequence[EvalRunResponse]
) -> None:
    """The rules both :func:`differing_queries` and :func:`compare_arms` hold arms to."""
    own, other = first[0], second[0]
    refuse_unless_alike(own.arm, own.kernel_class, own.gold_set_sha256, other)
    if odd := _covered(own) ^ _covered(other):
        raise ArmsNotComparableError(
            f"The arms cover different queries. Only one has {', '.join(sorted(odd))}."
        )
    _refuse_unless_same_prompts(first, second)


def _refuse_unless_same_prompts(
    first: Sequence[EvalRunResponse], second: Sequence[EvalRunResponse]
) -> None:
    """Refuse arms of two models unless each query had the same Route and prompt in both."""
    a, b = first[0].arm, second[0].arm
    if a is None or b is None or a.model == b.model:
        return
    other = [
        _draw_name(query_id, report.sample)
        for report, theirs in _shared(first, second)
        for query_id, r, s in _pairs(report, theirs)
        if (r.chosen_route, r.prompt_key) != (s.chosen_route, s.prompt_key)
    ]
    if other:
        raise ArmsNotComparableError(
            "The two models were not asked the same: another Route or prompt for "
            f"{', '.join(other)}. Run both arms from the same code with the same --recording, "
            "which replays one set of Route and Noul decisions for both."
        )


def _shared(
    first: Sequence[EvalRunResponse], second: Sequence[EvalRunResponse]
) -> list[tuple[EvalRunResponse, EvalRunResponse]]:
    """The Samples both arms drew."""
    return list(zip(first, second, strict=False))


def _pairs(
    first: EvalRunResponse, second: EvalRunResponse
) -> list[tuple[str, EvalQueryResult, EvalQueryResult]]:
    """Each query both reports judged, with its two results."""
    theirs = _by_id(second)
    return [
        (q, r, s)
        for q, r in _by_id(first).items()
        if (s := theirs.get(q)) is not None and r.error is None and s.error is None
    ]


def _unchanged(first: Sequence[EvalRunResponse], second: Sequence[EvalRunResponse]) -> set[str]:
    """The queries that sent the same in every Sample both arms judged. One without such a
    Sample is not among them: nothing shows that it is the same."""
    differs: dict[str, bool] = {}
    for report, theirs in _shared(first, second):
        for q, r, s in _pairs(report, theirs):
            differs[q] = differs.get(q, False) or _differs(r, s)
    return {q for q, d in differs.items() if not d}


def _differs(first: EvalQueryResult | None, second: EvalQueryResult | None) -> bool:
    if first is None or second is None or first.judgment_key is None:
        return True
    return (first.generation_key, first.judgment_key) != (
        second.generation_key,
        second.judgment_key,
    )


def _by_id(report: EvalRunResponse) -> dict[str, EvalQueryResult]:
    return {r.query_id: r for r in report.results if r.query_id is not None}


def _covered(report: EvalRunResponse) -> set[str]:
    return set(_by_id(report)) | set(report.not_reached)


def _scores(
    reports: Sequence[EvalRunResponse], metric: str, exclude_vetoed: bool
) -> dict[str, list[float]]:
    """Each query's scores on ``metric``, one per Sample that has one."""
    scores: dict[str, list[float]] = {}
    for report in reports:
        for q, r in _by_id(report).items():
            if r.error is not None or metric not in (judged := judged_scores(r)):
                continue
            if exclude_vetoed and metric == "faithfulness" and r.faithfulness_vetoed:
                continue
            scores.setdefault(q, []).append(judged[metric])
    return scores


def _draws(reports: Sequence[EvalRunResponse], flag: str) -> list[str]:
    """The draws whose result has ``flag`` set."""
    return [
        _draw_name(q, report.sample)
        for report in reports
        for q, r in _by_id(report).items()
        if getattr(r, flag)
    ]


def _draw_name(query_id: str, sample: int) -> str:
    return f"{query_id} (sample {sample})" if sample else query_id


def model_name(arm: ExperimentArm) -> str:
    """The arm's model, with its thinking setting if it has one."""
    return f"{arm.model}@{arm.thinking}" if arm.thinking is not None else arm.model


def comparison_lines(comparison: ArmComparison, names: tuple[str, str]) -> list[str]:
    """The comparison in words. ``names`` are the two report files."""
    first, second = comparison.arms
    lines = []
    for label, name, arm, samples in zip(
        ("First arm", "Second arm"), names, comparison.arms, comparison.samples, strict=True
    ):
        plural = "" if samples == 1 else "s"
        lines.append(f"{label}:  {name}: {model_name(arm)}, {samples} Sample{plural}")
    differ = setting_differences(first, second)
    if first.model != second.model:
        differ.insert(0, "the model")
    lines += [
        f"Differ in: {', '.join(differ) or 'no setting'}",
        "Difference: the second arm's mean minus the first's, so better means the second is",
        f"Tolerance: {comparison.tolerance:.4f}",
    ]
    others = dict.fromkeys(a.model for a in comparison.arms if a.model != comparison.pinned_model)
    if others:
        lines.append(
            f"The noise was measured on the pinned model, {comparison.pinned_model}, so the "
            f"standard errors are an estimate for {' and '.join(others)}"
        )
    lines += _draw_lines(comparison)
    lines += [
        "",
        f"{'Slice':<14} {'Metric':<19} {'Difference':>10} {'Std error':>10} {'Queries':>8} "
        f"{'Changed':>8}  Verdict",
    ]
    for row in comparison.rows:
        d = row.difference
        if d is None:
            lines.append(
                f"{row.slice:<14} {row.metric:<19} not compared: no query has a score in both"
            )
            continue
        left_out = f" ({row.left_out} of {row.left_out + d.queries} queries not in it)"
        lines.append(
            f"{row.slice:<14} {row.metric:<19} {d.mean:>+10.4f} {d.standard_error:>10.4f} "
            f"{d.queries:>8} {d.changed:>8}  {row.verdict}{left_out if row.left_out else ''}"
        )
    if comparison.inconclusive:
        a, b = comparison.samples
        needed = max(a, b) if a != b else a + 1
        lines += [
            "",
            f"Inconclusive rows may be settled by more Samples. Run each arm's command again with "
            f"--samples {needed},",
            f"adding --differs-from {names[1]} for the first arm and --differs-from {names[0]} for "
            "the second: that pays only for",
            "the new Samples of the queries that differ.",
        ]
    return lines


def _draw_lines(comparison: ArmComparison) -> list[str]:
    """What to know about single draws: vetoes, failures and unchecked answers."""
    treated = "excluded" if comparison.vetoes_excluded else "included; --exclude-vetoed drops them"
    lines = [
        f"Faithfulness scores zeroed by a Noul veto ({treated}): {_both(comparison.vetoed)}",
    ]
    notes: dict[str, tuple[Collection[str], Collection[str]]] = {
        "Failed, not compared": comparison.failed,
        "Unverified (Jev did not check them)": comparison.unverified,
    }
    return lines + [f"{note}: {_both(draws)}" for note, draws in notes.items() if any(draws)]


def _both(draws: tuple[Collection[str], Collection[str]]) -> str:
    first, second = (", ".join(d) or "none" for d in draws)
    return f"first arm {first}; second arm {second}"
