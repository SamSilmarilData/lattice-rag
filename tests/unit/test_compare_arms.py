"""Comparing Experiment Arms per Slice with uncertainty (#86).

The verdict tests compare reports built by hand, so every number can be checked on paper. The
others run the arms through the eval runner over a recording on disk, as test_answer_replay.py
does, or through the command line.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import msgspec
import pytest
from click.testing import CliRunner

from lattice_rag import cli, eval_command
from lattice_rag.api.dtos import (
    EvalCompletion,
    EvalQueryError,
    EvalQueryResult,
    EvalRunResponse,
    ExperimentArm,
    MetricDifference,
)
from lattice_rag.config import AppConfig, ModelSpec, load_config
from lattice_rag.eval import runner as runner_module
from lattice_rag.eval.arms import (
    SETTINGS,
    ArmComparison,
    ArmRow,
    ArmsNotComparableError,
    ArmVerdict,
    compare_arms,
    comparison_lines,
    differing_queries,
    experiment_arm,
    shipped_arm,
    verdict_of,
)
from lattice_rag.eval.gate import Baseline, load_baseline
from lattice_rag.eval.gold_set import GoldSet, gold_set_sha256
from lattice_rag.eval.measurement import measure_baseline
from lattice_rag.eval.runner import EvalRunner
from lattice_rag.vocabulary import GenerationProvider, RecordKind
from tests.unit.test_answer_replay import LABEL, Run, write_files
from tests.unit.test_per_query_gate import scored_run

BASELINE_V2 = Path(__file__).with_name("baseline_v2.json")
PINNED = "gemini:m"
OTHER = "groq:n"
OFF = {"GRAPH_CONTEXT_IN_PROMPT": "off", "--force-hops": "per Route"}
ON = {**OFF, "GRAPH_CONTEXT_IN_PROMPT": "on"}
TEN = [f"q{i}" for i in range(10)]


def gold_set(slices: dict[str, list[str]] | None = None) -> GoldSet:
    queries = [
        {
            "id": q, "query": q, "slice": name, "case": "direct", "expected_route": "hybrid",
            "reference_answer": "a", "gold_passages": [],
        }
        for name, ids in (slices or {"long_context": TEN}).items()
        for q in ids
    ]  # fmt: skip
    return msgspec.convert(
        {"version": "3.0.0", "domain": "t", "corpus": [], "queries": queries}, GoldSet
    )


GOLD = gold_set()


def baseline(noise: float = 0.05, tolerance: float = 0.05, gold: GoldSet = GOLD) -> Baseline:
    metrics = ("faithfulness", "context_precision", "answer_relevance", "answer_correctness")
    passes = dict.fromkeys(metrics, 0.5)
    return msgspec.convert(
        {
            "version": "3.0.0",
            "pinned_model": PINNED,
            "known_good": [],
            "gate_thresholds": {
                "max_regression_delta": tolerance,
                "min_query_floor": 0.5,
                "pass_thresholds": passes,
            },
            "sampled": {
                "recording": {"file": "r.jsonl", "sha256": "0"},
                "gold_set_version": "3.0.0",
                "gold_set_sha256": gold_set_sha256(gold),
                "queries": {},
                "requests": {"arm": {}},
                "noise": dict.fromkeys(metrics, noise),
                "tolerance_rule": "",
                "pinned_model": PINNED,
                "routes": [],
            },
        },
        Baseline,
    )


def result(query: str, score: float, asked: str, **fields: Any) -> EvalQueryResult:
    """A judged query. ``asked`` names what the arm sent: the same name is the same request."""
    values: dict[str, Any] = {
        "generation_key": f"g-{asked}-{query}",
        "judgment_key": f"j-{asked}-{query}",
        "prompt_key": f"p-{query}",
        "chosen_route": "hybrid",
        "faithfulness": score,
    }
    return EvalQueryResult(query=query, query_id=query, passed=True, **(values | fields))


def report(
    results: list[EvalQueryResult],
    *,
    sample: int = 0,
    settings: dict[str, str] = OFF,
    model: str = PINNED,
    gold: GoldSet = GOLD,
    **fields: Any,
) -> EvalRunResponse:
    values: dict[str, Any] = {
        "arm": ExperimentArm(model, settings=settings),
        "kernel_class": "arm",
        "gold_set_sha256": gold_set_sha256(gold),
        "sample": sample,
        "results": results,
    }
    return EvalRunResponse(
        total_queries=len(results), passed_gate=None, regression_delta=None, **(values | fields)
    )


def arm(score: float, asked: str, *, samples: int = 1, **fields: Any) -> list[EvalRunResponse]:
    """An arm in which all ten queries score ``score`` on faithfulness."""
    return [
        report([result(q, score, f"{asked}{k}") for q in TEN], sample=k, **fields)
        for k in range(samples)
    ]


def only_row(comparison: ArmComparison) -> Any:
    """The one row with scores: the hand-built arms are judged on faithfulness alone."""
    [row] = [r for r in comparison.rows if r.difference is not None]
    return row


# --- Verdicts ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("second", "tolerance", "mean", "verdict"),
    [
        # Ten changed queries, one Sample each: SE = 0.05 x sqrt(10 x (1 + 1)) / 10 = 0.0224,
        # and two of them are 0.0448
        (0.86, 0.05, 0.06, "better"),
        (0.74, 0.05, -0.06, "worse"),
        # 0.005 + 0.0448 = 0.0498, inside 0.05
        (0.805, 0.05, 0.005, "no meaningful difference"),
        # 0.01 + 0.0448 = 0.0548 reaches past 0.05, and 0.01 is inside it
        (0.81, 0.05, 0.01, "inconclusive"),
        # Past the tolerance, but 0.04 is less than two standard errors
        (0.84, 0.02, 0.04, "inconclusive"),
        (0.76, 0.02, -0.04, "inconclusive"),
        # Past two standard errors, but not past the tolerance
        (0.86, 0.07, 0.06, "inconclusive"),
    ],
)
def test_the_verdict_on_a_slice_of_ten_queries(second, tolerance, mean, verdict):
    compared = compare_arms(arm(0.8, "off"), arm(second, "on"), baseline(tolerance=tolerance), GOLD)

    row = only_row(compared)
    assert (row.slice, row.metric) == ("long_context", "faithfulness")
    assert msgspec.structs.astuple(row.difference) == (mean, 0.0224, 10, 10)
    assert row.verdict == verdict


@pytest.mark.parametrize(
    ("mean", "error", "tolerance", "verdict"),
    [
        # "Exceeds" is more than: a difference of exactly the tolerance, or exactly 2 x SE
        (0.06, 0.01, 0.06, "inconclusive"),
        (0.04, 0.02, 0.01, "inconclusive"),
        # A range that ends exactly at the tolerance is inside it
        (0.01, 0.02, 0.05, "no meaningful difference"),
        (-0.01, 0.01, 0.03, "no meaningful difference"),
    ],
)
def test_the_verdict_exactly_on_a_boundary(mean, error, tolerance, verdict):
    assert verdict_of(MetricDifference(mean, error, 10, 10), tolerance) == verdict


def test_a_query_that_differs_in_any_shared_sample_is_changed():
    """q0's requests differ in Sample 0 only: (0.8 + 0.8) / 2 - (0.6 + 0.8) / 2 = 0.1, over ten
    queries 0.01."""
    first, second = arm(0.8, "off", samples=2), arm(0.8, "off", samples=2)
    first[0].results[0] = result("q0", 0.6, "other")

    row = only_row(compare_arms(first, second, baseline(), GOLD))

    assert (row.difference.mean, row.difference.changed) == (0.01, 1)


def test_a_judgment_without_a_recorded_request_cannot_show_that_it_is_unchanged():
    keys = {"generation_key": None, "judgment_key": None}
    first, second = ([report([result(q, s, "x", **keys) for q in TEN])] for s in (0.8, 0.86))
    assert only_row(compare_arms(first, second, baseline(), GOLD)).difference.changed == 10


def test_a_second_sample_can_settle_an_inconclusive_difference():
    """SE = 0.05 x sqrt(10 x (1/2 + 1/2)) / 10 = 0.0158: 0.04 is now past 0.0316 and 0.02."""
    first, second = arm(0.8, "off", samples=2), arm(0.84, "on", samples=2)

    row = only_row(compare_arms(first, second, baseline(tolerance=0.02), GOLD))

    assert (row.difference.mean, row.difference.standard_error) == (0.04, 0.0158)
    assert row.verdict is ArmVerdict.BETTER


def test_an_unchanged_query_counts_as_zero_and_adds_no_uncertainty():
    """Two of ten changed, by 0.3 each: 0.6 / 10 = 0.06, SE = 0.05 x sqrt(4) / 10 = 0.01."""
    second = [result(q, 1.0 if q in TEN[:2] else 0.7, "on" if q in TEN[:2] else "off") for q in TEN]
    compared = compare_arms(
        [report([result(q, 0.7, "off") for q in TEN])], [report(second)], baseline(), GOLD
    )

    assert msgspec.structs.astuple(only_row(compared).difference) == (0.06, 0.01, 10, 2)
    assert only_row(compared).verdict is ArmVerdict.BETTER


def test_an_extra_sample_of_an_unchanged_query_changes_nothing():
    """The first arm has a second Sample that scored lower; its requests were the same."""
    first = [*arm(0.8, "off"), report([result(q, 0.2, "again") for q in TEN], sample=1)]

    row = only_row(compare_arms(first, arm(0.8, "off"), baseline(), GOLD))

    assert msgspec.structs.astuple(row.difference) == (0.0, 0.0, 10, 0)
    assert row.verdict is ArmVerdict.NO_DIFFERENCE


def test_a_query_without_a_sample_both_arms_judged_counts_as_changed():
    """q0 failed in the second arm's Sample 0: only its Sample 1 can be compared. The other nine
    are unchanged: (0.3 - 0.8) / 10 = -0.05."""
    second = [
        report(
            [result("q0", 0.0, "off", faithfulness=None, error=EvalQueryError.JUDGE_ERROR)]
            + [result(q, 0.8, "off0") for q in TEN[1:]]
        ),
        report([result("q0", 0.3, "off1")], sample=1),
    ]

    compared = compare_arms(arm(0.8, "off"), second, baseline(), GOLD)

    assert msgspec.structs.astuple(only_row(compared).difference)[::3] == (-0.05, 1)
    assert compared.failed == ([], ["q0"])


def test_every_slice_and_judged_metric_gets_its_own_row():
    gold = gold_set({"factoid": ["a", "b"], "chitchat": ["c"]})

    def side(asked: str, score: float) -> list[EvalRunResponse]:
        scores = {"faithfulness": score, "answer_relevance": 0.5}
        results = [result(q, 0, asked, **scores) for q in ("a", "b")]
        results.append(result("c", 0, "same", faithfulness=None, answer_relevance=0.9))
        return [report(results, gold=gold)]

    compared = compare_arms(side("off", 0.4), side("on", 0.6), baseline(gold=gold), gold)

    assert [
        (r.slice, r.metric, r.difference.mean, r.difference.queries)
        for r in compared.rows
        if r.difference
    ] == [
        ("factoid", "faithfulness", 0.2, 2),
        ("factoid", "answer_relevance", 0.0, 2),
        ("chitchat", "answer_relevance", 0.0, 1),
    ]


# --- Noul vetoes ---------------------------------------------------------------------------


def _vetoed_arms() -> tuple[list[EvalRunResponse], list[EvalRunResponse]]:
    """Ten changed queries at 0.8 in both arms, except q3, which a veto zeroed in the second."""
    second = [
        result(q, 0.0, "on", faithfulness_vetoed=True) if q == "q3" else result(q, 0.8, "on")
        for q in TEN
    ]
    return arm(0.8, "off"), [report(second, settings=ON)]


def test_vetoed_faithfulness_scores_can_be_excluded_and_the_report_says_so():
    """Included: -0.8 / 10 = -0.08. Excluded: q3 leaves both arms, and nine are the same."""
    first, second = _vetoed_arms()

    included = compare_arms(first, second, baseline(), GOLD)
    excluded = compare_arms(first, second, baseline(), GOLD, exclude_vetoed=True)

    assert (only_row(included).difference.mean, only_row(included).difference.queries) == (
        -0.08,
        10,
    )
    assert (only_row(excluded).difference.mean, only_row(excluded).difference.queries) == (0.0, 9)
    text = ["\n".join(comparison_lines(c, ("a", "b"))) for c in (included, excluded)]
    assert "veto (included; --exclude-vetoed drops them): first arm none; second arm q3" in text[0]
    assert "veto (excluded): first arm none; second arm q3" in text[1]


def test_excluding_vetoes_keeps_the_querys_other_samples_and_metrics():
    first, [vetoed] = _vetoed_arms()
    second = [vetoed, report([result(q, 0.8, "on1") for q in TEN], sample=1, settings=ON)]
    for r in vetoed.results:
        r.answer_relevance = 0.9
    for r in first[0].results:
        r.answer_relevance = 0.9

    compared = compare_arms(first, second, baseline(), GOLD, exclude_vetoed=True)

    assert [
        (r.metric, r.difference.mean, r.difference.queries) for r in compared.rows if r.difference
    ] == [
        ("faithfulness", 0.0, 10),
        ("answer_relevance", 0.0, 10),
    ]


# --- What may be compared ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"gold_set_sha256": "other"}, "different versions of the Gold Set"),
        ({"kernel_class": "avx2"}, "different Kernel Classes.*arm and avx2"),
        ({"kernel_class": None}, "different Kernel Classes.*arm and unknown"),
        ({"arm": None}, "does not say which settings"),
        ({"completion": EvalCompletion.TOKEN_CAP}, "Sample 0 of an arm is incomplete"),
        ({"sample": 1}, "from Sample 0"),
    ],
)
def test_arms_measured_under_other_conditions_are_refused(fields, message):
    [other] = arm(0.8, "on")
    other = msgspec.structs.replace(other, **fields)

    with pytest.raises(ArmsNotComparableError, match=message):
        compare_arms(arm(0.8, "off"), [other], baseline(), GOLD)


def test_two_unknown_kernel_classes_are_not_the_same_one():
    first, second = arm(0.8, "off", kernel_class=None), arm(0.8, "on", kernel_class=None)
    with pytest.raises(ArmsNotComparableError, match="Kernel Classes"):
        compare_arms(first, second, baseline(), GOLD)


@pytest.mark.parametrize("swap", [False, True])
def test_arms_over_different_queries_are_refused(swap):
    arms = [arm(0.8, "off"), [report([result(q, 0.8, "on") for q in TEN[:9]])]]
    first, second = arms[::-1] if swap else arms
    with pytest.raises(ArmsNotComparableError, match="Only one has q9"):
        compare_arms(first, second, baseline(), GOLD)


@pytest.mark.parametrize(
    "fields",
    [
        {"arm": ExperimentArm(OTHER, settings=OFF)},
        {"arm": ExperimentArm(PINNED, settings=ON)},
        {"kernel_class": "avx2"},
        {"gold_set_sha256": "other"},
    ],
)
def test_an_arm_whose_samples_come_from_different_runs_is_refused(fields):
    first, second = arm(0.8, "off", samples=2), arm(0.8, "on", samples=2)
    second[1] = msgspec.structs.replace(second[1], **fields)
    with pytest.raises(ArmsNotComparableError, match="Sample 1 of an arm ran with another"):
        compare_arms(first, second, baseline(), GOLD)


def test_an_arm_with_another_models_answers_is_refused():
    second = arm(0.8, "on", answers_by_model={PINNED: 9, OTHER: 1})
    with pytest.raises(ArmsNotComparableError, match=f"holds answers from {OTHER}"):
        compare_arms(arm(0.8, "off"), second, baseline(), GOLD)


def test_arms_scored_by_different_judges_are_refused():
    """Their requests can be the same, so the scores would count as unchanged."""
    first, second = (
        arm(s, "off", settings={**OFF, "judge questions": j}) for s, j in ((0.9, "a"), (0.0, "b"))
    )
    with pytest.raises(ArmsNotComparableError, match="different judges"):
        compare_arms(first, second, baseline(), GOLD)


def test_a_slice_that_failed_in_one_arm_is_reported_as_not_compared():
    failed = {"faithfulness": None, "error": EvalQueryError.NO_ANSWER_TEXT}
    second = [report([result(q, 0, "on", **failed) for q in TEN])]

    compared = compare_arms(arm(0.8, "off"), second, baseline(), GOLD)

    assert [(r.metric, r.difference, r.left_out) for r in compared.rows][0] == (
        "faithfulness", None, 10,
    )  # fmt: skip
    text = "\n".join(comparison_lines(compared, ("a", "b")))
    assert "faithfulness        not compared: no query has a score in both" in text


def test_a_verdict_says_how_many_queries_are_not_in_it():
    second = arm(0.9, "on")
    for r in second[0].results[:8]:
        r.faithfulness, r.error = None, EvalQueryError.NO_ANSWER_TEXT

    compared = compare_arms(arm(0.8, "off"), second, baseline(noise=0.01), GOLD)

    assert only_row(compared).difference.queries == 2
    text = "\n".join(comparison_lines(compared, ("a", "b")))
    assert "better (8 of 10 queries not in it)" in text


def test_an_unfinished_arm_cannot_decide_which_queries_get_a_further_sample():
    [own], [other] = arm(0.8, "off"), arm(0.8, "on", completion=EvalCompletion.TOKEN_CAP)
    with pytest.raises(ArmsNotComparableError, match="incomplete"):
        differing_queries(own, other)


def test_the_given_gold_set_and_the_baselines_must_be_the_arms_own():
    other = gold_set({"factoid": TEN})
    first, second = arm(0.8, "off"), arm(0.8, "on")
    with pytest.raises(ArmsNotComparableError, match="than the one given here"):
        compare_arms(first, second, baseline(), other)
    with pytest.raises(ArmsNotComparableError, match="noise was measured on another Gold Set"):
        compare_arms(first, second, baseline(gold=other), GOLD)


def test_a_version_2_baseline_has_no_noise_to_compare_with():
    with pytest.raises(ArmsNotComparableError, match="version 3 baseline"):
        compare_arms(arm(0.8, "off"), arm(0.8, "on"), load_baseline(BASELINE_V2), GOLD)


def test_arms_of_two_models_are_compared_and_the_report_names_both():
    compared = compare_arms(arm(0.8, "off"), arm(0.86, "on", model=OTHER), baseline(), GOLD)

    assert only_row(compared).verdict is ArmVerdict.BETTER
    text = "\n".join(comparison_lines(compared, ("a.json", "b.json")))
    assert f"a.json: {PINNED}" in text
    assert f"b.json: {OTHER}" in text
    assert "Differ in: the model" in text
    assert (
        f"noise was measured on the pinned model, {PINNED}, so the standard errors are an "
        f"estimate for {OTHER}" in text
    )


def test_arms_of_the_pinned_model_carry_no_estimate_note():
    compared = compare_arms(arm(0.8, "off"), arm(0.8, "on", settings=ON), baseline(), GOLD)

    text = "\n".join(comparison_lines(compared, ("a", "b")))
    assert "estimate" not in text
    assert "Differ in: GRAPH_CONTEXT_IN_PROMPT (off, on)" in text


def test_two_models_with_another_setting_changed_are_refused_and_it_is_named():
    second = arm(0.8, "on", model=OTHER, settings=ON)
    with pytest.raises(ArmsNotComparableError, match=r"GRAPH_CONTEXT_IN_PROMPT \(off, on\)"):
        compare_arms(arm(0.8, "off"), second, baseline(), GOLD)


@pytest.mark.parametrize("change", [{"prompt_key": "p"}, {"chosen_route": "massive_context"}])
def test_two_models_that_were_not_asked_the_same_are_refused(change):
    [second] = arm(0.8, "on", model=OTHER)
    second.results[4] = msgspec.structs.replace(second.results[4], **change)
    with pytest.raises(ArmsNotComparableError, match=r"for q4\. .*same --recording"):
        compare_arms(arm(0.8, "off"), [second], baseline(), GOLD)


def test_two_models_must_be_asked_the_same_in_every_shared_sample():
    first, second = arm(0.8, "off", samples=2), arm(0.8, "on", samples=2, model=OTHER)
    second[1].results[4].prompt_key = "p"
    with pytest.raises(ArmsNotComparableError, match=r"for q4 \(sample 1\)"):
        compare_arms(first, second, baseline(), GOLD)


def test_a_query_that_failed_in_one_of_two_models_does_not_refuse_the_comparison():
    first, second = arm(0.8, "off"), arm(0.8, "on", model=OTHER)
    second[0].results[4] = result(
        "q4", 0, "on", faithfulness=None, prompt_key=None, error=EvalQueryError.NO_ANSWER_TEXT
    )
    assert only_row(compare_arms(first, second, baseline(), GOLD)).difference.queries == 9


def test_the_noise_is_of_the_model_that_was_measured_not_of_one_pinned_since():
    edited = msgspec.structs.replace(baseline(), pinned_model="groq:newer")

    assert compare_arms(arm(0.8, "a"), arm(0.8, "b"), edited, GOLD).pinned_model == PINNED


def test_a_models_own_thinking_setting_is_part_of_the_model():
    first = [report([result(q, 0.8, "a") for q in TEN], arm=ExperimentArm(PINNED, None))]
    other_model = [report([result(q, 0.8, "b") for q in TEN], arm=ExperimentArm("gemini:x", "low"))]
    same_model = [report([result(q, 0.8, "b") for q in TEN], arm=ExperimentArm(PINNED, "low"))]

    text = comparison_lines(compare_arms(first, other_model, baseline(), GOLD), ("a", "b"))
    assert "Differ in: the model" in text
    assert "Second arm:  b: gemini:x@low, 1 Sample" in text
    text = comparison_lines(compare_arms(first, same_model, baseline(), GOLD), ("a", "b"))
    assert "Differ in: thinking (None, low)" in text


# --- The report ----------------------------------------------------------------------------


def test_a_row_shows_the_difference_its_error_and_the_queries_behind_it():
    compared = dataclasses.replace(
        compare_arms(arm(0.8, "off"), arm(0.8, "on"), baseline(), GOLD),
        rows=[
            ArmRow(
                "factoid", "faithfulness", MetricDifference(-0.06, 0.01, 41, 7), ArmVerdict.WORSE
            )
        ],
    )

    lines = comparison_lines(compared, ("a", "b"))

    assert lines[-1].split() == ["factoid", "faithfulness", "-0.0600", "0.0100", "41", "7", "worse"]


@pytest.mark.parametrize(("counts", "samples"), [((1, 1), 2), ((2, 2), 3), ((2, 1), 2)])
def test_an_inconclusive_comparison_says_how_to_add_a_sample(counts, samples):
    first, second = (
        arm(s, a, samples=k) for s, a, k in zip((0.8, 0.81), "xy", counts, strict=True)
    )

    text = "\n".join(
        comparison_lines(compare_arms(first, second, baseline(0.1), GOLD), ("a.json", "b.json"))
    )

    assert f"--samples {samples}" in text
    assert "--differs-from b.json for the first arm" in text


# --- What an arm records -------------------------------------------------------------------


def test_every_config_field_is_a_compared_setting_or_known_not_to_matter():
    """A new setting must be put on one side: a forgotten one would let arms of two models differ
    in it unnoticed."""
    irrelevant = {
        "typesafe_api_key", "groq_api_key", "gemini_api_key", "cloudflare_api_token",
        "cloudflare_account_id", "admin_api_key", "redis_url", "latticedb_path", "host", "port",
        "cors_allow_origins", "query_rate_limit_per_minute", "trusted_proxy_hops",
        "using_mock_keys",
        "llm_pool",  # the eval uses one model, recorded apart
        "llm_timeout_seconds", "eval_degraded_retry_delay",  # decide whether, not what
    }  # fmt: skip
    assert {f.name for f in dataclasses.fields(AppConfig)} - irrelevant == set(SETTINGS)


def test_an_arm_records_its_settings_model_and_judge(monkeypatch):
    from lattice_rag.eval import triage_gate

    def made(**options: Any) -> ExperimentArm:
        values: dict[str, Any] = {"model_named": False, "force_hops": None, **options}
        return experiment_arm(
            load_config(), ModelSpec(GenerationProvider.GEMINI, "m", "low"), **values
        )

    plain = made()
    assert (plain.model, plain.thinking) == ("gemini:m", "low")
    assert made(force_hops=2).settings["--force-hops"] == "2"
    monkeypatch.setenv("GUARDRAIL_MASSIVE_CONTEXT_THRESHOLD", "0.5")
    assert made().settings["GUARDRAIL_MASSIVE_CONTEXT_THRESHOLD"] == "0.5"
    monkeypatch.setattr(triage_gate, "CONTRADICTION_VETO", 0.9)
    assert made().settings["judge questions"] != plain.settings["judge questions"]


# --- Arms over a recording -----------------------------------------------------------------

SMALL = pytest.mark.usefixtures("small_gold_sets")


@pytest.fixture(autouse=True)
def on_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_module, "detect_kernel_class", lambda: "arm")


REWORDED = {"shared": "LatticeDB is embedded.", "q1": "Fact 1.", "q2": "Reworded.", "q3": "Fact 3."}


async def _draw(run: Run, files: Any, samples: int = 1, **options: Any) -> list[EvalRunResponse]:
    """The reports of ``run``, saying which arm it is, as the command does."""
    ran = ExperimentArm(run.pinned.member.label, settings=OFF)
    reports = await run.evaluate_samples(files, samples, **options)
    return [msgspec.structs.replace(r, arm=ran) for r in reports]


@SMALL
async def test_a_further_sample_is_paid_only_for_the_queries_that_differ(tmp_path):
    path, files = tmp_path / "r.jsonl", write_files(tmp_path)
    [first] = await _draw(Run(path, "first"), files)
    [second] = await _draw(Run(path, "second", chunks=REWORDED), files)
    assert differing_queries(first, second) == {"q2"}

    def further(other: EvalRunResponse) -> Any:
        me = ExperimentArm(LABEL, settings=OFF)
        return lambda own: differing_queries(msgspec.structs.replace(own, arm=me), other)

    again = Run(path, "first again")
    reports = await _draw(again, files, 2, further_queries=further(second))
    other = Run(path, "second again", chunks=REWORDED)
    others = await _draw(other, files, 2, further_queries=further(first))

    assert again.groq.questions == ["q2"]
    assert other.groq.questions == ["q2"]
    for kind in (RecordKind.ROUTE, RecordKind.NOUL, RecordKind.JUDGMENT):
        assert len(again.jev[kind].calls) == 1
    assert [len(r.results) for r in reports] == [len(r.results) for r in others] == [3, 1]
    assert [r.partial for r in reports] == [False, True]


@SMALL
async def test_arms_that_do_not_differ_draw_no_further_sample(tmp_path):
    path, files = tmp_path / "r.jsonl", write_files(tmp_path)
    run = Run(path, "first")

    reports = await _draw(run, files, 3, further_queries=lambda _: set())

    assert len(reports) == 1
    assert len(run.groq.bodies) == 3


@SMALL
async def test_two_models_replay_one_set_of_decisions_and_get_the_same_prompts(tmp_path):
    """The second model asks Jev for no Route and no Chunk check, and answers everything itself."""
    path, files = tmp_path / "r.jsonl", write_files(tmp_path)
    [first] = await _draw(Run(path, "first"), files)

    other = Run(path, "second", model="other-model")
    [second] = await _draw(other, files)

    assert other.jev[RecordKind.ROUTE].calls == other.jev[RecordKind.NOUL].calls == []
    assert [b["model"] for b in other.groq.bodies] == ["other-model"] * 3
    assert second.answers_by_model == {"groq:other-model": 3}
    keys = [[r.prompt_key for r in side.results] for side in (first, second)]
    assert keys[0] == keys[1]
    assert None not in keys[0]
    assert differing_queries(first, second) == {"q1", "q2", "q3"}


@SMALL
async def test_two_models_that_kept_different_chunks_are_refused(tmp_path):
    """In a recording of its own, the second arm asked Noul again, which dropped a Chunk."""
    files = write_files(tmp_path)
    [first] = await _draw(Run(tmp_path / "a.jsonl", "first"), files)
    other = Run(tmp_path / "b.jsonl", "second", model="other-model")

    def drop_first_chunk(answers: dict[str, Any]) -> None:
        for name, answer in answers.items():
            answer.update(noul=0.1 if name == "relevant_0" else 0.9)

    other.jev[RecordKind.NOUL].reply = drop_first_chunk
    [second] = await _draw(other, files)

    with pytest.raises(ArmsNotComparableError, match="another Route or prompt for q1, q2, q3"):
        differing_queries(first, second)


@SMALL
async def test_a_result_says_when_a_veto_zeroed_its_faithfulness(tmp_path):
    run = Run(tmp_path / "r.jsonl", "first")
    run.jev[RecordKind.JUDGMENT].reply = lambda answers: answers["contradiction"].update(noul=0.9)
    [vetoed] = await _draw(run, write_files(tmp_path, 1))
    [clear] = await _draw(scored_run(tmp_path / "s.jsonl", "s", {}), write_files(tmp_path, 1))

    assert [(r.faithfulness, r.faithfulness_vetoed) for r in vetoed.results] == [(0.0, True)]
    assert [r.faithfulness_vetoed for r in clear.results] == [False]


@SMALL
async def test_an_arm_that_names_its_model_never_becomes_the_baseline(tmp_path):
    path, files = tmp_path / "r.jsonl", write_files(tmp_path)
    reports = await _draw(Run(path, "first"), files, 2)
    named = [
        msgspec.structs.replace(r, arm=ExperimentArm(LABEL, model_named=True)) for r in reports
    ]
    before = files[1].read_bytes()
    from lattice_rag.eval.gate import BaselineError
    from lattice_rag.eval.gold_set import load_gold_set

    gold = load_gold_set(files[0])
    with pytest.raises(BaselineError, match="--model"):
        measure_baseline(files[1], named, path, gold, "now")
    assert files[1].read_bytes() == before
    own = [msgspec.structs.replace(r, arm=shipped_arm(LABEL, None)) for r in reports]
    assert measure_baseline(files[1], own, path, gold, "now").pinned_model == LABEL


# --- The command line ----------------------------------------------------------------------


class Offline:
    """`lattice-rag` over fake providers, in one folder: the harness is a :class:`Run` with the
    model the command asks for. ``--graph-context on`` gives q2 another prompt."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.dataset, self.baseline = write_files(folder)
        data = json.loads(self.baseline.read_text())
        self.baseline.write_text(json.dumps({**data, "pinned_model": LABEL}))
        self.runs: list[Run] = []

    async def harness(
        self, *, pinned: ModelSpec, recording: Any, graph_context: Any, **_: Any
    ) -> dict[str, Any]:
        chunks = REWORDED if graph_context == "on" else {**REWORDED, "q2": "Fact 2."}
        run = Run(recording.path, f"run {len(self.runs)}", model=pinned.model, chunks=chunks)
        self.runs.append(run)
        return {
            "config": load_config(),
            "orchestrator": run.orchestrator,
            "embed_svc": None,
            "pinned": run.pinned,
            "jev_client_for": run._recorded,
        }

    async def close(self, _: Any) -> None:
        self.runs[-1].recording.close()

    def __call__(self, command: str, *args: str, code: int = 0) -> str:
        shared = ["--baseline", str(self.baseline), "--dataset", str(self.dataset)]
        if command != "compare-arms":
            shared += ["--recording", str(self.folder / "r.jsonl")]
        paths = [str(self.folder / a) if a.endswith(".json") else a for a in args]
        done = CliRunner().invoke(cli.main, [command, *shared, *paths])
        assert done.exit_code == code, done.output
        return " ".join(done.output.replace("│", " ").split())

    def eval(self, *args: str, code: int = 0) -> str:
        return self("eval", "--no-fail-on-regression", *args, code=code)


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, small_gold_sets: None) -> Offline:
    made = Offline(tmp_path)
    monkeypatch.setattr(eval_command, "build_harness", made.harness)
    monkeypatch.setattr(eval_command, "close_harness", made.close)
    monkeypatch.setattr("lattice_rag.storage.extract.EntityExtractor", MagicMock())
    # The fake retrieval needs no corpus
    run_samples = EvalRunner.run_samples

    async def unseeded(self: EvalRunner, **options: Any) -> list[EvalRunResponse]:
        return await run_samples(self, **{**options, "use_temp_db": False})

    monkeypatch.setattr(EvalRunner, "run_samples", unseeded)
    monkeypatch.setattr("lattice_rag.eval.hermetic.detect_kernel_class", lambda: "arm")
    for key in ("TYPESAFE_API_KEY", "GROQ_API_KEY"):
        monkeypatch.setenv(key, "mock")
    for name in SETTINGS.values():  # a developer's .env may set one
        monkeypatch.delenv(name, raising=False)
    return made


@pytest.mark.parametrize("published", [False, True])
def test_a_run_without_the_baselines_answers_is_warned_before_it_pays(offline, published):
    offline.eval("--samples", "2", "--output", "samples.json")
    offline("measure-baseline", "samples.json")
    if published:
        data = json.loads(offline.baseline.read_text())
        asset = {"tag": "t", "asset": "a", "sha256": "0"}
        data["sampled"]["recording"]["published"] = asset
        offline.baseline.write_text(json.dumps(data))
    runs = len(offline.runs)
    assert "Warning" not in offline.eval("--output", "same.json")
    (offline.folder / "r.jsonl").unlink()
    offline.eval("--query", "q1")  # one answer, drawn again

    two = ("--query", "q1", "--query", "q2")
    replayed = offline.eval("--replay", "only", *two)
    (offline.folder / "r.jsonl").unlink()
    offline.eval("--query", "q1")
    text = offline.eval(*two)
    (offline.folder / "r.jsonl").unlink()
    planned = offline.eval("--plan", "--samples", "2")

    assert "r.jsonl lacks 6 of the 6 answers" in planned
    warning = "lacks 1 of the 2 answers"
    assert text.index(warning) < text.index("Evaluation Results")
    how = "`lattice-rag fetch-recording`" if published else "a copy of r.jsonl"
    assert all(how in said for said in (text, planned, replayed))
    assert "This run asks for them again" in text
    assert "This run would ask for them again" in planned
    # It makes no calls, so it cannot ask
    assert warning in replayed
    assert "This run makes no calls: a query that needs one of them stays unresolved" in replayed
    assert "again" not in replayed[replayed.index("Warning") :].split("===")[0]
    assert len(offline.runs) == runs + 6


def test_no_warning_where_the_baselines_answers_do_not_apply(offline):
    offline.eval("--samples", "2", "--output", "samples.json")
    offline("measure-baseline", "samples.json")

    further = offline.eval("--samples", "3")
    fresh = offline.eval("--replay", "refresh")
    (offline.folder / "r.jsonl").unlink()
    other = offline.eval("--model", "groq:other-model", code=3)
    (offline.folder / "r.jsonl").unlink()
    data = json.loads(offline.baseline.read_text())
    offline.baseline.write_text(json.dumps({**data, "pinned_model": "groq:newer"}))
    newer = offline.eval(code=3)

    assert "Warning" not in further + fresh + other + newer


SHIPPED = "made with settings other than the shipped defaults"


@pytest.mark.parametrize(
    ("options", "env", "why"),
    [
        (["--graph-context", "on"], {}, "GRAPH_CONTEXT_IN_PROMPT (on, off)"),
        (["--force-hops", "2"], {}, "--force-hops (2, per Route)"),
        ([], {"GRAPH_CONTEXT_IN_PROMPT": "relational"}, "GRAPH_CONTEXT_IN_PROMPT (relational"),
        ([], {"GUARDRAIL_SKIP_RERANK_SCORE": "1.5"}, "GUARDRAIL_SKIP_RERANK_SCORE (1.5, None)"),
        (
            [],
            {"GUARDRAIL_MASSIVE_CONTEXT_THRESHOLD": "0.5"},
            "GUARDRAIL_MASSIVE_CONTEXT_THRESHOLD (0.5, 0.35)",
        ),
        (
            [],
            {"GUARDRAIL_SKIP_MASSIVE_CONTEXT": "true"},
            "GUARDRAIL_SKIP_MASSIVE_CONTEXT (True, False)",
        ),
        ([], {"LLM_MAX_TOKENS": "600"}, "LLM_MAX_TOKENS (600, 768)"),
        ([], {"EMBED_MODEL": "x/y"}, "EMBED_MODEL (x/y,"),
        ([], {"RERANKER_MODEL": "x/y"}, "RERANKER_MODEL (x/y,"),
        ([], {"RERANKER_ONNX_REPO": "x/y"}, "RERANKER_ONNX_REPO (x/y,"),
        ([], {"RERANKER_ONNX_REVISION": "abc"}, "RERANKER_ONNX_REVISION (abc,"),
        ([], {"TYPESAFE_DEFAULT_MODEL": "jev-x"}, "TYPESAFE_DEFAULT_MODEL (jev-x,"),
    ],
)
def test_a_run_with_other_settings_is_no_baseline(offline, monkeypatch, options, env, why):
    """The baseline describes the shipped defaults: anything else is an Experiment Arm. The
    commands still run in the overriding environment, which must not count as the default."""
    offline.eval("--samples", "2", "--output", "shipped.json")
    offline("measure-baseline", "shipped.json")
    before = offline.baseline.read_bytes()
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    offline.eval(*options, "--samples", "2", "--output", "arm.json")

    for command, more in (
        ("measure-baseline", []),
        ("accept-baseline", ["--reason", "any"]),
        ("measure-baseline", ["--add-kernel-class"]),
    ):
        # The class is covered already, which is not what must refuse it
        if more == ["--add-kernel-class"]:
            requests = {"avx2": json.loads(before)["sampled"]["requests"]["arm"]}
            data = json.loads(before)
            data["sampled"]["requests"] = requests
            offline.baseline.write_text(json.dumps(data))
        text = offline(command, "arm.json", *more, code=1)
        assert SHIPPED in text
        assert why in text
        offline.baseline.write_bytes(before)


def test_a_run_with_the_shipped_defaults_can_become_a_baseline(offline):
    """Also when an option names the default itself."""
    offline.eval(
        "--graph-context", "off", "--samples", "2", "--output", "samples.json",
    )  # fmt: skip

    offline("measure-baseline", "samples.json")


def test_the_environment_free_configuration_is_the_shipped_one(monkeypatch):
    """`AppConfig`'s own defaults and those `load_config` falls back to are written twice."""
    for name in SETTINGS.values():
        monkeypatch.delenv(name, raising=False)
    model = ModelSpec(GenerationProvider.GEMINI, "gemini-3-flash", "low")

    arm = experiment_arm(load_config(), model, model_named=False, force_hops=None)

    assert arm == shipped_arm("gemini:gemini-3-flash", None)


def test_two_arms_from_recording_to_verdict(offline, monkeypatch):
    """The documented workflow of #47's `on` and `off` arms, with fake providers."""
    offline.eval("--samples", "2", "--output", "samples.json")
    offline("measure-baseline", "samples.json")
    offline.eval("--graph-context", "off", "--output", "off.json")
    offline.eval("--graph-context", "on", "--output", "on.json")
    assert offline.runs[1].groq.bodies == []  # `off` replays the baseline's Sample 0
    assert offline.runs[2].groq.questions[0] == "q2"

    # `off` replays the baseline's Sample 1, and `on` pays for one more answer
    offline.eval(
        "--graph-context", "off", "--samples", "2", "--differs-from", "on.json",
        "--output", "off.json",
    )  # fmt: skip
    offline.eval(
        "--graph-context", "on", "--samples", "2", "--differs-from", "off.json",
        "--output", "on.json",
    )  # fmt: skip
    assert offline.runs[3].groq.bodies == []
    assert set(offline.runs[4].groq.questions) <= {"q2"}

    for key in ("TYPESAFE_API_KEY", "GROQ_API_KEY"):
        monkeypatch.setenv(key, "")
    text = offline("compare-arms", "off.json", "on.json")

    assert len(offline.runs) == 5  # comparing builds no harness, so nothing can be called
    assert "Differ in: GRAPH_CONTEXT_IN_PROMPT (off, on)" in text
    assert text.count("2 Samples") == 2
    rows = text.split("factoid ")[1:]
    assert len(rows) == 4
    assert [row.split()[3:5] for row in rows] == [["3", "1"]] * 4


def test_an_arm_answers_with_the_model_it_names_and_leaves_the_baseline_alone(offline):
    offline.eval("--samples", "2", "--output", "samples.json")
    offline("measure-baseline", "samples.json")
    offline.eval("--output", "pinned.json")
    before = offline.baseline.read_bytes()

    # 3: the baseline's gate says nothing about another model
    text = offline.eval("--model", "groq:other-model", "--output", "other.json", code=3)

    assert f"Model of this arm: groq:other-model (the baseline pins {LABEL})" in text
    assert {b["model"] for b in offline.runs[-1].groq.bodies} == {"other-model"}
    assert offline.baseline.read_bytes() == before
    written = json.loads((offline.folder / "other.json").read_text())
    assert written["arm"]["model"] == written["pinnedModel"] == "groq:other-model"
    assert written["arm"]["modelNamed"] is True
    text = offline("compare-arms", "pinned.json", "other.json")
    assert f"measured on the pinned model, {LABEL}" in text


def test_an_arm_that_cannot_be_compared_is_refused_before_it_is_paid_for(offline):
    offline.eval("--output", "pinned.json")

    text = offline.eval(
        "--model", "groq:other-model", "--graph-context", "on", "--samples", "2",
        "--differs-from", "pinned.json", code=2,
    )  # fmt: skip

    assert "GRAPH_CONTEXT_IN_PROMPT (on, off)" in text
    assert len(offline.runs) == 1


def test_equal_arms_say_that_no_further_sample_was_drawn(offline):
    offline.eval("--output", "a.json")

    text = offline.eval("--samples", "2", "--differs-from", "a.json", "--output", "b.json")

    assert "No query differs from" in text
    assert [r["sample"] for r in json.loads((offline.folder / "b.json").read_text())] == [0]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--model", "nonsense"], "--model"),
        (["--model", ""], "--model"),
        (["--model", "groq:a,groq:b"], "exactly one"),
        (["--differs-from", "base.json"], "add --samples 2"),
        (["--differs-from", "ds.json", "--samples", "2"], "not an `eval --output` report"),
        (["--differs-from", "empty.json", "--samples", "2"], "holds no report"),
    ],
)
def test_bad_arm_options_are_usage_errors(offline, args, message):
    (offline.folder / "empty.json").write_text("[]")

    assert message in offline.eval(*args, code=2)
    assert offline.runs == []


def test_an_arm_that_turns_out_not_to_be_comparable_is_refused_and_no_crash(offline, monkeypatch):
    """Two models must be asked the same, which shows only once Sample 0 is drawn."""
    offline.eval("--output", "a.json")
    monkeypatch.setattr("lattice_rag.eval.recording.prompt_key", lambda *_: "another prompt")

    text = offline.eval(
        "--model", "groq:other", "--samples", "2", "--differs-from", "a.json", code=2
    )

    assert "Traceback" not in text


def test_arms_that_cannot_be_compared_exit_2(offline):
    offline.eval("--output", "a.json")
    assert "version 3 baseline" in offline("compare-arms", "a.json", "a.json", code=2)
