"""The run plan (#78): what a Live Tier run would ask for, without asking for any of it.

The seam is the eval runner inside ``EvalRecording.planning``, as in test_answer_replay.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from lattice_rag.api.dtos import EvalQueryError, EvalQueryResult, EvalRunResponse
from lattice_rag.eval.cost import TokenEstimator
from lattice_rag.eval.current_query import working_on
from lattice_rag.eval.plan import RunPlan
from lattice_rag.token_usage import TokenUsage
from lattice_rag.vocabulary import GenerationProvider, RecordKind
from tests.unit.test_answer_replay import CHUNKS, MODEL, Run, _calls, _drop, write_files

pytestmark = pytest.mark.usefixtures("small_gold_sets")

NOTHING: frozenset[RecordKind] = frozenset()


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "recording.jsonl"


async def _plan(path: Path, files: tuple[Path, Path], *, route: str = "hybrid", **run: Any) -> Any:
    """Plan a run over ``files``; checks that it called nobody and wrote nothing."""
    before = path.read_bytes() if path.exists() else None
    planned = Run(path, "plan", **run)  # allowed to call: planning itself must prevent it
    plan = RunPlan(
        dict.fromkeys([f"q{i}" for i in range(1, 7)], route),
        planned.recording.token_estimator(GenerationProvider.GROQ, MODEL),
    )
    with planned.recording.planning(plan):
        report = await planned.evaluate(files)
    assert report.failed_queries == 0  # a judgment that is not made is no failure
    assert planned.recording.plan is None
    assert _calls(planned) == 0
    assert (path.read_bytes() if path.exists() else None) == before
    return plan


def _missing(plan: Any) -> dict[str, list[str]]:
    return {str(kind): ids for kind, ids in plan.missing().items()}


async def test_a_plan_without_a_recording_lists_every_call(path, tmp_path):
    plan = await _plan(path, write_files(tmp_path, 2, greeting=True))

    assert _missing(plan) == {
        "route": ["q1", "q2"],
        "noul": ["q1", "q2"],
        "generation": ["q1", "q2"],
        "judgment": ["q1", "q2", "hi"],  # the canned greeting is judged, not generated
    }
    assert plan.tokens > 0
    assert plan.approximate_for == ["q1", "q2"]


async def test_a_fully_recorded_run_plans_nothing(path, tmp_path):
    files = write_files(tmp_path)
    await Run(path, "first").evaluate(files)

    plan = await _plan(path, files)

    assert (_missing(plan), plan.tokens, plan.approximate_for) == ({}, 0, [])


async def test_a_plan_lists_only_what_is_missing_and_what_follows_from_it(path, tmp_path):
    files = write_files(tmp_path, 5)
    await Run(path, "first").evaluate(files)
    _drop(path, ("q1", "noul"), ("q2", "generation"), ("q3", "judgment"))

    plan = await _plan(path, files)

    # q1's Noul request keeps every Chunk again, as the plan assumes, so its answer is recorded
    assert _missing(plan) == {
        "noul": ["q1"],
        "generation": ["q2"],
        "judgment": ["q2", "q3"],
    }
    assert plan.approximate_for == ["q1"]


async def test_an_unknown_route_alone_makes_the_prompt_approximate(path, tmp_path):
    files = write_files(tmp_path)
    await Run(path, "first").evaluate(files)
    _drop(path, ("q2", "route"))

    assert (await _plan(path, files)).approximate_for == ["q2"]


def test_a_recording_makes_calls_again_after_a_plan_that_broke(path):
    recording = Run(path, "first").recording
    plan = RunPlan({}, TokenEstimator())

    with pytest.raises(RuntimeError), recording.planning(plan):
        raise RuntimeError("boom")

    assert (recording.plan, recording.may_call) == (None, frozenset(RecordKind))


async def test_a_known_prompt_is_not_approximate(path, tmp_path):
    files = write_files(tmp_path)
    await Run(path, "first").evaluate(files)
    _drop(path, *[(f"q{i}", "generation") for i in (1, 2, 3)])

    plan = await _plan(path, files)

    assert _missing(plan)["generation"] == ["q1", "q2", "q3"]
    assert plan.approximate_for == []


async def test_the_estimate_is_fitted_to_the_recorded_usage(path, tmp_path):
    """Six prompts of the same length cost what the recorded ones did."""
    files = write_files(tmp_path, 6)
    usage = {"usage": {"prompt_tokens": 700, "completion_tokens": 40, "total_tokens": 740}}
    await Run(path, "first", *[usage] * 6).evaluate(files)
    _drop(path, *[(f"q{i}", "generation") for i in (1, 2)])

    plan = await _plan(path, files)

    assert plan.tokens == 2 * 740


async def test_another_models_usage_does_not_shape_the_estimate(path, tmp_path):
    files = write_files(tmp_path, 1)
    fresh = await _plan(path, files)
    usage = {"usage": {"prompt_tokens": 9000, "completion_tokens": 900, "total_tokens": 9900}}
    limits = {"x-ratelimit-remaining-requests": "7"}
    await Run(path, "other", usage, model="other/model", headers=limits).evaluate(files)

    plan = await _plan(path, files)

    assert plan.tokens == fresh.tokens
    recording = Run(path, "later").recording
    assert recording.requests_left(GenerationProvider.GROQ, MODEL) is None
    assert recording.requests_left(GenerationProvider.GROQ, "other/model") is not None
    # The same model name at another provider is another model
    request = {"max_tokens": 1, "messages": "x" * 4000}
    elsewhere = recording.token_estimator(GenerationProvider.CLOUDFLARE, "other/model")
    assert elsewhere.at_most(request) == TokenEstimator().at_most(request)


@pytest.mark.parametrize("headers", [{}, {"x-ratelimit-limit-requests": "100"}])
async def test_a_provider_that_reports_no_remaining_requests_leaves_them_unknown(
    path, tmp_path, headers
):
    await Run(path, "first", headers=headers).evaluate(write_files(tmp_path, 1))

    assert Run(path, "later").recording.requests_left(GenerationProvider.GROQ, MODEL) is None


@pytest.mark.parametrize(
    "usage",
    [TokenUsage(), TokenUsage(prompt=9), TokenUsage(completion=9), TokenUsage(total=9)],
)
def test_usage_without_its_parts_is_not_measured(usage):
    request = {"max_tokens": 10, "messages": "x" * 4000}

    assert TokenEstimator([(request, usage)]).expected(request) == 1150


def test_a_prompt_reported_as_zero_tokens_does_not_break_the_estimate():
    request = {"max_tokens": 10, "messages": "x" * 4000}

    assert TokenEstimator([(request, TokenUsage(prompt=0, completion=9))]).at_most(request) == 1010


def test_the_plan_in_words():
    """One known prompt, and one Jev has not decided. The larger request comes first: a run
    keeps the largest answer budget free, whichever call comes last."""
    plan = RunPlan({"q1": "hybrid", "q2": "hybrid"}, TokenEstimator())
    with working_on("q1"):
        plan.answer({"max_tokens": 5000, "messages": "x" * 400})
    known = "\n".join(plan.lines([_report([])], cap=5100))
    with working_on("q2"):
        plan.decide(RecordKind.ROUTE, {"route": None})
        plan.answer({"max_tokens": 1000, "messages": "x" * 400})

    assert "~250 (estimated) in 1 requests" in known
    assert "Approximate" not in known
    assert "5,100 (enough)" in known
    results = [
        EvalQueryResult(query="", passed=True, query_id="q1"),
        EvalQueryResult(query="", passed=False, query_id="q2", error=EvalQueryError.JUDGE_ERROR),
    ]
    lines = "\n".join(plan.lines([_report(results)], cap=5350))
    assert "~500 (approximate) in 2 requests" in lines
    assert "the prompt of 1 queries" in lines
    assert "5,350 (enough)" in lines  # 500 expected, and 4,850 more if q1's answer is long
    assert "over it" in "\n".join(plan.lines([_report([])], cap=5349))
    assert "Could not be planned: q2 (judge_error)" in lines


def _report(results: list[EvalQueryResult]) -> EvalRunResponse:
    return EvalRunResponse(
        total_queries=len(results),
        passed_gate=None,
        regression_delta=None,
        failed_queries=sum(r.error is not None for r in results),
        results=results,
    )


@pytest.mark.parametrize(
    "request_",
    [
        {"max_tokens": 5000, "messages": [{"content": "x" * 400}]},
        {"config": {"max_output_tokens": 5000}, "contents": "x" * 400},
    ],
    ids=["groq and cloudflare", "gemini"],
)
def test_the_worst_case_is_the_prompt_and_the_whole_answer_budget(request_):
    assert TokenEstimator().at_most(request_) == 5100


async def test_an_unknown_route_is_planned_as_the_expected_one(path, tmp_path, monkeypatch):
    """massive_context prompts are several times longer, so hybrid would plan too little."""
    asked: list[str] = []

    async def execute(self: Any, query: str, route: str = "hybrid", **kwargs: Any) -> Any:
        asked.append(route)
        return await real(self, query, route, **kwargs)

    from tests.unit.test_answer_replay import Retrieval

    real = Retrieval.execute
    monkeypatch.setattr(Retrieval, "execute", execute)

    await _plan(path, write_files(tmp_path, 1), route="massive_context")

    assert asked == ["massive_context"]


async def test_an_unknown_noul_decision_is_planned_as_keeping_every_chunk(path, tmp_path):
    files = write_files(tmp_path, 1)
    long = {**CHUNKS, "q1": "A much longer fact. " * 100}

    short_plan = await _plan(path, files)
    long_plan = await _plan(path, files, chunks=long)

    assert long_plan.tokens - short_plan.tokens == pytest.approx(2000 / 4, abs=5)


async def test_a_query_that_failed_is_reported_and_not_planned(path, tmp_path, monkeypatch):
    from tests.unit.test_answer_replay import Retrieval

    async def broken(*_: Any, **__: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(Retrieval, "execute", broken)
    run = Run(path, "plan", may_call=NOTHING)
    plan = RunPlan({"q1": "hybrid"}, run.recording.token_estimator(GenerationProvider.GROQ, MODEL))
    with run.recording.planning(plan):
        report = await run.evaluate(write_files(tmp_path, 1))

    lines = "\n".join(plan.lines([report], cap=100))
    assert "Could not be planned: q1 (pipeline_error)" in lines


async def test_a_plan_shows_the_requests_the_provider_last_said_were_left(path, tmp_path):
    files = write_files(tmp_path, 2)
    left = [
        {"x-ratelimit-remaining-requests": "61", "x-ratelimit-limit-requests": "100"},
        {"x-ratelimit-remaining-requests": "60", "x-ratelimit-limit-requests": "100"},
    ]
    run = Run(path, "first")
    assert run.recording.requests_left(GenerationProvider.GROQ, MODEL) is None
    for headers in left:
        run = Run(path, "first", headers=headers)
        await run.evaluate(files, query_ids=[f"q{left.index(headers) + 1}"])

    remaining = Run(path, "later").recording.requests_left(GenerationProvider.GROQ, MODEL)

    assert remaining is not None
    assert remaining[0] == 60
    plan = await _plan(path, files)
    report = await Run(path, "none", may_call=NOTHING).evaluate(files)
    assert "last said: 60 (at " in "\n".join(plan.lines([report], cap=1, requests_left=remaining))


@pytest.mark.parametrize(("left", "warns"), [(1, True), (2, False), (0, True)])
async def test_the_plan_compares_its_requests_with_those_left(path, tmp_path, left, warns):
    files = write_files(tmp_path, 2)
    plan = await _plan(path, files)
    report = await Run(path, "none", may_call=NOTHING).evaluate(files)

    lines = "\n".join(plan.lines([report], cap=100_000, requests_left=(left, "2026-12-22")))

    assert ("fewer than the 2 this run needs" in lines) is warns


async def test_the_plan_warns_when_the_cap_would_stop_the_run(path, tmp_path):
    """The run keeps a call's whole answer budget free, so it stops before the estimate does."""
    files = write_files(tmp_path, 2)
    plan = await _plan(path, files, max_tokens=5_000)
    report = await Run(path, "none", may_call=NOTHING).evaluate(files)

    assert plan.tokens < 4_000
    assert "over it" in "\n".join(plan.lines([report], cap=5_000))
    assert "over it" not in "\n".join(plan.lines([report], cap=10_000))
