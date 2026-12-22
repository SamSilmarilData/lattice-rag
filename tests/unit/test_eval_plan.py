"""The run plan (#78): what a Live Tier run would ask for, without asking for any of it.

The seam is the eval runner inside ``EvalRecording.planning``, as in test_answer_replay.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from lattice_rag.eval.cost import TokenEstimator
from lattice_rag.eval.plan import RunPlan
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
        await planned.evaluate(files)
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

    lines = "\n".join(plan.lines(report, cap=100))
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
    assert "last said: 60 (at " in "\n".join(plan.lines(report, cap=1, requests_left=remaining))


async def test_the_plan_warns_when_the_cap_would_stop_the_run(path, tmp_path):
    """The run keeps a call's whole answer budget free, so it stops before the estimate does."""
    files = write_files(tmp_path, 2)
    plan = await _plan(path, files, max_tokens=5_000)
    report = await Run(path, "none", may_call=NOTHING).evaluate(files)

    assert plan.tokens < 4_000
    assert "over it" in "\n".join(plan.lines(report, cap=5_000))
    assert "over it" not in "\n".join(plan.lines(report, cap=10_000))
