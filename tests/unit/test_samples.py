"""Samples (#79): independent draws of Route, Noul and generation in one Live Tier run.

The seam is the eval runner over a real recording on disk, as in test_answer_replay.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from lattice_rag.vocabulary import RecordKind
from tests.unit.test_answer_replay import CHUNKS, Run, _calls, write_files

pytestmark = pytest.mark.usefixtures("small_gold_sets")


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "recording.jsonl"


def _entries(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def test_each_sample_draws_route_noul_and_answer_again(path, tmp_path):
    run = Run(path, "first")

    reports = await run.evaluate_samples(write_files(tmp_path, 2, greeting=True), 2)

    assert [r.sample for r in reports] == [0, 1]
    assert [r.completion for r in reports] == ["complete", "complete"]
    assert run.groq.questions == ["q1", "q2", "q1", "q2"]
    assert len(run.jev[RecordKind.ROUTE].calls) == len(run.jev[RecordKind.NOUL].calls) == 4
    drawn = {(e["kind"], e.get("sample"), e["query_id"]) for e in _entries(path)}
    for kind in ("route", "noul", "generation"):
        assert {(s, q) for k, s, q in drawn if k == kind} == {
            (0, "q1"), (0, "q2"), (1, "q1"), (1, "q2"),
        }  # fmt: skip


async def test_adding_a_sample_pays_only_for_that_one(path, tmp_path):
    files = write_files(tmp_path)
    [alone] = await Run(path, "first").evaluate_samples(files, 1)

    more = Run(path, "second")
    first, second = await more.evaluate_samples(files, 2)

    assert more.groq.questions == ["q1", "q2", "q3"]
    assert [r.replayed for r in first.results] == [True] * 3
    assert [r.replayed for r in second.results] == [False] * 3
    assert [r.faithfulness for r in first.results] == [r.faithfulness for r in alone.results]

    again = Run(path, "third", may_call=frozenset())
    assert [r.completion for r in await again.evaluate_samples(files, 2)] == ["complete"] * 2
    assert _calls(again) == 0


async def test_an_answer_recorded_for_one_sample_does_not_cover_another(path, tmp_path):
    """Sample 1 needs three answers and one request is left after its first."""
    files = write_files(tmp_path)
    await Run(path, "first").evaluate_samples(files, 1)

    more = Run(path, "second", headers={"x-ratelimit-remaining-requests": "1"})
    first, second = await more.evaluate_samples(files, 2)

    assert first.completion == "complete"
    assert (second.completion, second.not_reached) == ("short_of_requests", ["q2", "q3"])


async def test_a_run_stopped_in_one_sample_reports_the_later_ones_as_not_reached(path, tmp_path):
    run = Run(path, "first", token_cap=1)

    reports = await run.evaluate_samples(write_files(tmp_path), 2)

    assert [r.completion for r in reports] == ["token_cap", "token_cap"]
    assert [r.not_reached for r in reports] == [["q1", "q2", "q3"]] * 2


async def test_a_result_names_the_request_its_answer_came_from(path, tmp_path):
    files = write_files(tmp_path, 2, greeting=True)
    fresh = await Run(path, "first").evaluate_samples(files, 2)
    replayed = await Run(path, "second").evaluate_samples(files, 2)

    recorded = {
        (e["sample"], e["query_id"]): e["key"] for e in _entries(path) if e["kind"] == "generation"
    }
    for reports in (fresh, replayed):
        assert {
            (r.sample, q.query_id): q.generation_key
            for r in reports
            for q in r.results
            if q.query_id != "hi"
        } == recorded
        assert reports[0].results[-1].generation_key is None  # chitchat asks no model

    changed = Run(path, "third", chunks={**CHUNKS, "q2": "Fact 2, reworded."})
    [report] = await changed.evaluate_samples(files, 1)
    keys = [q.generation_key for q in report.results]
    assert keys[0] == recorded[(0, "q1")]
    assert keys[1] != recorded[(0, "q2")]


async def test_a_plan_names_the_sample_of_each_missing_request(path, tmp_path):
    from lattice_rag.eval.plan import RunPlan
    from lattice_rag.vocabulary import GenerationProvider
    from tests.unit.test_answer_replay import MODEL

    files = write_files(tmp_path, 2)
    await Run(path, "first").evaluate_samples(files, 1)
    planned = Run(path, "plan")
    plan = RunPlan(
        {"q1": "hybrid", "q2": "hybrid"},
        planned.recording.token_estimator(GenerationProvider.GROQ, MODEL),
    )
    with planned.recording.planning(plan):
        await planned.evaluate_samples(files, 2)

    ids = ["q1 (sample 1)", "q2 (sample 1)"]
    assert {str(k): v for k, v in plan.missing().items()} == dict.fromkeys(
        ["route", "noul", "generation", "judgment"], ids
    )
    assert plan.approximate_for == ids
    assert plan.tokens == 2 * 120


@pytest.mark.parametrize("kind", [RecordKind.ROUTE, RecordKind.NOUL])
async def test_a_query_jev_could_not_decide_is_reported_as_unverified(path, tmp_path, kind):
    run = Run(path, "first")
    run.jev[kind].fail = RuntimeError("down")

    [report] = await run.evaluate_samples(write_files(tmp_path, 1), 1)

    assert [r.unverified for r in report.results] == [True]
    [again] = await Run(path, "second").evaluate_samples(write_files(tmp_path, 1), 1)
    assert [r.unverified for r in again.results] == [False]


def test_the_sample_is_the_first_again_after_a_query():
    from lattice_rag.eval.current_query import current_sample, working_on

    with working_on("q1", 1):
        assert current_sample() == 1
    assert current_sample() == 0


async def test_a_result_names_the_judgment_behind_its_scores(path, tmp_path):
    """Chitchat is judged too. Another answer to the same request is another judgment."""
    files = write_files(tmp_path, 1, greeting=True)
    [fresh] = await Run(path, "first").evaluate_samples(files, 1)
    [replayed] = await Run(path, "second").evaluate_samples(files, 1)
    [other] = await Run(tmp_path / "other.jsonl", "other").evaluate_samples(files, 1)

    recorded = [e["key"] for e in _entries(path) if e["kind"] == "judgment"]
    assert [r.judgment_key for r in fresh.results] == recorded
    assert [r.judgment_key for r in replayed.results] == recorded
    assert other.results[0].generation_key == fresh.results[0].generation_key
    assert other.results[0].judgment_key != fresh.results[0].judgment_key
    assert fresh.gold_set_sha256 == other.gold_set_sha256 is not None


async def test_a_result_names_the_decisions_behind_its_prompt(path, tmp_path):
    """The Route, then the Noul decisions; pure small talk needs neither."""
    files = write_files(tmp_path, 1, greeting=True)
    [fresh] = await Run(path, "first").evaluate_samples(files, 1)
    [replayed] = await Run(path, "second").evaluate_samples(files, 1)

    kinds = {e["key"]: e["kind"] for e in _entries(path)}
    asked, greeting = fresh.results
    assert [kinds[key] for key in asked.decision_keys] == ["route", "noul"]
    assert greeting.decision_keys == []
    assert [r.decision_keys for r in replayed.results] == [asked.decision_keys, []]


async def test_a_retried_query_names_each_decision_once(path, tmp_path):
    run = Run(path, "first", httpx.Response(500))

    [report] = await run.evaluate_samples(write_files(tmp_path, 1), 1)

    [result] = report.results
    assert len(run.groq.bodies) == 2
    assert len(result.decision_keys) == len(set(result.decision_keys)) == 2


async def test_a_query_without_a_judgment_names_none(path, tmp_path):
    run = Run(path, "first")
    run.jev[RecordKind.JUDGMENT].fail = RuntimeError("down")

    [report] = await run.evaluate_samples(write_files(tmp_path, 1), 1)

    assert [(r.error, r.judgment_key) for r in report.results] == [("judge_error", None)]
