"""The token cap of a Live Tier run (#78): it stops before the call that could exceed it.

The seam is the eval runner, as in test_answer_replay.py. Each scripted call spends 45,000
tokens and may answer with up to 20,000, so a 100,000 cap has room for two.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from lattice_rag.eval.cost import TokenBudget, TokenEstimator
from lattice_rag.eval.pinned_model import PinnedModel
from lattice_rag.token_usage import TokenUsage
from lattice_rag.vocabulary import GenerationProvider
from tests.unit.test_answer_replay import Run, write_files

pytestmark = pytest.mark.usefixtures("small_gold_sets")

# A prompt of realistic size, because a resumed run estimates from what it finds recorded
BIG = {"usage": {"prompt_tokens": 400, "completion_tokens": 44_600, "total_tokens": 45_000}}
ANSWER_BUDGET = 20_000


def _run(path: Path, name: str, *script: Any, cap: int = 100_000) -> Run:
    return Run(path, name, *script, max_tokens=ANSWER_BUDGET, token_cap=cap)


async def test_a_run_stops_before_the_call_that_would_exceed_the_cap(tmp_path: Path):
    run = _run(tmp_path / "r.jsonl", "first", *[BIG] * 5)

    report = await run.evaluate(write_files(tmp_path, 5))

    assert run.groq.questions == ["q1", "q2"]
    assert report.completion == "token_cap"
    assert report.not_reached == ["q3", "q4", "q5"]
    assert report.passed_gate is False
    assert report.total_usage.total == 90_000


async def test_running_again_resumes_a_capped_run(tmp_path: Path):
    """The cap is per run: replayed answers do not count toward it."""
    path, files = tmp_path / "r.jsonl", write_files(tmp_path, 5)
    asked = []
    for name in ("first", "second", "third"):
        run = _run(path, name, *[BIG] * 5)
        report = await run.evaluate(files)
        asked.append(run.groq.questions)

    assert asked == [["q1", "q2"], ["q3", "q4"], ["q5"]]
    assert report.completion == "complete"
    assert [r.query_id for r in report.results] == ["q1", "q2", "q3", "q4", "q5"]


async def test_a_call_that_fits_the_cap_exactly_is_made(tmp_path: Path):
    """The cap is what may be spent, so the worst case may equal it."""
    probe = _run(tmp_path / "probe.jsonl", "probe", cap=1)
    await probe.evaluate(write_files(tmp_path, 1))
    assert probe.groq.bodies == []
    needed = probe.pinned.budget.refused_call

    for cap, calls in ((needed, 1), (needed - 1, 0)):
        run = _run(tmp_path / f"{cap}.jsonl", "first", cap=cap)
        await run.evaluate(write_files(tmp_path, 1))
        assert len(run.groq.bodies) == calls


async def test_an_answer_without_reported_usage_counts_as_its_worst_case(tmp_path: Path):
    run = _run(tmp_path / "r.jsonl", "first", *[{"without": ["usage"]}] * 9)

    report = await run.evaluate(write_files(tmp_path, 9))

    # A little over 20,000 each, so the fifth could pass 100,000
    assert run.groq.questions == ["q1", "q2", "q3", "q4"]
    assert report.completion == "token_cap"


def test_usage_without_a_total_counts_as_the_worst_case():
    budget = TokenBudget(10_000, TokenEstimator())

    budget.spend({"max_tokens": 5000, "messages": "x" * 400}, TokenUsage(prompt=100))

    assert budget.spent == 5100


async def test_the_budget_weighs_the_request_as_it_is_sent():
    """massive_context has a larger answer budget, and graph triples lengthen the prompt."""
    seen: list[Any] = []
    client = MagicMock()
    client.generation_request = lambda *args, **kwargs: seen.append((args, kwargs)) or {}
    client.synthesize = AsyncMock(return_value="An answer.")
    pinned = PinnedModel(
        GenerationProvider.GROQ, "m", client, budget=TokenBudget(100_000, TokenEstimator())
    )

    await pinned.synthesize("q", [{"text": "t"}], {"nodes": []}, max_tokens=1536)

    assert seen == [(("q", [{"text": "t"}], {"nodes": []}), {"max_tokens": 1536})]


async def test_a_blank_answer_counts_toward_the_cap(tmp_path: Path):
    run = _run(tmp_path / "r.jsonl", "first", *[{**BIG, "text": ""}] * 5)

    await run.evaluate(write_files(tmp_path, 5))

    assert run.groq.questions == ["q1", "q2"]


async def test_a_failed_call_that_reports_usage_counts_toward_the_cap(tmp_path: Path):
    """Cloudflare's adapter reports what a reasoning-only answer cost, then raises."""
    run = _run(tmp_path / "r.jsonl", "first")

    async def synthesize(*_: Any, outcome: Any, **__: Any) -> str:
        outcome.usage = TokenUsage(prompt=400, completion=44_600, total=45_000)
        raise RuntimeError("no text")

    run.pinned.client.synthesize = synthesize

    report = await run.evaluate(write_files(tmp_path, 5))

    assert run.pinned.budget.spent == 90_000
    assert report.completion == "token_cap"


async def test_a_rate_limited_call_spends_nothing(tmp_path: Path):
    limited = httpx.Response(429, headers={"retry-after": "1"}, json={"error": {}})
    run = _run(tmp_path / "r.jsonl", "first", BIG, limited, BIG)

    await run.evaluate(write_files(tmp_path, 2))

    assert run.groq.questions == ["q1", "q2", "q2"]
    assert run.pinned.budget.spent == 90_000


async def test_without_a_cap_nothing_is_counted(tmp_path: Path):
    run = Run(tmp_path / "r.jsonl", "first", *[BIG] * 3, max_tokens=ANSWER_BUDGET)

    report = await run.evaluate(write_files(tmp_path, 3))

    assert report.completion == "complete"
