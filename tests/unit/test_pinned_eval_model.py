"""Live Tier with a Pinned Eval Model (#74): every answer comes from one model, which waits
out its rate limits instead of handing the query to the next Model Pool member.

The seam is the eval runner over the real orchestrator; only the provider adapter is fake,
and waits go to a recording ``sleep`` so nothing really waits.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from lattice_rag.api.dtos import EvalQueryError, EvalQueryResult
from lattice_rag.eval.pinned_model import PinnedModel
from lattice_rag.eval.runner import EvalRunner
from lattice_rag.generation.provider_call import RateLimit
from lattice_rag.generation.resilient_synthesizer import ProviderOutcome
from lattice_rag.orchestration.graph import RAGOrchestrator
from lattice_rag.routing.router import RouteDecision
from lattice_rag.storage.db import SubgraphResult
from lattice_rag.token_usage import TokenUsage
from lattice_rag.vocabulary import GenerationProvider

pytestmark = pytest.mark.usefixtures("small_gold_sets")

PASS = {
    "faithfulness": 0.7,
    "context_precision": 0.65,
    "answer_relevance": 0.7,
    "answer_correctness": 0.7,
}
USAGE = TokenUsage(prompt=100, completion=20, total=120)


class ProviderError(RuntimeError):
    """What an adapter raises: the provider's error, already wrapped."""


class FakeProvider:
    """A provider adapter that plays a script: each entry answers or fails one call.

    An entry is answer text, ``(text, RateLimit)`` for an answer that reports its limits,
    or a callable that receives the call's outcome and raises.
    """

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    async def synthesize(
        self,
        query: str,
        context_chunks: list[dict[str, Any]],
        graph_context: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        outcome: ProviderOutcome | None = None,
    ) -> str:
        assert outcome is not None
        self.calls.append({"query": query, "max_tokens": max_tokens})
        step = self.script.pop(0) if self.script else "An answer."
        if callable(step):
            step(outcome)
        if isinstance(step, tuple):
            step, outcome.rate_limit = step
        outcome.record(finish_reason="stop", usage=USAGE, length_stop="length")
        return str(step)

    async def stream(self, *args: Any, **kwargs: Any) -> AsyncGenerator[str, None]:
        yield await self.synthesize(*args, **kwargs)


def rate_limited(seconds: float | None) -> Any:
    def refuse(outcome: ProviderOutcome) -> None:
        outcome.rate_limit = RateLimit(retry_after_seconds=seconds)
        raise ProviderError("429 Too Many Requests")

    return refuse


def failing(message: str) -> Any:
    def fail(outcome: ProviderOutcome) -> None:
        raise ProviderError(message)

    return fail


class Sleeps(list[float]):
    async def __call__(self, seconds: float) -> None:
        self.append(seconds)


def _orchestrator(pinned: PinnedModel) -> RAGOrchestrator:
    router = MagicMock()
    router.route_query = AsyncMock(return_value=RouteDecision(route="hybrid", confidence=0.9))
    pipeline = MagicMock()
    pipeline.execute = AsyncMock(
        return_value=MagicMock(
            final_chunks=[{"node_id": 1, "text": "LatticeDB is fast", "score": 0.9}],
            graph_context=SubgraphResult(nodes=[], edges=[]),
            timings={},
            low_grounding=False,
            unverified=False,
        )
    )
    fallback_cache = MagicMock()
    fallback_cache.find_closest_fallback = AsyncMock(return_value=None)
    embed = MagicMock()
    embed.embed_query = MagicMock(return_value=np.ones(384, dtype=np.float32))
    cache = MagicMock()
    cache.get = AsyncMock(return_value=None)
    return RAGOrchestrator(
        router=router,
        semantic_cache=cache,
        fallback_cache=fallback_cache,
        retrieval_pipeline=pipeline,
        chitchat=MagicMock(),
        embedding_service=embed,
        pool=(pinned.member,),
    )


def _evaluator() -> AsyncMock:
    ev = AsyncMock()

    async def judge(*, query: str, **_: Any) -> EvalQueryResult:
        return EvalQueryResult(query=query, passed=True, faithfulness=0.9, answer_correctness=0.9)

    ev.evaluate_query.side_effect = judge
    return ev


@pytest.fixture
def files(tmp_path: Path) -> Any:
    def write(queries: int = 1) -> tuple[Path, Path]:
        items = [
            {
                "id": f"q{i}",
                "query": f"Question {i}",
                "slice": "unanswerable",
                "case": "direct",
                "expected_route": "hybrid",
                "reference_answer": "R",
                "gold_passages": [],
            }
            for i in range(1, queries + 1)
        ]
        ds = tmp_path / "ds.json"
        ds.write_text(
            json.dumps({"version": "3.0.0", "domain": "t", "corpus": [], "queries": items}),
            encoding="utf-8",
        )
        base = tmp_path / "base.json"
        base.write_text(
            json.dumps(
                {
                    "version": "2.0.0",
                    "metrics": {},
                    "gate_thresholds": {
                        "max_regression_delta": 0.06,
                        "min_query_floor": 0.5,
                        "pass_thresholds": PASS,
                    },
                }
            ),
            encoding="utf-8",
        )
        return ds, base

    return write


def _pinned(provider: FakeProvider, sleeps: Sleeps, **kwargs: Any) -> PinnedModel:
    return PinnedModel(
        GenerationProvider.GEMINI,
        "gemini-3.5-flash-lite",
        provider,
        sleep=sleeps,
        clock=lambda: 0.0,
        **kwargs,
    )


async def _run(pinned: PinnedModel, files: Any, queries: int = 1) -> Any:
    runner = EvalRunner(
        _orchestrator(pinned), _evaluator(), pinned=pinned, degraded_retry_delay=0, sleep=Sleeps()
    )
    return await runner.run_evaluation(*files(queries))


async def test_a_short_rate_limit_waits_and_asks_the_same_model_again(files):
    provider = FakeProvider(rate_limited(7.0), "An answer.")
    sleeps = Sleeps()

    report = await _run(_pinned(provider, sleeps, fixed_pace_seconds=0), files)

    result = report.results[0]
    assert result.error is None
    assert (result.provider, result.model) == ("gemini", "gemini-3.5-flash-lite")
    assert len(provider.calls) == 2
    assert sleeps == [7.0]
    assert report.answers_by_model == {"gemini:gemini-3.5-flash-lite": 1}


async def test_a_wait_over_two_minutes_is_the_daily_limit_and_stops_the_run(files):
    provider = FakeProvider("An answer.", rate_limited(600.0))
    sleeps = Sleeps()

    report = await _run(_pinned(provider, sleeps, fixed_pace_seconds=0), files, queries=3)

    assert len(provider.calls) == 2  # q3 is never sent
    assert sleeps == []  # the run does not sit out a daily limit
    assert report.completion == "daily_limit"
    assert report.not_reached == ["q2", "q3"]
    assert [r.query_id for r in report.results] == ["q1"]
    assert report.failed_queries == 0
    assert report.passed_gate is False
    markdown = EvalRunner.format_markdown_report(report)
    assert "**Incomplete** (daily limit): 2 queries not reached: q2, q3" in markdown


async def test_an_answer_without_text_is_its_own_outcome_and_the_run_goes_on(files):
    provider = FakeProvider("  ", "An answer.")

    report = await _run(_pinned(provider, Sleeps(), fixed_pace_seconds=0), files, queries=2)

    blank, answered = report.results
    assert len(provider.calls) == 2  # the blank answer is not asked again
    assert blank.error == EvalQueryError.NO_ANSWER_TEXT
    assert blank.usage_by_model == {"gemini:gemini-3.5-flash-lite": USAGE}
    assert answered.error is None
    assert report.completion == "complete"


async def test_rate_limit_waits_never_open_the_circuit_breaker(files):
    """Four refusals in one call and four across queries: a breaker counting them would
    open at three and skip the only member."""
    provider = FakeProvider(*[rate_limited(5.0)] * 4, "An answer.", *[rate_limited(5.0)] * 4)
    sleeps = Sleeps()

    report = await _run(_pinned(provider, sleeps, fixed_pace_seconds=0), files, queries=3)

    assert [r.error for r in report.results] == [None, None, None]
    assert sleeps == [5.0] * 8
    assert report.answers_by_model == {"gemini:gemini-3.5-flash-lite": 3}


@pytest.mark.parametrize(
    "failure", [failing("timed out after 30s"), failing("503 Service Unavailable")]
)
async def test_a_timeout_or_server_error_is_not_waited_out_and_the_run_goes_on(files, failure):
    """Only a rate limit is waited out. A timeout or 5xx fails the call; the query gets the
    runner's one retry, then is provider_degraded, and the run carries on."""
    provider = FakeProvider(failure, failure, "An answer.")
    sleeps = Sleeps()

    report = await _run(_pinned(provider, sleeps, fixed_pace_seconds=0), files, queries=2)

    failed, answered = report.results
    assert len(provider.calls) == 3
    assert sleeps == []
    assert failed.error == EvalQueryError.PROVIDER_DEGRADED
    assert answered.error is None
    assert report.completion == "complete"


async def test_a_provider_that_reports_no_limits_is_called_at_a_fixed_pace(files):
    sleeps = Sleeps()

    await _run(_pinned(FakeProvider(), sleeps, fixed_pace_seconds=4.0), files, queries=3)

    assert sleeps == [4.0, 4.0]


def groq_limits(*, requests: int, tokens: int, reset_requests: float = 60.0) -> RateLimit:
    return RateLimit(
        limit_requests=100,
        limit_tokens=8000,
        remaining_requests=requests,
        remaining_tokens=tokens,
        reset_requests_seconds=reset_requests,
        reset_tokens_seconds=9.0,
    )


async def test_calls_are_paced_from_the_limits_the_provider_reports(files):
    """Enough tokens left: only the fixed pace. Fewer tokens left than the last call spent
    (120): wait for the token window to refill."""
    provider = FakeProvider(
        ("An answer.", groq_limits(requests=50, tokens=7000)),
        ("An answer.", groq_limits(requests=49, tokens=100)),
        "An answer.",
    )
    sleeps = Sleeps()

    await _run(_pinned(provider, sleeps, fixed_pace_seconds=6.0), files, queries=3)

    assert sleeps == [6.0, 9.0]


async def test_no_requests_left_until_the_next_day_stops_the_run(files):
    provider = FakeProvider(
        ("An answer.", groq_limits(requests=0, tokens=7000, reset_requests=864))
    )
    sleeps = Sleeps()

    report = await _run(_pinned(provider, sleeps, fixed_pace_seconds=0), files, queries=2)

    assert len(provider.calls) == 1
    assert sleeps == []
    assert report.completion == "daily_limit"
    assert report.not_reached == ["q2"]
