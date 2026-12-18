"""Live Tier with a Pinned Eval Model (#74): every answer comes from one model, which waits
out its rate limits instead of handing the query to the next Model Pool member.

The seam is the eval runner over the real orchestrator; only the provider adapter is fake,
and waits go to a recording ``sleep`` so nothing really waits.
"""

from __future__ import annotations

import json
import logging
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
from lattice_rag.security import configure_structlog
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
    or a callable that receives the call's outcome and raises or returns the answer.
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
            step = step(outcome)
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


def failing(message: str, *, spent: TokenUsage | None = None) -> Any:
    def fail(outcome: ProviderOutcome) -> None:
        outcome.usage = spent
        raise ProviderError(message)

    return fail


class QuotaExceededError(Exception):
    """An SDK's 429 that carries no retry delay (Gemini without ``RetryInfo``)."""

    code = 429


class TooManyRequestsError(Exception):
    """An OpenAI-style SDK's 429 (Groq, Cloudflare) that carries no retry delay."""

    status_code = 429


def refused_without_a_delay(outcome: ProviderOutcome) -> None:
    raise ProviderError("429 RESOURCE_EXHAUSTED") from QuotaExceededError()


def refused_by_status_without_a_delay(outcome: ProviderOutcome) -> None:
    raise ProviderError("429 Too Many Requests") from TooManyRequestsError()


class Sleeps(list[float]):
    """Records waits and moves a fake clock on by each, so nothing really waits."""

    def __init__(self) -> None:
        super().__init__()
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    async def __call__(self, seconds: float) -> None:
        self.append(seconds)
        self.now += seconds


def taking(seconds: float, sleeps: Sleeps) -> Any:
    """An answer that takes ``seconds`` of the fake clock."""

    def answer(outcome: ProviderOutcome) -> str:
        sleeps.now += seconds
        return "An answer."

    return answer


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
        synthesizer=pinned.synthesizer(fallback_cache),
    )


def _evaluator() -> AsyncMock:
    ev = AsyncMock()

    async def judge(*, query: str, **_: Any) -> EvalQueryResult:
        return EvalQueryResult(query=query, passed=True, faithfulness=0.9, answer_correctness=0.9)

    ev.evaluate_query.side_effect = judge
    return ev


@pytest.fixture
def files(tmp_path: Path) -> Any:
    def write(queries: int = 1, chitchat: frozenset[int] = frozenset()) -> tuple[Path, Path]:
        items = [
            {
                "id": f"q{i}",
                "query": f"Question {i}",
                "slice": "chitchat" if i in chitchat else "unanswerable",
                "case": "direct",
                "expected_route": "chitchat" if i in chitchat else "hybrid",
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


def _pinned(
    provider: FakeProvider,
    sleeps: Sleeps,
    *,
    on: GenerationProvider = GenerationProvider.GEMINI,
    **kwargs: Any,
) -> PinnedModel:
    model = "gemini-3.5-flash-lite" if on is GenerationProvider.GEMINI else "qwen/qwen3.8-27b"
    return PinnedModel(on, model, provider, sleep=sleeps, clock=sleeps.clock, **kwargs)


async def _run(
    pinned: PinnedModel,
    files: Any,
    queries: int = 1,
    runner_sleeps: Sleeps | None = None,
    chitchat: frozenset[int] = frozenset(),
) -> Any:
    runner = EvalRunner(
        _orchestrator(pinned),
        _evaluator(),
        pinned=pinned,
        degraded_retry_delay=5.0,
        sleep=runner_sleeps if runner_sleeps is not None else Sleeps(),
    )
    return await runner.run_evaluation(*files(queries, chitchat))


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
    sleeps, runner_sleeps = Sleeps(), Sleeps()

    report = await _run(
        _pinned(provider, sleeps, fixed_pace_seconds=0), files, 3, runner_sleeps=runner_sleeps
    )

    assert len(provider.calls) == 2  # q3 is never sent
    assert sleeps == []  # the run does not sit out a daily limit
    assert runner_sleeps == []  # nor pause for a degraded retry that cannot help
    assert report.completion == "daily_limit"
    assert report.not_reached == ["q2", "q3"]
    assert [r.query_id for r in report.results] == ["q1"]
    assert report.failed_queries == 0
    assert report.passed_gate is False
    markdown = EvalRunner.format_markdown_report(report)
    assert "**Pinned Eval Model**: gemini:gemini-3.5-flash-lite" in markdown
    assert "**Incomplete** (daily limit): 2 queries not reached: q2, q3" in markdown


async def test_an_answer_without_text_is_its_own_outcome_and_the_run_goes_on(files):
    provider = FakeProvider("  ", "An answer.")

    report = await _run(_pinned(provider, Sleeps(), fixed_pace_seconds=0), files, queries=2)

    blank, answered = report.results
    assert len(provider.calls) == 2  # the blank answer is not asked again
    assert blank.error == EvalQueryError.NO_ANSWER_TEXT
    assert (blank.provider, blank.model) == ("gemini", "gemini-3.5-flash-lite")
    assert blank.chosen_route == "hybrid"
    assert blank.usage_by_model == {"gemini:gemini-3.5-flash-lite": USAGE}
    # The Model Mix counts answers, and a blank one is not an answer
    assert report.answers_by_model == {"gemini:gemini-3.5-flash-lite": 1}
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
    ("failure", "spent"),
    [
        (failing("timed out after 30s"), None),
        # Two failed calls (the runner's retry) that each reported 120 tokens
        (failing("503 Service Unavailable", spent=USAGE), 240),
    ],
)
async def test_a_timeout_or_server_error_is_not_waited_out_and_the_run_goes_on(
    files, failure, spent
):
    """Only a rate limit is waited out. A timeout or 5xx fails the call; the query gets the
    runner's one retry, then is provider_degraded, and the run carries on."""
    provider = FakeProvider(failure, failure, "An answer.")
    sleeps = Sleeps()

    report = await _run(_pinned(provider, sleeps, fixed_pace_seconds=0), files, queries=2)

    failed, answered = report.results
    assert len(provider.calls) == 3
    assert sleeps == []
    assert failed.error == EvalQueryError.PROVIDER_DEGRADED
    # A failed call's reported tokens still count
    usage = failed.usage_by_model.get("gemini:gemini-3.5-flash-lite")
    assert (usage.total if usage else None) == spent
    # The FAQ/offline fallback is no model: the mix holds the pinned model alone
    assert report.answers_by_model == {"gemini:gemini-3.5-flash-lite": 1}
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
        "An answer.",
    )
    sleeps = Sleeps()

    await _run(_pinned(provider, sleeps, fixed_pace_seconds=6.0), files, queries=4)

    assert sleeps == [6.0, 9.0, 6.0]  # the token wait applies to the next call only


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


async def test_the_fixed_pace_counts_the_time_a_call_already_took(files):
    sleeps = Sleeps()
    provider = FakeProvider(taking(3.0, sleeps), taking(5.0, sleeps), "An answer.")

    await _run(_pinned(provider, sleeps, fixed_pace_seconds=4.0), files, queries=3)

    assert sleeps == [1.0]  # 4 s after the first start; the second took longer than that


@pytest.mark.parametrize(
    ("on", "pace"), [(GenerationProvider.GROQ, 6.0), (GenerationProvider.GEMINI, 4.0)]
)
async def test_the_default_fixed_pace_keeps_under_each_providers_requests_a_minute(files, on, pace):
    """Groq allows 10 requests a minute; Gemini reports nothing, so 15 a minute is assumed."""
    sleeps = Sleeps()

    await _run(_pinned(FakeProvider(), sleeps, on=on), files, queries=2)

    assert sleeps == [pace]


async def test_a_wait_of_exactly_two_minutes_is_still_waited_out(files):
    provider = FakeProvider(rate_limited(120.0), "An answer.")
    sleeps = Sleeps()

    report = await _run(_pinned(provider, sleeps, fixed_pace_seconds=0), files)

    assert sleeps == [120.0]
    assert report.results[0].error is None


@pytest.mark.parametrize("refusal", [refused_without_a_delay, refused_by_status_without_a_delay])
async def test_a_rate_limit_without_a_retry_delay_waits_a_minute_and_asks_again(files, refusal):
    provider = FakeProvider(refusal, "An answer.")
    sleeps = Sleeps()

    report = await _run(_pinned(provider, sleeps, fixed_pace_seconds=0), files)

    assert sleeps == [60.0]
    assert report.results[0].error is None


async def test_refusals_without_a_delay_for_over_two_minutes_are_the_daily_limit(files):
    provider = FakeProvider(*[refused_without_a_delay] * 3)
    sleeps = Sleeps()

    report = await _run(_pinned(provider, sleeps, fixed_pace_seconds=0), files, queries=2)

    assert sleeps == [60.0, 60.0]
    assert report.completion == "daily_limit"
    assert report.not_reached == ["q1", "q2"]


async def test_failures_in_a_row_never_skip_the_only_model(files):
    """In production three failures open a member's breaker so the pool moves on. A pinned
    run has nowhere to move: every query must still reach the model."""
    provider = FakeProvider(" ", " ", " ", " ", "An answer.")

    report = await _run(_pinned(provider, Sleeps(), fixed_pace_seconds=0), files, queries=5)

    assert len(provider.calls) == 5
    assert [r.error for r in report.results] == [EvalQueryError.NO_ANSWER_TEXT] * 4 + [None]


@pytest.mark.parametrize(("left", "reached"), [(1, ["q1"]), (2, ["q1", "q2", "q3"])])
async def test_the_run_stops_before_a_query_when_too_few_requests_remain_for_the_rest(
    files, left, reached
):
    """A partial run cannot be resumed, so the requests it would spend are wasted: with
    fewer requests left than the remaining queries need, it stops before spending them."""
    provider = FakeProvider(("An answer.", groq_limits(requests=left, tokens=7000)))

    report = await _run(_pinned(provider, Sleeps(), fixed_pace_seconds=0), files, queries=3)

    assert [r.query_id for r in report.results] == reached
    assert len(provider.calls) == len(reached)
    if reached != ["q1", "q2", "q3"]:
        # Not the daily limit: the provider would still answer, but not every query
        assert report.completion == "short_of_requests"
        assert report.not_reached == ["q2", "q3"]
        markdown = EvalRunner.format_markdown_report(report)
        assert "**Incomplete** (too few requests left): 2 queries not reached" in markdown


async def test_stated_per_minute_waits_are_each_waited_out_however_many_in_a_row(files):
    """Only one wait over two minutes is the daily limit; three of 50 s are not."""
    provider = FakeProvider(*[rate_limited(50.0)] * 3, "An answer.")
    sleeps = Sleeps()

    report = await _run(_pinned(provider, sleeps, fixed_pace_seconds=0), files)

    assert sleeps == [50.0, 50.0, 50.0]
    assert report.results[0].error is None


async def test_chitchat_queries_need_no_request_so_they_do_not_stop_the_run(files):
    """After q1, one request is left: q2 needs it and q3 is chitchat, which never generates."""
    provider = FakeProvider(("An answer.", groq_limits(requests=1, tokens=7000)))

    report = await _run(
        _pinned(provider, Sleeps(), fixed_pace_seconds=0), files, 3, chitchat=frozenset({3})
    )

    assert report.completion == "complete"
    assert [r.query_id for r in report.results] == ["q1", "q2", "q3"]


async def test_three_degraded_queries_in_a_row_stop_the_run_as_provider_down(files):
    """A hung provider costs each query two full timeouts; with the breaker never opening,
    83 of them would outlast the Live Tier job. Three in a row is enough to know."""
    down = failing("timed out after 30s")
    provider = FakeProvider(*[down] * 6, "An answer.")

    report = await _run(_pinned(provider, Sleeps(), fixed_pace_seconds=0), files, queries=5)

    assert len(provider.calls) == 6  # three queries, each with the runner's one retry
    assert [r.error for r in report.results] == [EvalQueryError.PROVIDER_DEGRADED] * 3
    assert report.completion == "provider_down"
    assert report.not_reached == ["q4", "q5"]
    markdown = EvalRunner.format_markdown_report(report)
    assert "**Incomplete** (provider down): 2 queries not reached: q4, q5" in markdown


async def test_an_answer_between_degraded_queries_starts_the_count_again(files):
    down = failing("timed out after 30s")
    provider = FakeProvider(down, down, down, down, "An answer.", down, down, down, down)

    report = await _run(_pinned(provider, Sleeps(), fixed_pace_seconds=0), files, queries=5)

    assert report.completion == "complete"
    assert [r.error is None for r in report.results] == [False, False, True, False, False]


async def test_a_run_whose_last_queries_were_degraded_is_still_complete(files):
    """Every query was reached: three failed queries fail the gate, but nothing is missing."""
    down = failing("timed out after 30s")
    provider = FakeProvider(*[down] * 6)

    report = await _run(_pinned(provider, Sleeps(), fixed_pace_seconds=0), files, queries=3)

    assert report.completion == "complete"
    assert report.not_reached == []
    assert report.failed_queries == 3
    assert report.passed_gate is False
    assert "**Incomplete**" not in EvalRunner.format_markdown_report(report)


async def test_the_requests_still_needed_are_counted_from_the_next_query_to_the_end(files):
    """After q1, two requests are left and q2, q3 and q4 still need three: the run stops.
    Counting from the start instead would say q2 needs two and carry on."""
    provider = FakeProvider(("An answer.", groq_limits(requests=2, tokens=7000)))

    report = await _run(_pinned(provider, Sleeps(), fixed_pace_seconds=0), files, queries=4)

    assert len(provider.calls) == 1
    assert report.completion == "short_of_requests"
    assert report.not_reached == ["q2", "q3", "q4"]


async def test_an_answer_without_text_is_logged_against_the_pinned_model(files, caplog):
    """The synthesizer has fallen back by then, so the pipeline names no model."""
    configure_structlog()  # structlog through stdlib, as in the app and CLI
    caplog.set_level(logging.ERROR)

    await _run(_pinned(FakeProvider(" "), Sleeps(), fixed_pace_seconds=0), files)

    (line,) = [m for r in caplog.records if "eval_query_no_answer_text" in (m := r.getMessage())]
    assert "model='gemini-3.5-flash-lite'" in line
