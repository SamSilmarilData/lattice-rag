"""The Pinned Eval Model: the one Model Pool member that answers every Live Tier query (#74).

Production never uses it; only ``lattice-rag eval`` wraps the pinned member's adapter in a
:class:`PinnedModel`. A rate-limited call waits and asks the same model again, so timing
never decides which model is measured. The waits happen here, between adapter calls, so
they neither open the Resilient Synthesizer's circuit breaker nor count against the
per-call timeout (``LLM_TIMEOUT_SECONDS``).
"""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Final

import structlog

from lattice_rag.api.dtos import EvalCompletion
from lattice_rag.config import (
    DEFAULT_LLM_MAX_TOKENS,
    ModelSpec,
    default_llm_pool,
    parse_model_spec,
)
from lattice_rag.eval.cost import TokenBudget
from lattice_rag.eval.gate import Baseline, BaselineError
from lattice_rag.generation.resilient_synthesizer import (
    PoolMember,
    ProviderOutcome,
    ResilientSynthesizer,
)
from lattice_rag.token_usage import TokenUsage
from lattice_rag.vocabulary import GenerationProvider, RecordKind

logger = structlog.get_logger(__name__)

# Waiting longer than this for one call means the provider's daily limit, not its
# per-minute one (#74)
DAILY_LIMIT_WAIT_SECONDS: Final = 120.0
# The wait after a 429 that names no delay (Gemini without ``RetryInfo``): one minute window
UNSTATED_RETRY_SECONDS: Final = 60.0

# The least time between two calls' starts, for request-per-minute limits no header reports.
# Groq allows 10 requests a minute per model (confirmed 2026-12-17). Gemini sends no
# rate-limit headers; this project's AI Studio page (read 2026-12-19) gives the free tier of
# gemini-3.5-flash-lite as 15 requests a minute, 250K tokens a minute and 500 requests a day,
# and showed a peak of 16 a minute: 4.5 s keeps it at about 13. Cloudflare reports none and
# was not measured, so 4 s is an assumption; a 429 is waited out if a pace is too fast.
# Gemini's daily refusal carries a RetryInfo of hours (reported as about 86,000 s), which
# DAILY_LIMIT_WAIT_SECONDS already reads as the daily limit.
FIXED_PACE_SECONDS: Final[dict[GenerationProvider, float]] = {
    GenerationProvider.GROQ: 6.0,
    GenerationProvider.GEMINI: 4.5,
}
DEFAULT_FIXED_PACE_SECONDS: Final = 4.0


class RunStoppedError(RuntimeError):
    """The pinned run has stopped (see :attr:`PinnedModel.stopped_for`): no more calls."""

    def __init__(self) -> None:
        super().__init__("pinned run stopped")


@dataclass
class QueryWatch:
    """What happened to the pinned model's calls while one query ran."""

    provider: GenerationProvider
    model: str
    # The run stopped during this query, which therefore was not answered
    stopped: bool = False
    # The model answered without text; the Resilient Synthesizer counts that as a failure
    no_answer_text: bool = False
    # Whether the answer came from an Eval Recording; None without an answer or a recording
    replayed: bool | None = None
    # The key of the request that answer belongs to
    generation_key: str | None = None
    # That request's prompt, hashed without the model it went to
    prompt_key: str | None = None
    # The key of the request that judged it
    judgment_key: str | None = None
    # The keys of the Route and Noul decisions its prompt was built from, each once
    decision_keys: list[str] = field(default_factory=list)
    # The tokens a replayed answer cost when it was recorded
    saved: TokenUsage | None = None
    # The first request this query needed that its Eval Recording lacks and may not make
    unresolved: RecordKind | None = None

    @property
    def retryable(self) -> bool:
        """Whether asking again could help: not once the run stopped, after an answer
        without text, or for a request that may not be made."""
        return not (self.stopped or self.no_answer_text or self.unresolved)


_watching: ContextVar[QueryWatch | None] = ContextVar("pinned_query_watch", default=None)


def current_watch() -> QueryWatch | None:
    """The watch of the query the current task runs; ``None`` outside a pinned run."""
    return _watching.get()


def pinned_eval_model(baseline: Baseline, env: Mapping[str, str]) -> ModelSpec:
    """The model the baseline pins; without one, the default Model Pool's first member.

    LLM_POOL never decides it: a run measures the baseline's model, whatever the pool. A
    pinned default-pool member without its own ``@thinking`` gets the thinking setting
    production sends it (GEMINI_THINKING included), so eval and production ask alike.
    """
    if baseline.pinned_model is None:
        return default_llm_pool(env)[0]
    try:
        return named_eval_model(baseline.pinned_model, env)
    except ValueError as e:
        raise BaselineError(f"Invalid pinned_model in the baseline: {e}") from e


def named_eval_model(raw: str, env: Mapping[str, str]) -> ModelSpec:
    """The model ``raw`` names as an LLM_POOL member, with production's thinking setting unless
    it states one.

    Raises:
        ValueError: ``raw`` is not one ``provider:model[@thinking]`` member.
    """
    spec = parse_model_spec(raw)
    # Only Gemini members take ``@thinking``, and Gemini model names hold no "@"
    if spec.provider is GenerationProvider.GEMINI and "@" in raw:
        return spec
    return next((d for d in default_llm_pool(env) if d.label == spec.label), spec)


def _is_rate_limit(error: BaseException) -> bool:
    """Whether the SDK error behind an adapter's error is an HTTP 429."""
    cause = error.__cause__
    while cause is not None:
        if 429 in (getattr(cause, "code", None), getattr(cause, "status_code", None)):
            return True
        cause = cause.__cause__
    return False


def _hand_over(attempt: ProviderOutcome, outcome: ProviderOutcome | None) -> None:
    if outcome is not None:
        outcome.truncated = attempt.truncated
        outcome.usage = attempt.usage
        outcome.finish_reason = attempt.finish_reason
        outcome.rate_limit = attempt.rate_limit
        outcome.response_model = attempt.response_model
        outcome.system_fingerprint = attempt.system_fingerprint


class PinnedModel:
    """Provider-adapter shape over the pinned member's adapter, with waiting and pacing."""

    def __init__(
        self,
        provider: GenerationProvider,
        model: str,
        client: Any,
        *,
        fixed_pace_seconds: float | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        budget: TokenBudget | None = None,
    ) -> None:
        """``budget`` caps the tokens the run may spend; ``None`` leaves it uncapped."""
        self.provider = provider
        self.model = model
        self.client = client
        self.fixed_pace_seconds = (
            FIXED_PACE_SECONDS.get(provider, DEFAULT_FIXED_PACE_SECONDS)
            if fixed_pace_seconds is None
            else fixed_pace_seconds
        )
        self._sleep = sleep
        self._clock = clock
        self.budget = budget
        # Why the run stopped; None while it goes on
        self.stopped_for: EvalCompletion | None = None
        self._last_call_at: float | None = None
        # When the window the last answer reported as spent resets, on ``clock``. A time and
        # not a wait, because replayed answers can fill the gap before the next call
        self._limit_resets_at: float | None = None
        # Requests the provider said were left after the last answer; None when it said nothing
        self.remaining_requests: int | None = None
        # How long the last answer took, without the waits before it
        self.last_latency_ms = 0.0

    @contextmanager
    def watch(self) -> Iterator[QueryWatch]:
        """Collect what the pinned model's calls report while one query runs in this task."""
        watch = QueryWatch(self.provider, self.model)
        token = _watching.set(watch)
        try:
            yield watch
        finally:
            _watching.reset(token)

    def answered(self, key: str, *, replayed: bool, saved: TokenUsage | None = None) -> None:
        """Tell the running query's watch which request its answer belongs to and where it came
        from (an Eval Recording's generation client calls this)."""
        if (watch := _watching.get()) is not None:
            watch.generation_key = key
            watch.replayed = replayed
            watch.saved = saved

    def short_of_requests(self, calls: int) -> bool:
        """Whether the provider said fewer requests are left than ``calls``; if so the run
        stops here (``SHORT_OF_REQUESTS``) instead of spending them on a run that cannot
        finish. With none left the reset time decides instead: a short wait, or the daily
        limit (see :meth:`_plan_next_call`)."""
        if not self.remaining_requests or self.remaining_requests >= calls:
            return False
        self.stop(EvalCompletion.SHORT_OF_REQUESTS, remaining=self.remaining_requests, needed=calls)
        return True

    def stop(self, reason: EvalCompletion, **detail: int) -> None:
        """Stop the run: from now on every call raises :class:`RunStoppedError`.

        ``detail`` holds the counts behind the reason, for the one log line it writes.
        """
        logger.error(
            "pinned_run_stopped",
            reason=str(reason),
            provider=str(self.provider),
            model=self.model,
            **detail,
        )
        self.stopped_for = reason

    async def _pace(self) -> None:
        """Wait out the fixed pace and whatever the last answer's limits asked for."""
        now = self._clock()
        since = None if self._last_call_at is None else now - self._last_call_at
        pace = 0.0 if since is None else self.fixed_pace_seconds - since
        reset = 0.0 if self._limit_resets_at is None else self._limit_resets_at - now
        self._limit_resets_at = None
        wait = max(pace, reset)
        if wait > 0:
            await self._wait(wait)
        self._last_call_at = self._clock()

    def _plan_next_call(self, attempt: ProviderOutcome) -> None:
        """Read the answer's rate limits: with no requests left, or fewer tokens left than
        this call spent, the next call waits for that window to reset."""
        limits = attempt.rate_limit
        self.remaining_requests = None if limits is None else limits.remaining_requests
        if limits is None:
            return
        waits = [0.0]
        if limits.remaining_requests == 0:
            waits.append(limits.reset_requests_seconds or 0.0)
        spent = attempt.usage.total if attempt.usage else None
        if limits.remaining_tokens is not None and spent and limits.remaining_tokens < spent:
            waits.append(limits.reset_tokens_seconds or 0.0)
        self._limit_resets_at = self._clock() + max(waits)

    async def _wait(self, seconds: float, *, waited: float = 0.0) -> None:
        """Wait before the next call, or stop the run at the daily limit: when the wait, on
        top of the assumed waits already ``waited`` for this call, passes two minutes."""
        if waited + seconds > DAILY_LIMIT_WAIT_SECONDS:
            self.stop(EvalCompletion.DAILY_LIMIT)
            self._refuse()
        await self._sleep(seconds)

    @staticmethod
    def _refuse() -> None:
        if (watch := _watching.get()) is not None:
            watch.stopped = True
        raise RunStoppedError()

    @property
    def member(self) -> PoolMember:
        """The one-member Model Pool of a pinned run."""
        return PoolMember(self.provider, self.model, self)

    def synthesizer(
        self,
        fallback_cache: Any,
        default_max_tokens: int = DEFAULT_LLM_MAX_TOKENS,
        *,
        member: PoolMember | None = None,
    ) -> ResilientSynthesizer:
        """The Resilient Synthesizer of a pinned run, whose breaker never opens.

        ``member`` replaces :attr:`member` when an Eval Recording wraps this model.

        A breaker lets production skip a failing member for the next one; a pinned run has
        no next one, so an open breaker would only turn later queries into the fallback.
        """
        return ResilientSynthesizer(
            pool=(member or self.member,),
            fallback_cache=fallback_cache,
            fail_max=sys.maxsize,
            default_max_tokens=default_max_tokens,
        )

    async def synthesize(
        self,
        query: str,
        context_chunks: list[dict[str, Any]],
        graph_context: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        outcome: ProviderOutcome | None = None,
    ) -> str:
        """Answer from the pinned model, waiting out every per-minute rate limit.

        A stated retry delay over two minutes is the daily limit; a 429 that states none
        waits ``UNSTATED_RETRY_SECONDS``, and those assumed waits add up toward the same two
        minutes. A call that could take the run past its token budget stops the run instead.
        Raises :class:`RunStoppedError` once the run has stopped, and the adapter's error at
        once for anything but a 429 (a timeout, a 5xx). ``outcome`` gets the last call's facts,
        as an adapter's would.
        """
        assumed = 0.0
        budget = self.budget
        request = (
            {}
            if budget is None
            else self.client.generation_request(
                query, context_chunks, graph_context, max_tokens=max_tokens
            )
        )
        while True:
            if self.stopped_for is not None:
                self._refuse()
            if budget is not None and not budget.allows(request):
                self.stop(EvalCompletion.TOKEN_CAP, spent=budget.spent, cap=budget.cap)
                self._refuse()
            await self._pace()
            attempt = ProviderOutcome()
            started = self._clock()
            try:
                answer: str = await self.client.synthesize(
                    query, context_chunks, graph_context, max_tokens=max_tokens, outcome=attempt
                )
            except Exception as e:
                if budget is not None and attempt.usage is not None:
                    budget.spend(request, attempt.usage)
                stated = attempt.rate_limit.retry_after_seconds if attempt.rate_limit else None
                if stated is None and not _is_rate_limit(e):
                    _hand_over(attempt, outcome)
                    raise
                wait = UNSTATED_RETRY_SECONDS if stated is None else stated
                logger.info("pinned_model_rate_limited", wait_seconds=wait, model=self.model)
                if stated is None:
                    await self._wait(wait, waited=assumed)
                    assumed += wait
                else:
                    await self._wait(wait)
                continue
            self.last_latency_ms = (self._clock() - started) * 1000
            self._plan_next_call(attempt)
            if budget is not None:
                budget.spend(request, attempt.usage)
            _hand_over(attempt, outcome)
            if not answer.strip() and (watch := _watching.get()) is not None:
                watch.no_answer_text = True
            return answer

    async def stream(
        self,
        query: str,
        context_chunks: list[dict[str, Any]],
        graph_context: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        outcome: ProviderOutcome | None = None,
    ) -> AsyncGenerator[str, None]:
        """The whole answer as one chunk: the Live Tier runs buffered, so nothing streams
        through a pinned model, but the adapter shape needs ``stream``."""
        yield await self.synthesize(
            query, context_chunks, graph_context, max_tokens=max_tokens, outcome=outcome
        )
