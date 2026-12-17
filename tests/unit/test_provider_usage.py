"""Provider adapters report token usage, finish reason and rate-limit state per call."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from google import genai
from google.genai import types

from lattice_rag.generation.cloudflare_synthesizer import CloudflareSynthesizer
from lattice_rag.generation.gemini_synthesizer import GeminiSynthesizer
from lattice_rag.generation.groq_synthesizer import GroqSynthesizer
from lattice_rag.generation.provider_call import RateLimit, parse_duration
from lattice_rag.generation.resilient_synthesizer import ProviderOutcome
from lattice_rag.token_usage import TokenUsage

KEY = "gsk_test_secret"
GROQ_HEADERS = {
    "x-ratelimit-limit-requests": "100",
    "x-ratelimit-limit-tokens": "8000",
    "x-ratelimit-remaining-requests": "97",
    "x-ratelimit-remaining-tokens": "7370",
    "x-ratelimit-reset-requests": "14m24s",
    "x-ratelimit-reset-tokens": "472.5ms",
    "x-request-id": "req_private",
    "set-cookie": "session=private",
}
GROQ_USAGE = {
    "prompt_tokens": 512,
    "completion_tokens": 118,
    "total_tokens": 630,
    "completion_tokens_details": {"reasoning_tokens": 40},
}


def _groq(handler: Callable[[httpx.Request], httpx.Response]) -> GroqSynthesizer:
    return GroqSynthesizer(api_key=KEY, model="m", transport=httpx.MockTransport(handler))


def _groq_answer(usage: dict[str, Any] | None = GROQ_USAGE) -> httpx.Response:
    choice = {
        "index": 0,
        "finish_reason": "stop",
        "message": {"role": "assistant", "content": "Yes."},
    }
    body = {"id": "x", "object": "chat.completion", "created": 1, "model": "m", "choices": [choice]}
    return httpx.Response(
        200, headers=GROQ_HEADERS, json=body if usage is None else {**body, "usage": usage}
    )


def _groq_stream() -> httpx.Response:
    base = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m"}
    first = {"index": 0, "delta": {"content": "Yes."}, "finish_reason": None}
    last = {"index": 0, "delta": {}, "finish_reason": "stop"}
    events = [
        {**base, "choices": [first]},
        {**base, "choices": [last], "x_groq": {"id": "r", "usage": GROQ_USAGE}},
    ]
    sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    headers = {**GROQ_HEADERS, "content-type": "text/event-stream"}
    return httpx.Response(200, headers=headers, content=sse.encode())


async def _call(adapter: Any, outcome: ProviderOutcome, *, stream: bool) -> str:
    if stream:
        return "".join([t async for t in adapter.stream("q", [], outcome=outcome)])
    return str(await adapter.synthesize("q", [], outcome=outcome))


@pytest.mark.parametrize("stream", [False, True])
async def test_a_groq_answer_reports_usage_finish_reason_and_rate_limits(stream: bool):
    outcome = ProviderOutcome()
    adapter = _groq(lambda _: _groq_stream() if stream else _groq_answer())

    assert await _call(adapter, outcome, stream=stream) == "Yes."

    assert outcome.usage == TokenUsage(prompt=512, completion=118, reasoning=40, total=630)
    assert outcome.finish_reason == "stop"
    assert outcome.rate_limit == RateLimit(
        limit_requests=100,
        limit_tokens=8000,
        remaining_requests=97,
        remaining_tokens=7370,
        reset_requests_seconds=864.0,
        reset_tokens_seconds=0.4725,
        retry_after_seconds=None,
    )


@pytest.mark.parametrize("stream", [False, True])
async def test_a_rate_limited_groq_call_reports_retry_after_without_retrying(stream: bool):
    calls = 0

    def refuse(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        headers = {**GROQ_HEADERS, "retry-after": "7", "x-ratelimit-remaining-tokens": "0"}
        return httpx.Response(429, headers=headers, json={"error": {"message": "Rate limit"}})

    outcome = ProviderOutcome()
    with pytest.raises(RuntimeError, match="429"):
        await _call(_groq(refuse), outcome, stream=stream)

    assert calls == 1
    assert outcome.rate_limit is not None
    assert outcome.rate_limit.retry_after_seconds == 7.0
    assert outcome.rate_limit.remaining_tokens == 0
    assert outcome.usage is None


async def test_overlapping_groq_calls_each_keep_their_own_rate_limits():
    second_answered = asyncio.Event()

    async def answer(request: httpx.Request) -> httpx.Response:
        first = "first question" in request.content.decode()
        if first:
            await asyncio.wait_for(second_answered.wait(), timeout=2)
        response = _groq_answer()
        response.headers["x-ratelimit-remaining-requests"] = "11" if first else "22"
        return response

    adapter = GroqSynthesizer(api_key=KEY, model="m", transport=httpx.MockTransport(answer))
    first, second = ProviderOutcome(), ProviderOutcome()

    async def ask_second() -> None:
        await adapter.synthesize("second question", [], outcome=second)
        second_answered.set()

    await asyncio.gather(adapter.synthesize("first question", [], outcome=first), ask_second())

    assert first.rate_limit is not None and first.rate_limit.remaining_requests == 11
    assert second.rate_limit is not None and second.rate_limit.remaining_requests == 22


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("7", 7.0), ("34s", 34.0), ("2m59.5s", 179.5), ("1h2m3s", 3723.0), ("250ms", 0.25)],
)
def test_provider_durations_are_read_as_seconds(text: str, seconds: float):
    assert parse_duration(text) == seconds


def test_a_length_stop_stays_recorded_when_a_later_chunk_gives_another_reason():
    outcome = ProviderOutcome()
    outcome.record(finish_reason="MAX_TOKENS", usage=None, length_stop="MAX_TOKENS")
    outcome.record(finish_reason="STOP", usage=None, length_stop="MAX_TOKENS")
    assert outcome.truncated


async def test_only_rate_limit_headers_are_kept():
    outcome = ProviderOutcome()
    await _call(_groq(lambda _: _groq_answer()), outcome, stream=False)

    kept = repr(outcome)
    assert "private" not in kept
    assert KEY not in kept


async def test_usage_a_provider_leaves_out_is_empty_not_zero():
    outcome = ProviderOutcome()
    await _call(_groq(lambda _: _groq_answer(usage=None)), outcome, stream=False)
    assert outcome.usage is None

    no_reasoning = {k: v for k, v in GROQ_USAGE.items() if k != "completion_tokens_details"}
    await _call(_groq(lambda _: _groq_answer(usage=no_reasoning)), outcome, stream=False)
    assert outcome.usage == TokenUsage(prompt=512, completion=118, reasoning=None, total=630)


async def test_unreadable_rate_limit_headers_never_fail_an_answer():
    def garbled(_: httpx.Request) -> httpx.Response:
        response = _groq_answer()
        response.headers["x-ratelimit-remaining-tokens"] = "plenty"
        response.headers["x-ratelimit-reset-tokens"] = "soon"
        return response

    outcome = ProviderOutcome()
    assert await _call(_groq(garbled), outcome, stream=False) == "Yes."
    assert outcome.rate_limit is not None
    assert outcome.rate_limit.remaining_tokens is None
    assert outcome.rate_limit.reset_tokens_seconds is None
    assert outcome.rate_limit.remaining_requests == 97


def _gemini(handler: Callable[[httpx.Request], httpx.Response]) -> GeminiSynthesizer:
    options = types.HttpOptions(async_client_args={"transport": httpx.MockTransport(handler)})
    return GeminiSynthesizer(client=genai.Client(api_key=KEY, http_options=options), model="g")


def _gemini_body(usage: dict[str, int], finish_reason: str | None = "STOP") -> dict[str, Any]:
    candidate = {
        "content": {"role": "model", "parts": [{"text": "Yes."}]},
        "finishReason": finish_reason,
    }
    return {"candidates": [candidate], "usageMetadata": usage}


@pytest.mark.parametrize("stream", [False, True])
async def test_a_gemini_answer_reports_usage_and_finish_reason(stream: bool):
    usage = {"promptTokenCount": 500, "candidatesTokenCount": 60, "totalTokenCount": 560}

    def answer(_: httpx.Request) -> httpx.Response:
        if not stream:
            return httpx.Response(200, json=_gemini_body(usage))
        # Gemini repeats usage on every chunk; the last one covers the whole answer
        early = {"promptTokenCount": 500, "candidatesTokenCount": 5, "totalTokenCount": 505}
        events = [_gemini_body(early, None), _gemini_body(usage)]
        sse = "".join(f"data: {json.dumps(e)}\r\n\r\n" for e in events)
        return httpx.Response(200, content=sse.encode())

    outcome = ProviderOutcome()
    assert (await _call(_gemini(answer), outcome, stream=stream)).startswith("Yes.")

    assert outcome.usage == TokenUsage(prompt=500, completion=60, reasoning=None, total=560)
    assert outcome.finish_reason == "STOP"


async def test_gemini_thinking_counts_as_completion_like_the_other_providers():
    usage = {
        "promptTokenCount": 500,
        "candidatesTokenCount": 60,
        "thoughtsTokenCount": 40,
        "totalTokenCount": 600,
    }
    outcome = ProviderOutcome()
    await _call(
        _gemini(lambda _: httpx.Response(200, json=_gemini_body(usage))), outcome, stream=False
    )
    assert outcome.usage == TokenUsage(prompt=500, completion=100, reasoning=40, total=600)


@pytest.mark.parametrize("stream", [False, True])
async def test_a_rate_limited_gemini_call_reports_the_delay_it_was_told(stream: bool):
    retry = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "34s"}
    error = {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota", "details": [retry]}
    outcome = ProviderOutcome()

    with pytest.raises(RuntimeError, match="429"):
        await _call(
            _gemini(lambda _: httpx.Response(429, json={"error": error})), outcome, stream=stream
        )

    assert outcome.rate_limit == RateLimit(retry_after_seconds=34.0)


async def test_a_gemini_error_other_than_429_is_not_a_rate_limit():
    retry = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "34s"}
    error = {"code": 503, "status": "UNAVAILABLE", "message": "busy", "details": [retry]}
    outcome = ProviderOutcome()

    with pytest.raises(RuntimeError, match="503"):
        await _call(
            _gemini(lambda _: httpx.Response(503, json={"error": error})), outcome, stream=False
        )

    assert outcome.rate_limit is None


def _cloudflare(response: Callable[[], httpx.Response]) -> CloudflareSynthesizer:
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response()))
    return CloudflareSynthesizer(api_token=KEY, account_id="acct", model="c", client=client)


CF_USAGE = {"prompt_tokens": 300, "completion_tokens": 90, "total_tokens": 390}


@pytest.mark.parametrize("stream", [False, True])
async def test_a_cloudflare_answer_reports_usage_and_finish_reason(stream: bool):
    def answer() -> httpx.Response:
        if not stream:
            choice = {"message": {"content": "Yes."}, "finish_reason": "stop"}
            return httpx.Response(200, json={"choices": [choice], "usage": CF_USAGE})
        events: list[dict[str, Any]] = [
            {"choices": [{"delta": {"content": "Yes."}, "finish_reason": None}], "usage": None},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": CF_USAGE},
        ]
        return httpx.Response(200, content="".join(f"data: {json.dumps(e)}\n\n" for e in events))

    outcome = ProviderOutcome()
    assert await _call(_cloudflare(answer), outcome, stream=stream) == "Yes."

    assert outcome.usage == TokenUsage(prompt=300, completion=90, reasoning=None, total=390)
    assert outcome.finish_reason == "stop"


async def test_a_cloudflare_call_that_only_reasoned_still_reports_the_tokens_it_spent():
    choice = {"message": {"content": None, "reasoning": "hm"}, "finish_reason": "length"}
    outcome = ProviderOutcome()

    with pytest.raises(RuntimeError, match="no answer text"):
        await _call(
            _cloudflare(lambda: httpx.Response(200, json={"choices": [choice], "usage": CF_USAGE})),
            outcome,
            stream=False,
        )

    assert outcome.usage == TokenUsage(prompt=300, completion=90, reasoning=None, total=390)


@pytest.mark.parametrize("stream", [False, True])
async def test_a_rate_limited_cloudflare_call_reports_retry_after(stream: bool):
    outcome = ProviderOutcome()
    with pytest.raises(RuntimeError, match="HTTP 429"):
        await _call(
            _cloudflare(lambda: httpx.Response(429, headers={"retry-after": "12"}, json={})),
            outcome,
            stream=stream,
        )
    assert outcome.rate_limit == RateLimit(retry_after_seconds=12.0)
