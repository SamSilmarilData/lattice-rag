"""CloudflareSynthesizer against a fake Workers AI server (a real httpx client, no network)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable

import httpx
import pytest

from lattice_rag.generation.cloudflare_synthesizer import CloudflareSynthesizer
from lattice_rag.generation.resilient_synthesizer import ProviderOutcome

MODEL = "@cf/openai/gpt-oss-120b"
EVIDENCE = [{"doc_id": "doc1", "text": "LatticeDB text"}]


def _adapter(handler: Callable[..., object], **kwargs: object) -> CloudflareSynthesizer:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]
    return CloudflareSynthesizer(
        api_token="cf-secret", account_id="acct123", model=MODEL, client=client, **kwargs
    )


def _answer(content: str | None, finish_reason: str = "stop") -> httpx.Response:
    message = {"role": "assistant", "content": content, "reasoning": "private thoughts"}
    return httpx.Response(
        200, json={"choices": [{"message": message, "finish_reason": finish_reason}]}
    )


def _sse(*deltas: dict[str, object], finish_reason: str = "stop") -> bytes:
    events = [{"choices": [{"delta": d, "finish_reason": None}]} for d in deltas]
    events.append({"choices": [{"delta": {}, "finish_reason": finish_reason}]})
    lines = [f"data: {json.dumps(e)}\n\n" for e in events]
    return "".join([*lines, "data: [DONE]\n\n"]).encode()


async def _drain(adapter: CloudflareSynthesizer, **kwargs: object) -> list[str]:
    return [token async for token in adapter.stream("What is LatticeDB?", EVIDENCE, **kwargs)]


async def test_a_buffered_answer_leaves_the_reasoning_out():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _answer("It stores vectors [Chunk 1].")

    answer = await _adapter(handler, max_tokens=500).synthesize("What is LatticeDB?", EVIDENCE)

    assert answer == "It stores vectors [Chunk 1]."
    (request,) = requests
    assert request.url.path == "/client/v4/accounts/acct123/ai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer cf-secret"
    body = json.loads(request.content)
    assert (body["model"], body["max_tokens"], body["stream"]) == (MODEL, 500, False)
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    # A busy model fails at once, so the pool can move on (ADR-0004)
    assert body["options"] == {"rejectIfBusy": True}


async def test_a_streamed_answer_leaves_the_reasoning_out():
    stream = _sse(
        {"role": "assistant", "content": ""},
        {"reasoning": "private thoughts"},
        {"content": "It stores "},
        {"content": "vectors."},
    )

    tokens = await _drain(_adapter(lambda _: httpx.Response(200, content=stream)))

    assert tokens == ["It stores ", "vectors."]


async def test_a_length_stop_is_reported_on_both_paths():
    buffered, streamed = ProviderOutcome(), ProviderOutcome()

    await _adapter(lambda _: _answer("Cut", "length")).synthesize("q", [], outcome=buffered)
    content = _sse({"content": "Cut"}, finish_reason="length")
    await _drain(_adapter(lambda _: httpx.Response(200, content=content)), outcome=streamed)

    assert buffered.truncated
    assert streamed.truncated


async def test_reasoning_that_uses_the_whole_budget_is_a_failure_not_an_empty_answer():
    with pytest.raises(RuntimeError, match="no answer text"):
        await _adapter(lambda _: _answer(None, "length")).synthesize("q", [])

    content = _sse({"reasoning": "private thoughts"}, finish_reason="length")
    with pytest.raises(RuntimeError, match="no answer text"):
        await _drain(_adapter(lambda _: httpx.Response(200, content=content)))


async def test_a_spent_daily_allowance_raises_at_once_without_leaking_credentials():
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        error = {"code": 3036, "message": "daily free allocation of 10,000 neurons used"}
        return httpx.Response(429, json={"success": False, "errors": [error]})

    adapter = _adapter(handler)
    with pytest.raises(RuntimeError, match="Cloudflare synthesis failed: HTTP 429") as buffered:
        await adapter.synthesize("q", [])
    with pytest.raises(RuntimeError, match="Cloudflare stream synthesis failed: HTTP 429"):
        await _drain(adapter)

    assert calls == 2
    assert "10,000 neurons" in str(buffered.value)
    assert "acct123" not in str(buffered.value)
    assert "cf-secret" not in str(buffered.value)


async def test_an_error_page_that_is_not_json_still_raises_a_short_error():
    with pytest.raises(RuntimeError, match="HTTP 502"):
        await _adapter(lambda _: httpx.Response(502, text="<html>bad gateway</html>")).synthesize(
            "q", []
        )


async def test_an_error_event_inside_a_stream_raises_after_the_tokens_already_sent():
    first = {"choices": [{"delta": {"content": "First "}, "finish_reason": None}]}
    failed = {"errors": [{"code": 3040, "message": "out of capacity"}]}
    content = "".join(f"data: {json.dumps(e)}\n\n" for e in (first, failed)).encode()
    adapter = _adapter(lambda _: httpx.Response(200, content=content))

    tokens: list[str] = []
    with pytest.raises(RuntimeError, match="out of capacity"):
        async for token in adapter.stream("q", []):
            tokens.append(token)

    assert tokens == ["First "]


async def test_a_hung_call_times_out_on_both_paths():
    async def hang(_: httpx.Request) -> httpx.Response:
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")

    adapter = _adapter(hang, timeout_seconds=0.05)

    with pytest.raises(RuntimeError, match="Cloudflare synthesis failed: timed out"):
        await asyncio.wait_for(adapter.synthesize("q", []), timeout=2)
    with pytest.raises(RuntimeError, match="Cloudflare stream synthesis failed: timed out"):
        await asyncio.wait_for(_drain(adapter), timeout=2)


async def test_a_stream_that_stalls_midway_times_out():
    class Stalled(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices": [{"delta": {"content": "First "}}]}\n\n'
            await asyncio.sleep(3600)

    adapter = _adapter(lambda _: httpx.Response(200, stream=Stalled()), timeout_seconds=0.05)

    with pytest.raises(RuntimeError, match="timed out"):
        await asyncio.wait_for(_drain(adapter), timeout=2)


@pytest.mark.parametrize("missing", ["CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"])
async def test_missing_credentials_raise_on_use_not_on_construction(
    monkeypatch: pytest.MonkeyPatch, missing: str
):
    credentials = {"CLOUDFLARE_API_TOKEN": "t", "CLOUDFLARE_ACCOUNT_ID": "a", missing: ""}
    for name, value in credentials.items():
        monkeypatch.setenv(name, value)
    adapter = CloudflareSynthesizer(model=MODEL)

    with pytest.raises(RuntimeError, match="not configured"):
        await adapter.synthesize("q", [])
    with pytest.raises(RuntimeError, match="not configured"):
        await _drain(adapter)
