"""``generation_request`` is what a provider adapter sends: an Eval Recording keys on it (#76),
so anything a call sends and this leaves out would replay a stale answer."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from lattice_rag.generation.cloudflare_synthesizer import CloudflareSynthesizer
from lattice_rag.generation.gemini_synthesizer import GeminiSynthesizer
from lattice_rag.generation.groq_synthesizer import GroqSynthesizer
from lattice_rag.generation.provider_call import read_text
from lattice_rag.generation.resilient_synthesizer import ProviderOutcome

GRAPH = {
    "nodes": [{"node_id": 1, "name": "LatticeDB"}, {"node_id": 2, "name": "HNSW"}],
    "edges": [{"source_id": 1, "target_id": 2, "relation_type": "USES"}],
}


def _budget(request: dict[str, Any]) -> Any:
    return request.get("max_tokens", request.get("config", {}).get("max_output_tokens"))


@pytest.mark.parametrize(
    "adapter",
    [
        GroqSynthesizer(model="m", max_tokens=500),
        GeminiSynthesizer(model="m", max_output_tokens=500),
        CloudflareSynthesizer(model="m", max_tokens=500),
    ],
    ids=["groq", "gemini", "cloudflare"],
)
def test_the_request_holds_the_calls_graph_and_budget(adapter):
    plain = adapter.generation_request("q", [])
    assert "USES" not in str(plain)
    assert "USES" in str(adapter.generation_request("q", [], GRAPH))
    budgets = [_budget(adapter.generation_request("q", [], max_tokens=n)) for n in (None, 9, 0)]
    assert budgets == [500, 9, 0]


async def test_cloudflare_sends_its_generation_request_and_records_who_answered():
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if bodies[-1]["stream"]:
            event = {"choices": [{"delta": {"content": "Hi."}, "finish_reason": "stop"}]}
            return httpx.Response(200, content=f"data: {json.dumps(event)}\n\n".encode())
        answer = {"message": {"content": "Hi."}, "finish_reason": "stop"}
        body = {"model": "m-0001", "system_fingerprint": "fp_1", "choices": [answer]}
        return httpx.Response(200, json=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = CloudflareSynthesizer(model="m", api_token="t", account_id="a", client=client)
    outcome = ProviderOutcome()

    await adapter.synthesize("q", [], GRAPH, max_tokens=9, outcome=outcome)
    async for _ in adapter.stream("q", [], GRAPH, max_tokens=9):
        pass

    assert bodies == [
        adapter.generation_request("q", [], GRAPH, 9),
        adapter.generation_request("q", [], GRAPH, 9, stream=True),
    ]
    assert [b["stream"] for b in bodies] == [False, True]
    assert (outcome.response_model, outcome.system_fingerprint) == ("m-0001", "fp_1")


def test_a_later_stream_chunk_that_names_no_model_keeps_the_last_one():
    outcome = ProviderOutcome()
    outcome.record(
        finish_reason=None,
        usage=None,
        length_stop="length",
        response_model="m-0001",
        system_fingerprint="fp_1",
    )
    outcome.record(finish_reason="stop", usage=None, length_stop="length")

    assert (outcome.response_model, outcome.system_fingerprint) == ("m-0001", "fp_1")


@pytest.mark.parametrize("value", ["", 7, None])
def test_only_a_non_empty_string_counts_as_text(value):
    assert read_text({"model": value}, "model") is None


async def test_groq_streams_its_generation_request():
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=b"data: [DONE]\n\n"
        )

    adapter = GroqSynthesizer(
        api_key="gsk_dummy", model="m", transport=httpx.MockTransport(handler)
    )
    async for _ in adapter.stream("q", [], GRAPH, max_tokens=9):
        pass

    assert bodies == [adapter.generation_request("q", [], GRAPH, 9, stream=True)]
    assert (bodies[0]["max_tokens"], bodies[0]["stream"]) == (9, True)
