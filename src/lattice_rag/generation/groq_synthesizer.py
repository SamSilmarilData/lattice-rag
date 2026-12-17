from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import httpx
import structlog
from groq import AsyncGroq, DefaultAsyncHttpxClient
from groq.types.chat import ChatCompletionMessageParam

from lattice_rag.config import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_LLM_MAX_TOKENS,
    DEFAULT_LLM_TIMEOUT_SECONDS,
)
from lattice_rag.generation.prompt import build_messages
from lattice_rag.generation.provider_call import (
    describe_failure,
    read_openai_usage,
    read_rate_limit,
    timed_chunks,
)
from lattice_rag.generation.resilient_synthesizer import ProviderOutcome

logger = structlog.get_logger(__name__)

# The outcome of the request being sent. The SDK drops the headers of a buffered answer, so
# an HTTP hook reads them; a context variable keeps concurrent calls on one client apart.
_sending: ContextVar[ProviderOutcome | None] = ContextVar("groq_sending", default=None)


async def _record_rate_limit(response: httpx.Response) -> None:
    if (outcome := _sending.get()) is not None:
        outcome.rate_limit = read_rate_limit(response.headers)


@contextmanager
def _recording_rate_limit(outcome: ProviderOutcome | None) -> Iterator[None]:
    token = _sending.set(outcome)
    try:
        yield
    finally:
        _sending.reset(token)


def _record(outcome: ProviderOutcome | None, choices: Any, usage: Any) -> None:
    """Record the finish reason and usage of an answer, or of one stream chunk."""
    if outcome is None:
        return
    reason = getattr(choices[0], "finish_reason", None) if choices else None
    if isinstance(reason, str):
        outcome.finish_reason = reason
        outcome.truncated = outcome.truncated or reason == "length"
    outcome.usage = read_openai_usage(usage) or outcome.usage


class GroqSynthesizer:
    """GroqCloud provider adapter for one Model Pool member.

    It never retries: a rate limit, quota exhaustion, 5xx or timeout raises at once so the
    Resilient Synthesizer moves to the next pool member (ADR-0004).
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_GROQ_MODEL,
        max_tokens: int = DEFAULT_LLM_MAX_TOKENS,
        client: AsyncGroq | None = None,
        timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Initializes the AsyncGroq client with configurable model and API key.

        Without a key (argument or GROQ_API_KEY) the client stays unset and every call
        raises, so the pool falls through to its next member instead of failing boot.

        ``timeout_seconds`` bounds each call: the whole buffered request, and each chunk
        (the first included) of a stream. A timeout raises like any provider failure.

        ``transport`` replaces the network. An injected ``client`` reports no rate limits,
        because only a client built here carries the hook that reads them.
        """
        self.model = model
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        resolved_key = api_key or os.environ.get("GROQ_API_KEY")
        self.client: AsyncGroq | None
        if client is not None:
            self.client = client
        elif resolved_key:
            # No SDK retries either: waiting out a 429 here would stall the whole pool
            self.client = AsyncGroq(
                api_key=resolved_key,
                max_retries=0,
                timeout=timeout_seconds,
                http_client=DefaultAsyncHttpxClient(
                    event_hooks={"response": [_record_rate_limit]}, transport=transport
                ),
            )
        else:
            self.client = None

    def _require_client(self) -> AsyncGroq:
        if self.client is None:
            raise RuntimeError("Groq synthesis unavailable: GROQ_API_KEY is not configured")
        return self.client

    def _messages(
        self,
        query: str,
        context_chunks: list[dict[str, Any]],
        graph_context: dict[str, Any] | None,
    ) -> list[ChatCompletionMessageParam]:
        prompt = build_messages(query, context_chunks, graph_context)
        return [
            {"role": "system", "content": prompt.system},
            {"role": "user", "content": prompt.user},
        ]

    async def synthesize(
        self,
        query: str,
        context_chunks: list[dict[str, Any]],
        graph_context: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        outcome: ProviderOutcome | None = None,
    ) -> str:
        """Non-streaming synthesis of a grounded answer.

        ``outcome`` receives the finish reason, token usage and rate-limit state; the caller
        decides how to report them.
        """
        logger.info("groq_synthesizing_answer", model=self.model)
        client = self._require_client()
        messages = self._messages(query, context_chunks, graph_context)

        try:
            with _recording_rate_limit(outcome):
                response = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        max_tokens=self.max_tokens if max_tokens is None else max_tokens,
                        stream=False,
                    ),
                    timeout=self.timeout_seconds,
                )
        except Exception as e:
            sanitized_error = describe_failure(e, self.timeout_seconds)
            logger.error("groq_synthesis_failed", model=self.model, error=sanitized_error)
            raise RuntimeError(f"Groq synthesis failed: {sanitized_error}") from e
        _record(outcome, response.choices, getattr(response, "usage", None))
        return response.choices[0].message.content or ""

    async def stream(
        self,
        query: str,
        context_chunks: list[dict[str, Any]],
        graph_context: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        outcome: ProviderOutcome | None = None,
    ) -> AsyncGenerator[str, None]:
        """Streaming synthesis of a grounded answer yielding delta text tokens.

        ``outcome`` receives the finish reason, token usage and rate-limit state; the caller
        decides how to report them.
        """
        logger.info("groq_streaming_synthesis", model=self.model)
        client = self._require_client()
        messages = self._messages(query, context_chunks, graph_context)

        try:
            with _recording_rate_limit(outcome):
                response = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        max_tokens=self.max_tokens if max_tokens is None else max_tokens,
                        stream=True,
                    ),
                    timeout=self.timeout_seconds,
                )
            async for chunk in timed_chunks(response, self.timeout_seconds):
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
                # Groq sends a stream's usage in ``x_groq`` on the last chunk
                _record(
                    outcome, chunk.choices, getattr(getattr(chunk, "x_groq", None), "usage", None)
                )
        except Exception as e:
            sanitized_error = describe_failure(e, self.timeout_seconds)
            logger.error("groq_stream_synthesis_failed", model=self.model, error=sanitized_error)
            raise RuntimeError(f"Groq stream synthesis failed: {sanitized_error}") from e
