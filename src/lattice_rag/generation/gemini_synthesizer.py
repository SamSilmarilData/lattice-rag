from __future__ import annotations

import asyncio
import inspect
import os
from collections.abc import AsyncGenerator
from typing import Any

import structlog
from google import genai
from google.genai import errors, types

from lattice_rag.config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LLM_MAX_TOKENS,
    DEFAULT_LLM_TIMEOUT_SECONDS,
)
from lattice_rag.generation.prompt import build_messages
from lattice_rag.generation.provider_call import (
    RateLimit,
    describe_failure,
    parse_duration,
    read_count,
    read_text,
    timed_chunks,
)
from lattice_rag.generation.resilient_synthesizer import ProviderOutcome
from lattice_rag.token_usage import TokenUsage

logger = structlog.get_logger(__name__)


def _read_usage(response: Any) -> TokenUsage | None:
    """Gemini counts thinking apart from the answer; ``completion`` here includes both."""
    meta = getattr(response, "usage_metadata", None)
    answer = read_count(meta, "candidates_token_count")
    thoughts = read_count(meta, "thoughts_token_count")
    usage = TokenUsage(
        prompt=read_count(meta, "prompt_token_count"),
        completion=None if answer is None and thoughts is None else (answer or 0) + (thoughts or 0),
        reasoning=thoughts,
        total=read_count(meta, "total_token_count"),
    )
    return None if usage == TokenUsage() else usage


def _read_retry_delay(error: Exception) -> RateLimit | None:
    """Gemini sends no rate-limit headers; a refusal carries a ``RetryInfo`` detail instead."""
    if not isinstance(error, errors.APIError) or error.code != 429:
        return None
    try:
        details = error.details["error"]["details"]
        delay = next(d["retryDelay"] for d in details if "retryDelay" in d)
        seconds = parse_duration(delay)
    except (KeyError, TypeError, StopIteration):
        return None
    return None if seconds is None else RateLimit(retry_after_seconds=seconds)


def _record(outcome: ProviderOutcome | None, response: Any) -> None:
    """Record what an answer, or one stream chunk, says about itself."""
    if outcome is None:
        return
    candidates = getattr(response, "candidates", None) or [None]
    reason = getattr(candidates[0], "finish_reason", None)
    # A stream repeats usage on every chunk, so the last one covers the whole answer
    outcome.record(
        finish_reason=None if reason is None else str(getattr(reason, "name", reason)),
        usage=_read_usage(response),
        length_stop="MAX_TOKENS",
        response_model=read_text(response, "model_version"),
    )


class GeminiSynthesizer:
    """Gemini provider adapter for one Model Pool member."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_GEMINI_MODEL,
        max_output_tokens: int = DEFAULT_LLM_MAX_TOKENS,
        client: genai.Client | None = None,
        timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS,
        thinking: str | None = None,
    ) -> None:
        """Initializes the Gemini genai client with configurable model and API key.

        Without a key (argument, GEMINI_API_KEY or GOOGLE_API_KEY) the client stays unset
        and every call raises, so the pool falls through instead of failing boot.

        ``timeout_seconds`` bounds each call: the whole buffered request, and each chunk
        (the first included) of a stream. A timeout raises like any provider failure.

        ``thinking`` is sent as the request's thinking config so thinking does not eat the
        answer budget: digits are a ``thinking_budget`` (``"0"`` turns thinking off), a
        name is a ``thinking_level``. ``None`` sends none (see ``default_gemini_thinking``).
        """
        self.model = model
        self.thinking = thinking
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        resolved_key = (
            api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        )
        self.client: genai.Client | None
        if client is not None:
            self.client = client
        elif resolved_key:
            self.client = genai.Client(
                api_key=resolved_key,
                http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
            )
        else:
            self.client = None

    def _require_client(self) -> genai.Client:
        if self.client is None:
            raise RuntimeError("Gemini synthesis unavailable: GEMINI_API_KEY is not configured")
        return self.client

    def _request_config(
        self, system: str, max_tokens: int | None
    ) -> types.GenerateContentConfigDict:
        config: types.GenerateContentConfigDict = {
            "system_instruction": system,
            "max_output_tokens": self.max_output_tokens if max_tokens is None else max_tokens,
        }
        if self.thinking is not None:
            config["thinking_config"] = (
                {"thinking_budget": int(self.thinking)}
                if self.thinking.isdigit()
                else {"thinking_level": types.ThinkingLevel(self.thinking.upper())}
            )
        return config

    def generation_request(
        self,
        query: str,
        context_chunks: list[dict[str, Any]],
        graph_context: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Everything a call sends."""
        prompt = build_messages(query, context_chunks, graph_context)
        return {
            "model": self.model,
            "contents": prompt.user,
            "config": self._request_config(prompt.system, max_tokens),
        }

    async def synthesize(
        self,
        query: str,
        context_chunks: list[dict[str, Any]],
        graph_context: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        outcome: ProviderOutcome | None = None,
    ) -> str:
        """Non-streaming synthesis using Gemini."""
        logger.info("gemini_synthesizing_answer", model=self.model)
        client = self._require_client()
        request = self.generation_request(query, context_chunks, graph_context, max_tokens)

        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(**request),
                timeout=self.timeout_seconds,
            )
            _record(outcome, response)
            return response.text or ""
        except Exception as e:
            if outcome is not None:
                outcome.rate_limit = _read_retry_delay(e)
            sanitized_error = describe_failure(e, self.timeout_seconds)
            logger.error("gemini_synthesis_failed", error=sanitized_error)
            raise RuntimeError(f"Gemini synthesis failed: {sanitized_error}") from e

    async def stream(
        self,
        query: str,
        context_chunks: list[dict[str, Any]],
        graph_context: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        outcome: ProviderOutcome | None = None,
    ) -> AsyncGenerator[str, None]:
        """Streaming synthesis using Gemini."""
        logger.info("gemini_streaming_synthesis", model=self.model)
        client = self._require_client()
        request = self.generation_request(query, context_chunks, graph_context, max_tokens)

        try:
            # The SDK returns a coroutine that resolves to the chunk iterator
            stream_result: Any = client.aio.models.generate_content_stream(**request)
            if inspect.isawaitable(stream_result):
                stream_result = await asyncio.wait_for(stream_result, timeout=self.timeout_seconds)
            chunk: types.GenerateContentResponse
            async for chunk in timed_chunks(stream_result, self.timeout_seconds):
                if chunk.text:
                    yield chunk.text
                _record(outcome, chunk)
        except Exception as e:
            if outcome is not None:
                outcome.rate_limit = _read_retry_delay(e)
            sanitized_error = describe_failure(e, self.timeout_seconds)
            logger.error("gemini_stream_synthesis_failed", error=sanitized_error)
            raise RuntimeError(f"Gemini stream synthesis failed: {sanitized_error}") from e
