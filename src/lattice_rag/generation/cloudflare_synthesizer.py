from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import structlog

from lattice_rag.config import DEFAULT_LLM_MAX_TOKENS, DEFAULT_LLM_TIMEOUT_SECONDS
from lattice_rag.generation.prompt import build_messages
from lattice_rag.generation.provider_call import (
    describe_failure,
    read_openai_usage,
    read_rate_limit,
    read_text,
    timed_chunks,
)
from lattice_rag.generation.resilient_synthesizer import ProviderOutcome

logger = structlog.get_logger(__name__)

_API_BASE = "https://api.cloudflare.com/client/v4/accounts"
_NO_TEXT = "no answer text (reasoning may have used the whole token budget)"


def _error_message(body: bytes) -> str:
    """The messages in a Cloudflare error body; empty when it holds none."""
    try:
        errors = json.loads(body).get("errors") or []
        return "; ".join(str(e["message"]) for e in errors)
    except (ValueError, AttributeError, KeyError, TypeError):
        return ""


def _record(outcome: ProviderOutcome | None, body: dict[str, Any]) -> None:
    """Record what an answer, or one stream event, says about itself."""
    if outcome is None:
        return
    choices = body.get("choices") or [{}]
    outcome.record(
        finish_reason=choices[0].get("finish_reason"),
        usage=read_openai_usage(body.get("usage")),
        length_stop="length",
        response_model=read_text(body, "model"),
        system_fingerprint=read_text(body, "system_fingerprint"),
    )


class CloudflareSynthesizer:
    """Cloudflare Workers AI adapter for one Model Pool member.

    It never retries, and asks Cloudflare to reject a request rather than queue it, so the
    Resilient Synthesizer moves to the next pool member at once (ADR-0004). These models
    return their reasoning in a separate field; only answer text leaves this adapter.
    """

    def __init__(
        self,
        model: str,
        api_token: str | None = None,
        account_id: str | None = None,
        max_tokens: int = DEFAULT_LLM_MAX_TOKENS,
        client: httpx.AsyncClient | None = None,
        timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS,
    ) -> None:
        """Without both credentials (arguments, CLOUDFLARE_API_TOKEN and
        CLOUDFLARE_ACCOUNT_ID) every call raises, so the pool falls through to its next
        member instead of failing boot.

        ``timeout_seconds`` bounds each call: the whole buffered request, and each event
        (the first included) of a stream.
        """
        self.model = model
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self._token = api_token or os.environ.get("CLOUDFLARE_API_TOKEN")
        self._account_id = account_id or os.environ.get("CLOUDFLARE_ACCOUNT_ID")
        # The adapter applies its own timeouts
        self.client = client or httpx.AsyncClient(timeout=None)

    def generation_request(
        self,
        query: str,
        context_chunks: list[dict[str, Any]],
        graph_context: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        *,
        stream: bool = False,
    ) -> dict[str, Any]:
        """Everything a call sends in its body, which holds no credentials."""
        prompt = build_messages(query, context_chunks, graph_context)
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ],
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "stream": stream,
            "options": {"rejectIfBusy": True},
        }

    def _request(
        self,
        query: str,
        context_chunks: list[dict[str, Any]],
        graph_context: dict[str, Any] | None,
        max_tokens: int | None,
        *,
        stream: bool,
    ) -> httpx.Request:
        if not self._token or not self._account_id:
            raise RuntimeError(
                "Cloudflare synthesis unavailable: CLOUDFLARE_API_TOKEN and "
                "CLOUDFLARE_ACCOUNT_ID are not configured"
            )
        return self.client.build_request(
            "POST",
            f"{_API_BASE}/{self._account_id}/ai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self._token}"},
            json=self.generation_request(
                query, context_chunks, graph_context, max_tokens, stream=stream
            ),
        )

    @staticmethod
    async def _raise_for_status(response: httpx.Response) -> None:
        # Not httpx's own raise_for_status: its message holds the URL, and so the account id
        if response.is_error:
            detail = _error_message(await response.aread())
            raise RuntimeError(f"HTTP {response.status_code} {detail}".rstrip())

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
        logger.info("cloudflare_synthesizing_answer", model=self.model)
        request = self._request(query, context_chunks, graph_context, max_tokens, stream=False)
        try:
            response = await asyncio.wait_for(
                self.client.send(request), timeout=self.timeout_seconds
            )
            if outcome is not None:
                outcome.rate_limit = read_rate_limit(response.headers)
            await self._raise_for_status(response)
            body = response.json()
            # Before the text check: an answer that only reasoned spent its tokens too
            _record(outcome, body)
            answer: str = body["choices"][0]["message"].get("content") or ""
            if not answer.strip():
                raise RuntimeError(_NO_TEXT)
        except Exception as e:
            sanitized_error = describe_failure(e, self.timeout_seconds)
            logger.error("cloudflare_synthesis_failed", model=self.model, error=sanitized_error)
            raise RuntimeError(f"Cloudflare synthesis failed: {sanitized_error}") from e
        return answer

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
        logger.info("cloudflare_streaming_synthesis", model=self.model)
        request = self._request(query, context_chunks, graph_context, max_tokens, stream=True)
        response: httpx.Response | None = None
        answered = False
        try:
            response = await asyncio.wait_for(
                self.client.send(request, stream=True), timeout=self.timeout_seconds
            )
            if outcome is not None:
                outcome.rate_limit = read_rate_limit(response.headers)
            await self._raise_for_status(response)
            async for line in timed_chunks(response.aiter_lines(), self.timeout_seconds):
                data = line.removeprefix("data:").strip()
                if not line.startswith("data:") or data == "[DONE]":
                    continue
                event = json.loads(data)
                if event.get("errors"):
                    raise RuntimeError(_error_message(data.encode()) or "stream error")
                _record(outcome, event)
                for choice in event.get("choices") or []:
                    if text := choice.get("delta", {}).get("content"):
                        answered = True
                        yield text
            if not answered:
                raise RuntimeError(_NO_TEXT)
        except Exception as e:
            sanitized_error = describe_failure(e, self.timeout_seconds)
            logger.error(
                "cloudflare_stream_synthesis_failed", model=self.model, error=sanitized_error
            )
            raise RuntimeError(f"Cloudflare stream synthesis failed: {sanitized_error}") from e
        finally:
            if response is not None:
                await response.aclose()
