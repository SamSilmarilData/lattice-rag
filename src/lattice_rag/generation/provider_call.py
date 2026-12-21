"""What every provider adapter does the same way: bound each call, describe a failure, and
read the token usage and rate-limit state a provider reports."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncGenerator, AsyncIterable, Mapping
from dataclasses import dataclass
from typing import Any

from lattice_rag.security import sanitize_error_detail
from lattice_rag.token_usage import TokenUsage

_DURATION = re.compile(r"(?:(\d+)h)?(?:(\d+)m(?!s))?(?:(\d+(?:\.\d+)?)s)?(?:(\d+(?:\.\d+)?)ms)?")


@dataclass(frozen=True)
class RateLimit:
    """The rate-limit state one provider response reported; ``None`` where it said nothing.

    These are the only response headers an adapter keeps. ``retry_after_seconds`` is set
    when the provider refused the call and said how long to wait.
    """

    limit_requests: int | None = None
    limit_tokens: int | None = None
    remaining_requests: int | None = None
    remaining_tokens: int | None = None
    reset_requests_seconds: float | None = None
    reset_tokens_seconds: float | None = None
    retry_after_seconds: float | None = None


def parse_duration(text: str | None) -> float | None:
    """Seconds in a provider's duration: ``"7"``, ``"34s"``, ``"14m24s"`` or ``"472.5ms"``."""
    if not text:
        return None
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    match = _DURATION.fullmatch(text)
    if match is None:
        return None
    hours, minutes, seconds, millis = (float(g or 0) for g in match.groups())
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


def read_rate_limit(headers: Mapping[str, str]) -> RateLimit | None:
    """The rate-limit headers of a response; ``None`` when it carried none."""

    def count(name: str) -> int | None:
        value = headers.get(f"x-ratelimit-{name}", "")
        return int(value) if value.isdecimal() else None

    limits = RateLimit(
        limit_requests=count("limit-requests"),
        limit_tokens=count("limit-tokens"),
        remaining_requests=count("remaining-requests"),
        remaining_tokens=count("remaining-tokens"),
        reset_requests_seconds=parse_duration(headers.get("x-ratelimit-reset-requests")),
        reset_tokens_seconds=parse_duration(headers.get("x-ratelimit-reset-tokens")),
        retry_after_seconds=parse_duration(headers.get("retry-after")),
    )
    return None if limits == RateLimit() else limits


def _field(source: Any, name: str) -> Any:
    return source.get(name) if isinstance(source, Mapping) else getattr(source, name, None)


def read_count(source: Any, name: str) -> int | None:
    """An integer field of an SDK object or JSON object; ``None`` when absent or not a number."""
    value = _field(source, name)
    return value if isinstance(value, int) else None


def read_text(source: Any, name: str) -> str | None:
    """A non-empty string field of an SDK object or JSON object; ``None`` when absent."""
    value = _field(source, name)
    return value if isinstance(value, str) and value else None


def read_openai_usage(usage: Any) -> TokenUsage | None:
    """Token usage in the OpenAI shape (Groq and Cloudflare); ``None`` when it holds none."""
    tokens = TokenUsage(
        prompt=read_count(usage, "prompt_tokens"),
        completion=read_count(usage, "completion_tokens"),
        reasoning=read_count(_field(usage, "completion_tokens_details"), "reasoning_tokens"),
        total=read_count(usage, "total_tokens"),
    )
    return None if tokens == TokenUsage() else tokens


def describe_failure(error: Exception, timeout_seconds: float) -> str:
    """A log- and response-safe description of a failed provider call."""
    if isinstance(error, TimeoutError):
        return f"timed out after {timeout_seconds:g}s"
    return sanitize_error_detail(str(error))


async def timed_chunks[T](
    stream: AsyncIterable[T], timeout_seconds: float
) -> AsyncGenerator[T, None]:
    """Yield ``stream``'s chunks, raising ``TimeoutError`` when any one (the first
    included) takes longer than ``timeout_seconds``."""
    chunks = aiter(stream)
    while True:
        try:
            chunk = await asyncio.wait_for(anext(chunks), timeout=timeout_seconds)
        except StopAsyncIteration:
            return
        yield chunk
