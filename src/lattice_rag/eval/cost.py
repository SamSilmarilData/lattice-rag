"""What a Live Tier run's generation costs: estimates before a call, and a cap on the run (#78).

Only generation tokens count. Jev's are left out: TypeSafe's price per input token makes them
a negligible part of a run's cost (#71).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Final

from lattice_rag.config import DEFAULT_LLM_MAX_TOKENS
from lattice_rag.token_usage import TokenUsage

# Used until the recording holds an answer from the model. On 2026-12-22, 14 answers from
# gemini-3.5-flash-lite measured 3.9 characters per prompt token, and answers of 88 tokens on
# hybrid (6 of them) and 323 on massive_context (8), which is the rarer Route in the Gold Set
_CHARS_PER_TOKEN: Final = 4.0
_ANSWER_TOKENS: Final = 150


class TokenEstimator:
    """Estimates a request's tokens from what earlier requests to the same model cost."""

    def __init__(self, measured: Iterable[tuple[Mapping[str, Any], TokenUsage]] = ()) -> None:
        """``measured`` holds requests with the usage the provider reported for them."""
        chars = prompt = answers = completion = 0
        for request, usage in measured:
            if usage.prompt is not None and usage.completion is not None:
                chars += _text_length(request)
                prompt += usage.prompt
                completion += usage.completion
                answers += 1
        self._chars_per_token = chars / prompt if chars and prompt else _CHARS_PER_TOKEN
        self._answer_tokens = completion / answers if answers else _ANSWER_TOKENS

    def expected(self, request: Mapping[str, Any]) -> int:
        """Prompt and answer tokens the call will probably use."""
        return self._prompt(request) + round(self._answer_tokens)

    def at_most(self, request: Mapping[str, Any]) -> int:
        """Tokens the call uses if its answer fills the answer budget."""
        return self._prompt(request) + _answer_budget(request)

    def _prompt(self, request: Mapping[str, Any]) -> int:
        return round(_text_length(request) / self._chars_per_token)


class TokenBudget:
    """The generation tokens one run may spend, and what it has spent."""

    def __init__(self, cap: int, estimator: TokenEstimator) -> None:
        self.cap = cap
        self.spent = 0
        # The most the call this budget refused could have used; None while it refused none
        self.refused_call: int | None = None
        self._estimator = estimator

    def allows(self, request: Mapping[str, Any]) -> bool:
        """Whether the cap holds even if this call fills its answer budget."""
        needed = self._estimator.at_most(request)
        if self.spent + needed <= self.cap:
            return True
        self.refused_call = needed
        return False

    def spend(self, request: Mapping[str, Any], usage: TokenUsage | None) -> None:
        """Count an answered call; one that reported no total counts as its worst case."""
        reported = usage.total if usage is not None else None
        self.spent += self._estimator.at_most(request) if reported is None else reported


def _text_length(value: Any) -> int:
    """Characters of every string in a request: the messages, and a few short settings."""
    if isinstance(value, str):
        return len(value)
    if isinstance(value, Mapping):
        return sum(_text_length(v) for v in value.values())
    if isinstance(value, list | tuple):
        return sum(_text_length(v) for v in value)
    return 0


def _answer_budget(request: Mapping[str, Any]) -> int:
    """The most answer tokens a request allows, in Gemini's shape or the others'."""
    config = request.get("config") or {}
    budget = request.get("max_tokens") or config.get("max_output_tokens")
    return int(budget or DEFAULT_LLM_MAX_TOKENS)
