"""Token usage as providers report it, shared by generation and the eval report.

Top-level so ``api.dtos`` can carry it without importing the provider SDKs, and generation
can report it without importing the API layer.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import msgspec


def _sum(a: int | None, b: int | None) -> int | None:
    return b if a is None else a if b is None else a + b


class TokenUsage(msgspec.Struct, rename="camel", frozen=True):
    """Tokens of one or more provider calls; ``None`` where the provider gave no number.

    ``completion`` includes ``reasoning``, so ``prompt + completion`` is ``total``.
    """

    prompt: int | None = None
    completion: int | None = None
    reasoning: int | None = None
    total: int | None = None

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt=_sum(self.prompt, other.prompt),
            completion=_sum(self.completion, other.completion),
            reasoning=_sum(self.reasoning, other.reasoning),
            total=_sum(self.total, other.total),
        )


# Usage per Model Pool member, keyed ``provider:model``. A member that answered without
# reporting usage is absent, never zero.
UsageByModel = dict[str, TokenUsage]


def merge_usage(parts: Iterable[Mapping[str, TokenUsage]]) -> UsageByModel:
    """Add up usage per model."""
    merged: UsageByModel = {}
    for part in parts:
        for who, usage in part.items():
            merged[who] = merged.get(who, TokenUsage()) + usage
    return merged


def total_usage(usage_by_model: Mapping[str, TokenUsage]) -> TokenUsage | None:
    """Usage over every model; ``None`` when no provider reported any."""
    return sum(usage_by_model.values(), TokenUsage()) if usage_by_model else None
