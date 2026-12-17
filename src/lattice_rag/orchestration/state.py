"""Buffered result of one pipeline run."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from lattice_rag.token_usage import UsageByModel
from lattice_rag.vocabulary import GenerationProvider


@dataclass
class PipelineState:
    """What ``RAGOrchestrator.run()`` returns: the same fields as a stream ``done`` event."""

    # --- Input ---
    query: str = ""
    use_cache: bool = True  # False: skip Tier 1 lookup and store (eval runs)

    # --- Routing ---
    route: str = ""
    # False when the route is the System 1 fallback because Jev could not choose one
    route_verified: bool = True

    # --- Caching ---
    cache_hit: bool = False

    # --- Retrieval ---
    graph_context: dict[str, Any] | None = None  # SubgraphResult as dict
    # The part of graph_context the generator was given (GRAPH_CONTEXT_IN_PROMPT); the
    # Live Tier judge sees exactly this, so it never judges evidence the answer lacked
    prompt_graph_context: dict[str, Any] | None = None

    # --- Reranked chunks that passed the guardrail (Jev Noul) ---
    filtered_chunks: list[dict[str, Any]] = field(default_factory=list)
    low_grounding: bool = False
    # Unverified Answer: a Jev check (routing or guardrail) could not run for this query
    unverified: bool = False

    # --- Generation ---
    answer: str = ""
    # True only when no Model Pool member gave a complete answer (FAQ / offline message,
    # or a stream cut off mid-answer)
    degraded: bool = False
    # Provider that generated the answer; None when nothing was generated (chitchat, cache hit)
    provider: GenerationProvider | None = None
    # Model Pool member's model that answered; None for the FAQ, chitchat and cache hits
    model: str | None = None
    # Tokens each Model Pool member spent on this query, failed calls included; empty when
    # nothing was generated or no provider reported usage
    usage_by_model: UsageByModel = field(default_factory=dict)

    # --- Telemetry ---
    timings: list[dict[str, Any]] = field(default_factory=list)
    total_latency_ms: float = 0.0
