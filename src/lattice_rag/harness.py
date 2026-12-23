"""The service graph behind the `query`, `benchmark`, `eval` and `drift` commands.

One of the two composition roots; ``app.py`` ``lifespan()`` is the other. ``cli.py`` imports this
module for every command, so the services are imported inside the functions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from typesafe_sdk import AsyncTypeSafeClient

    from lattice_rag.config import AppConfig, ModelSpec
    from lattice_rag.eval.cost import TokenBudget
    from lattice_rag.eval.recording import EvalRecording
    from lattice_rag.vocabulary import GraphContextMode, RecordKind


async def build_harness(
    *,
    force_hops: int | None = None,
    graph_context: GraphContextMode | None = None,
    pinned: ModelSpec | None = None,
    recording: EvalRecording | None = None,
    budget: TokenBudget | None = None,
    db_path: Path | None = None,
    embedded_redis: bool = False,
) -> dict[str, Any]:
    """Build unified CLI service harness with all dependencies wired.

    Mirrors ``app.py`` ``lifespan()``. The keyword arguments are Live Tier experiment arms
    (``lattice-rag eval``): ``force_hops`` is eval-only and has no app counterpart;
    ``graph_context`` overrides ``GRAPH_CONTEXT_IN_PROMPT`` for one run. ``pinned`` is the
    Pinned Eval Model: the pool becomes that one member, built as production builds it and
    wrapped in a :class:`PinnedModel` (``harness["pinned"]``), and LLM_POOL is ignored.
    ``recording`` replays Route and Noul decisions, and the pinned model's answers, from an
    Eval Recording (eval only); its TypeSafe client factory is ``harness["jev_client_for"]``,
    for the judge. ``budget`` caps what the pinned model may spend. ``db_path`` opens
    another database than ``LATTICEDB_PATH``, and ``embedded_redis`` ignores ``REDIS_URL``.
    """
    import dataclasses

    from lattice_rag.caching.fallback_cache import FallbackCache
    from lattice_rag.caching.semantic_cache import SemanticCache
    from lattice_rag.config import get_config, load_config
    from lattice_rag.eval.pinned_model import PinnedModel
    from lattice_rag.generation.chitchat import ChitchatHandler
    from lattice_rag.generation.model_pool import ADAPTERS, build_model_pool
    from lattice_rag.orchestration.graph import RAGOrchestrator
    from lattice_rag.retrieval.embeddings import EmbeddingService
    from lattice_rag.retrieval.pipeline import RetrievalPipeline
    from lattice_rag.routing.guardrail import ContextGuardrail, build_route_guardrails
    from lattice_rag.routing.router import QueryRouter
    from lattice_rag.storage.db import LatticeStore
    from lattice_rag.vocabulary import RecordKind

    # A recording can answer every request, so it decides which keys a run needs
    config = get_config() if recording is None else load_config(require_typesafe=False)
    if graph_context is not None:
        config = dataclasses.replace(config, graph_context_in_prompt=graph_context)
    store = LatticeStore(db_path or config.latticedb_path)
    embed_svc = EmbeddingService(
        config.embed_model,
        config.reranker_model,
        onnx_reranker_repo=config.reranker_onnx_repo,
        onnx_reranker_revision=config.reranker_onnx_revision,
    )
    jev_client_for = None if recording is None else _recorded_jev(recording, config)
    router = (
        QueryRouter()
        if jev_client_for is None
        else QueryRouter(ts_client=jev_client_for(RecordKind.ROUTE))
    )
    guardrail = build_route_guardrails(
        lambda threshold: ContextGuardrail(
            threshold=threshold,
            ts_client=None if jev_client_for is None else jev_client_for(RecordKind.NOUL),
        ),
        skip_rerank_score=config.guardrail_skip_rerank_score,
        massive_context_threshold=config.guardrail_massive_context_threshold,
        skip_massive_context=config.guardrail_skip_massive_context,
    )
    sem_cache = SemanticCache()
    fb_cache = FallbackCache("embedded" if embedded_redis else config.redis_url)
    await fb_cache.connect()

    pinned_model = (
        None
        if pinned is None
        else PinnedModel(
            pinned.provider,
            pinned.model,
            ADAPTERS[pinned.provider](pinned, config),
            budget=budget,
        )
    )
    if pinned_model is None:
        pool = build_model_pool(config)
    elif recording is None:
        pool = (pinned_model.member,)
    else:
        pool = (recording.pool_member(pinned_model),)
    cc = ChitchatHandler()
    pipeline = RetrievalPipeline(store, embed_svc, guardrail, forced_hops=force_hops)
    orchestrator = RAGOrchestrator(
        router=router,
        semantic_cache=sem_cache,
        fallback_cache=fb_cache,
        retrieval_pipeline=pipeline,
        pool=pool,
        synthesizer=(
            None
            if pinned_model is None
            else pinned_model.synthesizer(fb_cache, config.llm_max_tokens, member=pool[0])
        ),
        chitchat=cc,
        embedding_service=embed_svc,
        answer_max_tokens=config.llm_max_tokens,
        graph_context_in_prompt=config.graph_context_in_prompt,
    )
    return {
        "config": config,
        "store": store,
        "embed_svc": embed_svc,
        "router": router,
        "guardrail": guardrail,
        "sem_cache": sem_cache,
        "fb_cache": fb_cache,
        "pipeline": pipeline,
        "orchestrator": orchestrator,
        "pinned": pinned_model,
        "jev_client_for": jev_client_for,
    }


def _recorded_jev(
    recording: EvalRecording, config: AppConfig
) -> Callable[[RecordKind], AsyncTypeSafeClient]:
    """Builds, per caller, a TypeSafe client that replays ``recording`` before asking Jev.

    Each caller gets its own client, since closing a router or guardrail closes its client.
    Without a TypeSafe key there is no client behind the recording, only replay.
    """
    from typing import cast

    from typesafe_sdk import AsyncTypeSafeClient

    def jev(kind: RecordKind) -> AsyncTypeSafeClient:
        key = config.typesafe_api_key.get_secret_value()
        client = AsyncTypeSafeClient(api_key=key) if key else None
        # The adapter offers the same system_one and aclose the callers use
        recorded = recording.typesafe_client(client, kind, model=config.jev_model)
        return cast("AsyncTypeSafeClient", recorded)

    return jev


async def close_harness(harness: dict[str, Any]) -> None:
    """Gracefully close harness connections."""
    await harness["fb_cache"].close()
    await harness["sem_cache"].close()
    await harness["router"].close()
    await harness["guardrail"].close()
    harness["store"].close()
