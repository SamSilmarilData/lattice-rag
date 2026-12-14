"""Canary for the Hermetic Tier gate: it must fail when retrieval is deliberately broken.

Runs the shipped Gold Set and ``hermetic_thresholds.json`` through the real local models,
so it needs no API keys but does need the ONNX models (downloaded on first run, cached in
CI). It is not part of ``tests/unit``; CI runs it in the Hermetic Tier job right after the
gate itself, proving the floors are tight enough to catch a broken retriever.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lattice_rag.config import load_config
from lattice_rag.eval.gold_set import load_gold_set
from lattice_rag.eval.hermetic import load_thresholds, run_hermetic_tier
from lattice_rag.orchestration.graph import MASSIVE_CONTEXT_TOP_K
from lattice_rag.retrieval.embeddings import EmbeddingService
from lattice_rag.retrieval.pipeline import RetrievalPipeline, RetrievalResult

REPO_ROOT = Path(__file__).resolve().parents[2]

# Pool the canary reverses. It must stay well above the largest Route top_k (12, on
# massive_context), or reversing returns the same Chunks and only MRR drops. Every pooled
# candidate is reranked (~100 ms each on CPU), so a large pool makes the canary slow (#70).
REVERSED_POOL_SIZE = 20


class ReversedRetriever:
    """The real pipeline with its ranking inverted: the least relevant Chunks come first."""

    def __init__(self, store: Any, embedding_service: EmbeddingService) -> None:
        self.pipeline = RetrievalPipeline(store, embedding_service)

    async def retrieve(
        self, query: str, route: str = "hybrid", apply_guardrail: bool = True, top_k: int = 5
    ) -> RetrievalResult:
        pool = await self.pipeline.retrieve(
            query, route, apply_guardrail=False, top_k=REVERSED_POOL_SIZE
        )
        pool.final_chunks = list(reversed(pool.final_chunks))[:top_k]
        return pool


async def test_gate_fails_on_a_deliberately_broken_retriever() -> None:
    # A pool no bigger than the Route's top_k would only reorder the same Chunks.
    assert REVERSED_POOL_SIZE > MASSIVE_CONTEXT_TOP_K
    config = load_config(require_typesafe=False)
    embed_svc = EmbeddingService(
        config.embed_model,
        config.reranker_model,
        onnx_reranker_repo=config.reranker_onnx_repo,
        onnx_reranker_revision=config.reranker_onnx_revision,
    )

    report = await run_hermetic_tier(
        load_gold_set(REPO_ROOT / "eval_dataset.json"),
        load_thresholds(REPO_ROOT / "hermetic_thresholds.json"),
        embed_svc,
        retriever_factory=ReversedRetriever,
    )

    assert not report.passed
    assert any(f.startswith("overall:") for f in report.failures), report.failures
