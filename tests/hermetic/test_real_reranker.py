"""The real INT8 ONNX reranker (bge-reranker-v2-m3) ranks a relevant passage first.

Not part of ``tests/unit``, which needs no models: CI runs it in the Hermetic Tier job, which
has them.
"""

from __future__ import annotations

from lattice_rag.config import DEFAULT_RERANKER_ONNX_REVISION
from lattice_rag.retrieval.embeddings import ONNXReranker


def test_onnx_reranker_real_inference() -> None:
    """The pinned revision is the one the app loads and CI caches."""
    reranker = ONNXReranker(revision=DEFAULT_RERANKER_ONNX_REVISION)
    query = "What is LatticeDB?"
    docs = [
        "LatticeDB is an embedded property-graph database with native vector search.",
        "Bananas are rich in dietary potassium and vitamins.",
    ]
    scores = reranker.rerank(query, docs)
    assert len(scores) == 2
    # Relevant technical doc must score higher than unrelated fruit text
    assert scores[0] > scores[1]
    assert scores[0] > 0.0  # High positive logit for relevant match
    assert scores[1] < 0.0  # Negative logit for irrelevant match
