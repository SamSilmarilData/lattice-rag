"""Canary for Prompt Drift (#82): a deliberately broken retriever must show up as drift, and an
unmodified checkout must not.

Runs the real commands with the real embedder and reranker on this machine's Kernel Class, and
``scripts/fake_eval.py``'s fake providers, so it needs no keys. A small part of the Gold Set is
enough: whether each query's prompt can be rebuilt does not depend on how many there are.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lattice_rag.config import load_config
from lattice_rag.eval.gold_set import load_gold_set
from lattice_rag.retrieval.embeddings import EmbeddingService, RerankResult
from tests import drift_workflow

QUERIES = 4


class CanaryModels(EmbeddingService):
    """The real local models, loaded once. Texts are embedded once too, so only the first of the
    canary's seedings costs anything. ``broken`` turns the ranking upside down."""

    def __init__(self) -> None:
        config = load_config(require_typesafe=False)
        super().__init__(
            config.embed_model,
            config.reranker_model,
            onnx_reranker_repo=config.reranker_onnx_repo,
            onnx_reranker_revision=config.reranker_onnx_revision,
        )
        self.broken = False
        self._embedded: dict[tuple[str, ...], list[np.ndarray]] = {}

    def embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        key = tuple(texts)
        if key not in self._embedded:
            self._embedded[key] = super().embed_texts(texts)
        return self._embedded[key]

    def rerank(self, query: str, documents: list[str], top_k: int = 5) -> list[RerankResult]:
        ranked = super().rerank(query, documents, top_k=len(documents))
        return (ranked[::-1] if self.broken else ranked)[:top_k]


def test_a_broken_retriever_shows_as_drift_and_an_unmodified_one_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    whole = load_gold_set(drift_workflow.ROOT / "eval_dataset.json")
    monkeypatch.setattr("lattice_rag.eval.gold_set.MIN_SLICE_QUERIES", QUERIES)
    small = drift_workflow.fake_eval().small_gold_set(whole)
    models = CanaryModels()
    drift_workflow.measure(tmp_path, small, models)

    unmodified = drift_workflow.drift(tmp_path, models)
    models.broken = True
    broken = drift_workflow.drift(tmp_path, models)

    assert unmodified.exit_code == broken.exit_code == 0, unmodified.output + broken.output
    assert f"Affected: 0 of {QUERIES} generated queries" in unmodified.output
    assert f"Affected: {QUERIES} of {QUERIES} generated queries" in broken.output
