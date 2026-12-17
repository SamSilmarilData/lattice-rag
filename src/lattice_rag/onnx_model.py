"""Loading for the INT8 ONNX models that run on ONNX Runtime directly (reranker, GLiNER)."""

from __future__ import annotations

import functools
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


@functools.cache
def load_onnx_model(repo_id: str, filename: str, revision: str | None) -> tuple[Any, Any]:
    """The CPU session and tokenizer of a Hugging Face repo, loaded once per process."""
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    logger.info("Loading ONNX model %s (revision=%s)", repo_id, revision or "latest")
    model_path = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
    tokenizer_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json", revision=revision)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(4, os.cpu_count() or 4)
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        model_path, sess_options=opts, providers=["CPUExecutionProvider"]
    )
    return session, Tokenizer.from_file(tokenizer_path)
