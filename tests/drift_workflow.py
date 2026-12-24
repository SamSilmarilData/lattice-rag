"""The Prompt Drift workflow, run through its real commands: ``eval --samples 2``,
``measure-baseline``, ``accept-baseline`` and ``drift``. Jev and the Pinned Eval Model are
``scripts/fake_eval.py``'s fakes; the caller chooses the local models. Used by the unit tests
with fake ones and by the canary in ``tests/hermetic`` with the real ones.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import msgspec
import pytest
from click.testing import CliRunner, Result

from lattice_rag import cli
from lattice_rag.eval import arms
from lattice_rag.eval.gold_set import GoldSet
from lattice_rag.eval.hermetic import _NoEntities

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("TYPESAFE_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")
KEYS += ("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID")
# Settings a developer's .env may hold that change what is sent
SETTINGS = tuple(arms.SETTINGS.values())
MODEL = "groq:m"


def fake_eval() -> ModuleType:
    """``scripts/fake_eval.py`` as a module."""
    spec = importlib.util.spec_from_file_location("fake_eval", ROOT / "scripts" / "fake_eval.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _invoke(*args: str) -> Result:
    return CliRunner().invoke(cli.main, list(args))


def _setup(
    patch: pytest.MonkeyPatch, embedding_service: Any, key: str, extractor: Any = _NoEntities
) -> None:
    # GLiNER is slow, and entities reach no prompt while graph context is off. Both commands must
    # seed alike, though: LatticeDB's BM25 finds other Chunks in a database with entities
    patch.setattr("lattice_rag.storage.extract.EntityExtractor", extractor)
    for name in KEYS:
        patch.setenv(name, key)
    for name in SETTINGS:
        patch.delenv(name, raising=False)
    patch.setattr(
        "lattice_rag.retrieval.embeddings.EmbeddingService", lambda *a, **k: embedding_service
    )


def measure(
    folder: Path, gold_set: GoldSet, embedding_service: Any, extractor: Any = _NoEntities
) -> None:
    """Measure a version 3 baseline of ``gold_set`` in ``folder``, from fake answers."""
    dataset, baseline = folder / "gold.json", folder / "baseline.json"
    dataset.write_bytes(msgspec.json.encode(gold_set))
    thresholds = dict.fromkeys(
        ("faithfulness", "context_precision", "answer_relevance", "answer_correctness"), 0.5
    )
    gate = {"max_regression_delta": 0.03, "min_query_floor": 0.0, "pass_thresholds": thresholds}
    baseline.write_text(
        json.dumps({"version": "2.0.0", "pinned_model": MODEL, "gate_thresholds": gate})
    )
    done = _update("measure-baseline", folder, embedding_service, extractor)
    assert done.exit_code == 0, done.output


def accept(
    folder: Path, embedding_service: Any, *args: str, extractor: Any = _NoEntities
) -> Result:
    """Accept what this checkout sends now into that baseline."""
    return _update("accept-baseline", folder, embedding_service, extractor, *args)


def add_class(folder: Path, embedding_service: Any) -> Result:
    """Add what this checkout sends now on the patched Kernel Class to that baseline."""
    return _update("measure-baseline", folder, embedding_service, _NoEntities, "--add-kernel-class")


def _update(
    command: str, folder: Path, embedding_service: Any, extractor: Any, *args: str
) -> Result:
    """Run two Samples over the folder's recording with fake providers, then ``command``."""
    from lattice_rag.eval import pinned_model
    from lattice_rag.generation import model_pool
    from lattice_rag.vocabulary import GenerationProvider

    fakes, groq = fake_eval(), GenerationProvider.GROQ
    report = str(folder / "samples.json")
    with pytest.MonkeyPatch.context() as patch:
        _setup(patch, embedding_service, "fake", extractor)
        patch.setattr("typesafe_sdk.AsyncTypeSafeClient", fakes.FakeJev)
        patch.setitem(model_pool.ADAPTERS, groq, fakes._fake_answers(model_pool.ADAPTERS[groq]))
        patch.setitem(pinned_model.FIXED_PACE_SECONDS, groq, 0.0)
        files = (
            "--dataset",
            str(folder / "gold.json"),
            "--baseline",
            str(folder / "baseline.json"),
        )
        files += ("--recording", str(folder / "recording.jsonl"))
        run = (*files, "--samples", "2", "--output", report, "--no-fail-on-regression")
        ran = _invoke("eval", *run)
        # 3: no verdict, because the baseline does not cover the class yet
        assert ran.exit_code == (3 if "--add-kernel-class" in args else 0), ran.output
        return _invoke(command, report, *files, *args)


def drift(
    folder: Path,
    embedding_service: Any,
    *args: str,
    key: str = "",
    extractor: Any = _NoEntities,
) -> Result:
    """``lattice-rag drift`` against that baseline. The keys are ``key``: none, by default."""
    with pytest.MonkeyPatch.context() as patch:
        _setup(patch, embedding_service, key, extractor)
        files = (
            "--dataset",
            str(folder / "gold.json"),
            "--baseline",
            str(folder / "baseline.json"),
        )
        return _invoke("drift", *files, *args)
