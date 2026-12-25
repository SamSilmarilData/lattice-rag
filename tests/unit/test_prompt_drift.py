"""Prompt Drift (#82): which Gold Set queries would send the Pinned Eval Model another request.

The seam is the ``lattice-rag drift`` command, against a version 3 baseline that the real ``eval``
and ``measure-baseline`` commands measured from fake providers. The local models are the
word-overlap fakes of test_hermetic_tier.py; the network is refused (conftest.py), and no test
gives the command a key unless it says so.
"""

from __future__ import annotations

import json
import re
import shutil
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner, Result

from lattice_rag import cli
from lattice_rag.eval import gold_set as gold_set_module
from lattice_rag.eval.hermetic import _NoEntities
from lattice_rag.retrieval.embeddings import EmbeddingService
from lattice_rag.storage.db import EntityData, RelationData
from tests import drift_workflow
from tests.unit.test_hermetic_tier import WordHashEmbedder, WordOverlapReranker, _q, gold_set

pytestmark = pytest.mark.usefixtures("small_gold_sets")

GENERATED = ["q_both", "q_pulsar", "q_risotto", "q_transit"]
CHITCHAT = _q("q_hi", "hello", [], "chitchat", route="chitchat")


class Embedder(WordHashEmbedder):
    """Adds a little noise per text, as real embeddings have: HNSW orders exact ties at random,
    differently in every new index."""

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        noise = [np.random.default_rng(zlib.crc32(t.encode())).normal(0, 1e-3, 384) for t in texts]
        return [
            (v + n).astype(np.float32) for v, n in zip(super().embed(texts), noise, strict=True)
        ]


class Reranker(WordOverlapReranker):
    """Ranks the least relevant Chunk first for queries that mention ``broken_for``."""

    def __init__(self, broken_for: str | None = None) -> None:
        self.broken_for = broken_for

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        scores = super().rerank(query, documents)
        broken = self.broken_for is not None and self.broken_for in query
        return [-s for s in scores] if broken else scores


def models(broken_for: str | None = None) -> EmbeddingService:
    return EmbeddingService(embedder=Embedder(), reranker=Reranker(broken_for))


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """A baseline measured once for this file, on this machine's Kernel Class."""
    folder = tmp_path_factory.mktemp("measured")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gold_set_module, "MIN_SLICE_QUERIES", 1)
        patch.setattr("lattice_rag.eval.runner.detect_kernel_class", lambda: "arm")
        drift_workflow.measure(folder, gold_set(CHITCHAT), models())
    yield folder


@pytest.fixture
def files(measured: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr("lattice_rag.eval.drift.detect_kernel_class", lambda: "arm")
    return Path(shutil.copytree(measured, tmp_path / "files"))


def drift(files: Path, *args: str, broken_for: str | None = None, **options: Any) -> Result:
    result = drift_workflow.drift(files, models(broken_for), *args, **options)
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    return result


def affected(result: Result) -> dict[str, str]:
    """Each listed query's status."""
    assert result.exit_code == 0, result.output
    rows = [line.split() for line in result.output.splitlines()]
    return {row[0]: row[3] for row in rows if row and row[0] in [*GENERATED, "q_hi"]}


def test_an_unmodified_checkout_affects_nothing(files):
    result = drift(files)

    assert affected(result) == {}
    # The greeting has no prompt, so it is not one of the generated queries
    assert "Affected: 0 of 4 generated queries (0 changed, 0 unresolved)" in result.output


def test_a_prompt_edit_changes_every_query_and_says_what_it_costs(files, monkeypatch):
    monkeypatch.setattr("lattice_rag.generation.prompt.SYSTEM_PROMPT", "Answer briefly.")

    result = drift(files)

    assert affected(result) == dict.fromkeys(GENERATED, "changed")
    assert "Affected: 4 of 4 generated queries (4 changed, 0 unresolved)" in result.output
    cost = re.search(r"~([\d,]+) generation tokens per Sample", result.output)
    assert cost is not None
    # 150 answer tokens each, and prompts of a few Chunks of about 500 characters
    assert 4 * 150 < int(cost[1].replace(",", "")) < 4 * 1_000


def test_other_candidates_leave_a_query_unresolved(files):
    """They make a Noul request nobody has asked, so the prompt is unknown."""
    result = drift(files, broken_for="risotto")

    assert affected(result) == {"q_risotto": "unresolved"}
    assert re.search(r"^q_risotto +factoid +hybrid +unresolved +~\d+", result.output, re.M)
    assert "Affected: 1 of 4 generated queries (0 changed, 1 unresolved)" in result.output


def test_a_new_routing_question_leaves_every_query_unresolved(files, monkeypatch):
    monkeypatch.setattr("lattice_rag.routing.router._ROUTER_INSTRUCTIONS", "Pick a Route.")

    result = drift(files)

    # Even though the Expected Route leads to the baseline's prompt
    assert affected(result) == dict.fromkeys(GENERATED, "unresolved")


def test_a_query_that_no_longer_reaches_the_model_is_changed(files, monkeypatch):
    monkeypatch.setattr(
        "lattice_rag.routing.router.is_pure_chitchat", lambda q: q == "hello" or "risotto" in q
    )

    result = drift(files)

    assert affected(result) == {"q_risotto": "changed"}
    assert re.search(r"^q_risotto +factoid +chitchat +changed +~0", result.output, re.M)


def test_a_query_that_now_reaches_the_model_is_affected(files, monkeypatch):
    monkeypatch.setattr("lattice_rag.routing.router.is_pure_chitchat", lambda _: False)

    result = drift(files)

    assert affected(result) == {"q_hi": "unresolved"}
    assert "Affected: 1 of 5 generated queries" in result.output


@pytest.mark.parametrize(
    "broken",
    [
        "lattice_rag.retrieval.vector_search.HybridSearcher.search",
        "lattice_rag.generation.groq_synthesizer.GroqSynthesizer.generation_request",
    ],
)
def test_a_query_whose_prompt_cannot_be_built_is_unresolved(files, monkeypatch, broken):
    def fail(*_: Any, **__: Any) -> Any:
        raise RuntimeError("sk-secret-looking detail")

    monkeypatch.setattr(broken, fail)

    result = drift(files)

    assert affected(result) == dict.fromkeys(GENERATED, "unresolved")
    assert "Pipeline failed for: q_pulsar, q_transit, q_risotto, q_both" in result.output


def _refuse(*_: Any, **__: Any) -> Any:
    raise ValueError("no such question")


@pytest.mark.parametrize("question", ["router.Choice", "guardrail.Noul"])
def test_a_decision_that_cannot_be_made_is_unresolved(files, monkeypatch, question):
    """The pipeline falls back to `hybrid` and to every candidate Chunk. That can be the
    baseline's prompt, but it is no answer from Jev."""
    monkeypatch.setattr(f"lattice_rag.routing.{question}", _refuse)

    result = drift(files)

    assert affected(result) == dict.fromkeys(GENERATED, "unresolved")
    assert "Pipeline failed for: q_pulsar, q_transit, q_risotto, q_both" in result.output


def _edit_ledger(files: Path, old: str, new: str, query: str = "") -> None:
    path = files / "decision_ledger.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(x.replace(old, new) if query in x else x for x in lines))


def test_a_recorded_answer_to_another_question_is_unresolved(files):
    _edit_ledger(files, '"answers":{"route":', '"answers":{"rout":')

    assert affected(drift(files)) == dict.fromkeys(GENERATED, "unresolved")


def test_a_route_that_skips_the_guardrail_on_purpose_is_compared(files, monkeypatch):
    _edit_ledger(files, '"choice":"hybrid"', '"choice":"massive_context"', "q_risotto")
    assert affected(drift(files)) == {"q_risotto": "unresolved"}  # more candidates to check
    monkeypatch.setattr("tests.drift_workflow.SETTINGS", ())
    monkeypatch.setenv("GUARDRAIL_SKIP_MASSIVE_CONTEXT", "true")

    assert affected(drift(files)) == {"q_risotto": "changed"}


def test_a_query_no_model_answered_in_the_baseline_is_changed_when_one_would_now(files):
    def forget_prompt(baseline: Any) -> None:
        baseline["sampled"]["requests"]["arm"]["q_pulsar"]["generation"][0] = None

    _edit_json(files / "baseline.json", forget_prompt)

    assert affected(drift(files)) == {"q_pulsar": "changed"}


def _forget(files: Path, *queries: str) -> None:
    """As after an accepted change that affected them, on a Kernel Class it was not made on."""

    def forget(baseline: Any) -> None:
        for q in queries:
            del baseline["sampled"]["requests"]["arm"][q]

    _edit_json(files / "baseline.json", forget)


def test_a_query_without_an_entry_on_this_class_is_unresolved(files, monkeypatch):
    """Whatever would be sent for it now: also nothing at all."""
    _forget(files, "q_pulsar", "q_risotto")
    monkeypatch.setattr(
        "lattice_rag.routing.router.is_pure_chitchat", lambda q: q == "hello" or "risotto" in q
    )

    result = drift(files)

    assert affected(result) == dict.fromkeys(["q_pulsar", "q_risotto"], "unresolved")
    assert "No results on this Kernel Class since a change was accepted: q_pulsar, q_risotto" in (
        result.output
    )
    assert "a decision Jev has not been asked for" not in result.output


def test_a_greeting_without_an_entry_is_not_left_out(files):
    _forget(files, "q_hi")

    assert affected(drift(files)) == {"q_hi": "unresolved"}


def test_an_external_redis_is_not_asked(files, monkeypatch):
    """Not even for the FAQ, which answers when generation fails; conftest.py checks."""
    monkeypatch.setenv("REDIS_URL", "redis://redis.example.com:6379/0")
    monkeypatch.setattr(
        "lattice_rag.generation.groq_synthesizer.GroqSynthesizer.generation_request", _refuse
    )

    assert affected(drift(files)) == dict.fromkeys(GENERATED, "unresolved")


def test_a_key_in_the_environment_is_not_used(files):
    """conftest.py fails the test if anything tries to connect."""
    assert affected(drift(files, broken_for="risotto", key="a-key")) == {"q_risotto": "unresolved"}


def test_an_accepted_change_is_no_drift_and_pruning_changes_no_result(files, monkeypatch):
    """Also not for the code from before the change, whose decision is still in the ledger until
    then: a leftover must not answer for it."""
    monkeypatch.setattr("lattice_rag.eval.runner.detect_kernel_class", lambda: "arm")
    assert affected(drift(files, broken_for="risotto")) == {"q_risotto": "unresolved"}

    accepted = drift_workflow.accept(files, models("risotto"), "--reason", "made-up scores")

    assert "Accepted 1 of 5 queries: q_risotto" in accepted.output
    before = [drift(files, broken_for=code).output for code in ("risotto", None)]
    args = ["prune-ledger", "--baseline", str(files / "baseline.json")]
    pruned = CliRunner().invoke(cli.main, args)
    assert "Removed 1 of 9 decisions" in pruned.output
    after = [drift(files, broken_for=code) for code in ("risotto", None)]
    assert affected(after[0]) == {}
    assert affected(after[1]) == {"q_risotto": "unresolved"}
    assert [r.output for r in after] == before


# --- Unknown --------------------------------------------------------------------------------


def _unknown(result: Result, why: str) -> None:
    assert result.exit_code == 0, result.output
    assert "Prompt Drift: unknown" in result.output
    assert why in result.output
    assert "nchanged" not in result.output
    assert "Affected" not in result.output


def test_forcing_graph_context_on_leaves_no_query_unchanged(files):
    result = drift(files, "--graph-context", "on")

    assert affected(result) == dict.fromkeys(GENERATED, "changed")


class OneRelation(_NoEntities):
    """Finds the same relation in every Chunk."""

    def extract_entities_batch(self, texts: list[str]) -> list[list[EntityData]]:
        found = [EntityData("Pulsar", "Object"), EntityData("Neutron star", "Object")]
        return [found for _ in texts]

    def extract_triples(self, text: str, entities: list[EntityData]) -> list[RelationData]:
        return [RelationData("Pulsar", "Neutron star", "IS_A")]


def test_relational_graph_context_changes_only_prompts_that_get_relations(files):
    """The command seeds entities, as the measured run did."""
    result = drift(files, "--graph-context", "relational", extractor=OneRelation)

    assert affected(result) == dict.fromkeys(GENERATED, "changed")
    assert affected(drift(files, "--graph-context", "relational")) == {}


@pytest.mark.parametrize("mode", ["on", "relational"])
def test_graph_context_on_by_default_is_unknown(files, monkeypatch, mode):
    monkeypatch.setattr("tests.drift_workflow.SETTINGS", ())
    monkeypatch.setenv("GRAPH_CONTEXT_IN_PROMPT", mode)

    _unknown(drift(files), f"GRAPH_CONTEXT_IN_PROMPT is `{mode}`")
    assert affected(drift(files, "--graph-context", "off")) == {}


@pytest.mark.parametrize("kernel", ["avx2", None])
def test_a_kernel_class_the_baseline_does_not_cover_is_unknown(files, monkeypatch, kernel):
    monkeypatch.setattr("lattice_rag.eval.drift.detect_kernel_class", lambda: kernel)

    _unknown(drift(files), "Kernel Class")


def test_a_newly_pinned_model_is_unknown(files):
    """Every prompt would go to another model than the one that answered."""
    _edit_json(files / "baseline.json", lambda b: b.update(pinned_model="groq:another"))

    _unknown(drift(files), "measured with another model")


def test_another_gold_set_is_unknown(files):
    path = files / "gold.json"
    path.write_text(path.read_text().replace('"reference"', '"edited"'))

    _unknown(drift(files), "another Gold Set")


def test_a_version_2_baseline_is_unknown():
    root = Path(__file__).resolve().parents[2]
    args = ["--dataset", str(root / "eval_dataset.json")]

    old = Path(__file__).with_name("baseline_v2.json")
    result = CliRunner().invoke(cli.main, ["drift", *args, "--baseline", str(old)])

    _unknown(result, "version 2")


# --- Refused --------------------------------------------------------------------------------


def _edit_json(path: Path, edit: Any) -> None:
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("kernel", ["arm", "avx2"])
@pytest.mark.parametrize(
    ("broken", "why"),
    [
        ("garbled ledger", "malformed at line 1"),
        ("ledger that is not text", "malformed at line 1"),
        ("no such route", "malformed at line 2"),
        ("no ledger", "no Decision Ledger"),
        ("short ledger", "lacks 1 of the 8 decisions"),
        ("garbled baseline", "Invalid baseline"),
        ("no baseline", "not found"),
        ("garbled gold set", "Gold Set"),
    ],
)
def test_a_malformed_ledger_or_baseline_is_an_error(files, monkeypatch, broken, why, kernel):
    """Also where the result would be unknown: the file is as broken there."""
    monkeypatch.setattr("lattice_rag.eval.drift.detect_kernel_class", lambda: kernel)
    ledger, baseline = files / "decision_ledger.jsonl", files / "baseline.json"
    match broken:
        case "garbled ledger":
            ledger.write_text("<<<<<<< HEAD\n" + ledger.read_text())
        case "ledger that is not text":
            ledger.write_bytes(b'{"query_id": "\xff"}\n' + ledger.read_bytes())
        case "no such route":
            _edit_ledger(files, '"choice":"hybrid"', '"choice":"hybird"')
        case "no ledger":
            ledger.unlink()
        case "short ledger":
            ledger.write_text("".join(ledger.read_text().splitlines(keepends=True)[1:]))
        case "garbled baseline":
            _edit_json(baseline, lambda b: b["sampled"].pop("requests"))
        case "no baseline":
            baseline.unlink()
        case "garbled gold set":
            (files / "gold.json").write_text("{")

    result = drift(files)

    assert result.exit_code == 1
    assert why in result.output


def test_a_malformed_ledger_beside_a_version_2_baseline_is_an_error(files):
    _edit_json(files / "baseline.json", lambda b: (b.pop("sampled"), b.update(version="2.0.0")))
    (files / "decision_ledger.jsonl").write_text("{\n")

    result = drift(files)

    assert result.exit_code == 1
    assert "malformed at line 1" in result.output
