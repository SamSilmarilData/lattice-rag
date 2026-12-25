"""Eval Recording (#75): Route decisions, Noul decisions and judgments are replayed from a
local recording, so a repeated eval asks Jev nothing it has already been asked.

The seam is the eval runner over the real orchestrator, with the real router, guardrail and
judge. Only the TypeSafe client behind the recording adapter is fake, and the recording is
a real file on disk.
"""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import AsyncGenerator
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from typesafe_sdk import Choice, Noul, Score, SystemOneResponse

from lattice_rag.eval.recording import EvalRecording, RecordKind
from lattice_rag.eval.runner import EvalRunner
from lattice_rag.eval.triage_gate import JevEvaluator
from lattice_rag.orchestration.graph import RAGOrchestrator
from lattice_rag.retrieval.pipeline import RetrievalResult
from lattice_rag.routing.guardrail import ContextGuardrail
from lattice_rag.routing.router import QueryRouter
from lattice_rag.storage.db import SubgraphResult
from tests.unit.pool_helpers import pool_of

PASS = {
    "faithfulness": 0.5,
    "context_precision": 0.5,
    "answer_relevance": 0.5,
    "answer_correctness": 0.5,
}
JEV = "jev-latest"

pytestmark = pytest.mark.usefixtures("small_gold_sets")
FAKE_KEY = "ts_live_abcdefghijklmnopqrstuvwxyz0123456789"


class FakeJev:
    """A TypeSafe client that answers every question with a fresh random draw, as Jev's
    near-threshold answers vary between identical requests. ``fail`` makes calls raise;
    ``reply`` edits the answers before they are returned."""

    def __init__(self, seed: int, *, route: str = "hybrid") -> None:
        self.rng = random.Random(seed)
        self.route = route
        self.calls: list[dict[str, Any]] = []
        self.fail: Exception | None = None
        self.reply: Any = None
        self.closed = False
        self.api_key = FAKE_KEY

    async def system_one(
        self, state: Any, questions: Any, *, model: str | None = None, **_: Any
    ) -> SystemOneResponse:
        self.calls.append({"state": state, "questions": questions, "model": model})
        await asyncio.sleep(0)  # yield, as a network call does, so calls can overlap
        if self.fail is not None:
            raise self.fail
        answers: dict[str, Any] = {}
        for name, q in questions.items():
            if isinstance(q, Choice):
                answers[name] = {
                    "type": "choice",
                    "choice": self.route,
                    "confidence": 0.9,
                    "probabilities": {self.route: 0.9},
                }
            elif isinstance(q, Noul):
                answers[name] = {"type": "noul", "noul": round(self.rng.random(), 3)}
            elif isinstance(q, Score):
                level = round(self.rng.uniform(2.0, 4.0), 3)
                answers[name] = {
                    "type": "score",
                    "score": level,
                    "confidence": 0.8,
                    "legend": {str(i): c for i, c in enumerate(q.criteria)},
                    "probabilities": {"0": 1.0},
                }
        if self.reply is not None:
            self.reply(answers)
        body = {
            "model": "jev-2026-12",
            "usage": {"input_tokens": 50, "output_tokens": 2},
            "answers": answers,
        }
        return SystemOneResponse.model_validate_json(json.dumps(body))

    async def aclose(self) -> None:
        self.closed = True


CANDIDATES = [
    {"node_id": i, "text": f"Passage {i} about LatticeDB.", "score": 0.9 - i / 10} for i in range(4)
]


class GuardedRetrieval:
    """Retrieval that returns fixed candidates through the real Noul guardrail."""

    def __init__(self, guardrail: ContextGuardrail, candidates: list[dict[str, Any]]) -> None:
        self.guardrail = guardrail
        self.candidates = candidates

    async def execute(self, query: str, route: str = "hybrid", **_: Any) -> RetrievalResult:
        verdict = await self.guardrail.filter_chunks(query, self.candidates)
        return RetrievalResult(
            final_chunks=verdict.chunks,
            graph_context=SubgraphResult(nodes=[], edges=[]),
            low_grounding=verdict.low_grounding,
            unverified=not verdict.verified,
        )


class FixedAnswer:
    """A generator that always answers the same, and remembers every prompt it was given."""

    model = "fixed-model"

    def __init__(self) -> None:
        self.prompts: list[tuple[str, tuple[str, ...]]] = []

    async def synthesize(
        self, query: str, context_chunks: list[dict[str, Any]], *_: Any, **__: Any
    ) -> str:
        self.prompts.append((query, tuple(c["text"] for c in context_chunks)))
        return "LatticeDB is an embedded graph database."

    async def stream(self, *args: Any, **kwargs: Any) -> AsyncGenerator[str, None]:
        yield await self.synthesize(*args, **kwargs)


class Run:
    """One eval process: a fresh recording opened from ``path`` and fresh fake clients."""

    def __init__(
        self,
        path: Path,
        seed: int,
        *,
        candidates: list[dict[str, Any]] = CANDIDATES,
        judge_questions: Any = None,
    ) -> None:
        self.recording = EvalRecording(path)
        self.router_jev = FakeJev(seed)
        self.noul_jev = FakeJev(seed + 1)
        self.judge_jev = FakeJev(seed + 2)
        self.generator = FixedAnswer()
        rec = self.recording
        guardrail = ContextGuardrail(
            threshold=0.5,
            ts_client=rec.typesafe_client(self.noul_jev, RecordKind.NOUL, model=JEV),
        )
        router = QueryRouter(
            ts_client=rec.typesafe_client(self.router_jev, RecordKind.ROUTE, model=JEV)
        )
        embed = MagicMock()
        embed.embed_query = MagicMock(return_value=np.ones(384, dtype=np.float32))
        fallback = MagicMock()
        fallback.find_closest_fallback = AsyncMock(return_value=None)
        self.orchestrator = RAGOrchestrator(
            router=router,
            semantic_cache=MagicMock(),
            fallback_cache=fallback,
            retrieval_pipeline=GuardedRetrieval(guardrail, candidates),  # type: ignore[arg-type]
            chitchat=MagicMock(),
            embedding_service=embed,
            pool=pool_of(groq=self.generator),
        )
        self.evaluator = JevEvaluator(
            client=rec.typesafe_client(self.judge_jev, RecordKind.JUDGMENT, model=JEV)
        )

    @property
    def jev_calls(self) -> int:
        return len(self.router_jev.calls) + len(self.noul_jev.calls) + len(self.judge_jev.calls)

    async def evaluate(self, files: tuple[Path, Path]) -> Any:
        runner = EvalRunner(self.orchestrator, self.evaluator)
        try:
            return await runner.run_evaluation(*files)
        finally:
            self.recording.close()


CORPUS = [{"document_id": "d1", "title": "D", "text": "LatticeDB is embedded."}]


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    items = [
        {
            "id": f"q{i}",
            "query": f"What does LatticeDB do, part {i}?",
            "slice": "factoid",
            "case": "direct",
            "expected_route": "hybrid",
            "reference_answer": "LatticeDB is an embedded graph database.",
            "gold_passages": [{"document_id": "d1", "text": "LatticeDB is embedded"}],
        }
        for i in range(1, 4)
    ]
    ds = tmp_path / "ds.json"
    ds.write_text(
        json.dumps({"version": "3.0.0", "domain": "t", "corpus": CORPUS, "queries": items}),
        encoding="utf-8",
    )
    base = tmp_path / "base.json"
    base.write_text(
        json.dumps(
            {
                "version": "2.0.0",
                "metrics": {},
                "gate_thresholds": {
                    "max_regression_delta": 0.06,
                    "min_query_floor": 0.0,
                    "pass_thresholds": PASS,
                },
            }
        ),
        encoding="utf-8",
    )
    return ds, base


def _scores(report: Any) -> list[tuple[Any, ...]]:
    return [
        (
            r.query_id,
            r.chosen_route,
            r.faithfulness,
            r.context_precision,
            r.answer_relevance,
            r.answer_correctness,
        )
        for r in report.results
    ]


async def test_a_second_identical_run_asks_jev_nothing_and_scores_the_same(tmp_path, files):
    recording = tmp_path / "recording.jsonl"
    first = Run(recording, seed=1)
    first_report = await first.evaluate(files)
    assert first.jev_calls == 9  # a Route, a Noul and a judgment for each of 3 queries

    second = Run(recording, seed=99)  # a different draw, were Jev asked again
    second_report = await second.evaluate(files)

    assert second.jev_calls == 0
    assert _scores(second_report) == _scores(first_report)


async def test_two_replays_build_identical_prompts(tmp_path, files):
    recording = tmp_path / "recording.jsonl"
    await Run(recording, seed=1).evaluate(files)

    replays = [Run(recording, seed=seed) for seed in (7, 8)]
    for replay in replays:
        await replay.evaluate(files)

    assert replays[0].generator.prompts == replays[1].generator.prompts
    assert len(replays[0].generator.prompts) == 3


def _calls_by_kind(run: Run) -> dict[str, int]:
    return {
        "route": len(run.router_jev.calls),
        "noul": len(run.noul_jev.calls),
        "judgment": len(run.judge_jev.calls),
    }


async def test_editing_a_judge_question_asks_judgments_again_and_nothing_else(
    tmp_path, files, monkeypatch
):
    from lattice_rag.eval import triage_gate

    recording = tmp_path / "recording.jsonl"
    await Run(recording, seed=1).evaluate(files)

    edited = dict(triage_gate._METRIC_QUESTIONS)
    edited["faithfulness"] = Score(
        instructions="Rate how faithful the `answer` is to the `context`.",
        criteria=triage_gate.FAITHFULNESS_CRITERIA,
    )
    monkeypatch.setattr(triage_gate, "_METRIC_QUESTIONS", edited)
    rerun = Run(recording, seed=2)
    await rerun.evaluate(files)

    assert _calls_by_kind(rerun) == {"route": 0, "noul": 0, "judgment": 3}


async def test_editing_a_route_criterion_asks_routes_again(tmp_path, files, monkeypatch):
    from lattice_rag.routing import router

    recording = tmp_path / "recording.jsonl"
    await Run(recording, seed=1).evaluate(files)

    criteria = dict(router._ROUTER_CRITERIA)
    criteria["hybrid"] = str(criteria["hybrid"]) + " Prefer it when unsure."
    monkeypatch.setattr(router, "_ROUTER_CRITERIA", criteria)
    rerun = Run(recording, seed=2)
    await rerun.evaluate(files)

    assert _calls_by_kind(rerun) == {"route": 3, "noul": 0, "judgment": 0}


async def test_a_changed_chunk_text_asks_noul_again(tmp_path, files):
    recording = tmp_path / "recording.jsonl"
    await Run(recording, seed=1).evaluate(files)

    changed = [dict(c) for c in CANDIDATES]
    changed[2]["text"] = "Passage 2, reworded."
    rerun = Run(recording, seed=2, candidates=changed)
    await rerun.evaluate(files)

    assert _calls_by_kind(rerun)["route"] == 0
    assert _calls_by_kind(rerun)["noul"] == 3


async def test_reordered_candidates_ask_noul_again(tmp_path, files):
    recording = tmp_path / "recording.jsonl"
    await Run(recording, seed=1).evaluate(files)

    rerun = Run(recording, seed=2, candidates=list(reversed(CANDIDATES)))
    await rerun.evaluate(files)

    assert _calls_by_kind(rerun)["route"] == 0
    assert _calls_by_kind(rerun)["noul"] == 3


async def test_another_requested_model_misses_the_recording(tmp_path):
    recording = EvalRecording(tmp_path / "recording.jsonl")
    jev = FakeJev(1)
    question = {"relevant_0": Noul(instructions="Is chunk_0 relevant?")}
    state = {"query": "q", "chunk_0": "text"}

    await recording.typesafe_client(jev, RecordKind.NOUL, model="jev-a").system_one(state, question)
    await recording.typesafe_client(jev, RecordKind.NOUL, model="jev-a").system_one(state, question)
    await recording.typesafe_client(jev, RecordKind.NOUL, model="jev-b").system_one(state, question)

    assert [c["model"] for c in jev.calls] == ["jev-a", "jev-b"]


def _entries(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def test_a_new_noul_threshold_applies_to_the_replayed_responses(tmp_path):
    recording = EvalRecording(tmp_path / "recording.jsonl")
    jev = FakeJev(3)
    client = recording.typesafe_client(jev, RecordKind.NOUL, model=JEV)
    strict = await ContextGuardrail(threshold=0.9, ts_client=client).filter_chunks("q", CANDIDATES)
    lenient = await ContextGuardrail(threshold=0.0, ts_client=client).filter_chunks("q", CANDIDATES)

    assert len(jev.calls) == 1
    assert len(lenient.chunks) == len(CANDIDATES)
    assert len(strict.chunks) < len(CANDIDATES)


async def test_route_and_noul_entries_carry_sample_zero_and_judgments_none(tmp_path, files):
    recording = tmp_path / "recording.jsonl"
    await Run(recording, seed=1).evaluate(files)

    entries = _entries(recording)
    assert {(e["kind"], e.get("sample")) for e in entries} == {
        ("route", 0),
        ("noul", 0),
        ("judgment", None),
    }
    assert {e["query_id"] for e in entries} == {"q1", "q2", "q3"}
    assert all("sample" not in e for e in entries if e["kind"] == "judgment")
    for e in entries:
        assert isinstance(e["latency_ms"], float) and e["latency_ms"] >= 0
        assert datetime.fromisoformat(e["time"]).tzinfo is not None


async def test_a_failed_call_is_not_recorded(tmp_path, files):
    recording = tmp_path / "recording.jsonl"
    run = Run(recording, seed=1)
    run.noul_jev.fail = RuntimeError("503 from Jev")
    run.judge_jev.fail = RuntimeError("503 from Jev")
    report = await run.evaluate(files)

    assert all(r.error == "judge_error" for r in report.results)
    assert {e["kind"] for e in _entries(recording)} == {"route"}


async def test_a_router_fallback_is_not_recorded(tmp_path, files):
    recording = tmp_path / "recording.jsonl"
    run = Run(recording, seed=1)
    run.router_jev.route = "no_such_route"  # the router falls back to an unverified hybrid
    report = await run.evaluate(files)

    assert not any(r.route_verified for r in report.results)
    assert "route" not in {e["kind"] for e in _entries(recording)}


async def test_a_truncated_last_line_is_skipped_with_a_warning(tmp_path, structlog_lines):
    path = tmp_path / "recording.jsonl"
    recording = EvalRecording(path)
    jev = FakeJev(1)
    questions = {"relevant_0": Noul(instructions="Is chunk_0 relevant?")}
    for text in ("a", "b"):
        await recording.typesafe_client(jev, RecordKind.NOUL, model=JEV).system_one(
            {"query": "q", "chunk_0": text}, questions
        )
    recording.close()
    whole = path.read_bytes()
    path.write_bytes(whole[: whole.rindex(b"\n", 0, len(whole) - 1) + 20])  # cut line 2

    reopened = EvalRecording(path)
    assert len(reopened) == 1
    assert any("truncated" in m for m in structlog_lines())
    # The next entry starts a clean line, so the file still loads whole
    await reopened.typesafe_client(jev, RecordKind.NOUL, model=JEV).system_one(
        {"query": "q", "chunk_0": "c"}, questions
    )
    reopened.close()
    assert len(EvalRecording(path)) == 2


async def test_the_first_value_recorded_for_a_key_wins(tmp_path):
    path = tmp_path / "recording.jsonl"
    questions = {"relevant_0": Noul(instructions="Is chunk_0 relevant?")}
    state = {"query": "q", "chunk_0": "a"}
    first = EvalRecording(path)
    answer = await first.typesafe_client(FakeJev(1), RecordKind.NOUL, model=JEV).system_one(
        state, questions
    )
    first.close()
    # A duplicate line, as a merge of two recordings would leave
    line = path.read_text(encoding="utf-8").splitlines()[0]
    later = json.loads(line)
    later["response"]["relevant_0"]["noul"] = 0.123456
    path.write_text(line + "\n" + json.dumps(later) + "\n", encoding="utf-8")

    replayed = (
        await EvalRecording(path)
        .typesafe_client(FakeJev(2), RecordKind.NOUL, model=JEV)
        .system_one(state, questions)
    )

    assert replayed.nouls["relevant_0"].noul == answer.nouls["relevant_0"].noul
    assert len(_entries(path)) == 2  # replaying writes nothing


async def test_only_allowlisted_fields_reach_the_file_and_no_key(tmp_path, files):
    from lattice_rag.security import REDACT_PATTERN

    recording = tmp_path / "recording.jsonl"
    await Run(recording, seed=1).evaluate(files)

    text = recording.read_text(encoding="utf-8")
    assert FAKE_KEY not in text
    assert not REDACT_PATTERN.search(text)
    allowed = {
        "key", "kind", "sample", "query_id", "requested_model", "response_model",
        "response", "usage", "time", "latency_ms",
    }  # fmt: skip
    for entry in _entries(recording):
        assert set(entry) <= allowed
    assert "Passage 1 about LatticeDB" not in text  # requests are hashed, never stored


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[2] / ".git").exists(), reason="needs a git checkout"
)
def test_the_working_recording_is_gitignored():
    import subprocess

    from lattice_rag.eval_command import DEFAULT_EVAL_RECORDING

    ignored = subprocess.run(
        ["git", "check-ignore", "-q", DEFAULT_EVAL_RECORDING], check=False
    ).returncode
    assert ignored == 0


def test_only_eval_commands_wire_a_recording():
    src = Path(__file__).resolve().parents[2] / "src" / "lattice_rag"

    def users(module: str) -> list[str]:
        return sorted(
            str(p.relative_to(src))
            for p in src.rglob("*.py")
            if module in p.read_text(encoding="utf-8")
        )

    # fill-ledger uses only its request keys (#84)
    ledger = ["eval/drift.py", "eval/ledger.py", "eval/ledger_fill.py"]
    # The weekly check only reads the published one (#88)
    check = ["eval/provider_check.py", "eval/publishing.py", "harness.py"]
    assert users("eval.recording") == [
        "eval/access.py",
        *ledger,
        "eval/measurement.py",
        *check,
        "provider_check_command.py",
    ]
    assert users("eval.ledger") == [
        "accept_command.py",
        "cli.py",
        "drift_command.py",
        "eval/drift.py",
        "eval/ledger_fill.py",
        "eval/measurement.py",
    ]
    assert users("eval.drift") == ["drift_command.py", "eval/drift_report.py"]
    assert users("eval.publishing") == ["provider_check_command.py", "recording_command.py"]
    commands = ["accept_command.py", "cli.py", "compare_command.py", "eval_command.py"]
    assert users("eval.measurement") == commands
    assert users("eval.access") == ["eval_command.py"]


QUESTION = {"relevant_0": Noul(instructions="Is chunk_0 relevant?")}


def _noul_client(recording: EvalRecording, jev: FakeJev, model: str = JEV) -> Any:
    return recording.typesafe_client(jev, RecordKind.NOUL, model=model)


async def test_a_model_the_caller_names_is_requested_and_keyed(tmp_path):
    path = tmp_path / "recording.jsonl"
    recording = EvalRecording(path)
    jev = FakeJev(1)
    client = _noul_client(recording, jev)

    await client.system_one({"query": "q"}, QUESTION, model="jev-other")
    await client.system_one({"query": "q"}, QUESTION)

    assert [c["model"] for c in jev.calls] == ["jev-other", JEV]
    assert [e["requested_model"] for e in _entries(path)] == ["jev-other", JEV]


async def test_a_replayed_response_keeps_its_model_and_usage(tmp_path):
    path = tmp_path / "recording.jsonl"
    asked = await _noul_client(EvalRecording(path), FakeJev(1)).system_one({"query": "q"}, QUESTION)

    replayed = await _noul_client(EvalRecording(path), FakeJev(2)).system_one(
        {"query": "q"}, QUESTION
    )

    assert replayed.model == asked.model == "jev-2026-12"
    assert replayed.usage == asked.usage
    assert replayed.usage.input_tokens == 50


async def test_each_entry_is_on_disk_as_soon_as_its_call_returns(tmp_path):
    path = tmp_path / "new" / "dir" / "recording.jsonl"  # created on the first entry
    recording = EvalRecording(path)

    await _noul_client(recording, FakeJev(1)).system_one({"query": "q"}, QUESTION)

    assert len(_entries(path)) == 1  # before close()
    recording.close()


async def test_a_whole_last_entry_without_its_newline_is_kept_and_ended(tmp_path):
    path = tmp_path / "recording.jsonl"
    recording = EvalRecording(path)
    await _noul_client(recording, FakeJev(1)).system_one({"query": "a"}, QUESTION)
    recording.close()
    path.write_bytes(path.read_bytes().rstrip(b"\n"))

    reopened = EvalRecording(path)
    assert len(reopened) == 1
    await _noul_client(reopened, FakeJev(2)).system_one({"query": "b"}, QUESTION)
    reopened.close()

    assert len(EvalRecording(path)) == 2


async def test_blank_lines_are_skipped_and_the_entries_after_them_kept(tmp_path):
    path = tmp_path / "recording.jsonl"
    recording = EvalRecording(path)
    for query in ("a", "b"):
        await _noul_client(recording, FakeJev(1)).system_one({"query": query}, QUESTION)
    recording.close()
    first, second = path.read_text(encoding="utf-8").splitlines()
    path.write_text(f"{first}\n\n{second}\n", encoding="utf-8")

    assert len(EvalRecording(path)) == 2
    assert path.read_text(encoding="utf-8") == f"{first}\n\n{second}\n"  # left as it was


def test_a_malformed_line_before_the_last_refuses_the_file_and_keeps_it(tmp_path):
    path = tmp_path / "recording.jsonl"
    path.write_text('not json\n{"also": "bad"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="malformed at line 1"):
        EvalRecording(path)
    assert path.read_text(encoding="utf-8") == 'not json\n{"also": "bad"}\n'


def _wrong_type(answers: dict[str, Any]) -> None:
    answers["relevant_0"] = {
        "type": "choice",
        "choice": "x",
        "confidence": 1.0,
        "probabilities": {},
    }


@pytest.mark.parametrize(
    "reply", [_wrong_type, lambda answers: answers.clear()], ids=["wrong type", "missing"]
)
async def test_a_question_left_unanswered_is_not_recorded(tmp_path, reply):
    path = tmp_path / "recording.jsonl"
    jev = FakeJev(1)
    jev.reply = reply

    await _noul_client(EvalRecording(path), jev).system_one({"query": "q"}, QUESTION)

    assert not path.exists()


async def test_a_route_label_in_another_case_is_still_a_route(tmp_path):
    from lattice_rag.routing.router import QueryRouter

    path = tmp_path / "recording.jsonl"
    jev = FakeJev(1, route=" Hybrid ")
    router = QueryRouter(
        ts_client=EvalRecording(path).typesafe_client(jev, RecordKind.ROUTE, model=JEV)
    )

    decision = await router.route_query("What does LatticeDB store?")

    assert decision.route == "hybrid"
    assert [e["kind"] for e in _entries(path)] == ["route"]


async def test_two_identical_calls_in_flight_record_one_entry(tmp_path):
    path = tmp_path / "recording.jsonl"
    client = _noul_client(EvalRecording(path), FakeJev(1))

    jev = client._client
    await asyncio.gather(*(client.system_one({"query": "q"}, QUESTION) for _ in range(2)))

    assert len(jev.calls) == 2  # both missed: they were in flight together
    assert len(_entries(path)) == 1


async def test_closing_the_adapter_closes_the_client_it_wraps(tmp_path):
    jev = FakeJev(1)

    await _noul_client(EvalRecording(tmp_path / "r.jsonl"), jev).aclose()

    assert jev.closed


async def test_a_call_outside_an_eval_query_has_no_query_id(tmp_path):
    from lattice_rag.eval.current_query import working_on

    path = tmp_path / "recording.jsonl"
    client = _noul_client(EvalRecording(path), FakeJev(1))
    with working_on("q7"):
        await client.system_one({"query": "a"}, QUESTION)
    await client.system_one({"query": "b"}, QUESTION)

    assert [e.get("query_id") for e in _entries(path)] == ["q7", None]


async def test_a_new_contradiction_veto_applies_to_replayed_judgments(tmp_path, monkeypatch):
    from lattice_rag.eval import triage_gate

    path = tmp_path / "recording.jsonl"
    jev = FakeJev(1)
    jev.reply = lambda answers: answers.update(contradiction={"type": "noul", "noul": 0.5})
    judge_args = {
        "query": "q",
        "retrieved_chunks": ["LatticeDB is embedded."],
        "generated_answer": "LatticeDB is embedded.",
        "ground_truth": "LatticeDB is embedded.",
    }
    recording = EvalRecording(path)
    judge = JevEvaluator(client=recording.typesafe_client(jev, RecordKind.JUDGMENT, model=JEV))
    vetoed = await judge.evaluate_query(**judge_args)

    monkeypatch.setattr(triage_gate, "CONTRADICTION_VETO", 0.9)
    replayed = await judge.evaluate_query(**judge_args)

    assert len(jev.calls) == 1
    assert vetoed.faithfulness == 0.0
    assert replayed.faithfulness is not None and replayed.faithfulness > 0.0


async def test_an_interrupted_run_resumes_without_repeating_a_recorded_call(tmp_path, files):
    recording = tmp_path / "recording.jsonl"
    interrupted = Run(recording, seed=1)
    runner = EvalRunner(interrupted.orchestrator, interrupted.evaluator)
    await runner.run_evaluation(*files, limit=2)  # stopped after two of three queries
    interrupted.recording.close()

    resumed = Run(recording, seed=2)
    await resumed.evaluate(files)

    assert _calls_by_kind(resumed) == {"route": 1, "noul": 1, "judgment": 1}


async def test_a_closed_recording_appends_when_it_records_again(tmp_path):
    path = tmp_path / "recording.jsonl"
    recording = EvalRecording(path)
    client = _noul_client(recording, FakeJev(1))
    await client.system_one({"query": "a"}, QUESTION)
    recording.close()

    await client.system_one({"query": "b"}, QUESTION)
    recording.close()

    assert [e["kind"] for e in _entries(path)] == ["noul", "noul"]


async def test_the_same_state_in_another_key_order_replays(tmp_path):
    jev = FakeJev(1)
    client = _noul_client(EvalRecording(tmp_path / "r.jsonl"), jev)

    await client.system_one({"query": "q", "chunk_0": "a"}, QUESTION)
    await client.system_one({"chunk_0": "a", "query": "q"}, QUESTION)

    assert len(jev.calls) == 1


async def test_the_same_request_from_another_caller_misses(tmp_path):
    recording = EvalRecording(tmp_path / "r.jsonl")
    jev = FakeJev(1)
    state = {"query": "q"}

    await recording.typesafe_client(jev, RecordKind.NOUL, model=JEV).system_one(state, QUESTION)
    await recording.typesafe_client(jev, RecordKind.ROUTE, model=JEV).system_one(state, QUESTION)

    assert len(jev.calls) == 2


async def test_an_entry_records_how_long_jev_took(tmp_path, monkeypatch):
    from lattice_rag.eval import recording as recording_module

    ticks = iter([10.0, 10.25])
    monkeypatch.setattr(recording_module, "perf_counter", lambda: next(ticks))
    path = tmp_path / "recording.jsonl"

    await _noul_client(EvalRecording(path), FakeJev(1)).system_one({"query": "q"}, QUESTION)

    assert _entries(path)[0]["latency_ms"] == 250.0


async def test_a_miss_sends_jev_exactly_what_the_caller_asked(tmp_path):
    jev = FakeJev(1)
    state = {"query": "q", "chunk_0": "a"}

    await _noul_client(EvalRecording(tmp_path / "r.jsonl"), jev).system_one(state, QUESTION)

    [call] = jev.calls
    assert call["state"] == state
    assert call["questions"] == QUESTION


async def test_a_new_key_format_misses_every_older_entry(tmp_path, monkeypatch):
    from lattice_rag.eval import recording as recording_module

    path = tmp_path / "recording.jsonl"
    await _noul_client(EvalRecording(path), FakeJev(1)).system_one({"query": "q"}, QUESTION)

    monkeypatch.setattr(recording_module, "KEY_FORMAT", "2")
    jev = FakeJev(2)
    await _noul_client(EvalRecording(path), jev).system_one({"query": "q"}, QUESTION)

    assert len(jev.calls) == 1
