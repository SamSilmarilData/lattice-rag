"""Replayed answers and resumed runs (#76): an answer is generated again only when the request
sent to the Pinned Eval Model has changed.

The seam is the eval runner over the real orchestrator, router, guardrail, judge and Groq
adapter. Jev and Groq's HTTP transport are fake, and the recording is a real file on disk.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import numpy as np
import pytest

from lattice_rag.eval.cost import TokenBudget
from lattice_rag.eval.current_query import current_sample
from lattice_rag.eval.pinned_model import PinnedModel
from lattice_rag.eval.recording import EvalRecording, RecordKind
from lattice_rag.eval.runner import EvalRunner
from lattice_rag.eval.triage_gate import JevEvaluator
from lattice_rag.generation.groq_synthesizer import GroqSynthesizer
from lattice_rag.generation.resilient_synthesizer import ProviderOutcome
from lattice_rag.orchestration.graph import RAGOrchestrator
from lattice_rag.retrieval.pipeline import RetrievalResult
from lattice_rag.routing.guardrail import ContextGuardrail
from lattice_rag.routing.router import QueryRouter
from lattice_rag.storage.db import SubgraphResult
from lattice_rag.vocabulary import GenerationProvider
from tests.unit.test_eval_recording import JEV, FakeJev

pytestmark = pytest.mark.usefixtures("small_gold_sets")

MODEL = "qwen/qwen3.8-27b"
LABEL = f"groq:{MODEL}"
GROQ_KEY = "gsk_dummy_key_for_answer_replay_tests"
PASS = {
    "faithfulness": 0.5,
    "context_precision": 0.5,
    "answer_relevance": 0.5,
    "answer_correctness": 0.5,
}


class FakeGroq:
    """Groq's HTTP API: answers name the query, ``name`` and any further Sample, so no two
    runs or Samples answer alike.

    ``script`` holds, per call, changes to the response body, or a whole response to send
    instead; calls past its end answer normally. ``headers`` go with every answer.
    """

    def __init__(self, name: str, *script: Any, headers: dict[str, str] | None = None) -> None:
        self.name = name
        self.script = list(script)
        self.headers = headers or {}
        self.bodies: list[dict[str, Any]] = []

    @property
    def questions(self) -> list[str]:
        """Which query (``q1``) each call was for."""
        return [
            "q" + b["messages"][1]["content"].split("part ")[-1].split("?")[0] for b in self.bodies
        ]

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        step = self.script.pop(0) if self.script else {}
        if isinstance(step, httpx.Response):
            return step
        drawn = f"{self.name}, sample {sample}," if (sample := current_sample()) else self.name
        text = step.get("text", f"{drawn} on {self.questions[-1]} [Chunk 1].")
        body = {
            "id": "c1",
            "object": "chat.completion",
            "created": 1,
            "model": f"{MODEL}-0001",
            "system_fingerprint": "fp_1",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": step.get("finish_reason", "stop"),
                }
            ],
            "usage": step.get(
                "usage", {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
            ),
        }
        for name in step.get("without", ()):
            del body[name]
        return httpx.Response(200, json=body, headers=self.headers)


class Jev(FakeJev):
    """Draws again for every run ``name`` and request, but the same for both alike, so a
    resumed run can be compared with an uninterrupted one."""

    def __init__(self, name: str) -> None:
        super().__init__(0)
        self.name = name

    async def system_one(self, state: Any, questions: Any, **kwargs: Any) -> Any:
        self.rng.seed(self.name + json.dumps(state, sort_keys=True))
        return await super().system_one(state, questions, **kwargs)


class Retrieval:
    """Fixed candidates per query, through the real Noul guardrail."""

    def __init__(self, guardrail: ContextGuardrail, chunks: dict[str, str]) -> None:
        self.guardrail = guardrail
        self.chunks = chunks

    async def execute(self, query: str, route: str = "hybrid", **_: Any) -> RetrievalResult:
        part = query.split("part ")[-1].rstrip("?")
        texts = [self.chunks["shared"], self.chunks[f"q{part}"]]
        candidates = [{"node_id": i, "text": t, "score": 0.9} for i, t in enumerate(texts)]
        verdict = await self.guardrail.filter_chunks(query, candidates)
        return RetrievalResult(
            final_chunks=verdict.chunks,
            graph_context=SubgraphResult(nodes=[], edges=[]),
            low_grounding=verdict.low_grounding,
            unverified=not verdict.verified,
        )


CHUNKS = {"shared": "LatticeDB is embedded."} | {f"q{i}": f"Fact {i}." for i in range(1, 7)}


class Clock:
    """A clock that only waits move, and the waits asked of it."""

    def __init__(self) -> None:
        self.now = 0.0
        self.waits: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds


class Run:
    """One eval process: the recording opened from ``path`` and fresh fake providers."""

    def __init__(
        self,
        path: Path,
        name: str,
        *script: Any,
        chunks: dict[str, str] = CHUNKS,
        headers: dict[str, str] | None = None,
        model: str = MODEL,
        max_tokens: int = 512,
        pace: float = 0.0,
        may_call: frozenset[RecordKind] = frozenset(RecordKind),
        token_cap: int | None = None,
    ) -> None:
        self.recording = rec = EvalRecording(path, may_call=may_call)
        self.groq = FakeGroq(name, *script, headers=headers)
        self.clock = Clock()
        self.pinned = PinnedModel(
            GenerationProvider.GROQ,
            model,
            GroqSynthesizer(
                api_key=GROQ_KEY,
                model=model,
                max_tokens=max_tokens,
                transport=httpx.MockTransport(self.groq),
            ),
            fixed_pace_seconds=pace,
            sleep=self.clock.sleep,
            clock=self.clock,
            budget=(
                None
                if token_cap is None
                else TokenBudget(token_cap, rec.token_estimator(GenerationProvider.GROQ, model))
            ),
        )
        self.jev = {kind: Jev(name) for kind in RecordKind if kind != "generation"}
        self.jev[RecordKind.NOUL].reply = lambda answers: [
            a.update(noul=0.9) for a in answers.values()
        ]
        self.judged: dict[str, str] = {}
        member = rec.pool_member(self.pinned)
        fallback = MagicMock()
        fallback.find_closest_fallback = AsyncMock(return_value=None)
        embed = MagicMock()
        embed.embed_query = MagicMock(return_value=np.ones(384, dtype=np.float32))
        guardrail = ContextGuardrail(threshold=0.5, ts_client=self._recorded(RecordKind.NOUL))
        self.orchestrator = RAGOrchestrator(
            router=QueryRouter(ts_client=self._recorded(RecordKind.ROUTE)),
            semantic_cache=MagicMock(),
            fallback_cache=fallback,
            retrieval_pipeline=Retrieval(guardrail, chunks),  # type: ignore[arg-type]
            chitchat=MagicMock(handle=AsyncMock(return_value="Hello!")),
            embedding_service=embed,
            pool=(member,),
            synthesizer=self.pinned.synthesizer(fallback, max_tokens, member=member),
        )

    def _recorded(self, kind: RecordKind) -> Any:
        return self.recording.typesafe_client(self.jev[kind], kind, model=JEV)

    async def evaluate(self, files: tuple[Path, Path], **options: Any) -> Any:
        """The report of sample 0."""
        [report] = await self.evaluate_samples(files, 1, **options)
        return report

    async def evaluate_samples(self, files: tuple[Path, Path], samples: int, **options: Any) -> Any:
        evaluator = JevEvaluator(client=self._recorded(RecordKind.JUDGMENT))
        judge = evaluator.evaluate_query

        async def judge_and_keep(**kwargs: Any) -> Any:
            self.judged[kwargs["query"]] = kwargs["generated_answer"]
            return await judge(**kwargs)

        evaluator.evaluate_query = judge_and_keep  # type: ignore[method-assign]
        runner = EvalRunner(
            self.orchestrator,
            evaluator,
            pinned=self.pinned,
            sleep=self.clock.sleep,
            recorded_answers=self.recording.answered_queries(
                self.pinned.provider, self.pinned.model
            ),
        )
        try:
            return await runner.run_samples(*files, samples=samples, **options)
        finally:
            self.recording.close()


def write_files(folder: Path, queries: int = 3, *, greeting: bool = False) -> tuple[Path, Path]:
    """A Gold Set of factoid queries ``q1``... (and chitchat ``hi``) and a baseline."""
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
        for i in range(1, queries + 1)
    ]
    if greeting:
        items.append(
            {
                "id": "hi",
                "query": "hello",
                "slice": "chitchat",
                "case": "direct",
                "expected_route": "chitchat",
                "reference_answer": "A greeting.",
                "gold_passages": [],
            }
        )
    corpus = [{"document_id": "d1", "title": "D", "text": "LatticeDB is embedded."}]
    ds = folder / "ds.json"
    ds.write_text(
        json.dumps({"version": "3.0.0", "domain": "t", "corpus": corpus, "queries": items}),
        encoding="utf-8",
    )
    base = folder / "base.json"
    gates = {"max_regression_delta": 0.06, "min_query_floor": 0.0, "pass_thresholds": PASS}
    base.write_text(
        json.dumps({"version": "2.0.0", "metrics": {}, "gate_thresholds": gates}),
        encoding="utf-8",
    )
    return ds, base


@pytest.fixture
def files(tmp_path: Path) -> Any:
    return functools.partial(write_files, tmp_path)


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "recording.jsonl"


def _outcome(report: Any) -> list[tuple[Any, ...]]:
    """What a report says about each query, except what this run paid for it."""
    return [
        (
            r.query_id, r.passed, r.error, r.chosen_route, r.provider, r.model,
            r.faithfulness, r.context_precision, r.answer_relevance, r.answer_correctness,
        )
        for r in report.results
    ]  # fmt: skip


def _answers(path: Path) -> list[dict[str, Any]]:
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [e for e in entries if e["kind"] == "generation"]


async def test_a_second_identical_run_generates_nothing_and_reports_the_same(path, files):
    first = Run(path, "first")
    first_report = await first.evaluate(files())
    assert first.groq.questions == ["q1", "q2", "q3"]

    second = Run(path, "second")
    second_report = await second.evaluate(files())

    assert second.groq.bodies == []
    assert second.judged == first.judged
    assert _outcome(second_report) == _outcome(first_report)
    assert second_report.answers_by_model == first_report.answers_by_model == {LABEL: 3}


async def test_a_changed_chunk_regenerates_only_the_queries_that_were_given_it(path, files):
    await Run(path, "first").evaluate(files())

    rerun = Run(path, "second", chunks={**CHUNKS, "q2": "Fact 2, reworded."})
    await rerun.evaluate(files())

    assert rerun.groq.questions == ["q2"]


async def test_a_changed_chunk_that_noul_drops_regenerates_nothing(path, files):
    def drop_the_second(answers: dict[str, Any]) -> None:
        for name, answer in answers.items():
            answer["noul"] = 0.1 if name.endswith("1") else 0.9

    first = Run(path, "first")
    first.jev[RecordKind.NOUL].reply = drop_the_second
    await first.evaluate(files())
    assert "Fact 2" not in first.groq.bodies[1]["messages"][1]["content"]

    rerun = Run(path, "second", chunks={**CHUNKS, "q2": "Fact 2, reworded."})
    rerun.jev[RecordKind.NOUL].reply = drop_the_second
    await rerun.evaluate(files())

    assert len(rerun.jev[RecordKind.NOUL].calls) == 1  # asked again about the new candidates
    assert rerun.groq.bodies == []  # but the prompt is the same


async def test_an_edited_system_prompt_regenerates_every_answer(path, files, monkeypatch):
    from lattice_rag.generation import prompt

    await Run(path, "first").evaluate(files())

    monkeypatch.setattr(prompt, "SYSTEM_PROMPT", prompt.SYSTEM_PROMPT + "\n- Be kind.")
    rerun = Run(path, "second")
    await rerun.evaluate(files())

    assert rerun.groq.questions == ["q1", "q2", "q3"]


@pytest.mark.parametrize("change", [{"model": "openai/gpt-oss-120b"}, {"max_tokens": 600}])
async def test_another_model_or_answer_budget_regenerates_every_answer(path, files, change):
    await Run(path, "first").evaluate(files())

    rerun = Run(path, "second", **change)
    await rerun.evaluate(files())

    assert len(rerun.groq.bodies) == 3


def test_the_key_covers_the_provider_every_parameter_and_the_sample():
    from lattice_rag.eval.recording import generation_key

    request = {"model": "m", "messages": [{"role": "user", "content": "q"}], "max_tokens": 5}
    groq, gemini = GenerationProvider.GROQ, GenerationProvider.GEMINI
    keys = [
        generation_key(groq, request, 0),
        generation_key(gemini, request, 0),
        generation_key(groq, request, 1),
        generation_key(groq, {**request, "model": "n"}, 0),
        generation_key(groq, {**request, "max_tokens": 6}, 0),
        generation_key(groq, {**request, "temperature": 0}, 0),
        generation_key(groq, {**request, "messages": [{"role": "user", "content": "r"}]}, 0),
    ]

    assert len(set(keys)) == len(keys)
    assert generation_key(groq, dict(reversed(request.items())), 0) == keys[0]


async def test_a_gemini_thinking_setting_is_part_of_the_request(path):
    """Gemini is the default pinned model, and its config holds SDK types, not only JSON."""
    from google.genai import types

    from lattice_rag.generation.gemini_synthesizer import GeminiSynthesizer

    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(
        return_value=types.GenerateContentResponse(
            model_version="gemini-0001",
            candidates=[
                types.Candidate(
                    content=types.Content(parts=[types.Part(text="Hi.")]),
                    finish_reason=types.FinishReason.STOP,
                )
            ],
        )
    )
    recording = EvalRecording(path)

    async def ask(thinking: str) -> str:
        adapter = GeminiSynthesizer(model="gemini-m", client=client, thinking=thinking)
        pinned = PinnedModel(GenerationProvider.GEMINI, "gemini-m", adapter, fixed_pace_seconds=0)
        return str(await recording.pool_member(pinned).client.synthesize("q", []))

    assert [await ask("minimal"), await ask("minimal"), await ask("high")] == ["Hi."] * 3
    recording.close()

    assert client.aio.models.generate_content.await_count == 2
    entries = _answers(path)
    levels = [e["request"]["config"]["thinking_config"]["thinking_level"] for e in entries]
    assert levels == ["MINIMAL", "HIGH"]
    assert entries[0]["response_model"] == "gemini-0001"
    assert len(EvalRecording(path)) == 2  # the entries load again


# --- Resuming ------------------------------------------------------------------------------


async def test_a_run_stopped_by_the_daily_limit_continues_where_it_stopped(path, files, tmp_path):
    refusal = httpx.Response(429, headers={"retry-after": "3600"}, json={"error": {}})
    stopped = Run(path, "groq", {}, refusal)
    stopped_report = await stopped.evaluate(files())
    assert stopped_report.completion == "daily_limit"
    assert stopped_report.not_reached == ["q2", "q3"]

    resumed = Run(path, "groq")
    report = await resumed.evaluate(files())

    assert resumed.groq.questions == ["q2", "q3"]
    assert [r.replayed for r in report.results] == [True, False, False]
    assert (report.completion, report.not_reached) == ("complete", [])

    whole = Run(tmp_path / "other.jsonl", "groq")
    whole_report = await whole.evaluate(files())
    assert resumed.judged == whole.judged
    assert _outcome(report) == _outcome(whole_report)
    paid_for = {"results", "usage_by_model", "total_usage", "saved_usage"}
    for name in set(report.__struct_fields__) - paid_for:
        assert getattr(report, name) == getattr(whole_report, name), name


async def test_an_answer_is_kept_when_the_run_is_killed_before_it_is_judged(path, files):
    class Killed(BaseException):
        pass

    killed = Run(path, "first")
    killed.jev[RecordKind.JUDGMENT].fail = Killed()  # type: ignore[assignment]
    with pytest.raises(Killed):
        await killed.evaluate(files(1))

    resumed = Run(path, "second")
    await resumed.evaluate(files(1))

    assert resumed.groq.bodies == []
    assert len(resumed.jev[RecordKind.JUDGMENT].calls) == 1


async def test_recorded_answers_do_not_stop_a_run_as_short_of_requests(path, files):
    """The one request left after q1 covers q2, though four queries are still to go."""
    await Run(path, "first").evaluate(files(5))

    left = {"x-ratelimit-remaining-requests": "1"}
    changed = {**CHUNKS, "q1": "Fact 1, reworded.", "q2": "Fact 2, reworded."}
    rerun = Run(path, "second", chunks=changed, headers=left)
    report = await rerun.evaluate(files(5))

    assert rerun.groq.questions == ["q1", "q2"]
    assert report.completion == "complete"


async def test_unrecorded_answers_still_stop_a_run_as_short_of_requests(path, files):
    await Run(path, "first").evaluate(files(5), limit=2)

    left = {"x-ratelimit-remaining-requests": "1"}
    rerun = Run(path, "second", chunks={**CHUNKS, "q1": "Fact 1, reworded."}, headers=left)
    report = await rerun.evaluate(files(5))

    assert report.completion == "short_of_requests"
    assert rerun.groq.questions == ["q1"]


async def test_replayed_answers_between_failures_do_not_hide_a_provider_that_is_down(path, files):
    changed = {f"q{i}": f"Fact {i}, reworded." for i in (1, 3, 5)}
    await Run(path, "first").evaluate(files(6))

    rerun = Run(path, "second", *[httpx.Response(503, json={})] * 12, chunks={**CHUNKS, **changed})
    report = await rerun.evaluate(files(6))

    assert report.completion == "provider_down"
    assert report.not_reached == ["q6"]


async def test_replayed_queries_do_not_wait_for_pacing(path, files):
    first = Run(path, "first", pace=6.0)
    await first.evaluate(files())
    assert first.clock.waits == [6.0, 6.0]

    second = Run(path, "second", pace=6.0, chunks={**CHUNKS, "q3": "Fact 3, reworded."})
    await second.evaluate(files())

    assert second.groq.questions == ["q3"]
    assert second.clock.waits == []


async def test_time_spent_replaying_counts_toward_a_limits_reset(path, files):
    """q1 leaves no requests for 130 s. Replaying q2 and q3 takes 100 s of that, so q4 waits
    the 30 s left: not 130 s, which would read as the daily limit."""
    await Run(path, "first").evaluate(files(4))

    spent = {"x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "130"}
    changed = {**CHUNKS, "q1": "Fact 1, reworded.", "q4": "Fact 4, reworded."}
    rerun = Run(path, "second", chunks=changed, headers=spent)
    judge = rerun.jev[RecordKind.JUDGMENT]
    replay = rerun.recording.lookup

    def slow_replay(key: str) -> Any:
        entry = replay(key)
        if entry is not None and entry.kind is RecordKind.GENERATION:
            rerun.clock.now += 50
        return entry

    rerun.recording.lookup = slow_replay  # type: ignore[method-assign]
    report = await rerun.evaluate(files(4))

    assert rerun.groq.questions == ["q1", "q4"]
    assert rerun.clock.waits == [30.0]
    assert report.completion == "complete"
    assert len(judge.calls) == 2


# --- What is recorded ----------------------------------------------------------------------


async def test_an_answer_cut_off_by_the_length_limit_is_recorded_and_marked(path, files, caplog):
    await Run(path, "first", {"finish_reason": "length"}).evaluate(files(2))

    assert [(e["finish_reason"], e.get("truncated", False)) for e in _answers(path)] == [
        ("length", True),
        ("stop", False),
    ]
    caplog.clear()
    replay = Run(path, "second")
    await replay.evaluate(files(2))
    assert replay.groq.bodies == []
    # Users would get a cut answer, so its replay is reported as one too
    assert [r.message for r in caplog.records].count("generation_truncated") == 1


@pytest.mark.parametrize(
    ("step", "error"),
    [
        (httpx.Response(503, json={}), "provider_degraded"),
        ({"text": "  "}, "no_answer_text"),
    ],
)
async def test_a_failure_or_degraded_answer_is_not_recorded(path, files, step, error):
    first = Run(path, "first", step, step)
    report = await first.evaluate(files(1))
    assert report.results[0].error == error
    assert report.results[0].replayed is None
    assert _answers(path) == []

    second = Run(path, "second")
    await second.evaluate(files(1))
    assert second.groq.questions == ["q1"]


async def test_an_entry_keeps_the_whole_request_and_what_the_provider_reported(path, files):
    headers = {"x-ratelimit-remaining-requests": "42", "x-request-id": "secret-id"}
    run = Run(path, "first", {}, {"without": ["system_fingerprint", "usage"]}, headers=headers)
    await run.evaluate(files(2))

    full, sparse = _answers(path)
    assert full["request"] == run.groq.bodies[0]
    assert full["response"] == {"answer": "first on q1 [Chunk 1]."}
    assert full["usage"] == {"prompt": 100, "completion": 20, "reasoning": None, "total": 120}
    assert (full["finish_reason"], full["sample"], full["query_id"]) == ("stop", 0, "q1")
    assert full["rate_limit"]["remaining_requests"] == 42
    assert full["system_fingerprint"] == "fp_1"
    assert (full["provider"], full["requested_model"]) == ("groq", MODEL)
    assert full["response_model"] == f"{MODEL}-0001"
    assert "system_fingerprint" not in sparse
    assert sparse["usage"] == {}
    text = path.read_text(encoding="utf-8")
    assert GROQ_KEY not in text
    assert "secret-id" not in text


async def test_an_entry_times_the_call_and_not_the_waits_before_it(path, files):
    run = Run(path, "first", pace=6.0)
    answer = run.pinned.client.synthesize

    async def slow(*args: Any, **kwargs: Any) -> str:
        run.clock.now += 0.25
        return str(await answer(*args, **kwargs))

    run.pinned.client.synthesize = slow
    await run.evaluate(files(2))

    assert run.clock.waits == [5.75]
    assert [e["latency_ms"] for e in _answers(path)] == [250.0, 250.0]


# --- The report ----------------------------------------------------------------------------


async def test_the_report_says_what_was_replayed_and_what_that_saved(path, files):
    first_report = await Run(path, "first").evaluate(files())
    assert [r.replayed for r in first_report.results] == [False] * 3
    assert first_report.total_usage.total == 360
    assert first_report.saved_usage is None

    rerun = Run(path, "second", chunks={**CHUNKS, "q2": "Fact 2, reworded."})
    report = await rerun.evaluate(files())

    assert [r.replayed for r in report.results] == [True, False, True]
    assert [r.saved_usage and r.saved_usage.total for r in report.results] == [120, None, 120]
    assert report.results[0].usage_by_model == {}
    assert (report.total_usage.total, report.saved_usage.total) == (120, 240)
    markdown = EvalRunner.format_markdown_report(report)
    assert "- **Tokens**: 120\n" in markdown  # no note about answers without usage
    assert "- **Answers**: 2 replayed, 1 fresh; tokens saved: 240" in markdown
    assert f"| {LABEL} | replayed |" in markdown
    assert f"| {LABEL} | fresh |" in markdown


async def test_a_fully_replayed_run_spent_zero_tokens_not_an_unknown_number(path, files):
    await Run(path, "first").evaluate(files())

    report = await Run(path, "second").evaluate(files())

    assert report.total_usage.total == 0
    assert report.saved_usage.total == 360
    assert "- **Tokens**: 0\n" in EvalRunner.format_markdown_report(report)


async def test_chitchat_needs_no_model_so_a_replayed_run_with_it_still_spent_zero(path, files):
    await Run(path, "first").evaluate(files(1, greeting=True))

    report = await Run(path, "second").evaluate(files(1, greeting=True))

    assert [(r.query_id, r.replayed) for r in report.results] == [("q1", True), ("hi", None)]
    assert report.total_usage.total == 0
    markdown = EvalRunner.format_markdown_report(report)
    assert "- **Answers**: 1 replayed, 0 fresh; tokens saved: 120" in markdown
    assert "| hello | - | - |" in markdown


async def test_a_run_that_only_failed_or_greeted_spent_an_unknown_number(path, files):
    down = [httpx.Response(503, json={})] * 2
    report = await Run(path, "first", *down).evaluate(files(1, greeting=True))

    assert report.total_usage is None
    assert "**Answers**" not in EvalRunner.format_markdown_report(report)


@pytest.mark.parametrize("step", [httpx.Response(503, json={}), {"without": ["usage"]}])
async def test_a_call_without_usage_beside_a_replay_leaves_the_spend_unknown(path, files, step):
    await Run(path, "first").evaluate(files(1))

    report = await Run(path, "second", step, step).evaluate(files(2))

    assert report.results[0].replayed is True
    assert report.total_usage is None


async def test_a_pipeline_error_beside_a_replay_leaves_the_spend_unknown(path, files):
    await Run(path, "first").evaluate(files(1))

    broken = Run(path, "second", chunks={k: CHUNKS[k] for k in ("shared", "q1")})
    report = await broken.evaluate(files(2))

    assert [r.error for r in report.results] == [None, "pipeline_error"]
    assert report.total_usage is None


async def test_a_replayed_answer_whose_provider_reported_no_usage_saved_an_unknown_number(
    path, files
):
    first = await Run(path, "first", {"without": ["usage"]}).evaluate(files(1))
    assert "0 replayed, 1 fresh; tokens saved: 0" in EvalRunner.format_markdown_report(first)

    report = await Run(path, "second").evaluate(files(1))

    assert report.results[0].replayed is True
    assert report.saved_usage is None
    assert "1 replayed, 0 fresh; tokens saved: n/a" in EvalRunner.format_markdown_report(report)


# --- The recording's generation client -----------------------------------------------------

GRAPH = {
    "nodes": [{"node_id": 1, "name": "LatticeDB"}, {"node_id": 2, "name": "HNSW"}],
    "edges": [{"source_id": 1, "target_id": 2, "relation_type": "USES"}],
}


@pytest.mark.parametrize("change", [{"max_tokens": 1536}, {"graph_context": GRAPH}])
async def test_a_calls_own_budget_and_graph_are_sent_and_keyed(path, change):
    run = Run(path, "first")
    client = run.recording.pool_member(run.pinned).client

    for kwargs in ({}, change, change):
        await client.synthesize("part 1?", [], **kwargs)
    run.recording.close()

    assert len(run.groq.bodies) == 2
    # What was sent is what was keyed and stored
    assert [e["request"] for e in _answers(path)] == run.groq.bodies


async def test_streaming_gives_the_whole_answer_and_records_the_same_request(path):
    run = Run(path, "first", {"finish_reason": "length"})
    client = run.recording.pool_member(run.pinned).client
    outcome = ProviderOutcome()

    chunks = [
        c
        async for c in client.stream(
            "part 1?", [], graph_context=GRAPH, max_tokens=9, outcome=outcome
        )
    ]
    run.recording.close()

    assert chunks == ["first on q1 [Chunk 1]."]
    assert outcome.truncated
    assert run.groq.bodies[0]["max_tokens"] == 9
    assert "USES" in run.groq.bodies[0]["messages"][1]["content"]


async def test_a_run_that_needed_no_model_reports_no_spend(path, files):
    report = await Run(path, "first").evaluate(files(0, greeting=True))

    assert [r.query_id for r in report.results] == ["hi"]
    assert report.total_usage is None


# --- Runs that may not make every call (#77) -----------------------------------------------

NOTHING: frozenset[RecordKind] = frozenset()


def _calls(run: Run) -> int:
    return len(run.groq.bodies) + sum(len(j.calls) for j in run.jev.values())


def _unresolved(report: Any) -> list[tuple[str, str]]:
    return [(u.query_id, u.kind) for u in report.unresolved]


async def test_a_recorded_run_that_may_call_nothing_completes_and_reports_the_same(path, files):
    first_report = await Run(path, "first").evaluate(files())
    before = path.read_bytes()

    offline = Run(path, "second", may_call=NOTHING)
    report = await offline.evaluate(files())

    assert _calls(offline) == 0
    assert _outcome(report) == _outcome(first_report)
    assert (report.completion, report.unresolved) == ("complete", [])
    assert report.passed_gate == first_report.passed_gate
    assert path.read_bytes() == before


def _drop(path: Path, *missing: tuple[str, str]) -> None:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    entries = [(line, json.loads(line)) for line in lines]
    kept = [line for line, e in entries if (e["query_id"], e["kind"]) not in missing]
    assert len(kept) == len(lines) - len(missing)
    path.write_text("".join(kept), encoding="utf-8")


async def test_requests_that_may_not_be_made_are_unresolved_by_query_and_kind(path, files):
    """Each query lists the first request it lacks: what it would ask next depends on that
    answer. It has no result and is in no mean, and the run never passes the gate."""
    whole = await Run(path, "first").evaluate(files(5))
    kinds = ["route", "noul", "generation", "judgment"]
    _drop(path, *[(f"q{i}", kind) for i, kind in enumerate(kinds, start=1)])

    offline = Run(path, "second", may_call=NOTHING)
    report = await offline.evaluate(files(5))

    assert _calls(offline) == 0
    assert _unresolved(report) == [(f"q{i}", kind) for i, kind in enumerate(kinds, start=1)]
    assert report.completion == "unresolved"
    assert report.not_reached == ["q1", "q2", "q3", "q4"]
    assert _outcome(report) == _outcome(whole)[4:]
    assert report.passed_gate is False
    assert offline.clock.waits == []  # no retry of a request that cannot be answered
    markdown = EvalRunner.format_markdown_report(report)
    assert "INCOMPLETE" in markdown.splitlines()[0]
    assert "- **Gate Status**: NOT DECIDED (incomplete run)" in markdown
    assert "4 queries not reached: q1, q2, q3, q4" in markdown
    assert "  - unresolved route: q1" in markdown
    assert "  - unresolved judgment: q4" in markdown


async def test_a_missing_decision_never_leads_to_a_call_of_an_allowed_kind(path, files):
    """Without its Route, a query would generate from the fallback Route's prompt and record
    an answer nobody would get."""
    run = Run(path, "first", may_call=frozenset({RecordKind.GENERATION, RecordKind.JUDGMENT}))
    report = await run.evaluate(files(2))

    assert _calls(run) == 0
    assert _unresolved(report) == [("q1", "route"), ("q2", "route")]


@pytest.mark.parametrize("tail", [b'{"key": "v1:', b""], ids=["torn entry", "no newline"])
async def test_reading_a_recording_that_may_not_grow_leaves_its_last_line(path, files, tail):
    await Run(path, "first").evaluate(files(1))
    torn = path.read_bytes() + tail if tail else path.read_bytes().rstrip(b"\n")
    path.write_bytes(torn)

    report = await Run(path, "second", may_call=NOTHING).evaluate(files(1))

    assert report.completion == "complete"
    assert path.read_bytes() == torn


async def test_a_gold_set_without_queries_is_an_invalid_gold_set(path, files):
    from lattice_rag.eval.gold_set import GoldSetError

    with pytest.raises(GoldSetError, match="No queries"):
        await Run(path, "first").evaluate(files(0))
