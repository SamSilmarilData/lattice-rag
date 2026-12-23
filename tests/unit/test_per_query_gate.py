"""The Live Tier gate against a version 3 baseline: query by query (#80).

The seam is the eval runner over the real orchestrator and a recording on disk, as in
test_answer_replay.py, against a baseline that ``measure-baseline`` wrote from its first two
Samples. The fake judge gives every answer the scores a test sets for its query and Sample.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import msgspec
import pytest
from click.testing import CliRunner

from lattice_rag import cli
from lattice_rag.api.dtos import EvalQueryError, EvalQueryResult
from lattice_rag.eval import runner as runner_module
from lattice_rag.eval.current_query import current_query_id, current_sample
from lattice_rag.eval.gate import comparability, load_baseline
from lattice_rag.eval.runner import EvalRunner
from lattice_rag.vocabulary import GenerationProvider, RecordKind
from tests.unit.arm_helpers import as_shipped
from tests.unit.test_answer_replay import CHUNKS, LABEL, Run, write_files

pytestmark = pytest.mark.usefixtures("small_gold_sets")

METRICS = ("faithfulness", "context_precision", "answer_relevance", "answer_correctness")
FLOOR = 0.5
# Query id -> Sample -> its score on every metric
Scores = dict[str, dict[int, float]]
REWORDED = {**CHUNKS, "q2": "Fact 2, reworded."}


def scored_run(path: Path, name: str, scores: Scores, *script: Any, **options: Any) -> Run:
    """A run whose judge scores as ``scores`` says; 0.8 where it says nothing."""
    run = Run(path, name, *script, **options)
    judge = run.jev[RecordKind.JUDGMENT]

    def score(answers: dict[str, Any]) -> None:
        value = scores.get(current_query_id() or "", {}).get(current_sample(), 0.8)
        for question, answer in answers.items():
            if question == "contradiction":
                answer.update(noul=0.0)
            else:
                answer.update(score=4 * value)

    judge.reply = score
    return run


class Measured:
    """A version 3 baseline of five queries, and the recording behind it."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.path = folder / "recording.jsonl"
        self.files = write_files(folder, 4, greeting=True)
        self.edit(lambda data: data["gate_thresholds"].update(min_query_floor=FLOOR))

    def edit(self, change: Any) -> None:
        data = json.loads(self.files[1].read_text())
        change(data)
        self.files[1].write_text(json.dumps(data))

    async def measure(self, scores: Scores, chitchat_in: int | None = None) -> None:
        """Measure two Samples. Jev takes q2 for chitchat in Sample ``chitchat_in``."""
        run = scored_run(self.path, "first", scores)

        def route(answers: dict[str, Any]) -> None:
            if (current_query_id(), current_sample()) == ("q2", chitchat_in):
                for answer in answers.values():
                    answer.update(choice="chitchat", probabilities={"chitchat": 0.9})

        run.jev[RecordKind.ROUTE].reply = route
        self._write(await run.evaluate_samples(self.files, 2))

    def _write(self, report: Any, *options: str) -> str:
        run = self.folder / "run.json"
        reports = report if isinstance(report, list) else [report]
        run.write_bytes(msgspec.json.encode(as_shipped(reports, self.files[1])))
        args = ["--baseline", str(self.files[1]), "--dataset", str(self.files[0])]
        args += ["--recording", str(self.path), *options]
        done = CliRunner().invoke(cli.main, ["measure-baseline", str(run), *args])
        assert done.exit_code == 0, done.output
        return done.output

    async def add_class(self, report: Any) -> str:
        return self._write(report, "--add-kernel-class")

    async def gate(self, name: str = "second", scores: Scores | None = None, **options: Any) -> Any:
        [report] = await self.gate_samples(1, name, scores, **options)
        return report

    async def gate_samples(
        self, samples: int, name: str, scores: Scores | None = None, **options: Any
    ) -> Any:
        self.run = scored_run(self.path, name, scores or {}, **options)
        return await self.run.evaluate_samples(self.files, samples)


@pytest.fixture(autouse=True)
def on_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    _cpu(monkeypatch, "arm")


def _cpu(monkeypatch: pytest.MonkeyPatch, kernel: str | None) -> None:
    monkeypatch.setattr(runner_module, "detect_kernel_class", lambda: kernel)


@pytest.fixture
async def measured(tmp_path: Path) -> Measured:
    """q1 scored 0.9 and 0.7, q4 is below the floor in Sample 1, the rest 0.8 twice. By hand:
    the variances are 0.02 and 0.18, so the noise is sqrt(0.2 / 5) = 0.2 on the two metrics
    chitchat is judged on too, and sqrt(0.2 / 4) = 0.2236 on the other two."""
    baseline = Measured(tmp_path)
    await baseline.measure({"q1": {0: 0.9, 1: 0.7}, "q4": {0: 0.9, 1: 0.3}})
    return baseline


def _by_id(report: Any) -> dict[str, Any]:
    return {r.query_id: r for r in report.results}


async def test_an_untouched_run_differs_by_exactly_zero(measured):
    report = await measured.gate(may_call=frozenset())

    assert report.passed_gate is True
    assert report.comparison == "valid"
    assert report.regression_delta == 0.0
    assert {(d.mean, d.standard_error, d.changed) for d in report.metric_differences.values()} == {
        (0.0, 0.0, 0)
    }
    assert [r.changed for r in report.results] == [False] * 5
    # Sample 0 of q1 is not its baseline mean, and still differs by nothing
    assert _by_id(report)["q1"].differences == dict.fromkeys(METRICS, 0.0)


async def test_only_the_query_a_change_touched_moves_the_mean(measured):
    """q2: 0.6 - 0.8 = -0.2. Four queries have context precision: -0.05, five have
    correctness: -0.04. SE = 0.2236 x sqrt(1.5) / 4 = 0.0685 and 0.2 x sqrt(1.5) / 5 = 0.049."""
    report = await measured.gate(scores={"q2": {0: 0.6}}, chunks=REWORDED)

    assert [r.query_id for r in report.results if r.changed] == ["q2"]
    assert _by_id(report)["q2"].differences == dict.fromkeys(METRICS, -0.2)
    precision = report.metric_differences["context_precision"]
    correctness = report.metric_differences["answer_correctness"]
    assert msgspec.structs.astuple(precision) == (-0.05, 0.0685, 4, 1)
    assert msgspec.structs.astuple(correctness) == (-0.04, 0.049, 5, 1)
    assert report.regression_delta == -0.05


@pytest.mark.parametrize(("tolerance", "passes"), [(0.05, True), (0.04, False)])
async def test_the_gate_fails_on_a_mean_difference_below_the_tolerance(measured, tolerance, passes):
    measured.edit(lambda d: d["gate_thresholds"].update(max_regression_delta=tolerance))

    report = await measured.gate(scores={"q2": {0: 0.6}}, chunks=REWORDED)

    assert report.regression_delta == -0.05
    assert report.passed_gate is passes
    assert report.floor_failures == []


async def test_a_new_judge_question_changes_every_query(measured, monkeypatch):
    """The answers are replayed, but the judge is asked something else."""
    from lattice_rag.eval import triage_gate

    edited = triage_gate._METRIC_QUESTIONS["answer_correctness"].model_copy(
        update={"instructions": "Rate the `answer`."}
    )
    questions = {**triage_gate._METRIC_QUESTIONS, "answer_correctness": edited}
    monkeypatch.setattr(triage_gate, "_METRIC_QUESTIONS", questions)

    report = await measured.gate()

    assert measured.run.groq.bodies == []
    assert [r.changed for r in report.results] == [True] * 5


async def test_a_changed_request_counts_even_when_the_answer_comes_out_the_same(measured):
    """The judge is asked the same, so its scores are replayed. q1: 0.9 - 0.8."""
    report = await measured.gate("first", max_tokens=600)

    assert len(measured.run.groq.bodies) == 4
    assert measured.run.jev[RecordKind.JUDGMENT].calls == []
    assert [r.changed for r in report.results] == [True] * 4 + [False]
    assert _by_id(report)["q1"].differences["faithfulness"] == 0.1


@pytest.mark.parametrize("sample", [0, 1])
async def test_a_query_jev_took_for_chitchat_in_one_sample_is_compared(tmp_path, sample):
    """No model answered q2 in that Sample, and the other Sample's request stays its own."""
    baseline = Measured(tmp_path)
    await baseline.measure({}, chitchat_in=sample)
    sampled = load_baseline(baseline.files[1]).sampled
    assert sampled is not None
    sent = sampled.requests["arm"]["q2"].generation
    assert [key is None for key in sent] == [k == sample for k in (0, 1)]
    assert ("q2" in sampled.prompts("arm")) is (sample == 1)

    replays = await baseline.gate_samples(2, "second", may_call=frozenset())

    assert [r.changed for replay in replays for r in replay.results] == [False] * 10
    changed = await baseline.gate("third", chunks=REWORDED)
    # In Sample 0 q2 is still chitchat when Jev said so then, so its Chunks do not matter
    assert [r.query_id for r in changed.results if r.changed] == (["q2"] if sample else [])


async def test_a_greeting_that_a_change_sends_to_the_model_is_changed(measured, monkeypatch):
    monkeypatch.setattr("lattice_rag.routing.router.is_pure_chitchat", lambda _: False)

    report = await measured.gate(chunks={**CHUNKS, "qhello": "Greetings."})

    assert [r.query_id for r in report.results if r.changed] == ["hi"]
    assert _by_id(report)["hi"].generation_key is not None


async def test_an_independent_sample_is_compared_and_not_taken_as_unchanged(measured):
    """Confirming a baseline: Samples 0 and 1 are the measured ones, Sample 2 is a new draw.
    Nothing is sent to answer the greeting, so the judge is asked the same again."""
    first, second, third = await measured.gate_samples(3, "second", {"q3": {2: 0.7}})

    for replayed in (first, second):
        assert [r.changed for r in replayed.results] == [False] * 5
        assert replayed.regression_delta == 0.0
    assert [r.changed for r in third.results] == [True] * 4 + [False]
    assert _by_id(third)["q3"].differences["faithfulness"] == -0.1


# --- The floor and its redraws ---------------------------------------------------------------


def _loose(measured: Measured) -> None:
    """Leave the verdict to the floor."""
    measured.edit(lambda d: d["gate_thresholds"].update(max_regression_delta=1.0))


@pytest.mark.parametrize(
    ("draws", "passes"),
    [
        ((0.1, 0.8, 0.8), True),
        ((0.1, 0.5, 0.8), True),  # the median is the floor itself
        ((0.1, 0.8, 0.4), False),
        ((0.4, 0.1, 0.8), False),
    ],
)
async def test_a_known_good_query_fails_only_on_the_median_of_three(measured, draws, passes):
    _loose(measured)

    report = await measured.gate(scores={"q2": dict(enumerate(draws))}, chunks=REWORDED)

    assert measured.run.groq.questions == ["q2"] * 3
    assert [(r.query_id, r.faithfulness) for r in report.redraws] == [
        ("q2", draws[1]), ("q2", draws[2]),
    ]  # fmt: skip
    assert report.floor_failures == ([] if passes else ["q2"])
    assert report.known_weak == []
    assert report.passed_gate is passes


async def test_the_redraws_count_in_the_difference_but_not_in_the_results(measured):
    """mean(0.1, 0.9, 0.8) - 0.8 = -0.2, over four queries -0.05. SE with three Samples:
    0.2236 x sqrt(1/2 + 1/3) / 4 = 0.0510. Each answer spent 120 tokens."""
    draws = {"q2": {0: 0.1, 1: 0.9, 2: 0.8}}

    report = await measured.gate(scores=draws, chunks=REWORDED)

    q2 = _by_id(report)["q2"]
    assert (q2.faithfulness, q2.sample_count) == (0.1, 3)
    assert q2.differences["faithfulness"] == -0.2
    assert msgspec.structs.astuple(report.metric_differences["faithfulness"]) == (
        -0.05, 0.051, 4, 1,
    )  # fmt: skip
    assert report.total_queries == 5
    assert report.mean_faithfulness == 0.675  # (0.9 + 0.1 + 0.8 + 0.9) / 4: this Sample only
    assert report.total_usage.total == 3 * 120
    assert report.answers_by_model == {LABEL: 6}


async def test_a_metric_is_judged_by_its_own_median(measured):
    """Each Sample misses the floor, but never twice on one metric."""
    _loose(measured)
    low = {0: "answer_relevance", 1: "faithfulness", 2: "answer_correctness"}
    run = scored_run(measured.path, "second", {}, chunks=REWORDED)
    judge = run.jev[RecordKind.JUDGMENT]
    score = judge.reply

    def one_low(answers: dict[str, Any]) -> None:
        score(answers)
        if current_query_id() == "q2":
            answers[low[current_sample()]].update(score=0.4)

    judge.reply = one_low
    report = await run.evaluate(measured.files)

    assert len(report.redraws) == 2
    assert report.floor_failures == []
    assert report.passed_gate is True


async def test_a_changed_query_that_was_not_known_good_is_not_redrawn(measured):
    _loose(measured)
    changed = {**CHUNKS, "q4": "Fact 4, reworded."}

    report = await measured.gate(scores={"q4": {0: 0.1}}, chunks=changed)

    assert measured.run.groq.questions == ["q4"]
    assert (report.redraws, report.floor_failures, report.known_weak) == ([], [], ["q4"])
    assert report.passed_gate is True


async def test_an_unchanged_known_good_query_below_the_floor_is_not_redrawn(measured):
    """Here because the floor was raised by hand after measuring."""
    measured.edit(lambda d: d["gate_thresholds"].update(min_query_floor=0.85))

    report = await measured.gate(may_call=frozenset())

    assert report.completion == "complete"
    assert report.redraws == []
    assert report.floor_failures == ["q2", "q3", "hi"]
    assert report.passed_gate is False


async def test_redraws_stop_at_the_token_cap_and_a_later_run_finishes_them(measured):
    _loose(measured)
    low = {"q2": {0: 0.1}}

    stopped = await measured.gate(scores=low, chunks=REWORDED, token_cap=700)

    assert measured.run.groq.questions == ["q2"]
    assert (stopped.completion, stopped.passed_gate) == ("token_cap", False)
    assert (stopped.not_reached, stopped.redraws_pending) == ([], ["q2"])

    resumed = await measured.gate("third", low, chunks=REWORDED)

    assert measured.run.groq.questions == ["q2", "q2"]
    assert (resumed.completion, resumed.passed_gate) == ("complete", True)
    assert resumed.redraws_pending == []


async def test_a_run_that_did_not_reach_every_query_redraws_nothing(measured):
    chunks = {**REWORDED, "q3": "Fact 3, reworded."}

    report = await measured.gate(scores={"q2": {0: 0.1}}, chunks=chunks, token_cap=700)

    assert report.not_reached == ["q3", "q4", "hi"]
    assert (report.redraws, report.redraws_pending) == ([], [])


async def test_a_replay_that_lacks_the_redraws_is_incomplete(measured):
    _loose(measured)
    low = {"q2": {0: 0.1}}
    await measured.gate(scores=low, chunks=REWORDED, token_cap=700)

    report = await measured.gate("third", low, chunks=REWORDED, may_call=frozenset())

    assert (report.completion, report.passed_gate) == ("unresolved", False)
    assert report.redraws_pending == ["q2"]
    assert {(u.query_id, u.kind) for u in report.unresolved} == {
        ("q2", "generation"),  # the cap stopped the first redraw there
        ("q2", "route"),
    }


async def test_a_failed_redraw_does_not_clear_the_query(measured):
    """The other two Samples would: one low, one good, one unknown."""
    _loose(measured)
    script = {}, {"text": ""}, {}  # the first Sample and both redraws
    run = scored_run(measured.path, "second", {"q2": {0: 0.4}}, *script, chunks=REWORDED)

    report = await run.evaluate(measured.files)

    assert [r.error for r in report.redraws] == ["no_answer_text", None]
    assert _by_id(report)["q2"].sample_count == 2
    assert report.floor_failures == ["q2"]
    assert report.passed_gate is False


async def test_a_partial_run_redraws_nothing_and_has_no_verdict(measured):
    run = scored_run(measured.path, "second", {"q2": {0: 0.1}}, chunks=REWORDED)

    report = await run.evaluate(measured.files, query_ids=["q2"])

    assert run.groq.questions == ["q2"]
    assert (report.passed_gate, report.regression_delta) == (None, None)
    assert report.metric_differences == {}
    # What it can still say: how far the chosen query moved
    assert _by_id(report)["q2"].differences["faithfulness"] == -0.7


@pytest.mark.parametrize("fail", ["generation", "judgment"])
async def test_a_query_without_scores_fails_the_gate(measured, fail):
    _loose(measured)
    run = scored_run(measured.path, "second", {}, {"text": ""}, chunks=REWORDED)
    if fail == "judgment":
        run = scored_run(measured.path, "second", {}, chunks=REWORDED)
        run.jev[RecordKind.JUDGMENT].fail = RuntimeError("down")

    report = await run.evaluate(measured.files)

    q2 = _by_id(report)["q2"]
    assert q2.error == ("no_answer_text" if fail == "generation" else "judge_error")
    assert (q2.changed, q2.differences) == (None, {})
    assert report.failed_queries == 1
    assert report.redraws == []
    assert report.metric_differences["answer_correctness"].queries == 4
    assert report.passed_gate is False


# --- What a run can be compared with ---------------------------------------------------------


@pytest.mark.parametrize("kernel", ["avx2", None])
async def test_an_uncovered_kernel_class_is_not_comparable(measured, monkeypatch, kernel):
    _cpu(monkeypatch, kernel)

    report = await measured.gate(scores={"q2": {0: 0.1}}, chunks=REWORDED)

    assert report.comparison == "unknown_kernel_class"
    assert (report.passed_gate, report.regression_delta) == (None, None)
    assert report.metric_differences == {}
    assert [r.changed for r in report.results] == [None] * 5
    assert measured.run.groq.questions == ["q2"]  # no redraws


async def test_a_failed_query_fails_a_run_that_is_not_comparable(measured, monkeypatch):
    _cpu(monkeypatch, "avx2")
    run = scored_run(measured.path, "second", {}, {"text": ""}, chunks=REWORDED)

    assert (await run.evaluate(measured.files)).passed_gate is False


async def test_an_added_class_is_compared_with_its_own_result(measured, monkeypatch):
    """On avx2 the reranker gives q2 another prompt, whose answer scores 0.3 and not 0.8. The
    same code differs by nothing there, and q2 is not a Known-Good Query on that class."""
    _cpu(monkeypatch, "avx2")
    on_avx2 = {"q2": {0: 0.3}}
    drawn = await measured.gate("avx2", on_avx2, chunks=REWORDED)
    await measured.add_class(drawn)

    same = await measured.gate("again", may_call=frozenset(), chunks=REWORDED)

    assert (same.comparison, same.regression_delta) == ("valid", 0.0)
    assert (same.floor_failures, same.known_weak) == ([], ["q2"])
    assert same.passed_gate is True

    edited = {**CHUNKS, "q2": "Fact 2, reworded twice."}
    better = await measured.gate("edit", {"q2": {0: 0.4}}, chunks=edited)

    assert _by_id(better)["q2"].differences["faithfulness"] == 0.1
    # One Sample on each side: 0.2236 x sqrt(1 + 1) / 4
    assert better.metric_differences["faithfulness"].standard_error == 0.0791


async def test_an_added_classs_own_score_at_the_floor_is_known_good(measured, monkeypatch):
    _loose(measured)
    _cpu(monkeypatch, "avx2")
    await measured.add_class(await measured.gate("avx2", {"q2": {0: FLOOR}}, chunks=REWORDED))
    edited = {**CHUNKS, "q2": "Fact 2, reworded twice."}

    report = await measured.gate("edit", {"q2": dict.fromkeys(range(3), 0.1)}, chunks=edited)

    assert (report.floor_failures, report.passed_gate) == (["q2"], False)


async def test_a_metric_the_run_no_longer_judges_is_not_compared(measured, monkeypatch):
    """Here only for the greeting, so the metric still has other queries."""
    judged = runner_module.metrics_for_slice
    monkeypatch.setattr(
        runner_module,
        "metrics_for_slice",
        lambda name: ("answer_correctness",) if name == "chitchat" else judged(name),
    )

    report = await measured.gate()

    assert _by_id(report)["hi"].changed is True
    assert set(_by_id(report)["hi"].differences) == {"answer_correctness"}
    assert report.metric_differences["answer_relevance"].queries == 4


async def test_an_offline_message_is_not_another_models_answer(measured):
    """In an Eval Job the FAQ or offline message is served when no model answered."""
    failed = EvalQueryResult(
        query="q",
        passed=False,
        error=EvalQueryError.PROVIDER_DEGRADED,
        provider=GenerationProvider.OFFLINE,
    )
    baseline = load_baseline(measured.files[1])
    assert baseline.sampled is not None

    found = comparability(
        [failed], baseline, kernel_class="arm", gold_set=baseline.sampled.gold_set_sha256
    )

    assert found == "valid"


async def test_another_gold_set_is_not_comparable(measured):
    data = json.loads(measured.files[0].read_text())
    data["queries"][0]["reference_answer"] = "LatticeDB is an embedded database."
    measured.files[0].write_text(json.dumps(data))

    report = await measured.gate(scores={"q2": {0: 0.1}}, chunks=REWORDED)

    assert (report.comparison, report.passed_gate) == ("other_gold_set", None)
    assert (report.redraws, report.redraws_pending) == ([], [])


async def test_a_run_of_a_newly_pinned_model_is_not_comparable_and_can_be_measured(measured):
    """Someone edits ``pinned_model``: the scores in the file are still the old model's. q2
    falls below the floor, which would redraw it in a comparable run."""
    measured.edit(lambda d: d.update(pinned_model="groq:another"))

    reports = await measured.gate_samples(2, "new", {"q2": {0: 0.1}}, model="another")

    assert [(r.comparison, r.passed_gate) for r in reports] == [("other_model", None)] * 2
    assert [r.redraws for r in reports] == [[], []]
    assert [r.changed for r in reports[0].results] == [None] * 5
    measured._write(reports)
    sampled = load_baseline(measured.files[1]).sampled
    assert sampled is not None
    assert sampled.pinned_model == "groq:another"
    replayed = await measured.gate("later", model="another", may_call=frozenset())
    assert replayed.passed_gate is True


async def test_another_thinking_setting_is_not_comparable_either(measured):
    """A report's model label does not show it."""
    measured.edit(lambda d: d["sampled"].update(pinned_model=f"{LABEL}@minimal"))

    report = await measured.gate(may_call=frozenset())

    assert (report.comparison, report.passed_gate) == ("other_model", None)


async def test_an_eval_job_answered_by_another_model_is_not_comparable(measured):
    """Eval Jobs use the production Model Pool, with no pinned model and no recording."""
    run = scored_run(measured.path, "job", {"q2": {0: 0.1}}, model="other")
    runner = EvalRunner(run.orchestrator, _judge(run))

    report = await runner.run_evaluation(*measured.files)

    assert report.pinned_model is None
    assert (report.comparison, report.passed_gate) == ("other_model", None)
    assert report.answers_by_model == {"groq:other": 4}


async def test_an_eval_job_answered_by_the_pinned_model_is_compared(measured):
    """Its answers are new draws, and it has no token cap, so nothing is redrawn."""
    run = scored_run(measured.folder / "none.jsonl", "job", {"q2": {0: 0.1}})
    runner = EvalRunner(run.orchestrator, _judge(run))

    report = await runner.run_evaluation(*measured.files)

    assert (report.comparison, report.redraws) == ("valid", [])
    assert [r.changed for r in report.results] == [True] * 5
    assert (report.floor_failures, report.passed_gate) == (["q2"], False)


def _judge(run: Run) -> Any:
    from lattice_rag.eval.triage_gate import JevEvaluator

    return JevEvaluator(client=run._recorded(RecordKind.JUDGMENT))


# --- Version 2 -------------------------------------------------------------------------------


async def test_a_version_2_baseline_keeps_comparing_means(tmp_path):
    """Changed or not, every query counts, and nothing is redrawn."""
    files = write_files(tmp_path, 2)
    data = json.loads(files[1].read_text())
    data |= {"metrics": {"faithfulness": 0.9}, "known_good": ["q1", "q2"], "pinned_model": LABEL}
    data["gate_thresholds"] |= {"min_query_floor": FLOOR, "max_regression_delta": 0.25}
    files[1].write_text(json.dumps(data))
    run = scored_run(tmp_path / "r.jsonl", "first", {"q1": {0: 0.4}, "q2": {0: 1.0}})

    report = await run.evaluate(files)

    assert load_baseline(files[1]).sampled is None
    assert report.regression_delta == -0.2
    assert (report.metric_differences, report.redraws) == ({}, [])
    assert [r.changed for r in report.results] == [None, None]
    assert report.floor_failures == ["q1"]
    assert run.groq.questions == ["q1", "q2"]
    assert (report.comparison, report.passed_gate) == ("valid", False)


async def test_a_version_2_verdict_stands_beside_the_note_that_another_model_answered(tmp_path):
    files = write_files(tmp_path, 2)
    data = json.loads(files[1].read_text())
    files[1].write_text(json.dumps({**data, "pinned_model": "groq:other"}))
    run = scored_run(tmp_path / "r.jsonl", "first", {})

    report = await run.evaluate(files)

    assert (report.comparison, report.passed_gate) == ("other_model", True)


# --- What a reader sees ----------------------------------------------------------------------


async def test_the_report_names_the_queries_behind_a_difference(measured):
    report = await measured.gate(scores={"q2": {0: 0.6}}, chunks=REWORDED)

    text = EvalRunner.format_markdown_report(report)

    assert (
        "- **Difference from the baseline** (mean ± standard error):\n"
        "  - faithfulness: -0.0500 ± 0.0685 (1 of 4 queries changed)\n"
        "  - context_precision: -0.0500 ± 0.0685 (1 of 4 queries changed)\n"
        "  - answer_relevance: -0.0400 ± 0.0490 (1 of 5 queries changed)\n"
        "  - answer_correctness: -0.0400 ± 0.0490 (1 of 5 queries changed)\n"
        "  - changed, largest drop first: q2 (-0.2000)\n"
    ) in text
    assert "not valid" not in text


async def test_the_report_names_the_redrawn_queries(measured):
    _loose(measured)
    low = {"q2": {0: 0.1}}

    stopped = await measured.gate(scores=low, chunks=REWORDED, token_cap=700)
    text = EvalRunner.format_markdown_report(stopped)
    assert "- **Incomplete** (token cap): 1 redraw not finished: q2" in text
    assert "failing" not in text.split("## Query Breakdown")[0].split("Known-Good")[-1]

    done = await measured.gate("third", low, chunks=REWORDED)
    text = EvalRunner.format_markdown_report(done)
    assert "  - redrawn twice, judged on the median of three Samples: q2" in text


async def test_a_long_list_of_changed_queries_is_cut(measured):
    report = await measured.gate(scores={"q2": {0: 0.6}}, chunks=REWORDED)
    q2 = _by_id(report)["q2"]
    many = [
        msgspec.structs.replace(q2, query_id=f"x{i}", differences={"faithfulness": i / 100})
        for i in range(12)
    ]

    text = EvalRunner.format_markdown_report(msgspec.structs.replace(report, results=many))

    assert "x0 (+0.0000), x1 (+0.0100)" in text
    assert "x9 (+0.0900) and 2 more" in text


async def test_the_report_says_why_a_run_is_not_comparable(measured, monkeypatch):
    _cpu(monkeypatch, "avx2")

    text = EvalRunner.format_markdown_report(await measured.gate())

    assert "Audit Report: ⚠️ NOT COMPARABLE" in text
    assert "comparison is not valid**: the baseline does not cover this CPU's Kernel Class" in text
    assert "- **Gate Status**: NOT DECIDED (not comparable with the baseline)" in text
    assert "PASSED" not in text
