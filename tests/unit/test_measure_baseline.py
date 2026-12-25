"""Measuring a version 3 baseline from two Samples (#79).

The seams are the ``measure-baseline`` command with the baseline file it writes, and, for the
whole path from a recorded run, the eval runner of test_answer_replay.py.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import msgspec
import pytest
from click.testing import CliRunner, Result

from lattice_rag import cli
from lattice_rag.api.dtos import (
    EvalCompletion,
    EvalQueryError,
    EvalQueryResult,
    EvalRunResponse,
    ExperimentArm,
)
from lattice_rag.eval import runner as runner_module
from lattice_rag.eval.arms import shipped_arm
from lattice_rag.eval.gate import BaselineError, QueryRequests, load_baseline
from lattice_rag.eval.gold_set import gold_set_sha256, load_gold_set
from lattice_rag.eval.ledger import load_ledger_of
from lattice_rag.eval_command import DEFAULT_EVAL_RECORDING
from lattice_rag.vocabulary import GenerationProvider
from tests.unit.arm_helpers import as_shipped
from tests.unit.test_answer_replay import CHUNKS, LABEL, Run, _calls, write_files

MODEL = "groq:m"
POLICY = {
    "max_regression_delta": 0.03,
    "min_query_floor": 0.5,
    "route_accuracy_floor": 0.8,
    "pass_thresholds": {
        "faithfulness": 0.7,
        "context_precision": 0.65,
        "answer_relevance": 0.7,
        "answer_correctness": 0.7,
    },
}


def result(qid: str, sample: int, faithfulness: float | None, correctness: float) -> Any:
    return EvalQueryResult(
        query=qid,
        query_id=qid,
        passed=True,
        faithfulness=faithfulness,
        answer_correctness=correctness,
        provider=GenerationProvider.GROQ,
        model="m",
        generation_key=f"{qid}/{sample}",
        judgment_key=f"judged {qid}/{sample}",
        decision_keys=[f"route {qid}/{sample}", f"noul {qid}/{sample}"],
    )


def sample(number: int, *scores: tuple[float | None, float], **changes: Any) -> EvalRunResponse:
    """The report of one Sample over queries ``a``, ``b``...: (faithfulness, correctness) each."""
    fields: dict[str, Any] = {
        "total_queries": len(scores),
        "passed_gate": True,
        "regression_delta": 0.0,
        "results": [result(q, number, f, c) for q, (f, c) in zip("abcdefgh", scores, strict=False)],
        "answers_by_model": {MODEL: len(scores)},
        "pinned_model": MODEL,
        "sample": number,
        "kernel_class": "arm",
        "route_accuracy": [0.9, 0.95, 0.9][number],
    }
    return EvalRunResponse(**{**fields, **changes})


class Files:
    """A version 2 baseline, a recording of every answer the reports name, and a run report."""

    def __init__(self, folder: Path) -> None:
        self.baseline = folder / "baseline.json"
        self.recording = folder / "recording.jsonl"
        self.report = folder / "run.json"
        self.dataset = folder / "gold.json"
        self.ledger = folder / "decision_ledger.jsonl"
        self.write_baseline(version="2.0.0", metrics={"faithfulness": 0.5}, pinned_model=MODEL)

    def write_baseline(self, **fields: Any) -> None:
        self.baseline.write_text(json.dumps({**fields, "gate_thresholds": POLICY}))

    def record(self, reports: list[EvalRunResponse]) -> None:
        entry = {
            "kind": "generation", "requested_model": "m", "response_model": "m", "provider": "groq",
            "response": {"answer": "A."}, "usage": {}, "time": "2026-12-23T00:00:00+00:00",
            "latency_ms": 1.0,
        }  # fmt: skip
        choice = {"choice": "hybrid", "confidence": 0.9, "probabilities": {"hybrid": 0.9}}
        decisions = {
            "route": {"route": {"type": "choice", **choice}},
            "noul": {"relevant_0": {"type": "noul", "noul": 0.8}},
        }
        results = [r for report in reports for r in report.results]
        with self.recording.open("a") as f:
            for r in results:
                lines = [{**entry, "key": k} for k in (r.generation_key, r.judgment_key) if k]
                for key in r.decision_keys:
                    kind = key.split()[0]
                    lines.append({**entry, "key": key, "kind": kind, "response": decisions[kind]})
                f.writelines(json.dumps(line) + "\n" for line in lines)

    def gold_set_hash(self) -> str:
        return gold_set_sha256(load_gold_set(self.dataset))

    def write_gold_set(self, ids: list[str | None], reference: str = "A.") -> None:
        passage = {"document_id": "d", "text": "Embedded."}
        query = {
            "slice": "factoid", "case": "direct", "expected_route": "hybrid",
            "reference_answer": reference, "gold_passages": [passage],
        }  # fmt: skip
        gold = {
            "version": "3.0.0",
            "domain": "t",
            "corpus": [{"document_id": "d", "title": "D", "text": "Embedded."}],
            "queries": [{**query, "id": q, "query": q} for q in ids],
        }
        self.dataset.write_text(json.dumps(gold))

    def measure(
        self,
        *reports: EvalRunResponse,
        record: bool = True,
        add: bool = False,
        gold: list[str | None] | None = None,
        reference: str = "A.",
    ) -> Result:
        """Measure ``reports``. The Gold Set holds the first one's queries unless ``gold`` says,
        and the reports used it unless they name another."""
        self.recording.touch()
        ids = [r.query_id for r in reports[0].results] if reports else []
        self.write_gold_set(gold or ids or ["a"], reference)
        reports = tuple(
            r
            if r.gold_set_sha256
            else msgspec.structs.replace(r, gold_set_sha256=self.gold_set_hash())
            for r in reports
        )
        if record:
            self.record(list(reports))
        self.report.write_bytes(msgspec.json.encode(as_shipped(reports, self.baseline)))
        args = [str(self.report), "--baseline", str(self.baseline)]
        args += ["--recording", str(self.recording), "--dataset", str(self.dataset)]
        args += ["--add-kernel-class"] if add else []
        return CliRunner().invoke(cli.main, ["measure-baseline", *args])


pytestmark = pytest.mark.usefixtures("small_gold_sets")


@pytest.fixture
def files(tmp_path: Path) -> Files:
    return Files(tmp_path)


FIRST = [(0.9, 0.9), (0.8, 0.9), (0.7, 0.9), (0.6, 0.9)]
SECOND = [(0.7, 0.9), (0.8, 0.9), (0.7, 0.9), (0.6, 0.9)]


def test_a_baseline_says_what_it_measured(files):
    """By hand: only query a moved, by 0.2, so its variance is 0.02 and the mean over four
    queries 0.005: sd 0.0707. The standard error is 0.0707 x sqrt(1.5 / 4) = 0.0433, and two
    of them, 0.0866, round up to 0.09."""
    done = files.measure(sample(0, *FIRST), sample(1, *SECOND))

    assert done.exit_code == 0, done.output
    baseline = load_baseline(files.baseline)
    assert (baseline.version, baseline.pinned_model) == ("3.0.0", MODEL)
    assert baseline.metrics == {"faithfulness": 0.725, "answer_correctness": 0.9}
    assert baseline.known_good == ["a", "b", "c", "d"]
    assert baseline.gate_thresholds.max_regression_delta == 0.09
    measured = baseline.sampled
    assert measured is not None
    assert measured.queries["a"] == {"faithfulness": [0.9, 0.7], "answer_correctness": [0.9, 0.9]}
    assert measured.noise == {"faithfulness": 0.0707, "answer_correctness": 0.0}
    assert list(measured.requests) == ["arm"]
    assert measured.prompts("arm") == {"a": "a/0", "b": "b/0", "c": "c/0", "d": "d/0"}
    # What tells later whether the query's context or judge request changed: one key per Sample
    assert measured.requests["arm"]["b"] == QueryRequests(
        generation=["b/0", "b/1"],
        judgments=["judged b/0", "judged b/1"],
        decisions=[["route b/0", "noul b/0"], ["route b/1", "noul b/1"]],
    )
    assert measured.gold_set_version == "3.0.0"
    assert measured.gold_set_sha256 == files.gold_set_hash()
    assert measured.recording.file == "recording.jsonl"
    assert measured.recording.sha256 == hashlib.sha256(files.recording.read_bytes()).hexdigest()
    assert measured.route_accuracy_samples == [0.9, 0.95]
    assert measured.route_accuracy == 0.925
    # Floors and pass thresholds are policy: kept
    written = json.loads(files.baseline.read_text())
    assert "2 x the standard error" in measured.tolerance_rule
    stamp = datetime.strptime(written["updated_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    assert abs((datetime.now(UTC) - stamp).total_seconds()) < 60
    assert written["gate_thresholds"] == {**POLICY, "max_regression_delta": 0.09}
    assert written["total_queries"] == 4
    assert "faithfulness         mean 0.7250  noise 0.0707" in done.output
    assert "max_regression_delta -> 0.09" in done.output


def test_a_tolerance_that_is_a_whole_hundredth_is_not_rounded_up(files):
    """By hand: with three queries that each moved by d, two standard errors are exactly d.
    In floating point 0.03 comes out a hair above it."""
    done = files.measure(sample(0, *[(0.9, 0.9)] * 3), sample(1, *[(0.87, 0.9)] * 3))

    assert done.exit_code == 0, done.output
    baseline = load_baseline(files.baseline)
    assert baseline.gate_thresholds.max_regression_delta == 0.03
    assert baseline.metrics["faithfulness"] == 0.885


def test_means_are_kept_to_four_places(files):
    scores = [(0.9, 0.9), (0.8, 0.9), (0.8, 0.9)]

    assert files.measure(sample(0, *scores), sample(1, *scores)).exit_code == 0

    assert load_baseline(files.baseline).metrics["faithfulness"] == 0.8333


@pytest.mark.parametrize(
    ("accuracies", "kept", "mean"), [((0.9, None), [0.9], 0.9), ((None, None), [], None)]
)
def test_a_sample_without_route_accuracy_is_left_out_of_it(files, accuracies, kept, mean):
    reports = [sample(k, *FIRST, route_accuracy=a) for k, a in enumerate(accuracies)]

    assert files.measure(*reports).exit_code == 0

    measured = load_baseline(files.baseline).sampled
    assert measured is not None
    assert (measured.route_accuracy_samples, measured.route_accuracy) == (kept, mean)


def test_measuring_replaces_the_version_2_measurement(files):
    old = {"runs": [], "means": {}, "stdev": {}, "tolerance": 0.03}
    files.write_baseline(version="2.0.0", pinned_model=MODEL, measurement=old)

    assert files.measure(*GOOD).exit_code == 0

    assert "measurement" not in json.loads(files.baseline.read_text())


def test_samples_without_noise_get_the_least_tolerance(files):
    assert files.measure(sample(0, *FIRST), sample(1, *FIRST)).exit_code == 0

    assert load_baseline(files.baseline).gate_thresholds.max_regression_delta == 0.01


def test_the_tolerance_covers_a_metric_judged_on_few_queries(files):
    """By hand: faithfulness is judged on one query that moved 0.10 (sd 0.0707, standard error
    0.0866, two are 0.1732), correctness on four that each moved 0.12 (sd 0.0849, but standard
    error only 0.0520). The larger sd is not the larger uncertainty."""
    first = [(0.9, 0.9), (None, 0.9), (None, 0.9), (None, 0.9)]
    second = [(0.8, 0.78), (None, 0.78), (None, 0.78), (None, 0.78)]

    assert files.measure(sample(0, *first), sample(1, *second)).exit_code == 0

    assert load_baseline(files.baseline).gate_thresholds.max_regression_delta == 0.18


def test_a_known_good_query_clears_the_floor_in_both_samples(files):
    """a clears it exactly; b misses in Sample 0, c in Sample 1, d on another metric."""
    done = files.measure(
        sample(0, (0.5, 0.9), (0.49, 0.9), (0.9, 0.9), (0.9, 0.9)),
        sample(1, (0.5, 0.9), (0.9, 0.9), (0.0, 0.9), (0.9, 0.4)),
    )

    assert load_baseline(files.baseline).known_good == ["a"]
    assert "known_good -> 1 of 4" in done.output


def _exclude(files: Files, **exclusions: str) -> None:
    """Take queries off Known-Good by hand, as a person edits the file."""
    data = json.loads(files.baseline.read_text())
    data["known_good"] = [q for q in data.get("known_good", []) if q not in exclusions]
    files.baseline.write_text(json.dumps(data | {"known_good_exclusions": exclusions}))


def test_measuring_again_keeps_an_excluded_query_off_known_good(files):
    files.measure(*GOOD)
    _exclude(files, b="Two Routes, two answers")

    done = files.measure(*GOOD, record=False)

    assert done.exit_code == 0, done.output
    baseline = load_baseline(files.baseline)
    assert baseline.known_good == ["a", "c", "d"]
    assert baseline.known_good_exclusions == {"b": "Two Routes, two answers"}
    assert "Kept off Known-Good: b (Two Routes, two answers)" in done.output


def test_an_exclusion_the_new_gold_set_lacks_is_refused_before_anything_changes(files):
    """Kept, it would make a baseline that does not load; dropped, nobody would know."""
    files.measure(*GOOD)
    _exclude(files, d="Two Routes, two answers")
    before = files.baseline.read_bytes(), files.ledger.read_bytes()

    done = files.measure(sample(0, *FIRST[:3]), sample(1, *SECOND[:3]), record=False)

    assert done.exit_code == 1, done.output
    assert "known_good_exclusions names d" in done.output
    assert (files.baseline.read_bytes(), files.ledger.read_bytes()) == before


def test_a_query_no_model_answered_has_scores_but_no_prompt(files):
    def with_chitchat(number: int) -> EvalRunResponse:
        report = sample(number, *FIRST)
        greeting = EvalQueryResult(
            query="hi", query_id="hi", passed=True, answer_correctness=1.0, judgment_key="judged hi"
        )
        return msgspec.structs.replace(report, results=[*report.results, greeting])

    assert files.measure(with_chitchat(0), with_chitchat(1)).exit_code == 0

    measured = load_baseline(files.baseline).sampled
    assert measured is not None
    assert measured.queries["hi"] == {"answer_correctness": [1.0, 1.0]}
    assert "hi" not in measured.prompts("arm")
    assert measured.requests["arm"]["hi"] == QueryRequests(
        generation=[None, None], judgments=["judged hi", "judged hi"], decisions=[[], []]
    )


def test_a_baseline_without_a_pinned_model_gets_the_one_that_answered(files):
    files.write_baseline(version="2.0.0")

    assert files.measure(sample(0, *FIRST), sample(1, *SECOND)).exit_code == 0

    assert load_baseline(files.baseline).pinned_model == MODEL


def test_the_pinned_models_thinking_setting_is_kept(files):
    files.write_baseline(version="2.0.0", pinned_model="gemini:g@minimal")
    label = {"pinned_model": "gemini:g", "answers_by_model": {"gemini:g": 4}}

    done = files.measure(sample(0, *FIRST, **label), sample(1, *SECOND, **label))

    assert done.exit_code == 0, done.output
    assert load_baseline(files.baseline).pinned_model == "gemini:g@minimal"


@pytest.mark.parametrize("pin", ["gemini:gemini-3-flash", "gemini:gemini-3-flash@minimal"])
def test_an_overridden_thinking_setting_is_no_baseline(files, monkeypatch, pin):
    """GEMINI_THINKING, which only a baseline that states no setting of its own leaves room for."""
    monkeypatch.setenv("GEMINI_THINKING", "high")
    files.write_baseline(version="2.0.0", pinned_model=pin)
    shipped = shipped_arm("gemini:gemini-3-flash", pin)
    assert shipped.thinking == ("minimal" if "@" in pin else "low")
    label = {"pinned_model": shipped.model, "answers_by_model": {shipped.model: 4}}
    label["arm"] = msgspec.structs.replace(shipped, thinking="high")

    done = files.measure(sample(0, *FIRST, **label), sample(1, *SECOND, **label))

    assert done.exit_code == 1
    assert f"thinking (high, {shipped.thinking})" in done.output


def test_a_report_that_does_not_say_its_settings_is_no_baseline(files, monkeypatch):
    monkeypatch.setattr("tests.unit.test_measure_baseline.as_shipped", lambda reports, _: reports)

    done = files.measure(*GOOD)

    assert done.exit_code == 1
    assert "does not say which settings it ran with" in done.output


def _failed(report: EvalRunResponse) -> EvalRunResponse:
    down = EvalQueryResult(
        query="b", query_id="b", passed=False, error=EvalQueryError.PROVIDER_DEGRADED
    )
    return msgspec.structs.replace(report, results=[report.results[0], down, *report.results[2:]])


def _without_keys(report: EvalRunResponse, *names: str) -> EvalRunResponse:
    bare = [msgspec.structs.replace(r, **dict.fromkeys(names)) for r in report.results]
    return msgspec.structs.replace(report, results=bare)


def _without_decisions(report: EvalRunResponse) -> EvalRunResponse:
    bare = [msgspec.structs.replace(r, decision_keys=[]) for r in report.results]
    return msgspec.structs.replace(report, results=bare)


def _unverified(report: EvalRunResponse) -> EvalRunResponse:
    unchecked = msgspec.structs.replace(report.results[1], unverified=True)
    results = [report.results[0], unchecked, *report.results[2:]]
    return msgspec.structs.replace(report, results=results)


GOOD = sample(0, *FIRST), sample(1, *SECOND)
OTHER = "groq:other"


@pytest.mark.parametrize(
    ("reports", "why"),
    [
        ([], "this report holds none"),
        (GOOD[:1], "this report holds 0"),
        ([GOOD[0], GOOD[0]], "this report holds 0, 0"),
        ([GOOD[1], GOOD[0]], "this report holds 1, 0"),
        ([*GOOD, sample(2, *FIRST)], "this report holds 0, 1, 2"),
        ([GOOD[0], sample(1, *SECOND, partial=True)], "Sample 1 is partial"),
        ([_failed(GOOD[0]), GOOD[1]], "Sample 0 is incomplete: no scores for b (provider_deg"),
        ([GOOD[0], sample(1, *SECOND, gold_set_sha256="other")], "used another Gold Set than"),
        ([GOOD[0], _unverified(GOOD[1])], "Sample 1 is incomplete: Jev could not decide"),
        ([sample(0), sample(1)], "no scores for any query"),
        ([GOOD[0], sample(1, *SECOND[:3])], "different queries or metrics"),
        ([GOOD[0], sample(1, *SECOND[:3], (None, 0.9))], "different queries or metrics"),
        ([GOOD[0], sample(1, *SECOND, pinned_model=OTHER)], "one Pinned Eval Model"),
        ([sample(k, *FIRST, pinned_model=None) for k in (0, 1)], "one Pinned Eval Model"),
        (
            [GOOD[0], sample(1, *SECOND, answers_by_model={MODEL: 3, OTHER: 1})],
            f"these came from {MODEL}, {OTHER}",
        ),
        (
            [sample(k, *FIRST, pinned_model=OTHER, answers_by_model={OTHER: 4}) for k in (0, 1)],
            f"pins {MODEL}, but {OTHER} answered",
        ),
        ([sample(k, *FIRST, kernel_class=None) for k in (0, 1)], "an unknown one"),
        ([GOOD[0], sample(1, *SECOND, kernel_class="avx2")], "names arm, avx2"),
        (
            [GOOD[0], _without_keys(GOOD[1], "generation_key")],
            "Sample 1 names no recorded request for a, b",
        ),
        (
            [GOOD[0], _without_keys(GOOD[1], "judgment_key")],
            "Sample 1 names no recorded request for a, b",
        ),
        (
            [GOOD[0], _without_decisions(GOOD[1])],
            "Sample 1 names no recorded request for a, b",
        ),
    ],
)
def test_measuring_refuses_anything_but_two_whole_samples_of_one_model(files, reports, why):
    before = files.baseline.read_text()

    done = files.measure(*reports)

    assert done.exit_code == 1
    assert why in done.output
    assert files.baseline.read_text() == before


@pytest.mark.parametrize("completion", [c for c in EvalCompletion if c != EvalCompletion.COMPLETE])
def test_measuring_refuses_an_incomplete_sample(files, completion):
    stopped = sample(1, *SECOND, completion=completion, not_reached=["e"])

    done = files.measure(GOOD[0], stopped)

    assert done.exit_code == 1
    assert f"Sample 1 is incomplete ({completion})" in done.output


def test_measuring_refuses_a_recording_without_the_answers_of_both_samples(files):
    files.record([GOOD[0]])

    done = files.measure(*GOOD, record=False)

    assert done.exit_code == 1
    assert "lacks 16 of the 32 answers, decisions and judgments" in done.output


@pytest.mark.parametrize("content", ["{oops", '{"a": 1}', "[1]"])
def test_a_file_that_is_no_report_is_refused(files, content):
    files.recording.touch()
    files.report.write_text(content)
    args = ["--baseline", str(files.baseline), "--recording", str(files.recording)]

    done = CliRunner().invoke(cli.main, ["measure-baseline", str(files.report), *args])

    assert done.exit_code == 1
    assert "is not an `eval --output` report" in done.output


def test_measuring_refuses_a_baseline_with_a_malformed_pinned_model(files):
    files.write_baseline(version="2.0.0", pinned_model="nonsense")

    done = files.measure(*as_shipped(GOOD, Path("no baseline")))

    assert done.exit_code == 1
    assert "Invalid pinned_model in the baseline" in done.output


def test_measuring_refuses_a_malformed_recording(files):
    files.recording.write_text("{oops\n")

    done = files.measure(*GOOD)

    assert done.exit_code == 1
    assert "malformed at line 1" in done.output


def test_measuring_without_a_baseline_file_says_so(files):
    files.baseline.unlink()

    done = files.measure(*GOOD)

    assert done.exit_code == 1
    assert "Evaluation baseline not found" in done.output


@pytest.mark.parametrize("content", [None, "{oops"])
def test_a_gold_set_that_cannot_be_read_is_refused(files, content):
    files.measure(*GOOD)
    if content is None:
        files.dataset.unlink()
    else:
        files.dataset.write_text(content)
    args = ["--baseline", str(files.baseline), "--recording", str(files.recording)]
    args += ["--dataset", str(files.dataset)]

    done = CliRunner().invoke(cli.main, ["measure-baseline", str(files.report), *args])

    assert done.exit_code == 1
    assert "Gold Set" in done.output


def test_a_folder_is_no_report(files, tmp_path):
    files.recording.touch()
    args = ["--recording", str(files.recording)]

    done = CliRunner().invoke(cli.main, ["measure-baseline", str(tmp_path), *args])

    assert done.exit_code == 2
    assert "is a directory" in done.output


def test_the_working_recording_is_the_default(files, monkeypatch):
    monkeypatch.chdir(files.recording.parent)
    files.recording = Path(DEFAULT_EVAL_RECORDING)
    files.measure(*GOOD)
    args = ["--baseline", str(files.baseline), "--dataset", str(files.dataset)]

    done = CliRunner().invoke(cli.main, ["measure-baseline", str(files.report), *args])

    assert done.exit_code == 0, done.output


# --- Kernel Classes ------------------------------------------------------------------------


def _on_avx2(report: EvalRunResponse, *changed: str) -> EvalRunResponse:
    """The run on another CPU, whose reranker changed the prompts of ``changed``."""
    results = [
        msgspec.structs.replace(
            r,
            generation_key=f"{r.query_id}/0/avx2",
            judgment_key=f"judged {r.query_id}/0/avx2",
            decision_keys=[f"route {r.query_id}/0", f"noul {r.query_id}/0/avx2"],
            faithfulness=0.1,
        )
        if r.query_id in changed
        else r
        for r in report.results
    ]
    return msgspec.structs.replace(report, results=results, kernel_class="avx2")


def test_adding_a_kernel_class_keeps_the_exclusions(files):
    files.measure(*GOOD)
    _exclude(files, b="Two Routes, two answers")

    done = files.measure(_on_avx2(GOOD[0]), add=True)

    assert "Kept off Known-Good: b (Two Routes, two answers)" in done.output
    baseline = load_baseline(files.baseline)
    assert baseline.known_good == ["a", "c", "d"]
    assert baseline.known_good_exclusions == {"b": "Two Routes, two answers"}


def test_a_kernel_class_is_added_without_measuring_again(files):
    files.measure(*GOOD)
    before = json.loads(files.baseline.read_text())

    done = files.measure(_on_avx2(GOOD[0], "b"), add=True)

    assert done.exit_code == 0, done.output
    after = json.loads(files.baseline.read_text())
    requests = after["sampled"]["requests"]
    # The same request as on arm has the same Samples behind it; b's own answer was judged here
    assert {q: requests["avx2"][q] for q in "acd"} == {q: requests["arm"][q] for q in "acd"}
    assert requests["avx2"]["b"] == {
        "generation": ["b/0/avx2"],
        "judgments": ["judged b/0/avx2"],
        "decisions": [["route b/0", "noul b/0/avx2"]],
        "scores": {"faithfulness": [0.1], "answer_correctness": [0.9]},
    }
    assert "Kernel Class avx2 added" in done.output
    assert "1 differ from arm: b" in done.output
    assert "differ from avx2" not in done.output
    digest = hashlib.sha256(files.recording.read_bytes()).hexdigest()
    assert after["sampled"]["recording"]["sha256"] == digest
    # Everything measured stays
    del after["sampled"]["requests"]["avx2"]
    after["sampled"]["recording"] = before["sampled"]["recording"]
    assert after == before


def test_an_added_class_keeps_its_own_decisions_behind_the_same_prompt(files):
    """Its reranker offered Noul other candidates, and Noul kept the same Chunks."""
    files.measure(*GOOD)
    asked = _on_avx2(GOOD[0])
    b = msgspec.structs.replace(asked.results[1], decision_keys=["route b/0", "noul b/0/avx2"])
    asked = msgspec.structs.replace(asked, results=[asked.results[0], b, *asked.results[2:]])

    assert files.measure(asked, add=True).exit_code == 0

    measured = load_baseline(files.baseline).sampled
    assert measured is not None
    assert measured.requests["avx2"]["b"] == QueryRequests(
        generation=["b/0", "b/1"],
        judgments=["judged b/0", "judged b/1"],
        decisions=[["route b/0", "noul b/0/avx2"], ["route b/1", "noul b/1"]],
    )


@pytest.mark.parametrize("same", ["generation_key", "judgment_key"])
def test_an_added_class_that_sent_only_half_the_same_has_its_own_scores(files, same):
    """The same prompt judged with other Chunks or another answer, or the other way round."""
    files.measure(*GOOD)
    asked = _on_avx2(GOOD[0], "b")
    b = msgspec.structs.replace(asked.results[1], **{same: getattr(GOOD[0].results[1], same)})
    asked = msgspec.structs.replace(asked, results=[asked.results[0], b, *asked.results[2:]])

    assert files.measure(asked, add=True).exit_code == 0

    measured = load_baseline(files.baseline).sampled
    assert measured is not None
    assert measured.requests["avx2"]["b"].scores == {
        "faithfulness": [0.1],
        "answer_correctness": [0.9],
    }


@pytest.mark.parametrize("version", ["3.0.0", "3.0.7-throwaway.1"])
def test_a_class_added_to_a_published_baseline_raises_its_version(files, version):
    """The version names the published recording's tag, which is taken."""
    files.measure(*GOOD)
    data = json.loads(files.baseline.read_text())
    asset = {"tag": "eval-baseline-3.0.0", "asset": "a", "sha256": "0"}
    data["sampled"]["recording"]["published"] = asset
    data["version"] = version
    files.baseline.write_text(json.dumps(data))

    assert files.measure(_on_avx2(GOOD[0], "b"), add=True).exit_code == 0

    after = load_baseline(files.baseline)
    assert after.version == "3.1.0"
    assert after.sampled is not None and after.sampled.recording.published is None


def test_a_decision_key_that_names_another_kind_of_entry_is_refused(files):
    a = GOOD[0].results[0]
    odd = msgspec.structs.replace(a, decision_keys=[a.judgment_key])
    first = msgspec.structs.replace(GOOD[0], results=[odd, *GOOD[0].results[1:]])
    files.record([*GOOD])

    done = files.measure(first, GOOD[1], record=False)

    assert done.exit_code == 1
    assert "holds no decision judged a/0" in done.output


@pytest.mark.parametrize(
    ("report", "why"),
    [
        (GOOD[0], "already covers Kernel Class arm"),
        (_on_avx2(GOOD[1]), "added from Sample 0"),
        (_on_avx2(sample(0, *FIRST[:3])), "the Gold Set is not the one it was measured on"),
        (_on_avx2(sample(0, *FIRST, partial=True)), "Sample 0 is partial"),
        (
            _on_avx2(sample(0, *FIRST, arm=ExperimentArm(MODEL, model_named=True))),
            "Run it again without --model",
        ),
        (
            _on_avx2(sample(0, *FIRST, answers_by_model={MODEL: 3, OTHER: 1})),
            f"these came from {MODEL}, {OTHER}",
        ),
        (
            _on_avx2(sample(0, *FIRST, pinned_model=OTHER, answers_by_model={})),
            f"and {OTHER} answered",
        ),
    ],
)
def test_a_kernel_class_that_cannot_be_added_changes_nothing(files, report, why):
    files.measure(*GOOD)
    before = files.baseline.read_text()

    done = files.measure(report, add=True)

    assert done.exit_code == 1
    assert why in done.output
    assert files.baseline.read_text() == before


def test_an_added_class_needs_the_measured_recording_with_entries_added(files):
    """Here a new recording answers the same Sample 0 requests, but Sample 1 is gone."""
    files.measure(*GOOD)
    before = files.baseline.read_text()
    files.recording.unlink()

    done = files.measure(_on_avx2(GOOD[0]), add=True)

    assert done.exit_code == 1
    assert "does not start with the baseline's (recording.jsonl)" in done.output
    assert files.baseline.read_text() == before


def test_an_added_class_needs_its_own_answers_recorded(files):
    files.measure(*GOOD)

    done = files.measure(_on_avx2(GOOD[0], "b"), add=True, record=False)

    assert done.exit_code == 1
    assert "lacks 3 of the 16 answers, decisions and judgments" in done.output


def test_a_third_class_continues_the_second_ones_recording(files):
    files.measure(*GOOD)
    files.measure(_on_avx2(GOOD[0], "b"), add=True)
    third = msgspec.structs.replace(_on_avx2(GOOD[0], "c"), kernel_class="avx512_vnni")

    assert files.measure(third, add=True).exit_code == 0

    measured = load_baseline(files.baseline).sampled
    assert measured is not None
    assert list(measured.requests) == ["arm", "avx2", "avx512_vnni"]


@pytest.mark.parametrize("gold", [["a", "b", "c", "d", "e"], ["a", "b", "c"], None])
def test_measuring_refuses_samples_of_another_gold_set(files, gold):
    """Another file, or (None) a reference answer edited since the run."""
    files.write_gold_set(["a", "b", "c", "d"])
    used = files.gold_set_hash()
    before = files.baseline.read_text()
    reports = [msgspec.structs.replace(r, gold_set_sha256=used) for r in GOOD]

    done = files.measure(*reports, gold=gold, reference="A." if gold else "Edited.")

    assert done.exit_code == 1
    assert "used another Gold Set than" in done.output
    assert files.baseline.read_text() == before


def test_adding_a_class_from_an_empty_report_is_refused(files):
    files.measure(*GOOD)

    done = files.measure(add=True)

    assert done.exit_code == 1
    assert "added from Sample 0" in done.output


def test_a_class_is_added_only_to_a_version_3_baseline(files):
    done = files.measure(GOOD[0], add=True)

    assert done.exit_code == 1
    assert "no version 3 baseline" in done.output


# --- From a recorded run to a gate ----------------------------------------------------------


async def test_kernel_classes_share_the_answers_to_identical_requests(tmp_path, monkeypatch):
    """The second class pays only for the one prompt its CPU changes."""
    path = tmp_path / "recording.jsonl"
    dataset, baseline = write_files(tmp_path, greeting=True)
    report = tmp_path / "run.json"
    monkeypatch.setattr(runner_module, "detect_kernel_class", lambda: "avx512_vnni")
    drawn = await Run(path, "first").evaluate_samples((dataset, baseline), 2)
    report.write_bytes(msgspec.json.encode(as_shipped(drawn, baseline)))
    args = [str(report), "--baseline", str(baseline), "--recording", str(path)]
    args += ["--dataset", str(dataset)]
    done = CliRunner().invoke(cli.main, ["measure-baseline", *args])
    assert done.exit_code == 0, done.output

    monkeypatch.setattr(runner_module, "detect_kernel_class", lambda: "avx2")
    same = Run(path, "second")
    await same.evaluate((dataset, baseline))
    assert _calls(same) == 0
    other = Run(path, "third", chunks={**CHUNKS, "q2": "Fact 2, reworded."})
    added = await other.evaluate((dataset, baseline))
    report.write_bytes(msgspec.json.encode(as_shipped([added], baseline)))
    assert other.groq.questions == ["q2"]
    done = CliRunner().invoke(cli.main, ["measure-baseline", *args, "--add-kernel-class"])
    assert done.exit_code == 0, done.output

    measured = load_baseline(baseline)
    assert measured.pinned_model == LABEL
    assert measured.sampled is not None
    vnni, avx2 = (measured.sampled.prompts(k) for k in ("avx512_vnni", "avx2"))
    assert {q for q in avx2 if avx2[q] != vnni[q]} == {"q2"}
    # A version 3 baseline gates a run: replaying its own Sample passes
    monkeypatch.setattr(runner_module, "detect_kernel_class", lambda: "avx512_vnni")
    replayed = await Run(path, "fourth", may_call=frozenset()).evaluate((dataset, baseline))
    assert replayed.passed_gate is True
    assert replayed.floor_rule == "known_good"


async def test_a_recording_with_other_answers_to_the_same_requests_is_refused(tmp_path):
    """As after `--replay refresh`, when --recording still names the file that run ignored."""
    old, fresh = tmp_path / "recording.jsonl", tmp_path / "refreshed.jsonl"
    dataset, baseline = write_files(tmp_path)
    before = baseline.read_text()
    await Run(old, "old").evaluate_samples((dataset, baseline), 2)
    drawn = await Run(fresh, "fresh").evaluate_samples((dataset, baseline), 2)
    report = tmp_path / "run.json"
    report.write_bytes(msgspec.json.encode(as_shipped(drawn, baseline)))
    args = ["measure-baseline", str(report), "--baseline", str(baseline)]
    args += ["--dataset", str(dataset), "--recording"]

    wrong = CliRunner().invoke(cli.main, [*args, str(old)])

    assert wrong.exit_code == 1
    assert "lacks 6 of the 24 answers, decisions and judgments" in wrong.output
    assert baseline.read_text() == before
    assert CliRunner().invoke(cli.main, [*args, str(fresh)]).exit_code == 0


# --- Versions -------------------------------------------------------------------------------


def test_the_committed_baseline_loads():
    """With the Decision Ledger beside it, which holds every decision it used."""
    path = Path(__file__).resolve().parents[2] / "eval_baseline.json"

    load_ledger_of(path, load_baseline(path))


def test_a_version_2_baseline_still_loads():
    """A copy of the last one that was committed."""
    old = load_baseline(Path(__file__).with_name("baseline_v2.json"))

    assert old.version == "2.0.0"
    assert old.measurement is not None
    assert old.gate_thresholds.max_regression_delta == old.measurement.tolerance


@pytest.mark.parametrize("field", ["sampled", "known_good", "pinned_model"])
def test_a_version_3_baseline_without_its_evidence_is_refused(files, field):
    files.measure(*GOOD)
    data = json.loads(files.baseline.read_text())
    del data[field]
    files.baseline.write_text(json.dumps(data))

    with pytest.raises(BaselineError, match=f"version 3 needs {field}"):
        load_baseline(files.baseline)


@pytest.mark.parametrize(
    ("excluded", "why"),
    [("b", "b is in both known_good and known_good_exclusions"), ("z", "names z, which")],
)
def test_an_exclusion_that_contradicts_the_baseline_is_refused(files, excluded, why):
    files.measure(*GOOD)
    data = json.loads(files.baseline.read_text())
    data["known_good_exclusions"] = {excluded: "Two Routes, two answers"}
    files.baseline.write_text(json.dumps(data))

    with pytest.raises(BaselineError, match=why):
        load_baseline(files.baseline)


@pytest.mark.parametrize("field", ["generation", "decisions"])
def test_a_baseline_that_lost_a_sample_of_a_request_is_refused(files, field):
    files.measure(*GOOD)
    data = json.loads(files.baseline.read_text())
    del data["sampled"]["requests"]["arm"]["b"][field][0]
    files.baseline.write_text(json.dumps(data))

    with pytest.raises(BaselineError, match="b on arm needs one generation and one decisions"):
        load_baseline(files.baseline)


def test_an_entry_without_any_sample_is_refused(files):
    files.measure(*GOOD)
    data = json.loads(files.baseline.read_text())
    empty = {"generation": [], "judgments": [], "decisions": []}
    data["sampled"]["requests"]["arm"]["b"] = empty
    files.baseline.write_text(json.dumps(data))

    with pytest.raises(BaselineError, match="b on arm needs one generation"):
        load_baseline(files.baseline)


@pytest.mark.parametrize("version", ["2.0.0", "3.0.0"])
def test_a_malformed_pinned_model_is_refused_on_loading(files, version):
    """So an Eval Job fails before it pays for any answer."""
    files.measure(*GOOD)
    data = json.loads(files.baseline.read_text())
    files.baseline.write_text(json.dumps({**data, "version": version, "pinned_model": "nonsense"}))

    with pytest.raises(BaselineError, match="Invalid pinned_model"):
        load_baseline(files.baseline)


@pytest.mark.parametrize("version", ["1.0.0", "4.0.0", "30.0.0"])
def test_an_unknown_baseline_version_is_refused(files, version):
    files.write_baseline(version=version)

    with pytest.raises(BaselineError, match="unsupported version"):
        load_baseline(files.baseline)
