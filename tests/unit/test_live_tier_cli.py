"""Live Tier CLI tests: report export, missing-key failures and baseline measurement.

No real keys, models or network: the harness and the Jev judge are mocked.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import ANY, AsyncMock, MagicMock

import msgspec
import pytest
from click.testing import CliRunner

from lattice_rag import cli, eval_command
from lattice_rag.api.dtos import (
    EvalCompletion,
    EvalQueryError,
    EvalQueryResult,
    EvalRunResponse,
    UnresolvedRequest,
)
from lattice_rag.config import ModelSpec
from lattice_rag.eval.recording import UnresolvedRequestError
from lattice_rag.harness import build_harness, close_harness
from lattice_rag.token_usage import TokenUsage
from lattice_rag.vocabulary import GenerationProvider, RecordKind


def _report(passed: bool = True) -> EvalRunResponse:
    return EvalRunResponse(
        total_queries=1,
        passed_gate=passed,
        regression_delta=0.0,
        mean_faithfulness=0.9,
        mean_context_precision=0.8,
        mean_answer_relevance=0.95,
        mean_answer_correctness=0.85,
        results=[EvalQueryResult(query="q", passed=passed, faithfulness=0.9)],
    )


# The model the mocked_live_eval fixture's baseline pins
_FIXTURE_PIN = ModelSpec(GenerationProvider.GROQ, "some-model")


@pytest.fixture
def mocked_live_eval(monkeypatch, tmp_path: Path):
    """Replace the harness, judge and runner so `lattice-rag eval` runs offline.

    The default baseline is a copy in a temporary working directory that pins a Groq model.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "eval_baseline.json").write_text(
        json.dumps({**_BASELINE, "pinned_model": "groq:some-model"})
    )
    config = MagicMock()
    harness = {
        "config": config,
        "orchestrator": MagicMock(),
        "embed_svc": MagicMock(),
        "pinned": MagicMock(),
        "jev_client_for": lambda kind: AsyncMock(),
    }
    monkeypatch.setattr(eval_command, "build_harness", AsyncMock(return_value=harness))
    monkeypatch.setattr(eval_command, "close_harness", AsyncMock())
    monkeypatch.setattr("lattice_rag.eval.JevEvaluator", lambda **_: AsyncMock())
    monkeypatch.setattr("lattice_rag.storage.extract.EntityExtractor", MagicMock())
    runner = MagicMock()
    runner.run_evaluation = AsyncMock(return_value=_report())

    def make_runner(**kwargs: object) -> MagicMock:
        runner.made_with = kwargs
        return runner

    monkeypatch.setattr("lattice_rag.eval.EvalRunner", make_runner)
    monkeypatch.setenv("TYPESAFE_API_KEY", "mock-typesafe")
    monkeypatch.setenv("LLM_POOL", "groq:some-model,gemini:other-model")
    monkeypatch.setenv("GROQ_API_KEY", "mock-groq")
    return runner


def test_eval_writes_the_report_to_output(mocked_live_eval, tmp_path: Path):
    out = tmp_path / "run.json"

    result = CliRunner().invoke(cli.main, ["eval", "--output", str(out)])

    assert result.exit_code == 0, result.output
    assert "Max Regression Delta:    +0.0000" in result.output
    written = msgspec.json.decode(out.read_bytes(), type=EvalRunResponse)
    assert written.mean_answer_correctness == 0.85
    assert written.results[0].query == "q"


def test_eval_writes_the_report_even_when_the_gate_fails(mocked_live_eval, tmp_path: Path):
    """A failing run is still a measurement; the report must survive the non-zero exit."""
    mocked_live_eval.run_evaluation.return_value = _report(passed=False)
    out = tmp_path / "run.json"

    result = CliRunner().invoke(cli.main, ["eval", "--output", str(out)])

    assert result.exit_code == 1
    assert json.loads(out.read_text())["passedGate"] is False


@pytest.mark.parametrize("missing", ["TYPESAFE_API_KEY", "GROQ_API_KEY"])
def test_eval_without_a_live_key_fails_and_names_it(mocked_live_eval, monkeypatch, missing):
    """A missing secret is a visible failure, never a silent skip or a degraded run."""
    monkeypatch.setenv(missing, "")

    result = CliRunner().invoke(cli.main, ["eval"])

    assert result.exit_code == 2  # not 1: no gate failed
    assert missing in result.output
    mocked_live_eval.run_evaluation.assert_not_called()


def _baseline_naming(tmp_path: Path, pinned_model: str | None) -> str:
    data: dict[str, object] = dict(_BASELINE)
    if pinned_model is not None:
        data["pinned_model"] = pinned_model
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(data))
    return str(path)


def _pinned_spec(mocked_harness: AsyncMock) -> ModelSpec:
    return mocked_harness.await_args.kwargs["pinned"]


def test_eval_answers_with_the_model_the_baseline_pins_and_ignores_llm_pool(
    mocked_live_eval, monkeypatch, tmp_path: Path
):
    monkeypatch.setenv("LLM_POOL", "gemini:m,cloudflare:@cf/v/m")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    baseline = _baseline_naming(tmp_path, "groq:qwen/qwen3.8-27b")

    result = CliRunner().invoke(cli.main, ["eval", "--baseline", baseline])

    assert result.exit_code == 0, result.output
    assert _pinned_spec(eval_command.build_harness) == ModelSpec(
        GenerationProvider.GROQ, "qwen/qwen3.8-27b"
    )
    assert "Pinned Eval Model: groq:qwen/qwen3.8-27b" in result.output
    # The runner gets the harness's pinned model, so it can stop on the daily limit
    harness = eval_command.build_harness.return_value
    assert mocked_live_eval.made_with["pinned"] is harness["pinned"]


def test_a_baseline_that_pins_no_model_falls_back_to_the_production_default(
    mocked_live_eval, monkeypatch, tmp_path: Path
):
    """The production default is the first member of the default pool, not of LLM_POOL."""
    monkeypatch.setenv("LLM_POOL", "groq:m")
    monkeypatch.setenv("GEMINI_API_KEY", "mock-gemini")

    result = CliRunner().invoke(cli.main, ["eval", "--baseline", _baseline_naming(tmp_path, None)])

    assert result.exit_code == 0, result.output
    assert _pinned_spec(eval_command.build_harness) == ModelSpec(
        GenerationProvider.GEMINI, "gemini-3.5-flash-lite"
    )


@pytest.mark.parametrize(
    ("pinned", "missing"),
    [
        ("gemini:gemini-3.5-flash-lite", "GEMINI_API_KEY"),
        ("cloudflare:@cf/v/m", "CLOUDFLARE_API_TOKEN"),
        ("cloudflare:@cf/v/m", "CLOUDFLARE_ACCOUNT_ID"),
    ],
)
def test_eval_needs_the_credentials_of_the_pinned_model(
    mocked_live_eval, monkeypatch, tmp_path: Path, pinned, missing
):
    """Without them nothing could answer: a one-model run has no backup."""
    monkeypatch.setenv(missing, "")

    result = CliRunner().invoke(
        cli.main, ["eval", "--baseline", _baseline_naming(tmp_path, pinned)]
    )

    assert result.exit_code != 0
    assert missing in result.output
    mocked_live_eval.run_evaluation.assert_not_called()


def test_eval_runs_without_the_credentials_of_other_pool_members(
    mocked_live_eval, monkeypatch, tmp_path: Path
):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    baseline = _baseline_naming(tmp_path, "groq:some-model")

    assert CliRunner().invoke(cli.main, ["eval", "--baseline", baseline]).exit_code == 0


@pytest.mark.parametrize(
    ("completion", "reason"),
    [
        (EvalCompletion.DAILY_LIMIT, "daily limit"),
        (EvalCompletion.SHORT_OF_REQUESTS, "too few requests left"),
        (EvalCompletion.PROVIDER_DOWN, "provider down"),
    ],
)
def test_a_stopped_run_exits_incomplete_and_says_why_and_what_it_missed(
    mocked_live_eval, tmp_path: Path, completion, reason
):
    mocked_live_eval.run_evaluation.return_value = msgspec.structs.replace(
        _report(), completion=completion, not_reached=["eval_02", "eval_03"]
    )
    baseline = _baseline_naming(tmp_path, "groq:some-model")

    result = CliRunner().invoke(cli.main, ["eval", "--baseline", baseline])

    assert result.exit_code == 3
    assert f"INCOMPLETE (groq:some-model: {reason}): 2 queries not reached" in result.output
    assert "eval_02, eval_03" in result.output


# --- Baseline measurement from repeated Live Tier runs ---------------------------------

_BASELINE = {
    "version": "3.0.0",
    "updated_at": "2026-01-01T00:00:00Z",
    "total_queries": 3,
    "metrics": {"faithfulness": 0.5},
    "gate_thresholds": {
        "max_regression_delta": 0.03,
        "min_query_floor": 0.5,
        "pass_thresholds": {
            "faithfulness": 0.7,
            "context_precision": 0.65,
            "answer_relevance": 0.7,
            "answer_correctness": 0.7,
        },
    },
}


def _run_file(tmp_path: Path, name: str, faithfulness: float, precision: float) -> str:
    report = EvalRunResponse(
        total_queries=3,
        passed_gate=False,
        regression_delta=0.0,
        mean_faithfulness=faithfulness,
        mean_context_precision=precision,
        mean_answer_relevance=0.9,
        mean_answer_correctness=None,  # never judged in any run
    )
    path = tmp_path / name
    path.write_bytes(msgspec.json.encode(report))
    return str(path)


def test_measure_baseline_sets_means_and_two_sigma_tolerance(tmp_path: Path):
    """Faithfulness 0.80/0.84/0.88 has mean 0.84 and sample sd 0.04, so 2 sd = 0.08,
    the widest of the metrics; precision is constant (sd 0)."""
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_BASELINE))
    runs = [
        _run_file(tmp_path, "r1.json", 0.80, 0.70),
        _run_file(tmp_path, "r2.json", 0.84, 0.70),
        _run_file(tmp_path, "r3.json", 0.88, 0.70),
    ]

    result = CliRunner().invoke(cli.main, ["measure-baseline", *runs, "--baseline", str(baseline)])

    assert result.exit_code == 0, result.output
    from lattice_rag.eval.gate import load_baseline

    loaded = load_baseline(baseline)
    assert loaded.metrics == pytest.approx(
        {"faithfulness": 0.84, "context_precision": 0.70, "answer_relevance": 0.9}
    )
    assert loaded.gate_thresholds.max_regression_delta == pytest.approx(0.08)
    # Floor and per-query thresholds are policy, not measurements: untouched
    assert loaded.gate_thresholds.min_query_floor == 0.5
    assert loaded.gate_thresholds.pass_thresholds.faithfulness == 0.7
    assert loaded.measurement is not None
    assert [r["faithfulness"] for r in loaded.measurement.runs] == [0.80, 0.84, 0.88]
    assert loaded.measurement.stdev["faithfulness"] == pytest.approx(0.04)
    assert "2" in loaded.measurement.tolerance_rule


def test_measure_baseline_notes_record_the_model_mix(tmp_path: Path):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_BASELINE))
    mixes = [
        {"groq:qwen/qwen3.8-27b": 2, "groq:openai/gpt-oss-120b": 1},
        {"groq:qwen/qwen3.8-27b": 3},
    ]
    runs = []
    for i, mix in enumerate(mixes):
        path = tmp_path / f"r{i}.json"
        path.write_bytes(
            msgspec.json.encode(
                EvalRunResponse(
                    total_queries=3,
                    passed_gate=True,
                    regression_delta=0.0,
                    mean_faithfulness=0.8 + i / 100,
                    answers_by_model=mix,
                )
            )
        )
        runs.append(str(path))

    result = CliRunner().invoke(cli.main, ["measure-baseline", *runs, "--baseline", str(baseline)])

    assert result.exit_code == 0, result.output
    from lattice_rag.eval.gate import load_baseline

    measurement = load_baseline(baseline).measurement
    assert measurement is not None
    assert measurement.notes == (
        "Model mix over 2 runs: groq:qwen/qwen3.8-27b 5, groq:openai/gpt-oss-120b 1"
    )


def test_measure_baseline_records_route_accuracy_per_run_and_mean(tmp_path: Path):
    """Route Accuracy is advisory, so it is recorded next to the means but sets no tolerance."""
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_BASELINE))
    runs = []
    for i, accuracy in enumerate([0.975, 0.9625, None]):
        path = tmp_path / f"r{i}.json"
        path.write_bytes(
            msgspec.json.encode(
                EvalRunResponse(
                    total_queries=3,
                    passed_gate=True,
                    regression_delta=0.0,
                    mean_faithfulness=0.8,
                    route_accuracy=accuracy,
                )
            )
        )
        runs.append(str(path))

    result = CliRunner().invoke(cli.main, ["measure-baseline", *runs, "--baseline", str(baseline)])

    assert result.exit_code == 0, result.output
    from lattice_rag.eval.gate import load_baseline

    measurement = load_baseline(baseline).measurement
    assert measurement is not None
    assert measurement.route_accuracy_runs == [0.975, 0.9625]  # a run with none scored is skipped
    assert measurement.route_accuracy == pytest.approx(0.9688)
    assert measurement.tolerance == pytest.approx(0.01)  # Route Accuracy never widens it


def test_measure_baseline_needs_at_least_two_runs(tmp_path: Path):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_BASELINE))
    run = _run_file(tmp_path, "r1.json", 0.8, 0.7)

    result = CliRunner().invoke(cli.main, ["measure-baseline", run, "--baseline", str(baseline)])

    assert result.exit_code != 0
    assert "at least two" in result.output
    assert json.loads(baseline.read_text()) == _BASELINE


def _scored(qid: str, faithfulness: float, error: EvalQueryError | None = None) -> EvalQueryResult:
    if error is not None:
        return EvalQueryResult(query=qid, passed=False, error=error, query_id=qid)
    return EvalQueryResult(
        query=qid, passed=True, faithfulness=faithfulness, answer_correctness=0.9, query_id=qid
    )


def _run_with_results(tmp_path: Path, name: str, results: list[EvalQueryResult]) -> str:
    report = EvalRunResponse(
        total_queries=len(results),
        passed_gate=False,
        regression_delta=0.0,
        mean_faithfulness=0.8,
        results=results,
    )
    path = tmp_path / name
    path.write_bytes(msgspec.json.encode(report))
    return str(path)


def test_measure_baseline_records_queries_that_cleared_the_floor_in_every_run(tmp_path: Path):
    """good clears 0.50 in both runs; flaky misses once; erred fails once; vetoed has a
    Noul veto (faithfulness zeroed) once. Only good is a Known-Good Query."""
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_BASELINE))
    runs = [
        _run_with_results(
            tmp_path,
            "r1.json",
            [
                _scored("good", 0.9),
                _scored("flaky", 0.9),
                _scored("erred", 0.9),
                _scored("vetoed", 0.0),
            ],
        ),
        _run_with_results(
            tmp_path,
            "r2.json",
            [
                _scored("good", 0.5),
                _scored("flaky", 0.49),
                _scored("erred", 0, EvalQueryError.JUDGE_ERROR),
                _scored("vetoed", 0.9),
            ],
        ),
    ]

    result = CliRunner().invoke(cli.main, ["measure-baseline", *runs, "--baseline", str(baseline)])

    assert result.exit_code == 0, result.output
    from lattice_rag.eval.gate import load_baseline

    assert load_baseline(baseline).known_good == ["good"]
    assert "known_good -> 1 of 4" in result.output


def test_measure_baseline_without_query_ids_leaves_known_good_unset(tmp_path: Path):
    """Reports written before ids were recorded cannot name Known-Good Queries."""
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_BASELINE))
    runs = [_run_file(tmp_path, f"r{i}.json", 0.8 + i / 100, 0.7) for i in range(2)]

    result = CliRunner().invoke(cli.main, ["measure-baseline", *runs, "--baseline", str(baseline)])

    assert result.exit_code == 0, result.output
    assert "known_good" not in json.loads(baseline.read_text())
    assert "any query below the floor fails" in result.output


@pytest.mark.parametrize(
    "third",
    [
        [0.91, 0.82, 0.73],  # every query repeats the first run
        [0.91, 0.82, 0.40],  # one was generated again, e.g. after a failure in the first run
    ],
)
def test_measure_baseline_refuses_runs_that_repeat_the_same_answers(tmp_path: Path, third):
    """Runs sharing an Eval Recording replay one draw, so their variance would read as zero."""
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_BASELINE))
    runs = [
        _run_with_results(tmp_path, f"r{i}.json", [_scored(f"q{n}", v) for n, v in enumerate(vs)])
        for i, vs in enumerate([[0.91, 0.82, 0.73], [0.90, 0.80, 0.70], third], start=1)
    ]

    result = CliRunner().invoke(cli.main, ["measure-baseline", *runs, "--baseline", str(baseline)])

    assert result.exit_code == 1
    assert "Reports 1 and 3" in result.output
    assert "--recording" in result.output
    assert json.loads(baseline.read_text()) == _BASELINE


def test_measure_baseline_accepts_independent_runs_that_agree_on_a_few_queries(tmp_path: Path):
    """Half the queries scoring alike is not yet a repeated run, and failed ones never count."""
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_BASELINE))
    down = EvalQueryError.PROVIDER_DEGRADED
    runs = [
        _run_with_results(
            tmp_path, f"r{i}.json", [_scored("a", 1.0), _scored("b", v), _scored("c", 0, down)]
        )
        for i, v in enumerate([0.8, 0.9])
    ]

    result = CliRunner().invoke(cli.main, ["measure-baseline", *runs, "--baseline", str(baseline)])

    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("failed_run", [0, 1])
def test_measure_baseline_compares_only_queries_judged_in_both_runs(tmp_path: Path, failed_run):
    """Half the queries failed in one run; the other half are the same recorded answers."""
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_BASELINE))
    down = EvalQueryError.PROVIDER_DEGRADED
    runs = [
        _run_with_results(
            tmp_path,
            f"r{i}.json",
            [_scored("a", 0.8, down if i == failed_run else None), _scored("b", 0.9)],
        )
        for i in range(2)
    ]

    result = CliRunner().invoke(cli.main, ["measure-baseline", *runs, "--baseline", str(baseline)])

    assert result.exit_code == 1
    assert "Reports 1 and 2" in result.output


def test_measure_baseline_does_not_compare_reports_without_query_ids(tmp_path: Path):
    """Reports from before ids were recorded predate replay and cannot be matched up."""
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_BASELINE))
    result_without_id = EvalQueryResult(query="q", passed=True, faithfulness=0.9)
    runs = [_run_with_results(tmp_path, f"r{i}.json", [result_without_id]) for i in range(2)]

    result = CliRunner().invoke(cli.main, ["measure-baseline", *runs, "--baseline", str(baseline)])

    assert result.exit_code == 0, result.output


def test_eval_passes_configured_degraded_retry_delay(monkeypatch, mocked_live_eval):
    captured: dict = {}

    def _runner(**kwargs):
        captured.update(kwargs)
        return mocked_live_eval

    monkeypatch.setattr("lattice_rag.eval.EvalRunner", _runner)
    eval_command.build_harness.return_value["config"].eval_degraded_retry_delay = 9.0

    result = CliRunner().invoke(cli.main, ["eval"])

    assert result.exit_code == 0, result.output
    assert captured["degraded_retry_delay"] == 9.0


# --- Experiment Arms (#46 forced hops, #47 graph context) ----------------------


def test_eval_runs_the_configured_system_by_default(mocked_live_eval):
    result = CliRunner().invoke(cli.main, ["eval"])

    assert result.exit_code == 0, result.output
    eval_command.build_harness.assert_awaited_once_with(
        force_hops=None,
        graph_context=None,
        pinned=_FIXTURE_PIN,
        recording=ANY,
        budget=ANY,
        db_path=ANY,
    )


def test_eval_passes_the_experiment_arm_to_the_harness(mocked_live_eval):
    from lattice_rag.vocabulary import GraphContextMode

    result = CliRunner().invoke(
        cli.main, ["eval", "--force-hops", "2", "--graph-context", "relational"]
    )

    assert result.exit_code == 0, result.output
    eval_command.build_harness.assert_awaited_once_with(
        force_hops=2,
        graph_context=GraphContextMode.RELATIONAL,
        pinned=_FIXTURE_PIN,
        recording=ANY,
        budget=ANY,
        db_path=ANY,
    )


def test_eval_replays_the_working_recording_by_default(mocked_live_eval, tmp_path: Path):
    from lattice_rag.eval.recording import EvalRecording

    result = CliRunner().invoke(cli.main, ["eval"])

    assert result.exit_code == 0, result.output
    recording = eval_command.build_harness.call_args.kwargs["recording"]
    assert isinstance(recording, EvalRecording)
    assert recording.path == Path(eval_command.DEFAULT_EVAL_RECORDING)
    assert "Eval Recording: eval_recording.jsonl (0 recorded calls)" in result.output


def test_eval_judges_through_the_recording_and_closes_the_judge(monkeypatch, mocked_live_eval):
    from lattice_rag.eval.recording import RecordKind

    judges: list[tuple[RecordKind, AsyncMock]] = []

    def judge_client_for(kind: RecordKind) -> AsyncMock:
        judges.append((kind, AsyncMock()))
        return judges[-1][1]

    eval_command.build_harness.return_value["jev_client_for"] = judge_client_for
    evaluators: list[dict] = []
    monkeypatch.setattr(
        "lattice_rag.eval.JevEvaluator", lambda **kw: evaluators.append(kw) or AsyncMock()
    )

    result = CliRunner().invoke(cli.main, ["eval"])

    assert result.exit_code == 0, result.output
    [(kind, client)] = judges
    assert kind is RecordKind.JUDGMENT
    assert evaluators == [{"client": client}]
    client.aclose.assert_awaited_once()


def test_eval_takes_another_recording(mocked_live_eval, tmp_path: Path):
    result = CliRunner().invoke(cli.main, ["eval", "--recording", "arm.jsonl"])

    assert result.exit_code == 0, result.output
    assert eval_command.build_harness.call_args.kwargs["recording"].path == Path("arm.jsonl")


def test_eval_refuses_a_malformed_recording(mocked_live_eval, tmp_path: Path):
    (tmp_path / "bad.jsonl").write_text("not json\n{}\n")

    result = CliRunner().invoke(cli.main, ["eval", "--recording", "bad.jsonl"])

    assert result.exit_code == 2
    assert "malformed at line 1" in result.output
    mocked_live_eval.run_evaluation.assert_not_called()


@pytest.mark.parametrize("run_fails", [False, True], ids=["run ends", "run raises"])
def test_eval_closes_the_recording(monkeypatch, mocked_live_eval, run_fails):
    from lattice_rag.eval import access

    opened: list[access.EvalRecording] = []

    class Spy(access.EvalRecording):
        closes = 0

        def close(self) -> None:
            self.closes += 1
            super().close()

    monkeypatch.setattr(
        access,
        "EvalRecording",
        lambda path, **kw: opened.append(Spy(path, **kw)) or opened[-1],
    )
    if run_fails:
        mocked_live_eval.run_evaluation.side_effect = RuntimeError("boom")

    result = CliRunner().invoke(cli.main, ["eval"])

    assert (result.exit_code != 0) is run_fails
    [recording] = opened
    assert recording.closes == 1


@pytest.mark.parametrize("args", [["--force-hops", "3"], ["--graph-context", "sometimes"]])
def test_eval_rejects_an_unknown_arm(mocked_live_eval, args):
    result = CliRunner().invoke(cli.main, ["eval", *args])

    assert result.exit_code == 2
    mocked_live_eval.run_evaluation.assert_not_called()


def test_eval_tells_the_runner_which_queries_the_pinned_model_has_answered(
    mocked_live_eval, tmp_path: Path
):
    """Only the pinned model's answers count: another provider's or model's cannot replay."""

    def answer(query_id: str, provider: str, model: str) -> str:
        entry = {
            "key": query_id, "kind": "generation", "query_id": query_id, "provider": provider,
            "requested_model": model, "response_model": None, "response": {"answer": "A."},
            "usage": {}, "time": "2026-12-22T00:00:00+00:00", "latency_ms": 1.0,
        }  # fmt: skip
        return json.dumps(entry) + "\n"

    (tmp_path / eval_command.DEFAULT_EVAL_RECORDING).write_text(
        answer("mine", "groq", "some-model")
        + answer("other-model", "groq", "another")
        + answer("other-provider", "gemini", "some-model")
    )

    result = CliRunner().invoke(cli.main, ["eval"])

    assert result.exit_code == 0, result.output
    assert mocked_live_eval.made_with["recorded_answers"] == {"mine"}


@pytest.fixture
def offline_services(monkeypatch):
    """Stub every service `build_harness` constructs, so the real wiring runs offline."""
    made_guardrails: list[float] = []

    def guardrail(threshold: float = 0.5, **_kw):
        made_guardrails.append(threshold)
        return MagicMock()

    for target in (
        "lattice_rag.storage.db.LatticeStore",
        "lattice_rag.retrieval.embeddings.EmbeddingService",
        "lattice_rag.routing.router.QueryRouter",
        "lattice_rag.caching.semantic_cache.SemanticCache",
        "lattice_rag.generation.groq_synthesizer.GroqSynthesizer",
        "lattice_rag.generation.gemini_synthesizer.GeminiSynthesizer",
    ):
        monkeypatch.setattr(target, MagicMock())
    fallback = MagicMock()
    fallback.return_value.connect = AsyncMock()
    monkeypatch.setattr("lattice_rag.caching.fallback_cache.FallbackCache", fallback)
    monkeypatch.setattr("lattice_rag.routing.guardrail.ContextGuardrail", guardrail)
    return made_guardrails


async def test_harness_applies_the_arm_and_the_phase5_config(offline_services, monkeypatch):
    from lattice_rag.vocabulary import GraphContextMode

    monkeypatch.setenv("GRAPH_CONTEXT_IN_PROMPT", "on")
    monkeypatch.setenv("GUARDRAIL_MASSIVE_CONTEXT_THRESHOLD", "0.35")
    monkeypatch.setenv("GUARDRAIL_SKIP_MASSIVE_CONTEXT", "false")

    h = await build_harness(force_hops=1, graph_context=GraphContextMode.OFF)

    assert h["pipeline"].forced_hops == 1
    assert h["orchestrator"].graph_context_in_prompt is GraphContextMode.OFF
    assert offline_services == [0.5, 0.35]
    guardrails = h["pipeline"].guardrails
    assert guardrails.for_route("massive_context") is not guardrails.for_route("hybrid")


async def test_harness_builds_the_configured_pool_with_the_llm_timeout(
    offline_services, monkeypatch
):
    from lattice_rag.generation import gemini_synthesizer, groq_synthesizer

    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "11")
    monkeypatch.setenv("LLM_POOL", "groq:a,gemini:g@low")

    h = await build_harness()

    assert [m.label for m in h["orchestrator"].pool] == ["groq:a", "gemini:g"]
    groq_kwargs = groq_synthesizer.GroqSynthesizer.call_args.kwargs
    gemini_kwargs = gemini_synthesizer.GeminiSynthesizer.call_args.kwargs
    assert (groq_kwargs["model"], groq_kwargs["timeout_seconds"]) == ("a", 11.0)
    assert (gemini_kwargs["model"], gemini_kwargs["timeout_seconds"]) == ("g", 11.0)
    assert gemini_kwargs["thinking"] == "low"


async def test_harness_without_an_arm_follows_the_environment(offline_services, monkeypatch):
    from lattice_rag.vocabulary import GraphContextMode

    monkeypatch.setenv("GRAPH_CONTEXT_IN_PROMPT", "relational")
    monkeypatch.setenv("GUARDRAIL_SKIP_MASSIVE_CONTEXT", "true")

    h = await build_harness()

    assert h["pipeline"].forced_hops is None
    assert h["orchestrator"].graph_context_in_prompt is GraphContextMode.RELATIONAL
    assert h["pipeline"].guardrails.for_route("massive_context") is None


def test_eval_prints_the_tokens_the_run_spent_per_model(mocked_live_eval):
    usage = TokenUsage(prompt=1200, completion=300, total=1500)
    mocked_live_eval.run_evaluation.return_value = msgspec.structs.replace(
        _report(), usage_by_model={"groq:m": usage}, total_usage=usage
    )

    result = CliRunner().invoke(cli.main, ["eval"])

    assert "Tokens: 1,500" in result.output
    assert "groq:m: 1,500 (prompt 1,200, completion 300)" in result.output
    assert "Answers:" not in result.output  # nothing came through a recording


async def test_harness_for_a_pinned_run_has_one_member_built_as_production_builds_it(
    offline_services, monkeypatch
):
    """Same adapter, answer budget, timeout and thinking as production; no temperature."""
    from lattice_rag.eval.pinned_model import PinnedModel
    from lattice_rag.generation import gemini_synthesizer

    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "11")
    monkeypatch.setenv("LLM_MAX_TOKENS", "900")
    monkeypatch.setenv("LLM_POOL", "groq:a,gemini:g@low")

    h = await build_harness(pinned=ModelSpec(GenerationProvider.GEMINI, "g", "low"))

    assert [m.label for m in h["orchestrator"].pool] == ["gemini:g"]
    pinned = h["pinned"]
    assert isinstance(pinned, PinnedModel)
    assert h["orchestrator"].pool[0].client is pinned
    assert pinned.client is gemini_synthesizer.GeminiSynthesizer.return_value
    gemini_synthesizer.GeminiSynthesizer.assert_called_once()
    kwargs = gemini_synthesizer.GeminiSynthesizer.call_args.kwargs
    assert kwargs.pop("api_key")
    assert kwargs == {
        "model": "g",
        "max_output_tokens": 900,
        "timeout_seconds": 11.0,
        "thinking": "low",
    }


async def test_harness_without_a_pinned_model_keeps_the_production_pool(offline_services):
    h = await build_harness()

    assert h["pinned"] is None


def test_a_pinned_default_model_gets_the_thinking_production_sends_it(
    mocked_live_eval, monkeypatch, tmp_path: Path
):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("GEMINI_THINKING", "medium")
    baseline = _baseline_naming(tmp_path, "gemini:gemini-3.8-flash")

    assert CliRunner().invoke(cli.main, ["eval", "--baseline", baseline]).exit_code == 0
    assert _pinned_spec(eval_command.build_harness).thinking == "medium"


def test_a_pinned_models_own_thinking_setting_wins(mocked_live_eval, monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("GEMINI_THINKING", "medium")
    baseline = _baseline_naming(tmp_path, "gemini:gemini-3.8-flash@high")

    assert CliRunner().invoke(cli.main, ["eval", "--baseline", baseline]).exit_code == 0
    assert _pinned_spec(eval_command.build_harness).thinking == "high"


@pytest.mark.parametrize(
    ("pinned", "message"),
    [("groq:a,gemini:b", "exactly one"), ("openai:gpt", "Invalid LLM_POOL provider")],
)
def test_a_baseline_pinning_an_invalid_model_is_refused(
    mocked_live_eval, tmp_path: Path, pinned, message
):
    result = CliRunner().invoke(
        cli.main, ["eval", "--baseline", _baseline_naming(tmp_path, pinned)]
    )

    assert result.exit_code == 2
    assert "pinned_model" in result.output and message in result.output
    mocked_live_eval.run_evaluation.assert_not_called()


def test_a_missing_baseline_is_refused_by_name(mocked_live_eval, tmp_path: Path):
    result = CliRunner().invoke(cli.main, ["eval", "--baseline", str(tmp_path / "none.json")])

    assert result.exit_code == 2
    assert "none.json" in result.output
    mocked_live_eval.run_evaluation.assert_not_called()


def _no_pinned_pace(monkeypatch: pytest.MonkeyPatch) -> None:
    """These harness tests build a real PinnedModel, whose pace would really sleep."""
    from lattice_rag.eval import pinned_model

    monkeypatch.setitem(pinned_model.FIXED_PACE_SECONDS, GenerationProvider.GEMINI, 0.0)
    monkeypatch.setattr(pinned_model, "DEFAULT_FIXED_PACE_SECONDS", 0.0)


async def test_harness_for_a_pinned_run_never_opens_the_breaker(offline_services, monkeypatch):
    """The stubbed adapter fails every call; production's breaker would open at three."""
    _no_pinned_pace(monkeypatch)
    h = await build_harness(pinned=ModelSpec(GenerationProvider.GEMINI, "g"))
    synthesizer = h["orchestrator"].synthesizer

    for _ in range(4):
        await synthesizer.synthesize("q", [])

    assert synthesizer.circuit_status == "closed"


async def test_harness_gives_the_pinned_run_productions_answer_budget(
    offline_services, monkeypatch
):
    """massive_context gets max(1536, LLM_MAX_TOKENS), as in production."""
    _no_pinned_pace(monkeypatch)
    monkeypatch.setenv("LLM_MAX_TOKENS", "2000")
    h = await build_harness(pinned=ModelSpec(GenerationProvider.GEMINI, "g"))
    adapter = h["pinned"].client
    adapter.synthesize = AsyncMock(return_value="An answer.")

    await h["orchestrator"].synthesizer.synthesize("q", [], route="massive_context")

    assert adapter.synthesize.await_args.kwargs["max_tokens"] == 2000


async def test_harness_routes_and_guards_through_the_recording(
    offline_services, monkeypatch, tmp_path: Path
):
    from lattice_rag.eval.recording import EvalRecording, RecordingTypeSafeClient, RecordKind
    from lattice_rag.routing import router as router_module

    made: list[RecordingTypeSafeClient] = []
    monkeypatch.setattr(
        "lattice_rag.routing.guardrail.ContextGuardrail",
        lambda threshold=0.5, ts_client=None: made.append(ts_client) or MagicMock(),
    )
    monkeypatch.setenv("TYPESAFE_DEFAULT_MODEL", "jev-pinned")
    recording = EvalRecording(tmp_path / "r.jsonl")

    h = await build_harness(recording=recording)

    route_client = router_module.QueryRouter.call_args.kwargs["ts_client"]
    assert isinstance(route_client, RecordingTypeSafeClient)
    assert route_client.kind is RecordKind.ROUTE
    assert route_client.model == "jev-pinned"
    assert made and all(c.kind is RecordKind.NOUL for c in made)
    judge_client = h["jev_client_for"](RecordKind.JUDGMENT)
    assert judge_client.kind is RecordKind.JUDGMENT
    # Closing one caller's client must not close another's
    wrapped = [c._client for c in (route_client, *made, judge_client)]
    assert len({id(c) for c in wrapped}) == len(wrapped)


async def test_harness_replays_the_pinned_models_answers_from_the_recording(
    offline_services, monkeypatch, tmp_path: Path
):
    """Same request, same recording: the second is replayed, through the orchestrator's own
    synthesizer. The pinned model stays what the runner watches."""
    from lattice_rag.eval.recording import EvalRecording

    _no_pinned_pace(monkeypatch)
    recording = EvalRecording(tmp_path / "r.jsonl")
    h = await build_harness(pinned=ModelSpec(GenerationProvider.GEMINI, "g"), recording=recording)
    adapter = h["pinned"].client
    adapter.generation_request = lambda query, *_, **__: {"model": "g", "contents": query}
    adapter.synthesize = AsyncMock(return_value="An answer.")

    synthesizer = h["orchestrator"].synthesizer
    answers = [await synthesizer.synthesize(q, []) for q in ("a", "a", "b")]
    recording.close()

    assert [a.answer for a in answers] == ["An answer."] * 3
    assert adapter.synthesize.await_count == 2
    assert [m.label for m in h["orchestrator"].pool] == ["gemini:g"]


async def test_harness_gives_the_pinned_model_the_token_budget(offline_services, monkeypatch):
    from lattice_rag.eval.cost import TokenBudget, TokenEstimator

    _no_pinned_pace(monkeypatch)
    budget = TokenBudget(5, TokenEstimator())

    h = await build_harness(pinned=ModelSpec(GenerationProvider.GEMINI, "g"), budget=budget)

    assert h["pinned"].budget is budget


def test_eval_prints_what_was_replayed_and_the_tokens_saved(mocked_live_eval):
    saved = TokenUsage(prompt=100, completion=20, total=120)
    results = [
        EvalQueryResult(query="a", passed=True, replayed=True, saved_usage=saved),
        EvalQueryResult(query="b", passed=True, replayed=False),
    ]
    mocked_live_eval.run_evaluation.return_value = msgspec.structs.replace(
        _report(), results=results, saved_usage=saved
    )

    output = CliRunner().invoke(cli.main, ["eval"]).output

    assert "Answers: 1 replayed, 1 fresh; tokens saved: 120" in output
    rows = [line for line in output.splitlines() if line.startswith("eval_0")]
    assert ["replayed" in rows[0], "fresh" in rows[1]] == [True, True]


async def test_harness_without_a_recording_keeps_its_own_clients(offline_services):
    from lattice_rag.routing import router as router_module

    h = await build_harness()

    router_module.QueryRouter.assert_called_once_with()
    assert h["jev_client_for"] is None


# --- Replay modes and exit codes (#77) --------------------------------------------------------

_KEYS = ("TYPESAFE_API_KEY", "GROQ_API_KEY")


@pytest.fixture
def recorded(mocked_live_eval, tmp_path: Path) -> Path:
    """A working recording that holds something."""
    entry = {
        "key": "v1:k", "kind": "route", "query_id": "q1", "requested_model": "jev",
        "response_model": None, "response": {}, "usage": {},
        "time": "2026-12-22T00:00:00+00:00", "latency_ms": 1.0,
    }  # fmt: skip
    path = tmp_path / eval_command.DEFAULT_EVAL_RECORDING
    path.write_text(json.dumps(entry) + "\n")
    return path


def _unresolved_report(*missing: tuple[str, str]) -> EvalRunResponse:
    return msgspec.structs.replace(
        _report(passed=False),
        completion=EvalCompletion.UNRESOLVED,
        not_reached=[q for q, _ in missing],
        unresolved=[UnresolvedRequest(q, RecordKind(kind)) for q, kind in missing],
    )


def _script_runs(runner: MagicMock, *reports: EvalRunResponse) -> list[frozenset[RecordKind]]:
    """Give each evaluation the next report; returns what each was allowed to call."""
    allowed: list[frozenset[RecordKind]] = []
    left = list(reports)

    async def run_evaluation(**_: object) -> EvalRunResponse:
        allowed.append(eval_command.build_harness.call_args.kwargs["recording"].may_call)
        return left.pop(0)

    runner.run_evaluation = run_evaluation
    return allowed


def _without_keys(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    for name in names:
        monkeypatch.setenv(name, "")


def test_only_mode_needs_no_keys_and_allows_no_call(mocked_live_eval, recorded, monkeypatch):
    _without_keys(monkeypatch, *_KEYS)
    allowed = _script_runs(mocked_live_eval, _report())

    result = CliRunner().invoke(cli.main, ["eval", "--replay", "only"])

    assert result.exit_code == 0, result.output
    assert allowed == [frozenset()]


def test_only_mode_makes_no_call_although_the_keys_are_set(mocked_live_eval, recorded):
    allowed = _script_runs(mocked_live_eval, _report())

    assert CliRunner().invoke(cli.main, ["eval", "--replay", "only"]).exit_code == 0
    assert allowed == [frozenset()]


@pytest.mark.parametrize("absent", [(), _KEYS], ids=["with keys", "without keys"])
def test_only_mode_lists_what_is_missing_and_exits_incomplete(
    mocked_live_eval, recorded, monkeypatch, absent
):
    _without_keys(monkeypatch, *absent)
    _script_runs(
        mocked_live_eval, _unresolved_report(("q1", "noul"), ("q2", "judgment"), ("q3", "noul"))
    )

    result = CliRunner().invoke(cli.main, ["eval", "--replay", "only"])

    assert result.exit_code == 3
    assert "unresolved requests): 3 queries not reached: q1, q2, q3" in result.output
    assert "unresolved noul: q1, q3" in result.output
    assert "unresolved judgment: q2" in result.output
    assert "GATE PASSED" not in result.output


def test_only_mode_without_a_recording_is_a_usage_error(mocked_live_eval):
    result = CliRunner().invoke(cli.main, ["eval", "--replay", "only"])

    assert result.exit_code == 2
    assert eval_command.DEFAULT_EVAL_RECORDING in result.output
    mocked_live_eval.run_evaluation.assert_not_called()


def test_auto_without_keys_names_every_missing_one(mocked_live_eval, recorded, monkeypatch):
    _without_keys(monkeypatch, *_KEYS)

    output = CliRunner().invoke(cli.main, ["eval"]).output

    assert "TYPESAFE_API_KEY, GROQ_API_KEY not set: replaying first" in output


def test_auto_without_keys_reports_a_fully_recorded_run(mocked_live_eval, recorded, monkeypatch):
    _without_keys(monkeypatch, *_KEYS)
    allowed = _script_runs(mocked_live_eval, _report())

    result = CliRunner().invoke(cli.main, ["eval"])

    assert result.exit_code == 0, result.output
    assert allowed == [frozenset()]


def test_auto_that_lacks_only_judgments_needs_only_the_judge_key(
    mocked_live_eval, recorded, monkeypatch
):
    _without_keys(monkeypatch, "GROQ_API_KEY")
    allowed = _script_runs(mocked_live_eval, _unresolved_report(("q1", "judgment")), _report())

    result = CliRunner().invoke(cli.main, ["eval"])

    assert result.exit_code == 0, result.output
    assert allowed == [frozenset(), frozenset(RecordKind) - {RecordKind.GENERATION}]


@pytest.mark.parametrize(
    ("absent", "kind"),
    [
        ("TYPESAFE_API_KEY", "judgment"),
        ("TYPESAFE_API_KEY", "generation"),  # a new answer needs a new judgment
        ("GROQ_API_KEY", "generation"),
        # A new decision may change the prompt; finding out would already cost the Jev call
        ("GROQ_API_KEY", "route"),
        ("GROQ_API_KEY", "noul"),
    ],
)
def test_auto_refuses_before_any_call_when_a_missing_request_needs_an_absent_key(
    mocked_live_eval, recorded, monkeypatch, absent, kind
):
    _without_keys(monkeypatch, absent)
    allowed = _script_runs(mocked_live_eval, _unresolved_report(("q7", kind)))

    result = CliRunner().invoke(cli.main, ["eval"])

    assert result.exit_code == 2
    assert absent in result.output
    assert f"unresolved {kind}: q7" in result.output
    [other] = set(_KEYS) - {absent}
    assert other not in result.output
    assert allowed == [frozenset()]


def test_auto_refuses_when_only_some_missing_requests_need_the_absent_key(
    mocked_live_eval, recorded, monkeypatch
):
    """The missing judgment could be paid for, but not the missing answer."""
    _without_keys(monkeypatch, "GROQ_API_KEY")
    missing = _unresolved_report(("q1", "judgment"), ("q2", "generation"))
    allowed = _script_runs(mocked_live_eval, missing)

    assert CliRunner().invoke(cli.main, ["eval"]).exit_code == 2
    assert allowed == [frozenset()]


def test_auto_with_every_key_runs_once(mocked_live_eval, recorded):
    allowed = _script_runs(mocked_live_eval, _report())

    result = CliRunner().invoke(cli.main, ["eval"])

    assert result.exit_code == 0
    assert "resume it with" not in result.output  # the same command resumes it
    assert allowed == [frozenset(RecordKind)]


def test_refresh_writes_a_new_recording_and_leaves_the_old_one(
    mocked_live_eval, recorded, tmp_path: Path
):
    recorded.write_text("not even\na recording")
    allowed = _script_runs(mocked_live_eval, _report())

    result = CliRunner().invoke(cli.main, ["eval", "--replay", "refresh"])

    assert result.exit_code == 0, result.output
    assert recorded.read_text() == "not even\na recording"
    fresh = eval_command.build_harness.call_args.kwargs["recording"].path
    assert fresh != Path(eval_command.DEFAULT_EVAL_RECORDING)
    assert fresh.name.startswith("eval_recording-") and fresh.suffix == ".jsonl"  # gitignored
    assert f"--recording {fresh}" in result.output  # how to resume it
    assert f"Eval Recording: {fresh} (0 recorded calls)" in result.output
    assert allowed == [frozenset(RecordKind)]


def test_refresh_uses_the_named_file_when_there_is_nothing_to_ignore(mocked_live_eval):
    result = CliRunner().invoke(
        cli.main, ["eval", "--replay", "refresh", "--recording", "eval_recording-r1.jsonl"]
    )

    assert result.exit_code == 0, result.output
    recording = eval_command.build_harness.call_args.kwargs["recording"]
    assert recording.path == Path("eval_recording-r1.jsonl")


@pytest.mark.parametrize("absent", _KEYS)
def test_refresh_needs_every_key_whatever_is_recorded(
    mocked_live_eval, recorded, monkeypatch, absent
):
    _without_keys(monkeypatch, absent)

    result = CliRunner().invoke(cli.main, ["eval", "--replay", "refresh"])

    assert result.exit_code == 2
    assert absent in result.output
    mocked_live_eval.run_evaluation.assert_not_called()


def test_two_refreshes_in_one_second_write_two_recordings(tmp_path: Path):
    from datetime import UTC, datetime

    from lattice_rag.eval.recording import new_recording_path

    old = tmp_path / "eval_recording.jsonl"
    now = datetime(2026, 12, 22, 10, 30, 5, tzinfo=UTC)
    names = []
    for _ in range(3):
        path = new_recording_path(old, now)
        path.write_text("")
        assert path.parent == tmp_path
        names.append(path.name)

    assert names == [
        "eval_recording.jsonl",
        "eval_recording-20261222T103005Z.jsonl",
        "eval_recording-20261222T103005Z-2.jsonl",
    ]


@pytest.mark.parametrize(
    ("report", "code"),
    [
        (_report(passed=False), 0),
        (_unresolved_report(("q1", "route")), 3),
        (
            msgspec.structs.replace(
                _report(passed=False), completion=EvalCompletion.DAILY_LIMIT, not_reached=["q2"]
            ),
            3,
        ),
    ],
)
def test_no_fail_on_regression_forgives_only_a_failed_gate(mocked_live_eval, report, code):
    mocked_live_eval.run_evaluation.return_value = report

    result = CliRunner().invoke(cli.main, ["eval", "--no-fail-on-regression"])

    assert result.exit_code == code, result.output


def test_no_fail_on_regression_still_refuses_without_a_key(mocked_live_eval, monkeypatch):
    _without_keys(monkeypatch, *_KEYS)

    assert CliRunner().invoke(cli.main, ["eval", "--no-fail-on-regression"]).exit_code == 2


@pytest.mark.parametrize("problem", ["missing", "invalid"])
def test_a_gold_set_that_cannot_be_used_is_not_a_failed_gate(
    mocked_live_eval, tmp_path: Path, problem
):
    from lattice_rag.eval.gold_set import GoldSetError

    mocked_live_eval.run_evaluation.side_effect = (
        FileNotFoundError("no gold.json") if problem == "missing" else GoldSetError("bad gold.json")
    )

    result = CliRunner().invoke(cli.main, ["eval", "--dataset", "gold.json"])

    assert result.exit_code == 2
    assert "gold.json" in result.output


def test_an_existing_gold_set_that_is_invalid_is_refused(mocked_live_eval, tmp_path: Path):
    from lattice_rag.eval.gold_set import GoldSetError

    (tmp_path / "gold.json").write_text("{}")
    mocked_live_eval.run_evaluation.side_effect = GoldSetError("bad gold.json")

    assert CliRunner().invoke(cli.main, ["eval", "--dataset", "gold.json"]).exit_code == 2


def test_another_missing_file_is_a_crash_and_not_a_refusal(mocked_live_eval, tmp_path: Path):
    """For example a local model's: blaming the Gold Set would mislead."""
    (tmp_path / "gold.json").write_text("{}")
    mocked_live_eval.run_evaluation.side_effect = FileNotFoundError("model.onnx")

    result = CliRunner().invoke(cli.main, ["eval", "--dataset", "gold.json"])

    assert result.exit_code == eval_command.EXIT_CRASHED
    assert "Usage:" not in result.output


async def test_harness_without_a_recording_still_needs_the_jev_key(offline_services, monkeypatch):
    _without_keys(monkeypatch, "TYPESAFE_API_KEY")

    with pytest.raises(SystemExit, match="TYPESAFE_API_KEY"):
        await build_harness()


def test_a_run_never_allows_a_kind_whose_key_is_missing(mocked_live_eval, recorded, monkeypatch):
    """Without a client, an allowed kind would fall back instead of being unresolved."""
    _without_keys(monkeypatch, "TYPESAFE_API_KEY")
    _script_runs(mocked_live_eval, _report())

    assert CliRunner().invoke(cli.main, ["eval"]).exit_code == 0
    recording = eval_command.build_harness.call_args.kwargs["recording"]
    assert recording.may_call == {RecordKind.GENERATION}


async def test_harness_replays_a_recording_without_any_key(monkeypatch, tmp_path: Path):
    """The real router, guardrail and adapters: none may ask for a key to be built."""
    from lattice_rag.eval.recording import EvalRecording

    for name in (*_KEYS, "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LATTICEDB_PATH", str(tmp_path / "db"))
    monkeypatch.setattr("lattice_rag.retrieval.embeddings.EmbeddingService", MagicMock())
    monkeypatch.setattr("lattice_rag.storage.db.LatticeStore", MagicMock())
    monkeypatch.setenv("REDIS_URL", "embedded")

    h = await build_harness(
        pinned=ModelSpec(GenerationProvider.GEMINI, "g"),
        recording=EvalRecording(tmp_path / "r.jsonl", may_call=frozenset()),
    )
    judge = h["jev_client_for"](RecordKind.JUDGMENT)

    with pytest.raises(UnresolvedRequestError):
        await judge.system_one({"query": "q"}, {})
    await judge.aclose()
    assert (await h["router"].route_query("What is LatticeDB?")).verified is False
    await close_harness(h)


def test_a_baseline_that_is_not_json_is_not_a_failed_gate(mocked_live_eval, tmp_path: Path):
    (tmp_path / "broken.json").write_text("{oops")

    result = CliRunner().invoke(cli.main, ["eval", "--baseline", "broken.json"])

    assert result.exit_code == 2
    assert "broken.json" in result.output


@pytest.mark.parametrize(
    "output", ["no-such-folder/run.json", ".", "read-only/run.json", "read-only.json"]
)
def test_a_report_that_could_not_be_written_is_refused_before_the_run(
    mocked_live_eval, tmp_path: Path, output
):
    (tmp_path / "read-only").mkdir(mode=0o500)
    (tmp_path / "read-only.json").touch(mode=0o400)

    result = CliRunner().invoke(cli.main, ["eval", "--output", output])

    assert result.exit_code == 2
    assert "--output" in result.output
    mocked_live_eval.run_evaluation.assert_not_called()


def test_a_folder_as_baseline_is_a_usage_error(mocked_live_eval):
    assert CliRunner().invoke(cli.main, ["eval", "--baseline", "."]).exit_code == 2


@pytest.mark.parametrize("completion", [c for c in EvalCompletion if c != EvalCompletion.COMPLETE])
def test_measure_baseline_refuses_an_incomplete_report(tmp_path: Path, completion):
    """Its means and Known-Good Queries would cover only the queries it reached."""
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_BASELINE))
    runs = [
        _run_with_results(tmp_path, f"r{i}.json", [_scored("a", v)])
        for i, v in ((1, 0.8), (2, 0.9))
    ]
    partial = msgspec.json.decode(Path(runs[1]).read_bytes(), type=EvalRunResponse)
    partial = msgspec.structs.replace(partial, completion=completion, not_reached=["b"])
    Path(runs[1]).write_bytes(msgspec.json.encode(partial))

    result = CliRunner().invoke(cli.main, ["measure-baseline", *runs, "--baseline", str(baseline)])

    assert result.exit_code == 1
    assert "Report 2 is incomplete" in result.output
    assert json.loads(baseline.read_text()) == _BASELINE


@pytest.mark.parametrize("args", [[], ["--no-fail-on-regression"]])
def test_a_crash_is_never_reported_as_a_failed_gate(mocked_live_eval, args):
    """Whatever breaks, exit 1 stays the gate's; the traceback is printed without secrets."""
    key = "gsk_dummyKey0123456789abcdefghijklmnop"
    mocked_live_eval.run_evaluation.side_effect = RuntimeError(f"boom with {key}")

    result = CliRunner().invoke(cli.main, ["eval", *args])

    assert result.exit_code == 4
    assert "Traceback" in result.output and "RuntimeError: boom" in result.output
    assert key not in result.output


async def test_harness_opens_the_store_it_is_given(offline_services, monkeypatch, tmp_path: Path):
    from lattice_rag.storage import db

    monkeypatch.setenv("LATTICEDB_PATH", str(tmp_path / "served.db"))

    await build_harness(db_path=tmp_path / "own.db")

    db.LatticeStore.assert_called_once_with(tmp_path / "own.db")


def test_eval_leaves_the_served_database_alone(mocked_live_eval, monkeypatch, tmp_path: Path):
    """It evaluates on an ephemeral one, and the served one may be locked by a server."""
    monkeypatch.setenv("LATTICEDB_PATH", str(tmp_path / "served.db"))

    assert CliRunner().invoke(cli.main, ["eval"]).exit_code == 0

    db_path = eval_command.build_harness.call_args.kwargs["db_path"]
    assert db_path != tmp_path / "served.db"
    assert not db_path.parent.exists()  # removed with the run


# --- Plan, token cap and filters (#78) ----------------------------------------------------------


def test_filters_reach_the_runner(mocked_live_eval):
    args = ["--query", "q1", "--query", "q2", "--slice", "factoid"]
    result = CliRunner().invoke(cli.main, ["eval", *args])

    assert result.exit_code == 0, result.output
    options = mocked_live_eval.run_evaluation.call_args.kwargs
    assert (options["query_ids"], options["slices"]) == (("q1", "q2"), ("factoid",))


def test_a_partial_run_states_no_verdict_and_exits_0(mocked_live_eval):
    results = [EvalQueryResult(query="q", passed=False, query_id="mh_07", faithfulness=0.1)]
    mocked_live_eval.run_evaluation.return_value = msgspec.structs.replace(
        _report(), partial=True, passed_gate=None, regression_delta=None, results=results
    )

    result = CliRunner().invoke(cli.main, ["eval", "--query", "mh_07"])

    assert result.exit_code == 0, result.output
    assert "PARTIAL RUN" in result.output
    assert "QUALITY GATE" not in result.output
    assert "Regression Delta" not in result.output
    assert "mh_07" in result.output  # its own id, not its position in the run


def test_an_unknown_query_id_is_a_usage_error(mocked_live_eval):
    from lattice_rag.eval.gold_set import GoldSetError

    mocked_live_eval.run_evaluation.side_effect = GoldSetError("no id q9")

    result = CliRunner().invoke(cli.main, ["eval", "--query", "q9"])

    assert result.exit_code == 2
    assert "no id q9" in result.output


@pytest.mark.parametrize(("args", "cap"), [([], 100_000), (["--token-cap", "5000"], 5000)])
def test_every_run_has_a_token_cap(mocked_live_eval, args, cap):
    CliRunner().invoke(cli.main, ["eval", *args])

    assert eval_command.build_harness.call_args.kwargs["budget"].cap == cap


@pytest.mark.parametrize("cap", ["0", "-1"])
def test_a_cap_that_allows_nothing_is_a_usage_error(mocked_live_eval, cap):
    assert CliRunner().invoke(cli.main, ["eval", "--token-cap", cap]).exit_code == 2


@pytest.mark.parametrize(
    ("refused_call", "advice"),
    [
        (900, "To continue, run the same command with --recording eval_recording.jsonl"),
        (5000, "To continue, run the same command with --recording eval_recording.jsonl"),
        (6000, "Raise --token-cap to at least 6,000"),  # no rerun could ever make this call
    ],
)
def test_a_capped_run_exits_incomplete_and_says_how_to_go_on(
    mocked_live_eval, refused_call, advice
):
    async def run_evaluation(**_: object) -> EvalRunResponse:
        budget = eval_command.build_harness.call_args.kwargs["budget"]
        budget.spent, budget.refused_call = 4500, refused_call
        return msgspec.structs.replace(
            _report(passed=False), completion=EvalCompletion.TOKEN_CAP, not_reached=["q2"]
        )

    mocked_live_eval.run_evaluation = run_evaluation

    result = CliRunner().invoke(cli.main, ["eval", "--token-cap", "5000"])

    assert result.exit_code == 3
    assert "token cap): 1 queries not reached: q2" in result.output
    assert f"Spent 4,500 of 5,000 tokens; the next call could use {refused_call:,}" in result.output
    assert advice in result.output


def test_a_capped_refresh_is_not_continued_with_another_refresh(mocked_live_eval, recorded):
    """Another refresh would open yet another empty recording and pay for everything again."""

    async def run_evaluation(**_: object) -> EvalRunResponse:
        eval_command.build_harness.call_args.kwargs["budget"].refused_call = 900
        return msgspec.structs.replace(
            _report(passed=False), completion=EvalCompletion.TOKEN_CAP, not_reached=["q2"]
        )

    mocked_live_eval.run_evaluation = run_evaluation

    output = CliRunner().invoke(cli.main, ["eval", "--replay", "refresh"]).output

    # The new file, not the one the refresh ignored
    assert (
        "To continue, run the same command without --replay refresh and with "
        "--recording eval_recording-" in output
    )


@pytest.fixture
def planned(mocked_live_eval, tmp_path: Path) -> MagicMock:
    """`--plan` over a one-query Gold Set; the runner asks for that query's Route."""
    from lattice_rag.eval.current_query import working_on

    query = {
        "id": "hi", "query": "hello", "slice": "chitchat", "case": "direct",
        "expected_route": "chitchat", "reference_answer": "Hi.", "gold_passages": [],
    }  # fmt: skip
    (tmp_path / "eval_dataset.json").write_text(
        json.dumps({"version": "3.0.0", "domain": "t", "corpus": [], "queries": [query]})
    )

    async def run_evaluation(**_: object) -> EvalRunResponse:
        recording = eval_command.build_harness.call_args.kwargs["recording"]
        assert recording.may_call == frozenset()
        with working_on("hi"):
            recording.plan.decide(RecordKind.ROUTE, {})
        return mocked_live_eval.planning_report

    mocked_live_eval.planning_report = msgspec.structs.replace(_report(), results=[])
    mocked_live_eval.run_evaluation = run_evaluation
    return mocked_live_eval


@pytest.mark.parametrize("args", [[], ["--replay", "refresh"]])
def test_a_plan_needs_no_keys_and_no_recording(planned, monkeypatch, tmp_path: Path, args):
    _without_keys(monkeypatch, *_KEYS)

    result = CliRunner().invoke(cli.main, ["eval", "--plan", *args])

    assert result.exit_code == 0, result.output
    assert "route         1  hi" in result.output
    assert "Evaluation Results" not in result.output
    assert "stops early, resume it" not in result.output
    assert list(tmp_path.glob("*.jsonl")) == []


def test_a_plan_of_a_refresh_estimates_from_the_recording_it_ignores(
    planned, monkeypatch, tmp_path: Path
):
    from lattice_rag.eval import access

    fitted: list[str] = []
    real = access.EvalRecording.token_estimator

    def token_estimator(self: access.EvalRecording, *args: object) -> object:
        fitted.append(self.path.name)
        return real(self, *args)

    monkeypatch.setattr(access.EvalRecording, "token_estimator", token_estimator)
    (tmp_path / eval_command.DEFAULT_EVAL_RECORDING).write_text("")

    result = CliRunner().invoke(cli.main, ["eval", "--plan", "--replay", "refresh"])

    assert result.exit_code == 0, result.output
    assert fitted == [eval_command.DEFAULT_EVAL_RECORDING]


def test_a_plan_that_could_not_cover_a_query_exits_incomplete(planned):
    failed = EvalQueryResult(
        query="q", passed=False, query_id="hi", error=EvalQueryError.PIPELINE_ERROR
    )
    planned.planning_report = msgspec.structs.replace(_report(), results=[failed], failed_queries=1)

    result = CliRunner().invoke(cli.main, ["eval", "--plan"])

    assert result.exit_code == 3
    assert "Could not be planned: hi (pipeline_error)" in result.output


def test_a_plan_reads_the_pinned_models_usage_and_remaining_requests(
    planned, tmp_path: Path, monkeypatch
):
    from lattice_rag.eval.current_query import working_on

    entry = {
        "key": "v1:a", "kind": "generation", "query_id": "hi", "provider": "groq",
        "requested_model": "some-model", "response_model": None, "response": {"answer": "a"},
        "request": {"max_tokens": 50, "messages": "x" * 100},
        "usage": {"prompt": 100, "completion": 7, "total": 107},
        "rate_limit": {"remaining_requests": 0},
        "time": "2026-12-22T00:00:00+00:00", "latency_ms": 1.0,
    }  # fmt: skip
    (tmp_path / eval_command.DEFAULT_EVAL_RECORDING).write_text(json.dumps(entry) + "\n")

    async def run_evaluation(**_: object) -> EvalRunResponse:
        made_with = eval_command.build_harness.call_args.kwargs
        with working_on("hi"):
            made_with["recording"].plan.answer({"max_tokens": 50, "messages": "x" * 200})
        # The run's own cap is fitted to the same measurements: 200 for the prompt, 50 to answer
        assert not made_with["budget"].allows({"max_tokens": 50, "messages": "x" * 200})
        assert made_with["budget"].refused_call == 250
        return planned.planning_report

    planned.run_evaluation = run_evaluation

    output = CliRunner().invoke(cli.main, ["eval", "--plan", "--token-cap", "240"]).output

    assert "~207 (estimated) in 1 requests" in output
    assert "Token cap: 240 (over it" in output
    assert "last said: 0 (at 2026-12-22T00:00:00+00:00): fewer than the 1 this run needs" in output


def test_a_plan_leaves_a_damaged_last_line_alone(planned, recorded):
    """Opening a recording for a run repairs it; a plan only reads."""
    with recorded.open("a") as f:
        f.write('{"key": "v1:cut')
    before = recorded.read_bytes()

    assert CliRunner().invoke(cli.main, ["eval", "--plan"]).exit_code == 0
    assert recorded.read_bytes() == before


@pytest.mark.parametrize("args", [["--replay", "only"], ["--output", "run.json"]])
def test_a_plan_refuses_options_it_would_ignore(planned, recorded, args):
    result = CliRunner().invoke(cli.main, ["eval", "--plan", *args])

    assert result.exit_code == 2
    assert args[0] in result.output
