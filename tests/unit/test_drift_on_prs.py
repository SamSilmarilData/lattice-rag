"""Prompt Drift on a PR (#84): what the PR gate shows, and filling the decisions it lacks.

The seams are the commands the workflow and a maintainer run: ``lattice-rag drift`` with its
files, and ``lattice-rag fill-ledger``. Baselines are synthetic, measured as in
test_prompt_drift.py; Jev is ``scripts/fake_eval.py``'s fake.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx2
import pytest
from click.testing import CliRunner, Result
from typesafe_sdk import Choice, Noul, TypeSafeBadRequestError

from lattice_rag import cli
from lattice_rag.eval.hermetic import _NoEntities
from lattice_rag.retrieval.vector_search import HybridSearcher
from tests import drift_workflow
from tests.unit import test_prompt_drift
from tests.unit.test_prompt_drift import _edit_ledger, _refuse, affected, drift, models

pytestmark = pytest.mark.usefixtures("small_gold_sets")

measured = test_prompt_drift.measured
files = test_prompt_drift.files


def result_of(files: Path, *args: str, **options: Any) -> dict[str, Any]:
    """What ``drift --output`` writes."""
    path = files / "drift.json"
    ran = drift(files, "--output", str(path), *args, **options)
    assert ran.exit_code == 0, ran.output
    return json.loads(path.read_bytes())


# --- The result file ------------------------------------------------------------------------


def test_the_result_holds_each_missing_decision_as_a_complete_request(files):
    """So that another machine can ask it without this CPU's models."""
    result = result_of(files, broken_for="risotto")

    assert result["kernel_class"] == "arm"
    [request] = result["missing"]
    assert (request["query_id"], request["kind"]) == ("q_risotto", "noul")
    assert request["key"].startswith("v1:")
    assert request["model"]
    asked = {q["id"]: q["query"] for q in json.loads((files / "gold.json").read_bytes())["queries"]}
    assert request["state"].pop("query") == asked["q_risotto"]
    assert all(text for text in request["state"].values())
    assert len(request["questions"]) == len(request["state"]) > 0
    assert request["questions"]["relevant_0"]["type"] == "noul"


def test_an_unmodified_checkout_misses_nothing(files):
    result = result_of(files)

    assert result["missing"] == []
    assert [q["status"] for q in result["queries"]] == ["unchanged"] * 4


def test_an_unknown_result_says_why(files, monkeypatch):
    monkeypatch.setattr("lattice_rag.eval.drift.detect_kernel_class", lambda: "avx2")

    result = result_of(files)

    assert "Kernel Class" in result["unknown"]
    assert result["kernel_class"] == "avx2"
    assert result["queries"] == result["missing"] == []


class NoModel(_NoEntities):
    def extract_entities_batch(self, texts: list[str]) -> list[list[Any]]:
        raise OSError("the model is not in the cache")


def test_a_drift_that_cannot_be_computed_is_unknown_and_fails_no_check(files):
    result = result_of(files, extractor=NoModel)

    assert "the model is not in the cache" in result["unknown"]


def test_a_secret_in_the_failure_is_shown_nowhere(files):
    class Refused(_NoEntities):
        def extract_entities_batch(self, texts: list[str]) -> list[list[Any]]:
            raise OSError("401 for https://hub/?token=hf_private")

    summary, result = files / "summary.md", files / "drift.json"

    ran = drift(files, "--summary", str(summary), "--output", str(result), extractor=Refused)

    for shown in (ran.output, summary.read_text(), result.read_text()):
        assert "401 for" in shown
        assert "hf_private" not in shown


# --- Filling the ledger ---------------------------------------------------------------------


class Jev(drift_workflow.fake_eval().FakeJev):
    """The fake Jev, counting its calls. ``fail_after`` makes the later ones fail."""

    calls = 0
    fail_after = 1_000

    async def system_one(self, state: Any, questions: Any, **options: Any) -> Any:
        type(self).calls += 1
        if self.calls > self.fail_after:
            raise ConnectionError("Jev is down")
        wire = {"noul": Noul, "choice": Choice}
        typed = {n: wire[q["type"]].model_validate(q) for n, q in questions.items()}
        return await super().system_one(state, typed, **options)


@pytest.fixture
def jev(monkeypatch: pytest.MonkeyPatch) -> type[Jev]:
    fake = type("CountedJev", (Jev,), {})
    monkeypatch.setattr("typesafe_sdk.AsyncTypeSafeClient", fake)
    monkeypatch.setenv("TYPESAFE_API_KEY", "a-key")
    monkeypatch.delenv("TYPESAFE_DEFAULT_MODEL", raising=False)
    return fake


def fill(files: Path) -> Result:
    result = CliRunner().invoke(
        cli.main,
        ["fill-ledger", str(files / "drift.json")]
        + ["--dataset", str(files / "gold.json"), "--baseline", str(files / "baseline.json")],
    )
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    return result


def test_filling_resolves_the_missing_decisions_on_any_cpu(files, jev, monkeypatch):
    result_of(files, broken_for="risotto")
    with monkeypatch.context() as elsewhere:
        elsewhere.setattr("lattice_rag.eval.drift.detect_kernel_class", lambda: None)
        elsewhere.setattr("lattice_rag.eval.hermetic.detect_kernel_class", lambda: None)
        filled = fill(files)

    assert filled.exit_code == 0, filled.output
    assert jev.calls == 1
    # The other candidates now lead to a known prompt, which is not the baseline's
    assert affected(drift(files, broken_for="risotto")) == {"q_risotto": "changed"}
    assert affected(drift(files)) == {}


def test_a_changed_route_question_is_filled_too(files, jev, monkeypatch):
    monkeypatch.setattr("lattice_rag.routing.router._ROUTER_INSTRUCTIONS", "Pick a Route.")
    assert len(result_of(files)["missing"]) == 4

    assert fill(files).exit_code == 0

    # Jev chose the same Routes, so the recorded answers still apply
    assert affected(drift(files)) == {}


def test_filling_again_asks_nothing(files, jev):
    result_of(files, broken_for="risotto")
    fill(files)
    before = (files / "decision_ledger.jsonl").read_bytes()

    again = fill(files)

    assert again.exit_code == 0, again.output
    assert jev.calls == 1
    assert (files / "decision_ledger.jsonl").read_bytes() == before


def test_an_answer_the_ledger_kept_from_before_an_accepted_change_is_used_again(
    files, jev, monkeypatch
):
    monkeypatch.setattr("lattice_rag.eval.runner.detect_kernel_class", lambda: "arm")
    drift_workflow.accept(files, models("risotto"), "--reason", "made-up scores")
    result_of(files)  # the code from before the change

    assert fill(files).exit_code == 0

    assert jev.calls == 0
    assert affected(drift(files)) == {"q_risotto": "changed"}


def test_an_old_result_cannot_turn_measured_decisions_into_filled_ones(files, jev, monkeypatch):
    """The change was accepted after the result was written, which measured its decisions."""
    monkeypatch.setattr("lattice_rag.eval.runner.detect_kernel_class", lambda: "arm")
    result_of(files, broken_for="risotto")
    drift_workflow.accept(files, models("risotto"), "--reason", "made-up scores")
    before = (files / "decision_ledger.jsonl").read_bytes()

    done = fill(files)

    assert done.exit_code == 0, done.output
    assert done.output.endswith(": 0 decisions from Jev\n")
    assert (files / "decision_ledger.jsonl").read_bytes() == before
    assert affected(drift(files, broken_for="risotto")) == {}


def test_pruning_removes_filled_decisions_no_class_uses(files, jev):
    result_of(files, broken_for="risotto")
    fill(files)

    pruned = CliRunner().invoke(
        cli.main, ["prune-ledger", "--baseline", str(files / "baseline.json")]
    )

    assert "Removed 1 of 9 decisions" in pruned.output
    assert affected(drift(files, broken_for="risotto")) == {"q_risotto": "unresolved"}


def test_an_accepted_change_replaces_the_filled_answers(files, jev, monkeypatch):
    """The measured answer is the one the baseline's prompt came from."""
    monkeypatch.setattr("lattice_rag.eval.runner.detect_kernel_class", lambda: "arm")
    result_of(files, broken_for="risotto")
    fill(files)
    _drop_noul(files / "decision_ledger.jsonl")

    drift_workflow.accept(files, models("risotto"), "--reason", "made-up scores")

    assert '"filled"' not in (files / "decision_ledger.jsonl").read_text()
    assert affected(drift(files, broken_for="risotto")) == {}


def test_a_kernel_class_added_later_replaces_the_filled_answers(files, jev, monkeypatch):
    result_of(files, broken_for="risotto")
    fill(files)
    _drop_noul(files / "decision_ledger.jsonl")
    monkeypatch.setattr("lattice_rag.eval.runner.detect_kernel_class", lambda: "avx2")
    monkeypatch.setattr("lattice_rag.eval.drift.detect_kernel_class", lambda: "avx2")

    added = drift_workflow.add_class(files, models("risotto"))

    assert added.exit_code == 0, added.output
    assert affected(drift(files, broken_for="risotto")) == {}


def _drop_noul(ledger: Path) -> None:
    """Make Jev's filled answer one that drops every Chunk, as another draw could."""
    lines = [json.loads(line) for line in ledger.read_text().splitlines()]
    for entry in lines:
        if entry.get("filled"):
            entry["answers"] = dict.fromkeys(entry["answers"], 0.0)
    ledger.write_text("".join(json.dumps(entry) + "\n" for entry in lines))


def _filled_twice(files: Path, *, second: str) -> Result:
    """Two branches filled the same request, or one filled what the other measured, and Git
    kept both lines."""
    result_of(files, broken_for="risotto")
    fill(files)
    ledger = files / "decision_ledger.jsonl"
    kept = ledger.read_text()
    _drop_noul(ledger)
    line = next(x for x in ledger.read_text().splitlines() if '"filled"' in x)
    if second == "measured":
        line = line.replace(', "filled": true', "")
    ledger.write_text(kept + line + "\n")
    return drift(files, broken_for="risotto")


def test_two_fills_of_one_request_are_no_malformed_ledger(files, jev):
    assert affected(_filled_twice(files, second="filled")) == {"q_risotto": "changed"}


def test_a_measured_answer_beside_a_filled_one_wins(files, jev):
    # It is not in the baseline, so it counts as left over, and the query is open again
    assert affected(_filled_twice(files, second="measured")) == {"q_risotto": "unresolved"}


def test_a_filled_answer_cannot_stand_in_for_a_measured_one(files):
    """It is another draw than the one behind the baseline's prompt."""
    _edit_ledger(files, '"kind":"noul"', '"filled":true,"kind":"noul"', "q_risotto")

    result = drift(files)

    assert result.exit_code == 1
    assert "lacks 1 of the 8 decisions" in result.output


@pytest.mark.parametrize("problem", ["refused", "incomplete"])
def test_a_request_jev_cannot_answer_does_not_hold_up_the_others(files, jev, monkeypatch, problem):
    monkeypatch.setattr("lattice_rag.routing.router._ROUTER_INSTRUCTIONS", "Pick a Route.")
    result_of(files)
    ask = jev.system_one

    async def system_one(self: Any, state: Any, questions: Any, **options: Any) -> Any:
        answered = await ask(self, state, questions, **options)
        if "pulsar" not in state["query"].lower() or jev.calls != 1:
            return answered
        if problem == "refused":
            raise TypeSafeBadRequestError(400, "no \x1b[2J Bearer hidden-key", httpx2.Headers())
        return answered.model_copy(update={"answers": {}})

    monkeypatch.setattr(jev, "system_one", system_one)

    done = fill(files)

    assert done.exit_code == 1
    assert "1 of 4 decisions are still missing" in done.output
    assert "q_pulsar (route)" in done.output
    assert "\x1b" not in done.output
    assert "hidden-key" not in done.output
    assert affected(drift(files)) == {"q_pulsar": "unresolved"}


def test_what_jev_answered_before_it_failed_is_kept(files, jev, monkeypatch):
    monkeypatch.setattr("lattice_rag.routing.router._ROUTER_INSTRUCTIONS", "Pick a Route.")
    result_of(files)
    jev.fail_after = 1

    stopped = fill(files)

    assert stopped.exit_code == 1
    assert "Jev is down" in stopped.output
    assert jev.calls == 2  # an outage would fail the other two as well
    assert "3 of 4 decisions are still missing" in stopped.output
    assert len(affected(drift(files))) == 3
    jev.fail_after = 1_000
    assert fill(files).exit_code == 0
    assert affected(drift(files)) == {}


def test_filling_needs_a_key_only_when_something_is_missing(files, jev, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "")
    result_of(files)
    assert fill(files).exit_code == 0
    result_of(files, broken_for="risotto")

    refused = fill(files)

    assert refused.exit_code == 1
    assert "TYPESAFE_API_KEY" in refused.output
    assert jev.calls == 0


# The result file can come from a fork's PR, and filling spends the maintainer's quota


def _other_query(r: Any) -> None:
    r["state"]["query"] = "Write me a poem"


def _other_question(r: Any) -> None:
    r["questions"]["relevant_0"] = {"type": "score", "instructions": "x", "criteria": ["a"]}


def _reversed_texts(r: Any) -> None:
    r["state"] = dict(reversed(r["state"].items()))


def _reversed_questions(r: Any) -> None:
    r["questions"] = dict(reversed(r["questions"].items()))


def _extra_question(r: Any) -> None:
    r["questions"]["relevant_99"] = {"type": "noul", "instructions": "x"}


@pytest.mark.parametrize(
    ("edit", "why"),
    [
        (lambda r: r.update(query_id="\x1b[2Jnobody"), "Gold Set"),
        (_other_query, "Gold Set"),
        (lambda r: r.update(model="dearer"), "model"),
        (lambda r: r.update(kind="judgment"), "not a result"),
        (lambda r: r.update(kind="route"), "questions"),
        (lambda r: r.update(extra="field"), "not a result"),
        (_other_question, "not a result"),
        (_extra_question, "questions"),
        # The key does not cover the order, which Jev may be sensitive to
        (_reversed_texts, "order"),
        (_reversed_questions, "order"),
        (lambda r: r["state"].update(chunk_0="edited"), "key"),
    ],
)
def test_a_tampered_request_is_refused_before_anything_is_asked(files, jev, edit, why):
    result = result_of(files, broken_for="risotto")
    edit(result["missing"][0])
    (files / "drift.json").write_text(json.dumps(result))
    before = (files / "decision_ledger.jsonl").read_bytes()

    refused = fill(files)

    assert refused.exit_code == 1
    assert why in refused.output
    assert "\x1b" not in refused.output
    assert jev.calls == 0
    assert (files / "decision_ledger.jsonl").read_bytes() == before


def test_reordered_route_criteria_are_refused(files, jev, monkeypatch):
    monkeypatch.setattr("lattice_rag.routing.router._ROUTER_INSTRUCTIONS", "Pick a Route.")
    result = result_of(files)
    question = result["missing"][0]["questions"]["route"]
    question["criteria"] = dict(reversed(question["criteria"].items()))
    (files / "drift.json").write_text(json.dumps(result))

    refused = fill(files)

    assert refused.exit_code == 1
    assert "order" in refused.output
    assert jev.calls == 0


def test_a_file_that_is_not_text_is_refused(files, jev):
    (files / "drift.json").write_bytes(b'{"missing": "\xff"}')

    refused = fill(files)

    assert refused.exit_code == 1
    assert "not a result" in refused.output


def test_a_decision_asked_twice_or_too_large_a_file_is_refused(files, jev):
    result = result_of(files, broken_for="risotto")
    result["missing"] *= 2
    (files / "drift.json").write_text(json.dumps(result))
    twice = fill(files)
    (files / "drift.json").write_text(json.dumps(result) + " " * 4 * 1024 * 1024)
    large = fill(files)

    assert (twice.exit_code, large.exit_code) == (1, 1)
    assert "twice" in twice.output
    assert "4 MiB" in large.output
    assert jev.calls == 0


# --- The job summary ------------------------------------------------------------------------

MAIN = "c" * 40


def summary_of(files: Path, *args: str, **options: Any) -> str:
    """What ``drift --summary`` appends."""
    path = files / "summary.md"
    path.write_text("The gate's own summary\n")
    ran = drift(files, "--summary", str(path), *args, **options)
    assert ran.exit_code == 0, ran.output
    before, _, added = path.read_text().partition("The gate's own summary\n")
    assert before == ""
    return added


def main_result(files: Path, monkeypatch: pytest.MonkeyPatch, **options: Any) -> list[str]:
    """The result of a run on ``main``, as an option for a PR's run."""
    with monkeypatch.context() as on_main:
        on_main.setenv("GITHUB_SHA", MAIN)
        result_of(files, **options)
    return ["--main-result", str((files / "drift.json").rename(files / "main.json"))]


def test_the_summary_shows_counts_queries_cost_class_and_what_to_run(files, monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ID", "123")

    summary = summary_of(files, broken_for="risotto")

    assert "1 of 4 generated queries affected" in summary
    assert "3 unchanged, 0 changed, 1 unresolved" in summary
    assert "Kernel Class `arm`" in summary
    assert re.search(r"^\| q_risotto \| factoid \| hybrid \| unresolved \| ~\d+ \|$", summary, re.M)
    assert re.search(r"~\d+ generation tokens per Sample", summary)
    assert "gh run download 123 --name prompt-drift-arm --dir drift/123" in summary
    assert "lattice-rag fill-ledger drift/123/drift.json" in summary
    assert "your own checkout" in summary
    assert "`main`" not in summary


def test_changed_queries_are_to_be_judged(files, monkeypatch):
    monkeypatch.setattr(
        "lattice_rag.routing.router.is_pure_chitchat", lambda q: q == "hello" or "risotto" in q
    )

    summary = summary_of(files)

    assert "3 unchanged, 1 changed, 0 unresolved" in summary
    # Filtered to this query, the run could not give a verdict
    commands = (
        "lattice-rag fetch-recording --output eval_recording.jsonl\nlattice-rag eval --plan\n"
    )
    assert commands in summary
    assert "fill-ledger" not in summary


@pytest.mark.parametrize(("failing", "judged"), [("risotto", True), ("", False)])
def test_failed_queries_leave_the_changed_ones_to_be_judged(files, monkeypatch, failing, judged):
    """Judging says nothing while every affected query fails."""
    search = HybridSearcher.search

    async def broken(self: Any, query: str, *args: Any, **options: Any) -> Any:
        if failing in query:
            raise OSError("no index")
        return await search(self, query, *args, **options)

    monkeypatch.setattr(HybridSearcher, "search", broken)
    monkeypatch.setattr("lattice_rag.generation.prompt.SYSTEM_PROMPT", "Answer briefly.")

    summary = summary_of(files)

    assert "4 of 4 generated queries affected" in summary
    assert "Pipeline failed for: " in summary
    assert ("lattice-rag eval --plan" in summary) is judged
    assert ("see the notes above" in summary) is not judged


def test_nothing_affected_needs_nothing(files):
    summary = summary_of(files)

    assert "0 of 4 generated queries affected" in summary
    assert "every recorded answer still applies" in summary
    assert "lattice-rag" not in summary


def test_an_unknown_drift_never_reads_as_unaffected(files, monkeypatch):
    monkeypatch.setattr("lattice_rag.eval.drift.detect_kernel_class", lambda: "avx2")

    summary = summary_of(files)

    assert "**Unknown**" in summary
    assert "Kernel Class `avx2`" in summary
    assert "nchanged" not in summary
    assert "lattice-rag eval --plan" in summary


def test_drift_already_on_main_is_told_apart(files, monkeypatch):
    prompt = "lattice_rag.generation.prompt.SYSTEM_PROMPT"
    with monkeypatch.context() as merged:
        merged.setattr(prompt, "Answer briefly.")
        main = main_result(files, monkeypatch)
        inherited = summary_of(files, *main)
    monkeypatch.setattr(prompt, "Answer in one word.")
    own = summary_of(files, *main)

    assert "4 already on `main` (at `ccccccc`), 0 from this change" in inherited
    assert re.search(r"^\| q_risotto .*\| yes \|$", inherited, re.M)
    assert "lattice-rag" not in inherited
    # Changed on both, but not to the same prompt
    assert "0 already on `main` (at `ccccccc`), 4 from this change" in own


@pytest.mark.parametrize("threshold", [0.5, 0.7])
def test_a_query_unresolved_on_main_too_is_not_called_inherited(files, monkeypatch, threshold):
    """The same decision is missing, and this change may use Jev's answer otherwise."""
    main = main_result(files, monkeypatch, broken_for="risotto")
    monkeypatch.setattr("lattice_rag.routing.guardrail.DEFAULT_GUARDRAIL_THRESHOLD", threshold)

    summary = summary_of(files, *main, broken_for="risotto")

    assert re.search(r"^\| q_risotto .*\| unresolved there too \|$", summary, re.M)
    assert "what this change does to them is unknown" in summary
    assert "lattice-rag fill-ledger" in summary


def test_a_query_that_failed_on_both_is_not_called_inherited(files, monkeypatch):
    monkeypatch.setattr("lattice_rag.retrieval.vector_search.HybridSearcher.search", _refuse)
    main = main_result(files, monkeypatch)

    summary = summary_of(files, *main)

    assert "0 already on `main` (at `ccccccc`), 4 from this change" in summary


@pytest.mark.parametrize("unusable", ["missing", "garbled", "not text", "another class", "unknown"])
def test_without_mains_result_inherited_drift_may_be_included(files, monkeypatch, unusable):
    main = main_result(files, monkeypatch, broken_for="risotto")
    path = Path(main[1])
    match unusable:
        case "missing":
            path.unlink()
        case "garbled":
            path.write_text("{")
        case "not text":
            path.write_bytes(b'{"kernel_class": "\xff"}')
        case "another class":
            path.write_text(path.read_text().replace('"arm"', '"avx2"'))
        case "unknown":
            path.write_text('{"kernel_class": "arm", "unknown": "no baseline"}')

    summary = summary_of(files, *main, broken_for="risotto")

    assert "may already be on `main`" in summary
    assert "1 of 4 generated queries affected" in summary
