"""Accepting a deliberate change into the baseline, and pruning the Decision Ledger (#85).

The seams are the ``accept-baseline`` and ``prune-ledger`` commands with the files they write.
Runs come from the eval runner over a recording on disk with fake providers, as in
test_per_query_gate.py.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import msgspec
import pytest
from click.testing import CliRunner, Result

from lattice_rag import cli
from lattice_rag.api.dtos import ExperimentArm
from lattice_rag.eval import measurement
from lattice_rag.eval.gate import load_baseline
from lattice_rag.eval.gold_set import load_gold_set
from lattice_rag.eval.publishing import prepare_recording
from lattice_rag.vocabulary import RecordKind
from tests.unit.arm_helpers import as_shipped
from tests.unit.test_answer_replay import CHUNKS, LABEL, Run, write_files
from tests.unit.test_per_query_gate import METRICS, REWORDED, Measured, _cpu

pytestmark = pytest.mark.usefixtures("small_gold_sets")

PUBLISHED = {"tag": "eval-baseline-3.0.0", "asset": "a.jsonl.gz", "sha256": "0"}


@pytest.fixture(autouse=True)
def on_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    _cpu(monkeypatch, "arm")


class Accepting(Measured):
    """A measured baseline, and the commands that change it."""

    @property
    def baseline(self) -> Path:
        return self.files[1]

    @property
    def ledger(self) -> Path:
        return self.folder / "decision_ledger.jsonl"

    def data(self) -> Any:
        return json.loads(self.baseline.read_text())

    def ledger_keys(self) -> set[str]:
        return {json.loads(line)["key"] for line in self.ledger.read_text().splitlines()}

    def state(self) -> tuple[bytes, bytes]:
        return self.baseline.read_bytes(), self.ledger.read_bytes()

    def accept(self, reports: Any, *options: str) -> Result:
        run = self.folder / "accept.json"
        run.write_bytes(msgspec.json.encode(as_shipped(reports, self.baseline)))
        args = ["--baseline", str(self.baseline), "--dataset", str(self.files[0])]
        args += ["--recording", str(self.path), *options]
        return CliRunner().invoke(cli.main, ["accept-baseline", str(run), *args])

    def refused(self, reports: Any, *options: str) -> str:
        """The message of a refusal that changed nothing."""
        before = self.state()
        done = self.accept(reports, *options)
        assert done.exit_code == 1, done.output
        assert self.state() == before
        return " ".join(done.output.split())

    def prune(self) -> Result:
        return CliRunner().invoke(cli.main, ["prune-ledger", "--baseline", str(self.baseline)])


@pytest.fixture
async def work(tmp_path: Path) -> Accepting:
    """q1 scored 0.9 and 0.7, q4 0.9 and 0.3 (below the floor), the rest 0.8 twice."""
    work = Accepting(tmp_path)
    await work.measure({"q1": {0: 0.9, 1: 0.7}, "q4": {0: 0.9, 1: 0.3}})
    return work


async def test_only_the_affected_query_is_paid_for_and_replaced(work):
    """By hand: q2 goes from 0.8 twice to 0.9 and 1.0, so the faithfulness mean goes from
    (0.8 + 0.8 + 0.8 + 0.6) / 4 = 0.75 to (0.8 + 0.95 + 0.8 + 0.6) / 4 = 0.7875."""
    before, old_ledger = work.data(), work.ledger.read_text().splitlines()
    assert before["metrics"]["faithfulness"] == 0.75

    reports = await work.gate_samples(2, "new", {"q2": {0: 0.9, 1: 1.0}}, chunks=REWORDED)
    assert work.run.groq.questions == ["q2", "q2"]
    done = work.accept(reports)

    assert done.exit_code == 0, done.output
    assert "Accepted 1 of 5 queries: q2" in done.output
    assert "faithfulness         mean 0.7500 -> 0.7875" in done.output
    after = work.data()
    assert after["metrics"]["faithfulness"] == 0.7875
    sampled, was = after["sampled"], before["sampled"]
    assert sampled["queries"].pop("q2") == dict.fromkeys(METRICS, [0.9, 1.0])
    del was["queries"]["q2"]
    accepted = sampled["requests"]["arm"].pop("q2")
    old = was["requests"]["arm"].pop("q2")
    sent = [next(r for r in report.results if r.query_id == "q2") for report in reports]
    assert accepted == {
        "generation": [r.generation_key for r in sent],
        "judgments": [r.judgment_key for r in sent],
        "decisions": [r.decision_keys for r in sent],
    }
    assert not {*accepted["generation"], *accepted["judgments"]} & {
        *old["generation"], *old["judgments"],
    }  # fmt: skip
    # Every other entry, in the same order and the same bytes
    for part in ("queries", "requests"):
        assert json.dumps(sampled[part]) == json.dumps(was[part])
    new_ledger = work.ledger.read_text().splitlines()
    assert set(old_ledger) < set(new_ledger)
    assert set(accepted["decisions"][0]) <= work.ledger_keys()
    # What a full measure derives stays: an accepted change must not widen its own gate
    assert (sampled["noise"], sampled["tolerance_rule"]) == (was["noise"], was["tolerance_rule"])
    assert after["gate_thresholds"] == before["gate_thresholds"]


# q2 at 0.6 in both Samples: 0.2 below its baseline, which is 0.05 of the mean over four queries
WORSE: Any = {"q2": {0: 0.6, 1: 0.6}}


def _tolerance(work: Accepting, value: float) -> None:
    work.edit(lambda d: d["gate_thresholds"].update(max_regression_delta=value))


async def test_the_accepted_change_is_what_the_next_run_is_compared_with(work):
    accepted = await work.gate_samples(2, "new", chunks=REWORDED)
    assert work.accept(accepted).exit_code == 0

    replayed = await work.gate_samples(2, "later", chunks=REWORDED, may_call=frozenset())

    for report in replayed:
        assert report.passed_gate is True
        assert [r.changed for r in report.results] == [False] * 5


@pytest.mark.parametrize("rescored", [False, True])
async def test_a_change_that_reached_the_model_alike_replaces_only_the_decisions(
    tmp_path, rescored
):
    """Noul was asked about another candidate and dropped it, as it did the one before, so every
    prompt is the same. Prompt Drift needs the new decision to know that. The gate sees no
    difference then, so scores that moved all the same are refused, as for any other query."""

    def drop_the_first(run: Any) -> None:
        run.jev[RecordKind.NOUL].reply = lambda answers: [
            a.update(noul=0.1 if name.endswith("_0") else 0.9) for name, a in answers.items()
        ]

    work = Accepting(tmp_path)
    first = Run(work.path, "first")
    drop_the_first(first)
    work._write(await first.evaluate_samples(work.files, 2))
    before = work.data()
    again = Run(work.path, "new", chunks={**CHUNKS, "shared": "Another candidate."})
    drop_the_first(again)
    reports = await again.evaluate_samples(work.files, 2)
    assert again.groq.bodies == []
    if rescored:
        reports[0].results[0].faithfulness = 0.123
        assert REMEASURE in work.refused(reports)
        return

    assert "Accepted 4 of 5 queries: q1, q2, q3, q4" in work.accept(reports).output

    after = work.data()
    assert after["sampled"]["queries"] == before["sampled"]["queries"]
    for q, sent in after["sampled"]["requests"]["arm"].items():
        was = before["sampled"]["requests"]["arm"][q]
        assert (sent["generation"], sent["judgments"]) == (was["generation"], was["judgments"])
        assert (sent["decisions"] == was["decisions"]) is (q == "hi")


async def test_the_date_and_route_accuracy_are_those_of_the_accepted_run(work):
    work.edit(lambda d: d.update(updated_at="2026-12-01T00:00:00Z"))
    reports = await work.gate_samples(2, "new", chunks=REWORDED)
    for report, accuracy in zip(reports, (0.5, 0.75), strict=True):
        report.route_accuracy = accuracy
    start = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    assert work.accept(reports).exit_code == 0

    after = work.data()
    assert after["updated_at"] >= start
    assert after["sampled"]["route_accuracy_samples"] == [0.5, 0.75]
    assert after["sampled"]["route_accuracy"] == 0.625


async def test_the_updated_baseline_is_ready_to_publish(work):
    """Its recording holds the kept entries and the new ones."""
    work.edit(lambda d: d["sampled"]["recording"].update(published=PUBLISHED))

    assert work.accept(await work.gate_samples(2, "new", chunks=REWORDED)).exit_code == 0

    baseline = load_baseline(work.baseline)
    assert baseline.version == "3.1.0"  # 3.0.0 is the tag of the published one
    assert baseline.sampled is not None
    assert baseline.sampled.recording.published is None
    ready = prepare_recording(baseline, work.path, load_gold_set(work.files[0]), [])
    # Per Sample four Routes, four Noul decisions, four answers and four judgments, and the
    # greeting's one judgment. Left out are the Noul decision, answer and judgment that q2 had in
    # each Sample; its Route was asked for in the same words
    assert (ready.entries, ready.dropped) == (33, 6)


# --- Refused --------------------------------------------------------------------------------


async def test_a_failed_gate_is_accepted_only_with_a_reason_that_is_kept(work):
    _tolerance(work, 0.04)
    reports = await work.gate_samples(2, "new", WORSE, chunks=REWORDED)

    why = work.refused(reports)
    assert "The gate fails" in why
    assert "Sample 0" in why and "Sample 1" in why
    assert "faithfulness -0.0500" in why
    assert "--reason" in why
    assert "answer_relevance" not in why  # -0.04 is within the tolerance
    assert "The gate fails" in work.refused(reports, "--reason", "  ")
    done = work.accept(reports, "--reason", "Shorter Chunks, half the tokens")

    assert done.exit_code == 0, done.output
    [note] = work.data()["notes"]
    assert "Shorter Chunks, half the tokens" in note
    assert "q2" in note and "gate failed" in note
    assert load_baseline(work.baseline).notes == [note]


async def test_one_failing_sample_is_a_failed_gate(work):
    _tolerance(work, 0.04)
    reports = await work.gate_samples(2, "new", {"q2": {1: 0.6}}, chunks=REWORDED)

    why = work.refused(reports)

    assert "Sample 1" in why and "Sample 0" not in why


async def test_a_known_good_query_below_the_floor_is_a_failed_gate(work):
    _tolerance(work, 1.0)
    low: Any = {"q2": dict.fromkeys(range(4), 0.1)}

    why = work.refused(await work.gate_samples(2, "new", low, chunks=REWORDED))

    assert "below the floor: q2" in why


async def test_the_gate_is_that_of_the_baseline_being_changed(work):
    """The reports say they passed, by a tolerance the baseline no longer has."""
    reports = await work.gate_samples(2, "new", WORSE, chunks=REWORDED)
    assert [r.passed_gate for r in reports] == [True, True]
    _tolerance(work, 0.04)

    assert "The gate fails" in work.refused(reports)


async def test_a_run_gated_on_another_baseline_lacks_the_redraws_and_is_refused(work):
    _tolerance(work, 1.0)
    low: Any = {"q2": {0: 0.1, 1: 0.8}}
    known_good = work.data()["known_good"]
    work.edit(lambda d: d.update(known_good=[]))
    reports = await work.gate_samples(2, "new", low, chunks=REWORDED)
    work.edit(lambda d: d.update(known_good=known_good))

    assert "gated on another baseline" in work.refused(reports, "--reason", "any")


async def test_an_accept_that_needed_no_reason_is_noted_too(work):
    work.accept(await work.gate_samples(2, "new", chunks=REWORDED))
    work.accept(await work.gate_samples(2, "newer", chunks={**REWORDED, "q3": "New."}))

    first, second = work.data()["notes"]
    assert "accepted 1 of 5 queries (q2)" in first
    assert "accepted 1 of 5 queries (q3)" in second
    assert "gate failed" not in first + second


@pytest.mark.parametrize(
    ("options", "why"),
    [
        ({"query_ids": ["q2"]}, "Sample 0 is partial"),
        ({"slices": ["factoid"]}, "Sample 0 is partial"),
        ({"further_queries": lambda _: {"q2"}}, "Sample 1 is partial"),
    ],
)
async def test_a_limited_run_is_refused(work, options, why):
    run = Run(work.path, "new", chunks=REWORDED)

    assert why in work.refused(await run.evaluate_samples(work.files, 2, **options))


async def test_a_partial_run_that_lost_its_mark_is_refused(work):
    run = Run(work.path, "new", chunks=REWORDED)
    reports = await run.evaluate_samples(work.files, 2, query_ids=["q2"])
    unmarked = [msgspec.structs.replace(r, partial=False) for r in reports]

    assert "does not cover the baseline's queries" in work.refused(unmarked)


async def test_an_incomplete_run_is_refused(work):
    reports = await work.gate_samples(2, "new", chunks=REWORDED, token_cap=700)

    assert "is incomplete (token_cap)" in work.refused(reports)


@pytest.mark.parametrize("samples", [1, 3])
async def test_only_two_samples_are_accepted(work, samples):
    reports = await work.gate_samples(samples, "new", chunks=REWORDED)

    assert "Samples 0 and 1" in work.refused(reports)


async def test_a_run_that_changed_nothing_is_refused(work):
    reports = await work.gate_samples(2, "same")

    assert "nothing to accept" in work.refused(reports)


async def test_an_unmeasured_baseline_is_refused(work):
    reports = await work.gate_samples(2, "new", chunks=REWORDED)
    write_files(work.folder, 4, greeting=True)  # version 2

    assert "no version 3 baseline" in work.refused(reports)


REMEASURE = "full re-measure"


async def test_another_pinned_model_needs_a_full_re_measure(work):
    """The usual way to change it: edit the baseline, then run."""
    work.edit(lambda d: d.update(pinned_model="groq:another"))
    reports = await work.gate_samples(2, "new", model="another")

    why = work.refused(reports)

    assert REMEASURE in why
    assert f"{LABEL}, and now pins groq:another" in why


async def test_another_thinking_setting_needs_a_full_re_measure(work):
    reports = await work.gate_samples(2, "new", chunks=REWORDED)
    # Both name the same model in a report
    work.edit(lambda d: d["sampled"].update(pinned_model=f"{LABEL}@minimal"))

    assert REMEASURE in work.refused(reports)


async def test_a_class_of_another_pinned_model_or_route_set_is_not_added(work, monkeypatch):
    _cpu(monkeypatch, "avx2")
    same = await work.gate("same")
    work.edit(lambda d: d.update(pinned_model="groq:another"))
    other = await work.gate("new", model="another")

    with pytest.raises(AssertionError, match=REMEASURE):
        await work.add_class(other)
    work.edit(lambda d: d.update(pinned_model=LABEL))
    with monkeypatch.context() as patch, pytest.raises(AssertionError, match=REMEASURE):
        patch.setattr(measurement, "ROUTES", ("hybrid", "chitchat"))
        await work.add_class(same)
    assert list(work.data()["sampled"]["requests"]) == ["arm"]


async def test_a_run_of_another_model_needs_a_full_re_measure(work):
    reports = await work.gate_samples(2, "new", model="another")

    assert REMEASURE in work.refused(reports)


async def test_an_arm_that_named_its_model_is_no_change_to_accept(work):
    reports = await work.gate_samples(2, "new", chunks=REWORDED)
    arm = ExperimentArm(LABEL, model_named=True)
    named = [msgspec.structs.replace(r, arm=arm) for r in reports]
    other = [msgspec.structs.replace(r, pinned_model="groq:another") for r in named]

    assert "without --model" in work.refused(named)
    assert "without --model" in work.refused(other)


async def test_another_gold_set_needs_a_full_re_measure(work):
    dataset = work.files[0]
    dataset.write_text(dataset.read_text().replace("an embedded graph", "a graph"))
    reports = await work.gate_samples(2, "new")

    assert REMEASURE in work.refused(reports)


async def test_another_route_set_needs_a_full_re_measure(work, monkeypatch):
    reports = await work.gate_samples(2, "new", chunks=REWORDED)
    monkeypatch.setattr(
        measurement, "ROUTES", ("hybrid", "massive_context", "chitchat", "relational")
    )

    why = work.refused(reports)

    assert REMEASURE in why
    assert "Route" in why


async def test_scores_that_moved_without_a_new_request_need_a_full_re_measure(work):
    """As after an edit to how recorded judgments are scored: the kept queries' scores would be
    of the old rule and the new ones' of the new."""
    reports = await work.gate_samples(2, "new", chunks=REWORDED)
    q3 = next(r for r in reports[1].results if r.query_id == "q3")
    q3.faithfulness = 0.7

    why = work.refused(reports)

    assert REMEASURE in why
    assert "q3" in why


LUCKY: Any = {q: {0: 1.0, 1: 1.0} for q in ("q1", "q2", "q3", "q4")}


@pytest.mark.parametrize("chunks", [CHUNKS, REWORDED])
async def test_a_run_on_a_fresh_recording_is_refused(work, chunks):
    """It draws every answer again, so the baseline could be redrawn until it is lucky."""
    work.path = work.folder / "fresh.jsonl"
    reports = await work.gate_samples(2, "luck", LUCKY, chunks=chunks)

    why = work.refused(reports)
    assert "does not start with the baseline's (recording.jsonl)" in why
    assert "fetch-recording" not in why
    work.edit(lambda d: d["sampled"]["recording"].update(published=PUBLISHED))
    assert "`lattice-rag fetch-recording`" in work.refused(reports)


@pytest.mark.parametrize("chunks", [CHUNKS, REWORDED])
async def test_a_fresh_recording_appended_to_the_baselines_is_refused(work, chunks):
    """The report scored the second answers to the same requests, and a replay gives the first."""
    known = work.path.read_bytes()
    work.path = work.folder / "fresh.jsonl"
    reports = await work.gate_samples(2, "luck", LUCKY, chunks=chunks)
    work.path.write_bytes(known + work.path.read_bytes())

    assert "answers the same request twice, differently" in work.refused(reports)


async def test_a_recording_with_other_decisions_for_a_kept_query_is_refused(work):
    """The baseline and its ledger would no longer describe the recording they name."""
    reports = await work.gate_samples(2, "new", chunks=REWORDED)
    lines = work.path.read_text().splitlines(keepends=True)
    kept = next(r for r in reports[0].results if r.query_id == "q3").decision_keys[1]
    work.path.write_text("".join(x.replace("0.9", "0.8") if kept in x else x for x in lines))

    assert "does not start with the baseline's" in work.refused(reports)


async def test_two_answers_to_a_request_the_run_did_not_use_do_not_matter(work):
    reports = await work.gate_samples(2, "new", chunks=REWORDED)
    lines = work.path.read_text().splitlines()
    unused = {**json.loads(lines[-1]), "key": "v1:unused"}
    other = {**unused, "response": {"answer": "Something else."}}
    with work.path.open("a") as f:
        f.writelines(json.dumps(line) + "\n" for line in (unused, other))

    assert work.accept(reports).exit_code == 0


async def test_a_new_decision_replaces_a_leftover_answer_to_the_same_request(work):
    """As when a change is accepted, reverted after publishing, and made again: the recording no
    longer holds the first answer, so Jev was asked again."""
    reports = await work.gate_samples(2, "new", chunks=REWORDED)
    noul = next(r for r in reports[0].results if r.query_id == "q2").decision_keys[1]
    leftover = {"query_id": "q2", "kind": "noul", "key": noul, "answers": {"relevant_0": 0.1}}
    with work.ledger.open("a") as f:
        f.write(json.dumps(leftover) + "\n")

    assert work.accept(reports).exit_code == 0

    [line] = [x for x in map(json.loads, work.ledger.read_text().splitlines()) if x["key"] == noul]
    assert line["answers"] == {"relevant_0": 0.9, "relevant_1": 0.9}


async def test_a_ledger_that_lacks_a_kept_querys_decision_is_refused(work):
    """Accepting must not write a baseline that `drift` then calls broken."""
    reports = await work.gate_samples(2, "new", chunks=REWORDED)
    lines = work.ledger.read_text().splitlines(keepends=True)
    work.ledger.write_text("".join(x for x in lines if '"q3"' not in x))

    assert "lacks 2 of the 8 decisions" in work.refused(reports)


async def test_a_run_without_its_recording_is_refused(work):
    reports = await work.gate_samples(2, "new", chunks=REWORDED)
    work.path.write_text("")

    assert "lacks" in work.refused(reports)


# --- Known-Good Queries and Kernel Classes ---------------------------------------------------


async def test_known_good_is_decided_again_for_the_affected_queries_only(work):
    """q4 clears the floor now, q2 misses it in one Sample, and q3 was not touched: whatever
    the file says about it stays."""
    work.edit(lambda d: d["known_good"].remove("q3"))
    assert work.data()["known_good"] == ["q1", "q2", "hi"]
    scores: Any = {"q2": {1: 0.4, 2: 0.8, 3: 0.8}, "q4": {0: 0.9, 1: 0.9}}
    chunks = {**REWORDED, "q4": "Fact 4, reworded."}

    done = work.accept(await work.gate_samples(2, "new", scores, chunks=chunks))

    assert done.exit_code == 0, done.output
    assert work.data()["known_good"] == ["q1", "q4", "hi"]
    assert "Known-Good now: q4" in done.output
    assert "Known-Good no longer: q2" in done.output


async def test_accepting_keeps_an_excluded_query_off_known_good(work):
    """q2 is affected and clears the floor in both Samples; only the exclusion keeps it off."""
    exclusions = {"q2": "Two Routes, two answers"}
    work.edit(lambda d: d.update(known_good=["q1", "q3", "hi"], known_good_exclusions=exclusions))

    done = work.accept(await work.gate_samples(2, "new", chunks=REWORDED))

    assert done.exit_code == 0, done.output
    assert work.data()["known_good"] == ["q1", "q3", "hi"]
    assert work.data()["known_good_exclusions"] == exclusions
    assert "Kept off Known-Good: q2 (Two Routes, two answers)" in done.output
    assert "Known-Good now" not in done.output


RANKED: Any = {**CHUNKS, "q3": "Ranked otherwise."}


async def _with_avx2(work: Accepting, monkeypatch: pytest.MonkeyPatch, **options: Any) -> None:
    """Cover avx2 too, which sends another prompt for q3. Leaves the CPU at arm."""
    _cpu(monkeypatch, "avx2")
    await work.add_class(await work.gate("avx2", chunks=RANKED, **options))
    _cpu(monkeypatch, "arm")


async def test_other_kernel_classes_lose_only_the_affected_queries(work, monkeypatch):
    """What they send for q2 is not known any more; what they sent for the others stays true."""
    await _with_avx2(work, monkeypatch, scores={"q3": {0: 0.6}})
    before = work.data()["sampled"]["requests"]["avx2"]
    assert before["q3"]["scores"]["faithfulness"] == [0.6]

    done = work.accept(await work.gate_samples(2, "new", chunks=REWORDED))

    assert done.exit_code == 0, done.output
    after = work.data()["sampled"]["requests"]
    assert list(after) == ["arm", "avx2"]
    del before["q2"]
    assert json.dumps(after["avx2"]) == json.dumps(before)
    assert "avx2 (4 of 5 queries left)" in done.output and "--add-kernel-class" in done.output
    assert "avx2" in work.data()["notes"][0]
    sampled = load_baseline(work.baseline).sampled
    assert sampled is not None
    assert set(sampled.scores("avx2")) == {"q1", "q3", "q4", "hi"}


async def test_a_partly_covered_class_gets_no_verdict_until_it_is_added_again(work, monkeypatch):
    await _with_avx2(work, monkeypatch)
    work.accept(await work.gate_samples(2, "new", chunks=REWORDED))
    _cpu(monkeypatch, "avx2")
    both = {**REWORDED, "q3": "Ranked otherwise."}

    # q2 falls below the floor, which would redraw it in a comparable run
    low = await work.gate("low", {"q2": {0: 0.1}}, chunks={**both, "q2": "Reworded again."})
    report = await work.gate("later", chunks=both, may_call=frozenset())

    for r in (low, report):
        assert (r.comparison, r.passed_gate) == ("partial_kernel_class", None)
        assert ([q.changed for q in r.results], r.redraws) == ([None] * 5, [])
    # Its own answers are still in the recording, so covering it again is free here
    await work.add_class(report)
    assert (await work.gate("last", chunks=both, may_call=frozenset())).passed_gate is True


async def test_adding_a_partly_covered_class_again_replaces_all_of_it(work, monkeypatch):
    """A kept entry can hold a score that today's scoring code would not give: accepting looks at
    the measured class only. It must not get into a verdict."""
    await _with_avx2(work, monkeypatch, scores={"q3": {0: 0.6}})
    work.accept(await work.gate_samples(2, "new", chunks=REWORDED))
    _cpu(monkeypatch, "avx2")
    both = {**REWORDED, "q3": "Ranked otherwise."}
    report = await work.gate("later", chunks=both, may_call=frozenset())
    q3 = next(r for r in report.results if r.query_id == "q3")
    q3.faithfulness = 0.75

    await work.add_class(report)

    entry = work.data()["sampled"]["requests"]["avx2"]["q3"]
    assert entry["scores"]["faithfulness"] == [0.75]


async def test_a_class_with_nothing_left_is_removed(work, monkeypatch):
    """So it reads as unknown, not as a class whose every query drifted."""
    from lattice_rag.eval import triage_gate

    await _with_avx2(work, monkeypatch)
    edited = triage_gate._METRIC_QUESTIONS["answer_correctness"].model_copy(
        update={"instructions": "Rate the `answer`."}
    )
    questions = {**triage_gate._METRIC_QUESTIONS, "answer_correctness": edited}
    monkeypatch.setattr(triage_gate, "_METRIC_QUESTIONS", questions)

    done = work.accept(await work.gate_samples(2, "new"))

    assert "Accepted 5 of 5 queries" in done.output
    assert list(work.data()["sampled"]["requests"]) == ["arm"]
    assert "avx2 (0 of 5 queries left)" in done.output


async def test_a_partly_covered_class_is_published_and_pruned_with_the_baseline(work, monkeypatch):
    await _with_avx2(work, monkeypatch)
    work.accept(await work.gate_samples(2, "new", chunks=REWORDED))
    own = set(work.data()["sampled"]["requests"]["avx2"]["q3"]["decisions"][0])

    assert "Removed 1 of 10 decisions" in work.prune().output  # q2's replaced one

    assert own <= work.ledger_keys()
    ready = prepare_recording(
        load_baseline(work.baseline), work.path, load_gold_set(work.files[0]), []
    )
    # arm's 33, and avx2's own Noul decision, answer and judgment for q3
    assert ready.entries == 36


async def test_a_third_class_is_not_said_to_differ_where_another_has_no_entry(work, monkeypatch):
    await _with_avx2(work, monkeypatch)
    work.accept(await work.gate_samples(2, "new", chunks=REWORDED))
    _cpu(monkeypatch, "avx512_vnni")

    output = await work.add_class(await work.gate("vnni", chunks=REWORDED))

    assert "0 differ from arm: -" in output
    assert "1 differ from avx2: q3" in output


@pytest.mark.parametrize("covered", [True, False])
async def test_a_run_on_another_kernel_class_is_refused(work, monkeypatch, covered):
    _cpu(monkeypatch, "avx2")
    if covered:
        await work.add_class(await work.gate("avx2"))

    reports = await work.gate_samples(2, "new", chunks=REWORDED)

    assert "measured on Kernel Class arm, and this run is from avx2" in work.refused(reports)


async def test_measuring_again_starts_without_notes(work):
    reports = await work.gate_samples(2, "new", chunks=REWORDED)
    assert work.accept(reports).exit_code == 0

    work._write(reports)

    assert "notes" not in work.data()


# --- Pruning --------------------------------------------------------------------------------


async def test_pruning_removes_only_what_no_covered_class_uses_and_lists_it(work, monkeypatch):
    await _with_avx2(work, monkeypatch)
    assert "nothing to remove" in work.prune().output
    was = work.data()["sampled"]["requests"]["arm"]["q2"]["decisions"][0]
    work.accept(await work.gate_samples(2, "new", chunks=REWORDED))
    before, full = work.baseline.read_bytes(), work.ledger_keys()
    now = work.data()["sampled"]["requests"]["arm"]["q2"]["decisions"][0]
    replaced = set(was) - set(now)
    assert len(replaced) == 1  # the Noul request; the Route is asked for in the same words

    done = work.prune()

    assert done.exit_code == 0, done.output
    assert full - work.ledger_keys() == replaced
    listed = {line.split()[-1] for line in done.output.splitlines() if "v1:" in line}
    assert listed == replaced
    assert work.baseline.read_bytes() == before
    assert "nothing to remove" in work.prune().output


@pytest.mark.parametrize("trouble", ["version 2", "no ledger", "short ledger"])
async def test_a_ledger_that_does_not_belong_to_its_baseline_is_not_pruned(work, trouble):
    if trouble == "version 2":
        write_files(work.folder, 4, greeting=True)
    elif trouble == "no ledger":
        work.ledger.unlink()
    else:
        work.ledger.write_text("".join(work.ledger.read_text().splitlines(keepends=True)[1:]))
    before = work.ledger.exists() and work.ledger.read_text()

    done = work.prune()

    assert done.exit_code == 1
    assert (work.ledger.exists() and work.ledger.read_text()) == before
