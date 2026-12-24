"""The Decision Ledger (#82): the Route and Noul decisions of a baseline's Sample 0, committed.

The seams are the ``measure-baseline`` command, which writes the file, and ``DecisionLedger``,
which reads it.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import msgspec
import pytest
from click.testing import CliRunner

from lattice_rag import cli
from lattice_rag.eval import runner as runner_module
from lattice_rag.eval.ledger import DecisionLedger, LedgerError, ledger_beside
from tests.unit.arm_helpers import as_shipped
from tests.unit.test_answer_replay import CHUNKS, Run, write_files
from tests.unit.test_measure_baseline import GOOD, Files, _on_avx2

pytestmark = pytest.mark.usefixtures("small_gold_sets")

ROUTE: dict[str, Any] = {
    "query_id": "q1",
    "kind": "route",
    "key": "v1:aa",
    "answers": {"route": {"choice": "hybrid", "confidence": 0.9, "probabilities": {"hybrid": 0.9}}},
}
NOUL: dict[str, Any] = {
    "query_id": "q1",
    "kind": "noul",
    "key": "v1:bb",
    "answers": {"relevant_0": 0.8, "relevant_1": 0.25},
}


@pytest.fixture
def files(tmp_path: Path) -> Files:
    return Files(tmp_path)


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "decision_ledger.jsonl"


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _write(path: Path, *lines: Any) -> None:
    path.write_text("".join(f"{x if isinstance(x, str) else json.dumps(x)}\n" for x in lines))


async def test_measuring_a_baseline_writes_its_first_samples_decisions(tmp_path, monkeypatch):
    """The recording also holds Sample 1, and a Noul request from before a Chunk was edited."""
    monkeypatch.setattr(runner_module, "detect_kernel_class", lambda: "arm")
    recording = tmp_path / "recording.jsonl"
    dataset, baseline = write_files(tmp_path, 2, greeting=True)
    older = {**CHUNKS, "q1": "Fact 1, before an edit."}
    await Run(recording, "older", chunks=older).evaluate((dataset, baseline))
    drawn = await Run(recording, "first").evaluate_samples((dataset, baseline), 2)
    report = tmp_path / "run.json"
    report.write_bytes(msgspec.json.encode(as_shipped(drawn, baseline)))
    args = [str(report), "--baseline", str(baseline), "--recording", str(recording)]

    done = CliRunner().invoke(cli.main, ["measure-baseline", *args, "--dataset", str(dataset)])

    assert done.exit_code == 0, done.output
    written = _lines(ledger_beside(baseline))
    assert [(e["query_id"], e["kind"]) for e in written] == [
        ("q1", "noul"),
        ("q1", "route"),
        ("q2", "noul"),
        ("q2", "route"),
    ]
    asked = {r.query_id: r.decision_keys for r in drawn[0].results}
    assert {e["key"] for e in written} == {*asked["q1"], *asked["q2"]}
    assert written[0]["answers"] == {"relevant_0": 0.9, "relevant_1": 0.9}
    assert written[1]["answers"]["route"]["choice"] == "hybrid"
    text = ledger_beside(baseline).read_text()
    assert not any(chunk in text for chunk in CHUNKS.values())
    assert "What does LatticeDB do" not in text
    assert f"4 decisions -> {ledger_beside(baseline)}" in done.output


def test_measuring_again_replaces_the_ledger(files):
    _write(files.ledger, {**NOUL, "key": "v1:old"})

    assert files.measure(*GOOD).exit_code == 0

    assert "v1:old" not in files.ledger.read_text()


def test_an_added_class_adds_the_decisions_only_it_asked_for(files):
    files.measure(*GOOD)
    before = files.ledger.read_text().splitlines()

    assert files.measure(_on_avx2(GOOD[0], "b"), add=True).exit_code == 0

    after = files.ledger.read_text().splitlines()
    [added] = set(after) - set(before)
    assert set(before) < set(after)
    assert json.loads(added)["key"] == "noul b/0/avx2"
    assert after.index(added) == 3  # after a's two and b's other Noul request


def _locked(files: Files, _: pytest.MonkeyPatch) -> None:
    files.baseline.chmod(0o444)


def _failing(files: Files, monkeypatch: pytest.MonkeyPatch) -> None:
    replace = os.replace

    def fail_on_the_baseline(source: Any, target: Any) -> None:
        if Path(target).name == files.baseline.name:
            raise OSError("disk trouble")
        replace(source, target)

    monkeypatch.setattr(os, "replace", fail_on_the_baseline)


@pytest.mark.parametrize("trouble", [_locked, _failing])
@pytest.mark.parametrize("step", ["first", "again", "add"])
def test_the_baseline_and_its_ledger_are_written_together_or_not_at_all(
    files, monkeypatch, trouble, step
):
    if step != "first":
        files.measure(*GOOD)
        _write(files.ledger, *_lines(files.ledger), {**NOUL, "key": "v1:mark"})
    before = files.baseline.read_text(), files.ledger.exists() and files.ledger.read_text()
    trouble(files, monkeypatch)

    added = (_on_avx2(GOOD[0], "b"),)
    done = files.measure(*(added if step == "add" else GOOD), add=step == "add")

    assert done.exit_code == 1
    assert "nothing was changed" in done.output
    after = files.baseline.read_text(), files.ledger.exists() and files.ledger.read_text()
    assert after == before
    expected = {files.baseline, files.recording, files.report, files.dataset}
    assert set(files.baseline.parent.iterdir()) - {files.ledger} == expected


def test_a_route_is_stored_as_the_router_reads_it(files):
    files.record([*GOOD])
    written = files.recording.read_text()
    files.recording.write_text(written.replace('"choice": "hybrid"', '"choice": " Hybrid"'))

    assert files.measure(*GOOD, record=False).exit_code == 0

    routes = [e for e in _lines(files.ledger) if e["kind"] == "route"]
    assert {e["answers"]["route"]["choice"] for e in routes} == {"hybrid"}


def test_measuring_keeps_the_files_modes_and_the_links_to_them(files, tmp_path):
    kept = tmp_path / "kept"
    kept.mkdir()
    real = files.baseline.rename(kept / "baseline.json")
    files.baseline.symlink_to(real)
    real.chmod(0o640)

    assert files.measure(*GOOD).exit_code == 0

    assert files.baseline.is_symlink()
    assert json.loads(real.read_text())["version"] == "3.0.0"
    assert stat.S_IMODE(real.stat().st_mode) == 0o640
    assert stat.S_IMODE(files.ledger.stat().st_mode) == 0o644


@pytest.mark.parametrize("content", [None, "{"])
def test_a_class_is_not_added_without_the_measured_classs_ledger(files, content):
    files.measure(*GOOD)
    before = files.baseline.read_text()
    files.ledger.unlink()
    if content is not None:
        files.ledger.write_text(content)

    done = files.measure(_on_avx2(GOOD[0]), add=True)

    assert done.exit_code == 1
    assert "Decision Ledger" in done.output
    assert files.baseline.read_text() == before


def test_a_ledger_reads_back_as_it_was_written(path, tmp_path):
    _write(path, ROUTE, NOUL)
    again = tmp_path / "again.jsonl"

    ledger = DecisionLedger.load(path)
    again.write_bytes(ledger.encoded())

    assert len(ledger) == 2
    entry = ledger.lookup("v1:bb")
    assert entry is not None
    assert entry.answers == {"relevant_0": 0.8, "relevant_1": 0.25}
    assert ledger.lookup("v1:cc") is None
    assert _lines(again) == [NOUL, ROUTE]


def test_both_sides_of_a_merge_may_hold_the_same_line(path):
    """So a conflict resolves by keeping both sides."""
    _write(path, NOUL, ROUTE, NOUL)

    assert len(DecisionLedger.load(path)) == 2


@pytest.mark.parametrize(
    "line",
    [
        "<<<<<<< HEAD",
        "[]",
        {**NOUL, "key": "v1:cc", "text": "A Chunk."},
        {**NOUL, "key": "v1:cc", "kind": "judgment"},
        {**NOUL, "key": "v1:cc", "kind": "route"},
        {**ROUTE, "key": "v1:cc", "kind": "noul"},
        {**NOUL, "key": "v1:cc", "answers": {}},
        {**NOUL, "key": "v1:cc", "answers": {"relevant_0": 1.5}},
        {**NOUL, "key": "v1:cc", "answers": {"relevant_0": "A Chunk."}},
        {**NOUL, "answers": {"relevant_0": 0.1}},  # another answer to the first line's request
        {k: v for k, v in NOUL.items() if k != "key"},
    ],
)
def test_a_malformed_ledger_is_refused_by_line(path, line):
    _write(path, NOUL, line, ROUTE)

    with pytest.raises(LedgerError, match=r"decision_ledger\.jsonl.* line 2"):
        DecisionLedger.load(path)


def test_a_missing_ledger_says_so(path):
    with pytest.raises(LedgerError, match="no Decision Ledger"):
        DecisionLedger.load(path)
