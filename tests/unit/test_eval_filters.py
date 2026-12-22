"""Partial Live Tier runs (#78): chosen queries or Slices only, never a full result.

The seam is the eval runner, as in test_answer_replay.py.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lattice_rag.eval.gate import BaselineError, measure
from lattice_rag.eval.gold_set import GoldSetError
from lattice_rag.eval.runner import EvalRunner
from tests.unit.test_answer_replay import Run, write_files

pytestmark = pytest.mark.usefixtures("small_gold_sets")


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "recording.jsonl"


@pytest.mark.parametrize(
    ("chosen", "ran"),
    [
        ({"query_ids": ["q3", "q1"]}, ["q1", "q3"]),  # in Gold Set order
        ({"slices": ["chitchat"]}, ["hi"]),
        ({"query_ids": ["q2"], "slices": ["chitchat"]}, ["q2", "hi"]),  # either, not both
        ({"query_ids": ["q1"], "slices": ["factoid"]}, ["q1", "q2", "q3"]),
    ],
)
async def test_only_the_chosen_queries_run(path: Path, tmp_path: Path, chosen, ran):
    run = Run(path, "first")

    report = await run.evaluate(write_files(tmp_path, greeting=True), **chosen)

    assert [r.query_id for r in report.results] == ran
    assert run.groq.questions == [q for q in ran if q != "hi"]
    assert report.partial is True


@pytest.mark.parametrize(
    ("chosen", "named"),
    [
        ({"query_ids": ["q1", "q9", "q8"]}, "q8, q9"),
        (
            {"slices": ["factoid", "multihop"]},
            "multihop; it has factoid",
        ),  # a real Slice this set lacks
    ],
)
async def test_an_unknown_id_or_slice_is_refused_before_any_call(
    path: Path,
    tmp_path: Path,
    chosen,
    named,
):
    run = Run(path, "first")

    with pytest.raises(GoldSetError, match=named):
        await run.evaluate(write_files(tmp_path), **chosen)

    assert run.groq.bodies == []
    assert not path.exists()


async def test_a_partial_report_has_no_gate_verdict(path: Path, tmp_path: Path):
    report = await Run(path, "first").evaluate(write_files(tmp_path), query_ids=["q1"])

    assert (report.passed_gate, report.regression_delta) == (None, None)
    markdown = EvalRunner.format_markdown_report(report)
    assert "PARTIAL" in markdown.splitlines()[0]
    assert "- **Gate Status**: NOT DECIDED (partial run)" in markdown
    assert "Regression Delta" not in markdown


async def test_an_incomplete_partial_run_has_no_verdict_either(path: Path, tmp_path: Path):
    run = Run(path, "first", may_call=frozenset())

    report = await run.evaluate(write_files(tmp_path), query_ids=["q1"])

    assert (report.completion, report.not_reached) == ("unresolved", ["q1"])
    assert (report.partial, report.passed_gate) == (True, None)


async def test_a_partial_run_lists_queries_below_the_floor_without_failing_them(
    path: Path, tmp_path: Path
):
    dataset, baseline = write_files(tmp_path)
    strict = baseline.read_text().replace('"min_query_floor": 0.0', '"min_query_floor": 1.0')
    baseline.write_text(strict)

    report = await Run(path, "first").evaluate((dataset, baseline), query_ids=["q1"])

    markdown = EvalRunner.format_markdown_report(report)
    assert "  - below the floor: q1" in markdown

    whole = EvalRunner.format_markdown_report(
        await Run(path, "first").evaluate((dataset, baseline))
    )
    assert "  - below the floor, failing: q1" in whole
    assert "- **Regression Delta**: +0.0000" in whole


async def test_a_whole_run_is_not_partial(path: Path, tmp_path: Path):
    report = await Run(path, "first").evaluate(write_files(tmp_path))

    assert report.partial is False
    assert report.passed_gate is not None
    assert report.regression_delta is not None


async def test_a_partial_report_cannot_become_a_baseline(tmp_path: Path):
    reports = [
        await Run(tmp_path / f"{name}.jsonl", name).evaluate(
            write_files(tmp_path), slices=["factoid"]
        )
        for name in ("a", "b")
    ]

    with pytest.raises(BaselineError, match="Report 1 is partial"):
        measure(reports)
