"""The suite's own guards in tests/conftest.py: the unit-test time budget and log capture."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
import structlog

from tests import conftest

ROOT = Path(__file__).resolve().parents[2]


def _report_after(path: Path, *, duration: float, when: str = "call", passed: bool = True):
    """Drive the time-budget hook as pytest does, and return the report it hands back."""
    item = SimpleNamespace(path=path, nodeid=f"{path.name}::test_x")
    report = SimpleNamespace(
        when=when, duration=duration, passed=passed, outcome="passed", longrepr=None
    )
    hook = conftest.pytest_runtest_makereport(item, None)
    next(hook)
    with pytest.raises(StopIteration) as done:
        hook.send(report)
    return done.value.value


UNIT = ROOT / "tests" / "unit" / "test_x.py"


def test_a_unit_test_over_the_budget_fails_and_says_why():
    report = _report_after(UNIT, duration=conftest.UNIT_TEST_SECONDS + 1)

    assert report.outcome == "failed"
    assert "unit-test budget" in report.longrepr


def test_a_unit_test_within_the_budget_passes():
    assert _report_after(UNIT, duration=conftest.UNIT_TEST_SECONDS - 1).outcome == "passed"


def test_the_budget_is_ten_seconds():
    """Long enough for the slowest real test on CI's runner, short enough to catch a real
    sleep (the pinned model's pace alone is 4-6 s a call)."""
    assert conftest.UNIT_TEST_SECONDS == 10.0


@pytest.mark.parametrize(
    "path",
    [
        ROOT / "tests" / "integration" / "test_x.py",
        ROOT / "tests" / "hermetic" / "test_x.py",
        ROOT / "elsewhere" / "unit" / "test_x.py",
    ],
)
def test_tests_outside_the_unit_suite_have_no_budget(path):
    assert _report_after(path, duration=60).outcome == "passed"


@pytest.mark.parametrize(("when", "passed"), [("setup", True), ("teardown", True), ("call", False)])
def test_only_a_passing_test_body_is_timed(when, passed):
    """Setup and teardown are not the test's own time, and a failure keeps its own reason."""
    report = _report_after(UNIT, duration=60, when=when, passed=passed)

    assert report.outcome == "passed"  # untouched: the hook only flips a passing call


def test_structlog_lines_sees_info_lines_even_after_loggers_are_cached(
    structlog_lines: Callable[[], list[str]],
):
    logger = structlog.get_logger("tests.harness")
    logger.info("harness_probe", answer=42)
    logger.info("harness_probe_again")  # served from the cache built by the first call

    lines = structlog_lines()
    assert any("event='harness_probe'" in line and "answer=42" in line for line in lines)
    assert any("event='harness_probe_again'" in line for line in lines)
