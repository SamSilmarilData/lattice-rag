"""The suite's own guards: the unit-test time budget, log capture and the network refusal."""

from __future__ import annotations

import asyncio
import contextlib
import socket
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
import structlog

from tests import conftest
from tests.unit.conftest import outside_network_refused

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


def test_every_unit_test_runs_with_the_outside_network_refused(request: pytest.FixtureRequest):
    assert "no_outside_network" in request.fixturenames


def test_a_swallowed_outside_connection_still_fails_the_test_and_names_the_host():
    """As the Model Pool does: it swallows a provider's error and falls through to the FAQ."""
    with (
        pytest.raises(pytest.fail.Exception, match=r"provider\.invalid"),
        outside_network_refused(),
        contextlib.suppress(OSError),
    ):
        socket.create_connection(("provider.invalid", 443), timeout=1)


async def test_an_outside_lookup_through_asyncio_fails_the_test():
    """asyncio resolves names in a worker thread."""
    with (
        pytest.raises(pytest.fail.Exception, match=r"provider\.invalid"),
        outside_network_refused(),
        contextlib.suppress(OSError),
    ):
        await asyncio.open_connection("provider.invalid", 443)


@pytest.mark.parametrize("method", ["connect", "connect_ex"])
def test_connecting_to_an_outside_address_without_a_lookup_fails_the_test(method: str):
    with (
        pytest.raises(pytest.fail.Exception, match=r"192\.0\.2\.1"),
        outside_network_refused(),
        contextlib.suppress(OSError),
        socket.socket() as client,
    ):
        client.settimeout(1)
        getattr(client, method)(("192.0.2.1", 443))  # TEST-NET-1: never a real host


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_loopback_connections_are_allowed(host: str):
    with outside_network_refused(), socket.create_server(("127.0.0.1", 0)) as server:
        socket.create_connection((host, server.getsockname()[1]), timeout=1).close()


def test_unix_socket_connections_are_allowed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)  # a relative path: macOS caps a socket's path at 104 bytes
    with (
        outside_network_refused(),
        socket.socket(socket.AF_UNIX) as server,
        socket.socket(socket.AF_UNIX) as client,
    ):
        server.bind("s")
        server.listen()
        client.connect("s")
