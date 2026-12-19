from __future__ import annotations

import logging
import os
from collections.abc import Callable, Generator
from typing import Any

import pytest
from dotenv import load_dotenv

# Automatically load .env environment variables for all test suites if present
load_dotenv()

# Provide hermetic dummy fallback keys for CI / test environments when .env is absent
os.environ.setdefault("TYPESAFE_API_KEY", "mock-typesafe-key-for-hermetic-unit-tests")
os.environ.setdefault("GROQ_API_KEY", "mock-groq-key-for-hermetic-unit-tests")
os.environ.setdefault("GEMINI_API_KEY", "mock-gemini-key-for-hermetic-unit-tests")
os.environ.setdefault("CLOUDFLARE_API_TOKEN", "mock-cloudflare-token-for-hermetic-unit-tests")
os.environ.setdefault("CLOUDFLARE_ACCOUNT_ID", "mock-cloudflare-account")


# A hermetic unit test never really waits, so one over this budget is almost always a real
# sleep or network call, and it fails. CI's runner is about twice as slow as a dev Mac;
# its slowest tests are printed by the unit-test step (--durations=10)
UNIT_TEST_SECONDS = 10.0


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, Any, pytest.TestReport]:
    report: pytest.TestReport = yield
    in_unit_suite = item.path.parent.name == "unit" and item.path.parent.parent.name == "tests"
    over_budget = report.when == "call" and report.duration > UNIT_TEST_SECONDS
    if in_unit_suite and over_budget and report.passed:
        report.outcome = "failed"
        report.longrepr = (
            f"{item.nodeid} took {report.duration:.1f}s, over the {UNIT_TEST_SECONDS:g}s "
            "unit-test budget: inject the sleep or clock (see PinnedModel's sleep/clock) "
            "instead of really waiting"
        )
    return report


@pytest.fixture(autouse=True)
def reset_config_cache():
    """Ensure AppConfig cache is fresh for each test and cleared afterwards."""
    from lattice_rag.config import get_config

    get_config.cache_clear()
    yield
    get_config.cache_clear()


@pytest.fixture
def structlog_lines(caplog: pytest.LogCaptureFixture) -> Callable[[], list[str]]:
    """Every log line so far as the app renders it, stdlib and structlog alike.

    structlog loggers are cached on first use, so a capture installed later sees nothing;
    routing structlog through stdlib (as the app and CLI do) lets ``caplog`` see it all.
    A structlog line reads ``event='name' key='value' ...``.
    """
    from lattice_rag.security import configure_structlog

    configure_structlog()
    caplog.set_level(logging.DEBUG)
    return lambda: [record.getMessage() for record in caplog.records]


@pytest.fixture
def small_gold_sets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a test load a hand-built Gold Set of a few queries per Slice.

    ``load_gold_set`` requires every non-chitchat Slice to hold at least
    ``MIN_SLICE_QUERIES`` queries, and the Hermetic Tier gates only Slices that do. Tests
    that exercise the runner, CLI or gate on tiny fixtures lower the minimum to one.
    """
    from lattice_rag.eval import gold_set

    monkeypatch.setattr(gold_set, "MIN_SLICE_QUERIES", 1)
