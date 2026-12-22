"""scripts/check.sh runs what the lint job runs, and a failing tool fails it."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ("ruff", "mypy", "pip-audit")


def _run(folder: Path, *args: str, failing: str = "") -> tuple[int, list[str]]:
    """The script's exit code and the tool calls it made, with stub tools; a call that starts
    with ``failing`` exits 3."""
    bin_folder = folder / ".venv" / "bin"
    bin_folder.mkdir(parents=True)
    (folder / "scripts").mkdir()
    (folder / ".github").mkdir()
    shutil.copy(ROOT / "scripts" / "check.sh", folder / "scripts" / "check.sh")
    (folder / ".github" / "pip-audit-ignore.txt").write_text("# why\nGHSA-1  # reason\nGHSA-2\n")
    log = folder / "calls"
    log.touch()
    for tool in TOOLS:
        stub = bin_folder / tool
        stub.write_text(
            f'#!/bin/sh\necho "{tool} $*" >> "{log}"\n'
            f'case "{tool} $*" in "{failing or "nothing"}"*) exit 3;; esac\n'
        )
        stub.chmod(0o755)
    result = subprocess.run(
        [folder / "scripts" / "check.sh", *args], capture_output=True, text=True, timeout=9
    )
    return result.returncode, log.read_text().splitlines()


LINT = "ruff check src tests scripts"
FORMAT = "ruff format --check src tests scripts"
TYPES = "mypy src scripts"
AUDIT = "pip-audit --skip-editable --ignore-vuln GHSA-1 --ignore-vuln GHSA-2"


@pytest.mark.parametrize(
    ("args", "calls"), [([], [LINT, FORMAT, TYPES, AUDIT]), (["audit"], [AUDIT])]
)
def test_it_runs_every_check(tmp_path: Path, args, calls):
    assert _run(tmp_path, *args) == (0, calls)


@pytest.mark.parametrize(
    ("failing", "calls"),
    [
        (LINT, [LINT]),
        (FORMAT, [LINT, FORMAT]),
        (TYPES, [LINT, FORMAT, TYPES]),
        (AUDIT, [LINT, FORMAT, TYPES, AUDIT]),
    ],
)
def test_the_first_failure_stops_it_and_is_its_exit_code(tmp_path: Path, failing, calls):
    assert _run(tmp_path, failing=failing) == (3, calls)


def test_an_unknown_argument_checks_nothing(tmp_path: Path):
    assert _run(tmp_path, "adit") == (2, [])


@pytest.mark.parametrize(
    ("workflow", "job", "command"),
    [
        ("eval-gate.yml", "lint", "scripts/check.sh"),
        ("audit.yml", "audit", "scripts/check.sh audit"),
    ],
)
def test_ci_runs_the_same_script(workflow: str, job: str, command: str):
    text = (ROOT / ".github" / "workflows" / workflow).read_text(encoding="utf-8")
    steps = yaml.safe_load(text)["jobs"][job]["steps"]

    assert command in [step.get("run") for step in steps]
