"""Run mutants against a scratch copy of the repo: the mutation check of a code review.

Each mutant is one small change to the code under review (a flipped condition, a dropped
field). The runner applies one at a time, runs the given tests, and reports whether they
caught it and which test did. A mutant that stays green is a missing test.

    python scripts/mutate.py mutants.toml              # the committed code (HEAD)
    python scripts/mutate.py mutants.toml --worktree   # uncommitted changes included
    python scripts/mutate.py mutants.toml --jobs 4     # four mutants at a time

mutants.toml (keep it in a scratch folder, not the repo):

    tests = ["tests/unit/test_pinned_eval_model.py"]   # run for every mutant

    [[mutant]]
    label = "count never resets"
    file = "src/lattice_rag/eval/runner.py"
    old = '''degraded_in_a_row + 1 if degraded else 0'''   # must occur exactly once
    new = '''degraded_in_a_row + 1 if degraded else degraded_in_a_row'''
    tests = ["tests/unit/test_eval_runner.py"]          # optional: these instead

Each job has its own copy, in a fresh temporary folder, and PYTHONPATH points at its ``src``: the
editable install otherwise imports the main checkout's code, which no mutant touches.
Every mutant's ``old`` is checked against the copy before anything runs, then a no-change
control must pass. A test run longer than ``--timeout`` seconds counts as caught (a mutant
that loops). Exit code: 0 when every mutant was caught, 1 when any survived, 2 when the
setup or the mutants file is wrong.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from queue import SimpleQueue
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TIMEOUT_SECONDS = 300.0


class MutantError(ValueError):
    """A mutants file or mutant that cannot be run as written."""


@dataclass(frozen=True)
class Mutant:
    label: str
    file: str
    old: str
    new: str
    # Test files for this mutant alone; None runs the plan's
    tests: list[str] | None = None


@dataclass(frozen=True)
class Plan:
    tests: list[str]
    mutants: list[Mutant]

    def tests_for(self, mutant: Mutant) -> list[str]:
        return mutant.tests or self.tests

    @property
    def all_tests(self) -> list[str]:
        """Every test file any mutant runs, for the control."""
        listed = [*self.tests, *(t for m in self.mutants for t in m.tests or ())]
        return list(dict.fromkeys(listed))


@dataclass(frozen=True)
class Outcome:
    """One test run: whether it passed, and the first failure when it did not."""

    passed: bool
    detail: str = ""


def _test_list(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(t, str) for t in value):
        raise MutantError(f"{where}: `tests` must be a list of test file paths")
    return value


def load_plan(path: Path) -> Plan:
    """Read and check a mutants file before anything is copied or run."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    tests = _test_list(data.get("tests"), str(path))
    entries = data.get("mutant")
    if entries is None:
        raise MutantError(f"{path}: add at least one [[mutant]]")
    if not isinstance(entries, list):
        raise MutantError(f"{path}: write each mutant as [[mutant]], not [mutant]")
    mutants = []
    for i, entry in enumerate(entries, 1):
        where = f"{path}: mutant {i}"
        missing = [k for k in ("label", "file", "old", "new") if not isinstance(entry.get(k), str)]
        if missing:
            raise MutantError(f"{where} needs {', '.join(missing)} as text")
        if entry["old"] == entry["new"]:
            raise MutantError(f"{where} ({entry['label']}) makes no change")
        own = _test_list(entry["tests"], where) if "tests" in entry else None
        mutants.append(Mutant(entry["label"], entry["file"], entry["old"], entry["new"], own))
    return Plan(tests=tests, mutants=mutants)


def apply_mutant(text: str, old: str, new: str) -> str:
    """``text`` with its one occurrence of ``old`` replaced by ``new``."""
    found = text.count(old)
    if found != 1:
        raise MutantError(f"the text to mutate must occur exactly once; found {found} times")
    return text.replace(old, new)


def first_failure(pytest_output: str) -> str:
    """The first ``FAILED``/``ERROR`` line of pytest's short summary; empty when none."""
    match = re.search(r"^(?:FAILED|ERROR) .*$", pytest_output, re.MULTILINE)
    return match.group(0)[:120] if match else ""


def _copy_repo(dest: Path, *, worktree: bool) -> None:
    if not worktree:
        archive = subprocess.run(
            ["git", "archive", "HEAD"], cwd=ROOT, check=True, capture_output=True
        ).stdout
        subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)
        return
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout.decode()
    for name in filter(None, listed.split("\0")):
        source = ROOT / name
        if source.is_file():
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest / name)


def _imports_from(copy: Path, env: dict[str, str]) -> str:
    """Where the tests in ``copy`` would import ``lattice_rag`` from."""
    return subprocess.run(
        [sys.executable, "-c", "import lattice_rag; print(lattice_rag.__file__)"],
        cwd=copy,
        env=env,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _run_tests(copy: Path, env: dict[str, str], tests: list[str], timeout: float) -> Outcome:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-x", "-rfE", "-p", "no:cacheprovider", *tests],
            cwd=copy,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return Outcome(passed=False, detail=f"timed out after {timeout:g}s")
    return Outcome(passed=result.returncode == 0, detail=first_failure(result.stdout))


def _check_mutants(copy: Path, plan: Plan) -> str | None:
    """The first mutant that cannot apply to the copy, described; None when all can."""
    for mutant in plan.mutants:
        target = copy / mutant.file
        if not target.is_file():
            return f"{mutant.label}: {mutant.file} does not exist"
        try:
            apply_mutant(target.read_text(encoding="utf-8"), mutant.old, mutant.new)
        except MutantError as e:
            return f"{mutant.label} ({mutant.file}): {e}"
    return None


def _env(copy: Path) -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": str(copy / "src")}


def run(
    plan: Plan,
    *,
    worktree: bool,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    jobs: int = 1,
    copy_repo: Callable[..., None] = _copy_repo,
    imports_from: Callable[[Path, dict[str, str]], str] = _imports_from,
    run_tests: Callable[[Path, dict[str, str], list[str], float], Outcome] = _run_tests,
) -> int:
    with tempfile.TemporaryDirectory(prefix="mutants-") as scratch:
        copy = Path(scratch).resolve() / "0"
        copy.mkdir()
        try:
            copy_repo(copy, worktree=worktree)
        except (subprocess.CalledProcessError, OSError) as e:
            print(f"setup: could not copy the repo: {e}")
            return 2
        env = _env(copy)
        imported = imports_from(copy, env)
        if not imported or not Path(imported).resolve().is_relative_to(copy):
            print(f"setup: tests would import {imported or 'nothing'}, not the copy")
            return 2
        if (problem := _check_mutants(copy, plan)) is not None:
            print(f"setup: {problem}")
            return 2
        if not run_tests(copy, env, plan.all_tests, timeout).passed:
            hint = "" if worktree else " (are the changes uncommitted? use --worktree)"
            print(f"setup: the no-change control fails{hint}; fix the tests before mutating")
            return 2
        print(f"control: passes ({'working tree' if worktree else 'HEAD'})")

        jobs = max(1, min(jobs, len(plan.mutants)))
        # Copies no job is using; a mutant is applied in place, so each job holds one alone
        idle: SimpleQueue[Path] = SimpleQueue()
        idle.put(copy)
        for n in range(1, jobs):
            idle.put(Path(shutil.copytree(copy, copy.with_name(str(n)), symlinks=True)))

        def check(mutant: Mutant) -> Outcome:
            mine = idle.get()
            target = mine / mutant.file
            original = target.read_text(encoding="utf-8")
            target.write_text(apply_mutant(original, mutant.old, mutant.new), encoding="utf-8")
            try:
                return run_tests(mine, _env(mine), plan.tests_for(mutant), timeout)
            finally:
                target.write_text(original, encoding="utf-8")
                idle.put(mine)

        survived = 0
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for mutant, outcome in zip(plan.mutants, pool.map(check, plan.mutants), strict=True):
                if outcome.passed:
                    survived += 1
                    print(f"SURVIVED  {mutant.label}")
                else:
                    print(f"caught    {mutant.label}  ({outcome.detail or 'tests failed'})")
        print(f"\n{len(plan.mutants) - survived} caught, {survived} survived")
        return 1 if survived else 0


def _positive(text: str) -> int:
    if (value := int(text)) < 1:
        raise ValueError(text)
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mutants", type=Path, help="TOML file listing tests and mutants")
    parser.add_argument(
        "--worktree", action="store_true", help="copy the working tree instead of HEAD"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="seconds before a test run counts as caught (a mutant that loops)",
    )
    parser.add_argument(
        "--jobs", type=_positive, default=1, help="mutants to run at the same time (default 1)"
    )
    args = parser.parse_args()
    try:
        plan = load_plan(args.mutants)
    except (MutantError, tomllib.TOMLDecodeError, OSError) as e:
        print(f"setup: {e}")
        return 2
    return run(plan, worktree=args.worktree, timeout=args.timeout, jobs=args.jobs)


if __name__ == "__main__":
    sys.exit(main())
