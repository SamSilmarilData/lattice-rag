"""Run mutants against a scratch copy of the repo: the mutation check of a code review.

Each mutant is one small change to the code under review (a flipped condition, a dropped
field). The runner applies one at a time, runs the given tests, and reports whether they
caught it. A mutant that stays green is a missing test.

    python scripts/mutate.py mutants.toml              # the committed code (HEAD)
    python scripts/mutate.py mutants.toml --worktree   # uncommitted changes included

mutants.toml (keep it in a scratch folder, not the repo):

    tests = ["tests/unit/test_pinned_eval_model.py"]

    [[mutant]]
    label = "count never resets"
    file = "src/lattice_rag/eval/runner.py"
    old = '''degraded_in_a_row + 1 if degraded else 0'''   # must occur exactly once
    new = '''degraded_in_a_row + 1 if degraded else degraded_in_a_row'''

The copy goes to a fresh temporary folder, and PYTHONPATH points at its ``src``: the
editable install otherwise imports the main checkout's code, which no mutant touches. A
no-change control must pass first. Exit code: 0 when every mutant was caught, 1 when any
survived, 2 when the setup or a mutants file is wrong.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class MutantError(ValueError):
    """A mutants file or mutant that cannot be run as written."""


@dataclass(frozen=True)
class Mutant:
    label: str
    file: str
    old: str
    new: str


@dataclass(frozen=True)
class Plan:
    tests: list[str]
    mutants: list[Mutant]


def load_plan(path: Path) -> Plan:
    """Read and check a mutants file before anything is copied or run."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    tests = data.get("tests")
    if not tests or not all(isinstance(t, str) for t in tests):
        raise MutantError(f"{path}: list the test files to run under `tests`")
    entries = data.get("mutant")
    if not entries:
        raise MutantError(f"{path}: add at least one [[mutant]]")
    mutants = []
    for i, entry in enumerate(entries, 1):
        missing = [k for k in ("label", "file", "old", "new") if not isinstance(entry.get(k), str)]
        if missing:
            raise MutantError(f"{path}: mutant {i} needs {', '.join(missing)}")
        if entry["old"] == entry["new"]:
            raise MutantError(f"{path}: mutant {i} ({entry['label']}) makes no change")
        mutants.append(Mutant(entry["label"], entry["file"], entry["old"], entry["new"]))
    return Plan(tests=list(tests), mutants=mutants)


def apply_mutant(text: str, old: str, new: str) -> str:
    """``text`` with its one occurrence of ``old`` replaced by ``new``."""
    found = text.count(old)
    if found != 1:
        raise MutantError(f"the text to mutate must occur exactly once; found {found} times")
    return text.replace(old, new)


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


def _run_tests(copy: Path, env: dict[str, str], tests: list[str]) -> bool:
    """Whether the tests pass in the copy."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *tests],
        cwd=copy,
        env=env,
        capture_output=True,
    )
    return result.returncode == 0


def run(plan: Plan, *, worktree: bool) -> int:
    with tempfile.TemporaryDirectory(prefix="mutants-") as scratch:
        copy = Path(scratch).resolve()
        _copy_repo(copy, worktree=worktree)
        env = {**os.environ, "PYTHONPATH": str(copy / "src")}
        imported = subprocess.run(
            [sys.executable, "-c", "import lattice_rag; print(lattice_rag.__file__)"],
            cwd=copy,
            env=env,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if not Path(imported).resolve().is_relative_to(copy):
            print(f"setup: tests would import {imported or 'nothing'}, not the copy")
            return 2
        if not _run_tests(copy, env, plan.tests):
            hint = "" if worktree else " (are the changes uncommitted? use --worktree)"
            print(f"setup: the no-change control fails{hint}; fix the tests before mutating")
            return 2
        print(f"control: passes ({'working tree' if worktree else 'HEAD'})")

        survived = 0
        for mutant in plan.mutants:
            target = copy / mutant.file
            original = target.read_text(encoding="utf-8")
            try:
                target.write_text(apply_mutant(original, mutant.old, mutant.new), "utf-8")
            except MutantError as e:
                print(f"setup: {mutant.label} ({mutant.file}): {e}")
                return 2
            try:
                caught = not _run_tests(copy, env, plan.tests)
            finally:
                target.write_text(original, encoding="utf-8")
            survived += not caught
            print(f"{'caught  ' if caught else 'SURVIVED'}  {mutant.label}")
        print(f"\n{len(plan.mutants) - survived} caught, {survived} survived")
        return 1 if survived else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mutants", type=Path, help="TOML file listing tests and mutants")
    parser.add_argument(
        "--worktree", action="store_true", help="copy the working tree instead of HEAD"
    )
    args = parser.parse_args()
    try:
        plan = load_plan(args.mutants)
    except (MutantError, tomllib.TOMLDecodeError, OSError) as e:
        print(f"setup: {e}")
        return 2
    return run(plan, worktree=args.worktree)


if __name__ == "__main__":
    sys.exit(main())
