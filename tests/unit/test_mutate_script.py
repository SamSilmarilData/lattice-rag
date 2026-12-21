"""scripts/mutate.py: the mutation runner the code-review skill uses.

The end-to-end path (copying the repo and running pytest per mutant) is exercised by using
it in review; these tests pin the parts that must be exact: a mutant applies to exactly one
place, and a mutants file is checked before anything runs.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mutate", ROOT / "scripts" / "mutate.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["mutate"] = module  # dataclasses look their module up while being built
    spec.loader.exec_module(module)
    return module


mutate = _load()


def test_a_mutant_replaces_its_one_occurrence():
    assert mutate.apply_mutant("a = x > 1\n", "x > 1", "x >= 1") == "a = x >= 1\n"


@pytest.mark.parametrize(("text", "found"), [("a = 1\n", 0), ("x > 1 or x > 1\n", 2)])
def test_a_mutant_that_does_not_occur_exactly_once_is_refused(text, found):
    with pytest.raises(mutate.MutantError, match=f"found {found} times"):
        mutate.apply_mutant(text, "x > 1", "x >= 1")


def test_a_mutants_file_lists_tests_and_mutants(tmp_path: Path):
    path = tmp_path / "m.toml"
    path.write_text(
        'tests = ["tests/unit/test_a.py"]\n'
        "[[mutant]]\n"
        'label = "boundary"\n'
        'file = "src/a.py"\n'
        "old = '''x > 1'''\n"
        "new = '''x >= 1'''\n",
        encoding="utf-8",
    )

    plan = mutate.load_plan(path)

    assert plan.tests == ["tests/unit/test_a.py"]
    assert [(m.label, m.file, m.old, m.new) for m in plan.mutants] == [
        ("boundary", "src/a.py", "x > 1", "x >= 1")
    ]


@pytest.mark.parametrize(
    ("body", "problem"),
    [
        ("[[mutant]]\nlabel='a'\nfile='f'\nold='x'\nnew='y'\n", "tests"),
        ('tests = ["t.py"]\n', "mutant"),
        ('tests = ["t.py"]\n[[mutant]]\nlabel="a"\nfile="f"\nold="x"\n', "new"),
        ('tests = ["t.py"]\n[[mutant]]\nlabel="a"\nfile="f"\nold="x"\nnew="x"\n', "no change"),
    ],
)
def test_a_malformed_mutants_file_is_refused_before_anything_runs(tmp_path: Path, body, problem):
    path = tmp_path / "m.toml"
    path.write_text(body, encoding="utf-8")

    with pytest.raises(mutate.MutantError, match=problem):
        mutate.load_plan(path)


@pytest.mark.parametrize(
    ("body", "problem"),
    [
        ('tests = "tests/unit/t.py"\n[[mutant]]\nlabel="a"\nfile="f"\nold="x"\nnew="y"\n', "tests"),
        ('tests = ["t.py", 1]\n[[mutant]]\nlabel="a"\nfile="f"\nold="x"\nnew="y"\n', "tests"),
        ('tests = ["t.py"]\n[mutant]\nlabel="a"\nfile="f"\nold="x"\nnew="y"\n', r"\[\[mutant\]\]"),
        ('tests = ["t.py"]\n[[mutant]]\nlabel="a"\nfile="f"\nold=1\nnew="y"\n', "old"),
        (
            'tests = ["t.py"]\n[[mutant]]\nlabel="a"\nfile="f"\nold="x"\nnew="y"\ntests="t"\n',
            "tests",
        ),
    ],
)
def test_a_misshapen_mutants_file_is_refused(tmp_path: Path, body, problem):
    path = tmp_path / "m.toml"
    path.write_text(body, encoding="utf-8")

    with pytest.raises(mutate.MutantError, match=problem):
        mutate.load_plan(path)


def test_an_unreadable_mutants_file_is_a_setup_error(tmp_path: Path, monkeypatch, capsys):
    path = tmp_path / "m.toml"
    path.write_text("tests = [\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["mutate.py", str(path)])

    assert mutate.main() == 2
    assert "setup:" in capsys.readouterr().out


# --- run(): the copy, import check and test runs are faked --------------------------

SOURCE = "def f(x):\n    return x > 1\n"


class FakeRepo:
    """A one-file repo whose tests pass only on the original code."""

    def __init__(self, *, control_passes: bool = True, imports_copy: bool = True) -> None:
        self.control_passes = control_passes
        self.imports_copy = imports_copy
        self.runs: list[tuple[str, tuple[str, ...]]] = []

    def copy(self, dest: Path, *, worktree: bool) -> None:
        (dest / "src").mkdir()
        (dest / "src" / "a.py").write_text(SOURCE, encoding="utf-8")

    def imports_from(self, copy: Path, env: dict[str, str]) -> str:
        return str(copy / "src" / "a.py") if self.imports_copy else "/elsewhere/a.py"

    def run_tests(
        self, copy: Path, env: dict[str, str], tests: list[str], timeout: float
    ) -> mutate.Outcome:
        text = (copy / "src" / "a.py").read_text(encoding="utf-8")
        self.runs.append((text, tuple(tests)))
        if text == SOURCE:
            return mutate.Outcome(passed=self.control_passes)
        return mutate.Outcome(passed="x >= 1" in text, detail="FAILED t.py::test_f")


def _plan(*mutants: tuple[str, str, str], tests: tuple[str, ...] = ("t.py",)) -> object:
    return mutate.Plan(
        tests=list(tests),
        mutants=[mutate.Mutant(label, "src/a.py", old, new) for label, old, new in mutants],
    )


def _run(repo: FakeRepo, plan: object, jobs: int = 1) -> int:
    return mutate.run(
        plan,
        worktree=False,
        copy_repo=repo.copy,
        imports_from=repo.imports_from,
        run_tests=repo.run_tests,
        jobs=jobs,
    )


def test_every_mutant_caught_exits_0_and_says_which_test_caught_it(capsys):
    repo = FakeRepo()

    code = _run(repo, _plan(("flip", "x > 1", "x < 1")))

    assert code == 0
    assert "caught    flip  (FAILED t.py::test_f)" in capsys.readouterr().out


def test_a_surviving_mutant_exits_1(capsys):
    code = _run(FakeRepo(), _plan(("boundary", "x > 1", "x >= 1")))

    assert code == 1
    assert "SURVIVED  boundary" in capsys.readouterr().out


def test_each_mutant_runs_alone_on_otherwise_original_code():
    repo = FakeRepo()

    _run(repo, _plan(("flip", "x > 1", "x < 1"), ("name", "def f", "def g")))

    control, flip, name = (text for text, _ in repo.runs)
    assert control == SOURCE
    assert flip == SOURCE.replace("x > 1", "x < 1")
    assert name == SOURCE.replace("def f", "def g")  # the first mutant was restored


def test_jobs_run_mutants_at_the_same_time_each_in_its_own_copy(capsys):
    """Three mutants of one file wait for each other, so they pass only if they overlap, and
    each must see its own change alone. Results stay in the file's order."""
    together = threading.Barrier(3, timeout=10)
    copies: list[Path] = []

    class Overlapping(FakeRepo):
        def run_tests(self, copy: Path, env: dict[str, str], *args: Any) -> mutate.Outcome:
            if len(self.runs) > 0:  # not the control
                together.wait()
                copies.append(copy)
                assert env["PYTHONPATH"] == str(copy / "src")
            return super().run_tests(copy, env, *args)

    repo = Overlapping()
    mutants = [("less", "x > 1", "x < 1"), ("edge", "x > 1", "x >= 1"), ("name", "def f", "def g")]

    code = _run(repo, _plan(*mutants), jobs=3)

    assert code == 1
    assert len(set(copies)) == 3
    assert {text for text, _ in repo.runs[1:]} == {
        SOURCE.replace(old, new) for _, old, new in mutants
    }
    out = capsys.readouterr().out
    assert [line.split()[:2] for line in out.splitlines()[1:4]] == [
        ["caught", "less"],
        ["SURVIVED", "edge"],
        ["caught", "name"],
    ]
    assert "2 caught, 1 survived" in out


def test_a_job_restores_its_copy_before_the_next_mutant():
    repo = FakeRepo()
    mutants = [("m" + str(i), "x > 1", f"x < {i}") for i in range(5)]

    _run(repo, _plan(*mutants), jobs=2)

    assert sorted(text for text, _ in repo.runs[1:]) == sorted(
        SOURCE.replace(old, new) for _, old, new in mutants
    )


@pytest.mark.parametrize("jobs", ["0", "-1", "two"])
def test_jobs_must_be_a_positive_number(jobs, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["mutate.py", "m.toml", "--jobs", jobs])

    with pytest.raises(SystemExit) as exit_info:
        mutate.main()

    assert exit_info.value.code == 2
    assert "--jobs" in capsys.readouterr().err


def test_the_jobs_flag_reaches_the_run(tmp_path: Path, monkeypatch):
    path = tmp_path / "m.toml"
    path.write_text(
        'tests = ["t.py"]\n[[mutant]]\nlabel="a"\nfile="f"\nold="x"\nnew="y"\n', encoding="utf-8"
    )
    asked: list[int] = []
    monkeypatch.setattr(mutate, "run", lambda plan, *, jobs, **_: asked.append(jobs) or 0)

    for flags in ([], ["--jobs", "3"]):
        monkeypatch.setattr(sys, "argv", ["mutate.py", str(path), *flags])
        assert mutate.main() == 0

    assert asked == [1, 3]


def test_a_file_with_an_empty_mutant_list_runs_only_the_control(capsys):
    assert _run(FakeRepo(), _plan(), jobs=4) == 0
    assert "0 caught, 0 survived" in capsys.readouterr().out


def test_a_mutant_can_name_its_own_tests_and_the_control_runs_them_all():
    repo = FakeRepo()
    plan = mutate.Plan(
        tests=["t.py"],
        mutants=[mutate.Mutant("flip", "src/a.py", "x > 1", "x < 1", tests=["u.py"])],
    )

    _run(repo, plan)

    assert [tests for _, tests in repo.runs] == [("t.py", "u.py"), ("u.py",)]


@pytest.mark.parametrize(
    ("repo", "plan", "problem"),
    [
        (FakeRepo(control_passes=False), _plan(("flip", "x > 1", "x < 1")), "control"),
        (FakeRepo(imports_copy=False), _plan(("flip", "x > 1", "x < 1")), "import"),
        # A typo in the last mutant is found before any test runs
        (FakeRepo(), _plan(("flip", "x > 1", "x < 1"), ("typo", "x > 2", "x")), "typo"),
        (
            FakeRepo(),
            mutate.Plan(tests=["t.py"], mutants=[mutate.Mutant("gone", "src/b.py", "a", "b")]),
            "src/b.py",
        ),
    ],
)
def test_a_setup_problem_exits_2_and_says_what(repo, plan, problem, capsys):
    code = _run(repo, plan)

    out = capsys.readouterr().out
    assert code == 2
    assert out.startswith("setup:") and problem in out
    if problem != "control":
        assert repo.runs == []  # nothing ran on a setup that cannot work


def test_a_copy_that_fails_is_a_setup_error(capsys):
    def broken_copy(dest: Path, *, worktree: bool) -> None:
        raise subprocess.CalledProcessError(128, ["git", "archive", "HEAD"])

    code = mutate.run(_plan(("flip", "x > 1", "x < 1")), worktree=False, copy_repo=broken_copy)

    assert code == 2
    assert "setup:" in capsys.readouterr().out


def test_a_test_run_that_hangs_times_out_and_counts_as_caught(tmp_path: Path):
    (tmp_path / "test_hang.py").write_text(
        "import time\n\ndef test_hang():\n    time.sleep(30)\n", encoding="utf-8"
    )

    outcome = mutate._run_tests(tmp_path, dict(os.environ), ["test_hang.py"], timeout=1.0)

    assert outcome == mutate.Outcome(passed=False, detail="timed out after 1s")


def test_the_first_failing_test_is_read_from_pytest_output():
    out = "..F.\n= short test summary info =\nFAILED t.py::test_a - assert 1\nFAILED t.py::b\n"

    assert mutate.first_failure(out) == "FAILED t.py::test_a - assert 1"
    assert mutate.first_failure("1 passed\n") == ""
