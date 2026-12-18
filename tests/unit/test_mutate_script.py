"""scripts/mutate.py: the mutation runner the code-review skill uses.

The end-to-end path (copying the repo and running pytest per mutant) is exercised by using
it in review; these tests pin the parts that must be exact: a mutant applies to exactly one
place, and a mutants file is checked before anything runs.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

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
