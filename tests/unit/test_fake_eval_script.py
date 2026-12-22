"""The offline eval script: its small Gold Set, and that it cannot touch the real recording."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from lattice_rag.eval.gold_set import find_problems, load_gold_set
from lattice_rag.eval_command import DEFAULT_EVAL_RECORDING

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "fake_eval.py"


def test_the_small_gold_set_is_valid_and_small(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from fake_eval import small_gold_set

    whole = load_gold_set(ROOT / "eval_dataset.json")
    small = small_gold_set(whole)

    assert find_problems(small) == []
    assert len(small.queries) == 11
    assert {q.slice for q in small.queries} == {"factoid", "chitchat"}
    assert len(small.corpus) < len(whole.corpus) / 2


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--replay", "auto"], "--recording`` is required"),
        (["--recording", DEFAULT_EVAL_RECORDING], "name another file"),
        ([f"--recording=./{DEFAULT_EVAL_RECORDING}"], "name another file"),
    ],
)
def test_it_never_writes_to_the_working_recording(tmp_path: Path, args, message):
    """Made-up answers there would later replay as real ones."""
    run = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=9,
    )

    assert run.returncode == 1
    assert message in run.stderr
    assert list(tmp_path.iterdir()) == []
