"""The PR gate's Prompt Drift steps (#84), read from the workflow and run with a fake ``gh``."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def job() -> dict[str, Any]:
    text = (ROOT / ".github" / "workflows" / "eval-gate.yml").read_text(encoding="utf-8")
    return yaml.safe_load(text)["jobs"]["hermetic-tier"]


def step(job: dict[str, Any], name: str) -> dict[str, Any]:
    return next(s for s in job["steps"] if s["name"] == name)


def test_the_job_works_for_a_fork(job):
    """No secret, and nothing to write with."""
    assert "secrets." not in str(job)
    assert set(job["permissions"].values()) == {"read"}


def test_the_model_cache_follows_gliners_pinned_revision(job):
    key = step(job, "Cache Embedding, Reranker & GLiNER Models")["with"]["key"]

    assert "'src/lattice_rag/storage/extract.py'" in key


def test_only_the_drift_command_itself_can_fail_the_job(job):
    names = [s["name"] for s in job["steps"]]
    added = job["steps"][names.index("Load GLiNER") :]

    strict = [s["name"] for s in added if not s.get("continue-on-error")]
    assert strict == ["Show Prompt Drift"]


def test_no_step_that_uses_the_network_can_stall_the_job(job):
    assert all(
        step(job, name)["timeout-minutes"] <= 5
        for name in ("Load GLiNER", "Fetch main's Prompt Drift", "Upload Prompt Drift")
    )


@pytest.mark.parametrize(("has_result", "downloaded"), [("22 33", "22"), ("33", "33"), ("", None)])
def test_mains_newest_result_for_this_kernel_class_is_fetched(
    job, tmp_path, has_result, downloaded
):
    gh = tmp_path / "gh"
    gh.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$2" = list ]; then\n'
        '  [[ "$*" == *"--branch main --event push"* ]] && printf "11\\n22\\n33\\n"\n'
        'elif [[ " $HAS_RESULT " == *" $3 "* && "$*" == *"--name prompt-drift-avx2 "* ]]; then\n'
        '  mkdir -p main-drift && echo "$3" > main-drift/drift.json\n'
        "else exit 1; fi\n"
    )
    gh.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "HAS_RESULT": has_result}
    script = step(job, "Fetch main's Prompt Drift")["run"]

    subprocess.run(
        ["bash", "-e", "-c", script], cwd=tmp_path, env=env | {"KERNEL_CLASS": "avx2"}, check=True
    )

    found = tmp_path / "main-drift" / "drift.json"
    assert (found.read_text().strip() if found.exists() else None) == downloaded
