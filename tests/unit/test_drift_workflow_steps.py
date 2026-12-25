"""The PR gate's Prompt Drift steps (#84), read from the workflow and run with a fake ``gh``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from lattice_rag.eval.hermetic import detect_kernel_class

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


def test_drift_is_shown_and_uploaded_although_the_gate_failed(job):
    """A PR that breaks the gate is the likeliest to move prompts, and a push to main that broke
    it is still what later PRs compare with. The setup must have worked: every step up to the
    Kernel Class has GitHub's default condition, that all before it succeeded."""
    names = [s["name"] for s in job["steps"]]
    kernel, gliner = names.index("Log reranker kernel class"), names.index("Load GLiNER")
    assert all("if" not in s for s in job["steps"][: kernel + 1])
    assert job["steps"][kernel]["id"] == "kernel"

    ready = "!cancelled() && steps.kernel.outcome == 'success'"
    assert {s["name"]: s["if"] for s in job["steps"][gliner:]} == {
        "Load GLiNER": f"${{{{ {ready} }}}}",
        "Fetch main's Prompt Drift": f"${{{{ {ready} && github.event_name == 'pull_request' }}}}",
        "Show Prompt Drift": f"${{{{ {ready} }}}}",
        # A malformed ledger or baseline leaves no result to upload
        "Upload Prompt Drift": "${{ !cancelled() && steps.drift.outcome == 'success' }}",
    }
    assert step(job, "Show Prompt Drift")["id"] == "drift"


def test_a_failed_gate_still_fails_the_job(job):
    gate = [s for s in job["steps"] if "lattice-rag hermetic" in s.get("run", "")]
    canary = [s for s in job["steps"] if "pytest tests/hermetic/" in s.get("run", "")]

    assert len(gate) == len(canary) == 1
    assert not any("continue-on-error" in s or "if" in s for s in gate + canary)


def command(folder: Path, name: str, script: str) -> None:
    stub = folder / name
    stub.write_text(f"#!/bin/sh\n{script}\n")
    stub.chmod(0o755)


def run(folder: Path, script: str, **env: str) -> None:
    """Run a step as GitHub does, with the commands in ``folder`` first on PATH."""
    path = f"{folder}{os.pathsep}{os.environ['PATH']}"
    subprocess.run(
        ["bash", "-e", "-c", script], cwd=folder, env=os.environ | {"PATH": path} | env, check=True
    )


def test_the_artifact_is_named_after_the_class_that_the_commands_detect(job, tmp_path):
    """`drift --summary` prints the artifact's name from what Python detects."""
    command(tmp_path, "grep", "echo 'model name : Some CPU'")  # not every machine has /proc
    command(tmp_path, "python", f'exec "{sys.executable}" "$@"')
    output = tmp_path / "output"

    script = step(job, "Log reranker kernel class")["run"]
    run(tmp_path, script, GITHUB_OUTPUT=str(output), PYTHONPATH=str(ROOT / "src"))

    assert output.read_text() == f"class={detect_kernel_class() or 'unknown'}\n"
    kernel_class = "${{ steps.kernel.outputs.class }}"
    assert step(job, "Fetch main's Prompt Drift")["env"]["KERNEL_CLASS"] == kernel_class
    uploaded = step(job, "Upload Prompt Drift")["with"]
    assert uploaded["name"] == f"prompt-drift-{kernel_class}"
    # Else a re-run of the job could not replace its first attempt's result
    assert uploaded["overwrite"] is True


@pytest.mark.parametrize("compared", ["", "--main-result main-drift/drift.json"])
def test_drift_writes_what_is_uploaded_and_a_pr_compares_it_with_main(job, tmp_path, compared):
    command(tmp_path, "lattice-rag", 'printf "%s\\n" "$@" > calls')
    show = step(job, "Show Prompt Drift")

    run(tmp_path, show["run"], MAIN_RESULT=compared, GITHUB_STEP_SUMMARY="summary.md")

    uploaded = step(job, "Upload Prompt Drift")["with"]["path"]
    expected = ["drift", "--output", uploaded, "--summary", "summary.md", *compared.split()]
    assert (tmp_path / "calls").read_text().splitlines() == expected
    if compared:
        on_a_pr = f"${{{{ github.event_name == 'pull_request' && '{compared}' || '' }}}}"
        assert show["env"]["MAIN_RESULT"] == on_a_pr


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
