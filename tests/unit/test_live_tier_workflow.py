"""The Live Tier workflow (#87): `scripts/live_tier.py`, which its steps run, and what the YAML
promises. The seams are the script's steps, with stand-ins for `gh` and `lattice-rag` on PATH, and
the parsed workflow file.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import msgspec
import pytest
import yaml

from lattice_rag.api.dtos import BaselineComparison, EvalCompletion, EvalRunResponse
from lattice_rag.eval.access import ReplayMode
from lattice_rag.eval_command import DEFAULT_TOKEN_CAP
from lattice_rag.token_usage import TokenUsage
from tests.unit.test_publish_recording import work  # noqa: F401  (a fixture)

ROOT = Path(__file__).resolve().parents[2]
WORKING = Path("live_tier/eval_recording.jsonl")
RUN = {
    "path": ".github/workflows/live-tier.yml",
    "event": "workflow_dispatch",
    "head_repository": {"full_name": "me/repo"},
}


class Job:
    """A runner's workspace: a checkout, the step environment, and commands that log their calls."""

    def __init__(self, folder: Path, patch: pytest.MonkeyPatch) -> None:
        self.folder = folder
        self.patch = patch
        self.bin = folder / "bin"
        self.bin.mkdir()
        self.log = folder / "calls"
        self.log.touch()
        self.output = folder / "output"
        self.summary_file = folder / "summary.md"
        patch.chdir(folder)
        patch.setenv("PATH", f"{self.bin}{os.pathsep}{os.environ['PATH']}")
        patch.setenv("GITHUB_OUTPUT", str(self.output))
        patch.setenv("GITHUB_STEP_SUMMARY", str(self.summary_file))
        patch.setenv("GITHUB_REPOSITORY", "me/repo")
        patch.setenv("GITHUB_RUN_ATTEMPT", "1")
        patch.setenv("GITHUB_RUN_ID", "555")
        patch.setenv("GITHUB_REF_NAME", "main")
        self.command("gh", "exit 9")
        self.command("lattice-rag", "exit 9")
        self.baseline({"version": "2.0.0"})

    def command(self, name: str, script: str) -> None:
        stub = self.bin / name
        stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "{name}" "$@" >> "{self.log}"\n{script}\n')
        stub.chmod(0o755)

    def baseline(self, changes: dict[str, Any]) -> None:
        committed = json.loads((ROOT / "tests" / "unit" / "baseline_v2.json").read_text())
        (self.folder / "eval_baseline.json").write_text(json.dumps({**committed, **changes}))

    def earlier_run(self, holds: str = "resumed\n", **changes: Any) -> None:
        """A run that `gh` knows, whose recording artifact holds ``holds``."""
        (self.folder / "run.json").write_text(json.dumps({**RUN, **changes}))
        (self.folder / "held").write_text(holds)
        self.command(
            "gh",
            f'if [ "$1" = api ]; then cat "{self.folder}/run.json"; exit; fi\n'
            'while [ $# -gt 0 ]; do [ "$1" = --dir ] && dir="$2"; shift; done\n'
            f'mkdir -p "$dir" && cp "{self.folder}/held" "$dir/eval_recording.jsonl"',
        )

    def run(self, step: str, **env: str) -> int:
        from live_tier import main

        for name, value in env.items():
            self.patch.setenv(name, value)
        try:
            main([step])
        except SystemExit as e:
            if isinstance(e.code, str):
                print(e.code)
                return 1
            return e.code or 0
        return 0

    @property
    def calls(self) -> list[str]:
        return self.log.read_text().splitlines()


@pytest.fixture
def job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Job]:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    for name in ("RESUME_RUN", "REPLAY", "QUERIES", "SLICES", "TOKEN_CAP"):
        monkeypatch.delenv(name, raising=False)
    handlers = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    yield Job(tmp_path, monkeypatch)
    for number, handler in handlers.items():
        signal.signal(number, handler)


# --- prepare: which recording the run works on ---


def test_without_any_recording_the_run_starts_a_new_one(job):
    """A version 2 baseline has no recording to fetch."""
    assert job.run("prepare", RESUME_RUN="") == 0

    assert not WORKING.exists()
    assert job.calls == []
    assert job.output.read_text() == "source=none: a new recording\n"


def test_naming_a_run_continues_its_recording(job):
    job.earlier_run()

    assert job.run("prepare", RESUME_RUN=" 123 ") == 0

    assert WORKING.read_text() == "resumed\n"
    assert "repos/me/repo/actions/runs/123" in job.calls
    assert "live-tier-recording" in job.calls
    assert job.output.read_text() == "source=run 123\n"


@pytest.mark.parametrize("name", ["1; id", "../7", "--help", "$(id)", "0", "٣", "1\nsource=x"])
def test_a_run_id_that_is_no_number_is_refused_before_it_is_used(job, capsys, name):
    job.earlier_run()

    assert job.run("prepare", RESUME_RUN=name) == 1

    assert job.calls == []
    assert "::error" in capsys.readouterr().out


@pytest.mark.parametrize(
    "changes",
    [
        {"path": ".github/workflows/eval-gate.yml"},
        {"event": "pull_request"},
        {"head_repository": {"full_name": "someone/fork"}},
        {"head_repository": None},
    ],
)
def test_only_a_dispatched_live_tier_run_of_this_repository_can_be_resumed(job, capsys, changes):
    """A pull request from a fork can upload an artifact of any name from its own workflow."""
    job.earlier_run(**changes)

    assert job.run("prepare", RESUME_RUN="123") == 1

    assert "download" not in job.calls
    assert "not a dispatched Live Tier run" in capsys.readouterr().out


def test_a_run_whose_recording_cannot_be_downloaded_stops_the_job(job, capsys):
    job.command("gh", f"if [ \"$1\" = api ]; then echo '{json.dumps(RUN)}'; else exit 1; fi")

    assert job.run("prepare", RESUME_RUN="123") == 1

    assert not WORKING.exists()
    assert "run 123" in capsys.readouterr().out


def test_a_refresh_ignores_every_recording_and_cannot_resume_one(job, capsys):
    job.earlier_run()

    assert job.run("prepare", REPLAY="refresh") == 0
    assert not WORKING.exists()

    assert job.run("prepare", REPLAY="refresh", RESUME_RUN="123") == 1
    assert "refresh" in capsys.readouterr().out


def test_running_a_job_again_is_refused_because_it_would_pay_again(job, capsys):
    """The earlier attempt's artifact holds what it paid for: a new dispatch resumes it."""
    assert job.run("prepare", GITHUB_RUN_ATTEMPT="2") == 1

    said = capsys.readouterr().out
    assert "resume_run=555 if this run uploaded a recording" in said


@pytest.fixture
def published(job, small_gold_sets, work) -> None:  # noqa: F811
    """Make the checkout's baseline one whose recording is published."""
    assert work.publish().exit_code == 0
    shutil.copyfile(work.baseline, "eval_baseline.json")


def test_the_baselines_published_recording_is_fetched_and_verified(job, published):
    job.command("lattice-rag", 'echo fetched > "$3"')

    assert job.run("prepare") == 0

    assert job.calls == ["lattice-rag", "fetch-recording", "--output", str(WORKING)]
    assert WORKING.read_text() == "fetched\n"
    assert "eval-baseline-3.0.0" in job.output.read_text()


def test_a_refresh_leaves_the_published_recording_alone(job, published):
    """Replaying it would make the new draws the refresh is for impossible."""
    assert job.run("prepare", REPLAY="refresh") == 0

    assert job.calls == []
    assert not WORKING.exists()
    assert "source=none: a refresh" in job.output.read_text()


def test_a_published_recording_that_fails_its_check_stops_the_job(job, published, capsys):
    job.command("lattice-rag", "exit 1")

    assert job.run("prepare") == 1

    assert "::error" in capsys.readouterr().out


# --- eval: the inputs become options, and the exit code is kept ---

FIXED = [
    "lattice-rag",
    "eval",
    "--dataset=eval_dataset.json",
    "--baseline=eval_baseline.json",
    f"--recording={WORKING}",
    "--output=live_tier_report.json",
]


def test_empty_inputs_leave_every_option_at_its_default(job):
    job.command("lattice-rag", "exit 0")

    assert job.run("eval", REPLAY="", TOKEN_CAP="", QUERIES="", SLICES=" ") == 0

    assert job.calls == FIXED
    assert "exit_code=0" in job.output.read_text()


def test_the_inputs_become_options_and_cannot_add_others(job):
    job.command("lattice-rag", "exit 0")

    inputs = {"REPLAY": "only", "TOKEN_CAP": "5000", "SLICES": "factoid"}
    job.run("eval", QUERIES="eval_01, eval_02 --token-cap;$(id)", **inputs)

    assert job.calls == [
        *FIXED,
        "--replay=only",
        "--token-cap=5000",
        "--query=eval_01",
        "--query=eval_02",
        "--query=--token-cap;$(id)",
        "--slice=factoid",
    ]


def test_a_token_cap_that_is_no_number_is_left_for_the_command_to_refuse(job):
    job.command("lattice-rag", "exit 0")

    job.run("eval", TOKEN_CAP="250,500")

    assert job.calls == [*FIXED, "--token-cap=250,500"]


@pytest.mark.parametrize("code", [1, 3, 4])
def test_the_job_ends_with_the_evals_exit_code(job, capsys, code):
    job.command("lattice-rag", f"echo oops >&2; exit {code}")

    assert job.run("eval") == code

    assert f"exit_code={code}\n" in job.output.read_text()
    shown = capsys.readouterr()
    assert "oops" in shown.err
    assert "::error" not in shown.out


def test_a_missing_secret_is_an_error_on_the_runs_page_when_the_run_needs_it(job, capsys):
    """The real command, with nothing recorded: it refuses before it loads a model."""
    src = ROOT / "src"
    code = f"import sys; sys.path.insert(0, '{src}'); from lattice_rag.cli import main; main()"
    job.command("lattice-rag", f'exec "{sys.executable}" -c "{code}" "$@"')
    # As GitHub passes a secret that is not set
    secrets = dict.fromkeys(["TYPESAFE_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"], "")

    assert job.run("eval", **secrets) == 2

    [annotation] = [x for x in capsys.readouterr().out.splitlines() if x.startswith("::error")]
    assert "TYPESAFE_API_KEY" in annotation
    assert "repository secret" in annotation


# --- summary: what happened, on which CPU, and what it cost ---


def report(**changes: Any) -> EvalRunResponse:
    fields: dict[str, Any] = {
        "total_queries": 1,
        "passed_gate": True,
        "regression_delta": 0.0,
        "pinned_model": "gemini:some-model",
        "kernel_class": "avx2",
        "total_usage": TokenUsage(prompt=1000, completion=234, total=1234),
        "saved_usage": TokenUsage(prompt=60000, completion=5678, total=65678),
    }
    return EvalRunResponse(**{**fields, **changes})


INCOMPLETE = {"completion": EvalCompletion.TOKEN_CAP, "not_reached": ["q2"], "passed_gate": None}
UNCOVERED = {"comparison": BaselineComparison.UNKNOWN_KERNEL_CLASS, "passed_gate": None}


@pytest.mark.parametrize(
    ("code", "outcome", "changes", "heading"),
    [
        ("0", "success", {}, "Passed"),
        ("0", "success", {"partial": True, "passed_gate": None}, "Partial run finished"),
        ("1", "failure", {"passed_gate": False}, "Gate failed"),
        ("3", "failure", INCOMPLETE, "Incomplete: token cap"),
        ("3", "failure", UNCOVERED, "No verdict: the baseline does not cover this CPU's"),
        ("2", "failure", None, "Refused"),
        ("4", "failure", None, "Crashed"),
        # Python's own code for an error, which would read as a failed gate
        ("1", "failure", None, "Crashed"),
        ("", "cancelled", None, "Cancelled"),
        ("", "failure", None, "Stopped before it finished"),
        ("", "skipped", None, "Not started"),
    ],
)
def test_the_summary_leads_with_what_happened(job, code, outcome, changes, heading):
    if changes is not None:
        Path("live_tier_report.json").write_bytes(msgspec.json.encode(report(**changes)))

    assert job.run("summary", EXIT_CODE=code, EVAL_OUTCOME=outcome, SOURCE="run 1") == 0

    text = job.summary_file.read_text()
    assert text.splitlines()[0].startswith(f"# Live Tier: {heading}")
    assert "**Kernel Class**: " in text
    assert "**Started from**: run 1" in text


def test_the_summary_shows_tokens_and_the_whole_report(job):
    Path("live_tier_report.json").write_bytes(msgspec.json.encode(report()))

    job.run("summary", EXIT_CODE="0", EVAL_OUTCOME="success")

    text = job.summary_file.read_text()
    assert "**Tokens spent**: 1,234" in text
    assert "**Tokens saved** by replay: 65,678" in text
    assert "Evaluation Gate Audit Report" in text


@pytest.mark.parametrize(
    ("flags", "named"), [("avx2 avx512_vnni", "avx512_vnni"), ("sse", "unknown")]
)
def test_the_summary_names_the_runners_kernel_class(job, monkeypatch, flags, named):
    import live_tier

    Path("cpuinfo").write_text(f"model name\t: Some CPU 9V74\nflags\t: {flags}\n")
    monkeypatch.setattr(live_tier, "CPUINFO", Path("cpuinfo"))
    monkeypatch.setattr("platform.machine", lambda: "x86_64")

    job.run("summary", EXIT_CODE="", EVAL_OUTCOME="cancelled")

    assert f"**Kernel Class**: {named} (Some CPU 9V74)" in job.summary_file.read_text()


@pytest.mark.parametrize(
    ("recorded", "changes", "told"),
    [(True, INCOMPLETE, True), (True, {}, False), (False, INCOMPLETE, False)],
)
def test_the_summary_says_how_to_continue_an_unfinished_run(job, recorded, changes, told):
    Path("live_tier_report.json").write_bytes(msgspec.json.encode(report(**changes)))
    WORKING.parent.mkdir()
    if recorded:
        WORKING.write_text("{}\n")

    env = {"GITHUB_REF_NAME": "a;b", "EXIT_CODE": "3" if changes else "0"}
    job.run("summary", EVAL_OUTCOME="failure", **env)

    command = "gh workflow run live-tier.yml --ref 'a;b' -f resume_run=555"
    assert (command in job.summary_file.read_text()) is told


# --- the workflow file ---

INPUTS = {
    "token_cap",
    "queries",
    "slices",
    "replay",
    "resume_run",
    "guardrail_skip_rerank_score",
    "publish",
}


@pytest.fixture(scope="module")
def workflow() -> dict[Any, Any]:
    text = (ROOT / ".github/workflows/live-tier.yml").read_text(encoding="utf-8")
    parsed: dict[Any, Any] = yaml.safe_load(text)
    return parsed


def steps_of(workflow: dict[Any, Any], job: str) -> dict[str, dict[str, Any]]:
    return {step["name"]: step for step in workflow["jobs"][job]["steps"]}


def test_it_only_runs_when_a_person_starts_it_and_one_at_a_time(workflow):
    triggers = workflow[True]  # YAML 1.1 reads the key `on` as true

    assert set(triggers) == {"workflow_dispatch"}
    assert set(triggers["workflow_dispatch"]["inputs"]) == INPUTS
    shared = {"group": "live-tier", "queue": "max", "cancel-in-progress": False}
    assert workflow["concurrency"] == shared


def test_the_offered_replay_modes_and_token_cap_are_the_commands_own(workflow):
    inputs = workflow[True]["workflow_dispatch"]["inputs"]

    assert set(inputs["replay"]["options"]) == set(ReplayMode)
    assert inputs["replay"]["default"] == ReplayMode.AUTO
    assert inputs["token_cap"]["default"] == str(DEFAULT_TOKEN_CAP)


def test_only_the_publish_job_can_write_and_only_when_asked(workflow):
    jobs = workflow["jobs"]

    assert set(jobs) == {"live-tier", "publish-recording"}
    assert jobs["publish-recording"]["if"] == "${{ inputs.publish }}"
    assert jobs["live-tier"]["if"] == "${{ !inputs.publish }}"
    assert workflow["permissions"] == {}
    assert jobs["live-tier"]["permissions"] == {"contents": "read", "actions": "read"}
    assert jobs["publish-recording"]["permissions"] == {"contents": "write", "actions": "read"}


@pytest.mark.parametrize("job_name", ["live-tier", "publish-recording"])
def test_actions_are_pinned_and_no_expression_reaches_a_shell(workflow, job_name):
    for step in workflow["jobs"][job_name]["steps"]:
        assert "${{" not in step.get("run", ""), step["name"]
        if "uses" in step:
            assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", step["uses"]), step["uses"]
        if step.get("uses", "").startswith("actions/checkout@"):
            # Otherwise the job's token stays in .git, where every later step can read it
            assert step["with"]["persist-credentials"] is False


SECRETS = {
    "TYPESAFE_API_KEY",
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "CLOUDFLARE_API_TOKEN",
    "CLOUDFLARE_ACCOUNT_ID",
}


@pytest.mark.parametrize(
    ("job_name", "step_name", "env"),
    [
        ("live-tier", "Choose the Eval Recording", {"RESUME_RUN": "inputs.resume_run"}),
        (
            "live-tier",
            "Run the Live Tier",
            {
                "TOKEN_CAP": "inputs.token_cap",
                "QUERIES": "inputs.queries",
                "SLICES": "inputs.slices",
                "REPLAY": "inputs.replay",
                "GUARDRAIL_SKIP_RERANK_SCORE": "inputs.guardrail_skip_rerank_score",
                **{name: f"secrets.{name}" for name in SECRETS},
            },
        ),
        (
            "live-tier",
            "Write the Job Summary",
            {
                "EXIT_CODE": "steps.eval.outputs.exit_code",
                "EVAL_OUTCOME": "steps.eval.outcome",
                "SOURCE": "steps.recording.outputs.source",
            },
        ),
        # Any key it is not given, it cannot find in what it is about to make public
        ("publish-recording", "Publish It", {name: f"secrets.{name}" for name in SECRETS}),
    ],
)
def test_each_step_gets_the_inputs_and_secrets_it_reads(workflow, job_name, step_name, env):
    """One that is missing here is only an empty default there, without an error."""
    given = steps_of(workflow, job_name)[step_name]["env"]

    assert {name: given.get(name) for name in env} == {
        name: f"${{{{ {source} }}}}" for name, source in env.items()
    }


def test_what_is_published_is_the_recording_that_was_chosen(workflow):
    publish = steps_of(workflow, "publish-recording")["Publish It"]["run"]

    assert publish == f"lattice-rag publish-recording --recording {WORKING}"


def test_what_a_run_paid_for_is_uploaded_however_it_ended(workflow):
    steps = steps_of(workflow, "live-tier")
    uploads = {
        step["with"]["name"]: step
        for step in steps.values()
        if step.get("uses", "").startswith("actions/upload-artifact@")
    }

    assert {name: step["with"]["path"] for name, step in uploads.items()} == {
        "live-tier-recording": str(WORKING),
        "live-tier-report": "live_tier_report.json",
    }
    for step in [*uploads.values(), steps["Write the Job Summary"]]:
        assert step["if"] == "${{ always() }}"
    # The eval stops first, which leaves the job time to upload
    limit = steps["Run the Live Tier"]["timeout-minutes"]
    assert limit < workflow["jobs"]["live-tier"]["timeout-minutes"]


@pytest.mark.parametrize(
    ("sent", "at_start"),
    [
        (signal.SIGINT, signal.SIG_DFL),
        # As a shell starts a background job; Python then has no handler of its own
        (signal.SIGINT, signal.SIG_IGN),
        # What the runner sends when SIGINT has not ended the step
        (signal.SIGTERM, signal.SIG_DFL),
    ],
)
def test_a_cancelled_eval_has_stopped_before_the_upload_can_start(workflow, job, sent, at_start):
    """The runner signals only the step's own process, a bash, and goes on once that has ended.
    An eval that outlived it would pay for calls the uploaded recording lacks."""
    job.command("python", f'exec "{sys.executable}" "$@"')
    job.command("lattice-rag", "echo $$ >&2; exec sleep 60")
    (job.folder / "scripts").symlink_to(ROOT / "scripts")
    (job.folder / "step.sh").write_text(steps_of(workflow, "live-tier")["Run the Live Tier"]["run"])
    step = subprocess.Popen(
        ["bash", "-e", "step.sh"],
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=lambda: signal.signal(signal.SIGINT, at_start),
    )
    assert step.stderr is not None
    # Passed on by the step, so it is past starting the eval
    eval_pid = int(step.stderr.readline())
    try:
        step.send_signal(sent)
        assert step.wait(timeout=7) != 0

        with pytest.raises(ProcessLookupError):
            os.kill(eval_pid, 0)
    finally:
        step.kill()
        step.stderr.close()
        with contextlib.suppress(ProcessLookupError):
            os.kill(eval_pid, signal.SIGKILL)
