"""The steps of the Live Tier workflow that are more than one command (#87).

    python scripts/live_tier.py prepare   # put the Eval Recording to work on in place
    python scripts/live_tier.py eval      # run `lattice-rag eval` on it with the inputs
    python scripts/live_tier.py summary   # write the job summary

Everything comes from the environment `.github/workflows/live-tier.yml` sets: the workflow's
inputs are untrusted text, so they are never part of a shell command. Commands are run from
argument lists, and an input that is an option's value is joined to it (``--query=<text>``), so
it cannot become an option of its own.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    from lattice_rag.api.dtos import EvalRunResponse

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ".github/workflows/live-tier.yml"
BASELINE = Path("eval_baseline.json")
# The one recording the run reads and adds to, and the artifact it is uploaded as
WORKING = Path("live_tier/eval_recording.jsonl")
RECORDING_ARTIFACT = "live-tier-recording"
REPORT = Path("live_tier_report.json")
CPUINFO = Path("/proc/cpuinfo")


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def _annotate(title: str, message: str) -> None:
    """Show ``message`` as an error on the run's page."""
    escaped = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"::error title={title}::{escaped}", flush=True)


def _refuse(message: str) -> NoReturn:
    _annotate("Live Tier not started", message)
    sys.exit(1)


def _set_output(name: str, value: str) -> None:
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as f:
        f.write(f"{name}={value}\n")


def prepare() -> None:
    """Put the recording the run continues at ``WORKING``: that of the run it resumes, else the
    baseline's published one. A refresh gets none."""
    if _env("GITHUB_RUN_ATTEMPT") not in ("", "1"):
        _refuse(
            "Do not re-run a Live Tier run: it would start without what the first attempt recorded. "
            "Dispatch it again with the same inputs, and with "
            f"resume_run={_env('GITHUB_RUN_ID')} if this run uploaded a recording."
        )
    resumed, refresh = _env("RESUME_RUN"), _env("REPLAY") == "refresh"
    if resumed and refresh:
        _refuse(
            "replay=refresh ignores recorded calls, so it cannot resume a run. To continue an "
            "interrupted refresh, resume it with replay=auto."
        )
    WORKING.parent.mkdir(exist_ok=True)
    if refresh:
        source = "none: a refresh ignores what is recorded"
    elif resumed:
        _download_recording_of(resumed)
        source = f"run {resumed}"
    elif tag := _published_tag():
        fetch = ["lattice-rag", "fetch-recording", "--output", str(WORKING)]
        if subprocess.run(fetch).returncode != 0:
            _refuse(f"The baseline's recording, {tag}, could not be fetched and verified.")
        source = f"the baseline's published recording, {tag}"
    else:
        source = "none: a new recording"
    _set_output("source", source)
    print(f"Eval Recording to start from: {source}")


def _download_recording_of(run: str) -> None:
    if not re.fullmatch(r"[1-9][0-9]{0,19}", run):
        _refuse("resume_run must be the number of a Live Tier run, as in its URL.")
    repository = _env("GITHUB_REPOSITORY")
    asked = subprocess.run(
        ["gh", "api", f"repos/{repository}/actions/runs/{run}"], stdout=subprocess.PIPE, text=True
    )
    if asked.returncode != 0:
        _refuse(f"There is no run {run} in {repository}, or GitHub could not be asked.")
    found = json.loads(asked.stdout)
    # A fork's pull request can upload an artifact of this name from a workflow it changed
    ours = (
        found["path"].split("@")[0] == WORKFLOW
        and found["event"] == "workflow_dispatch"
        and (found["head_repository"] or {}).get("full_name") == repository
    )
    if not ours:
        _refuse(f"Run {run} is not a dispatched Live Tier run of {repository}.")
    with tempfile.TemporaryDirectory() as folder:
        artifact = ["--name", RECORDING_ARTIFACT, "--dir", folder]
        download = ["gh", "run", "download", run, "--repo", repository, *artifact]
        held = Path(folder) / WORKING.name
        if subprocess.run(download).returncode != 0 or not held.is_file():
            _refuse(
                f"The recording of run {run} could not be downloaded: it recorded nothing, or its "
                "artifact has expired."
            )
        shutil.copyfile(held, WORKING)


def _published_tag() -> str | None:
    """The release that holds the baseline's recording; None when it names none."""
    from lattice_rag.eval import gate

    sampled = gate.load_baseline(BASELINE).sampled
    published = sampled.recording.published if sampled is not None else None
    return published.tag if published is not None else None


def run_eval() -> None:
    """Run ``lattice-rag eval`` with the workflow's inputs and exit with its code."""
    options = [
        "--dataset=eval_dataset.json",
        f"--baseline={BASELINE}",
        f"--recording={WORKING}",
        f"--output={REPORT}",
        *([f"--replay={mode}"] if (mode := _env("REPLAY")) else []),
        *([f"--token-cap={cap}"] if (cap := _env("TOKEN_CAP")) else []),
        *(f"--query={query}" for query in _words("QUERIES")),
        *(f"--slice={name}" for name in _words("SLICES")),
    ]
    # A cancel or the time limit: the runner sends SIGINT, then SIGTERM, to this process only. Set
    # here because Python handles no SIGTERM, nor a SIGINT that was ignored when it started
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, signal.default_int_handler)
    said = []
    with subprocess.Popen(
        ["lattice-rag", "eval", *options], stderr=subprocess.PIPE, text=True
    ) as command:
        assert command.stderr is not None
        try:
            for line in command.stderr:
                sys.stderr.write(line)
                sys.stderr.flush()
                said.append(line)
        except KeyboardInterrupt:
            # An eval left running would pay for calls that the uploaded recording lacks
            command.terminate()
            command.wait()
            raise
    code = command.returncode
    _set_output("exit_code", str(code))
    if code == 2:
        # Click's last words: the reason, such as the repository secret this run needs
        _annotate("Live Tier refused", "".join(said).rpartition("Error: ")[2].strip())
    sys.exit(code)


def _words(name: str) -> list[str]:
    """The values of an input that takes several, separated by commas or spaces."""
    return _env(name).replace(",", " ").split()


def summarize() -> None:
    """Write the job summary: the outcome, the CPU, the tokens, and the report if there is one."""
    from lattice_rag.api.dtos import EvalCompletion
    from lattice_rag.eval.hermetic import detect_kernel_class
    from lattice_rag.eval.measurement import read_reports
    from lattice_rag.eval.runner import EvalRunner

    # The workflow draws one Sample, so there is one report
    report = read_reports(REPORT)[0] if REPORT.exists() else None
    cpuinfo = CPUINFO.read_text(encoding="utf-8") if CPUINFO.exists() else ""
    cpu = re.search(r"^model name\s*: (.+)$", cpuinfo, re.MULTILINE)
    lines = [
        f"# Live Tier: {_outcome(report)}",
        "",
        f"- **Kernel Class**: {detect_kernel_class(cpu_flags=cpuinfo) or 'unknown'} "
        f"({cpu[1] if cpu else 'unnamed CPU'})",
        f"- **Started from**: {_env('SOURCE') or 'nothing: no recording was chosen'}",
    ]
    if report is not None:
        spent, saved = report.total_usage, report.saved_usage
        lines += [
            f"- **Tokens spent**: {(spent and spent.total) or 0:,}",
            f"- **Tokens saved** by replay: {(saved and saved.total) or 0:,}",
        ]
    if WORKING.exists() and (report is None or report.completion != EvalCompletion.COMPLETE):
        ref = shlex.quote(_env("GITHUB_REF_NAME"))
        lines += [
            "",
            "What was recorded is kept. To continue, with this run's other inputs added:",
            "",
            f"    gh workflow run live-tier.yml --ref {ref} -f resume_run={_env('GITHUB_RUN_ID')}",
        ]
    if report is not None:
        lines += ["", EvalRunner.format_markdown_report(report)]
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _outcome(report: EvalRunResponse | None) -> str:
    """What happened, in a few words, from the eval step's exit code and outcome."""
    from lattice_rag.api.dtos import EvalCompletion
    from lattice_rag.eval.runner import INCOMPLETE_REASONS, NOT_COMPARABLE_REASONS
    from lattice_rag.eval_command import EXIT_NOT_DECIDED

    code, step = _env("EXIT_CODE"), _env("EVAL_OUTCOME")
    if step == "cancelled":
        return "Cancelled"
    if step == "skipped":
        return "Not started: an earlier step failed"
    if not code:
        return "Stopped before it finished, for instance by its time limit"
    if code == "2":
        return "Refused: the run needs something it does not have (see the error above)"
    if report is None or code not in ("0", "1", str(EXIT_NOT_DECIDED)):
        return "Crashed"
    if report.completion != EvalCompletion.COMPLETE:
        return f"Incomplete: {INCOMPLETE_REASONS[report.completion]}"
    if report.partial:
        return "Partial run finished: no gate verdict"
    if code == str(EXIT_NOT_DECIDED):
        return f"No verdict: {NOT_COMPARABLE_REASONS[report.comparison]}"
    return "Passed" if code == "0" else "Gate failed"


STEPS = {"prepare": prepare, "eval": run_eval, "summary": summarize}


def main(args: list[str]) -> None:
    if len(args) != 1 or args[0] not in STEPS:
        sys.exit(__doc__)
    STEPS[args[0]]()


if __name__ == "__main__":
    # Run this checkout's code, also from a worktree
    sys.path.insert(0, str(ROOT / "src"))
    main(sys.argv[1:])
