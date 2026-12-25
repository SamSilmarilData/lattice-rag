"""Prompt Drift as a PR shows it: a Markdown summary, with the drift that ``main`` already has
told apart from the PR's own (#84)."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import msgspec

from lattice_rag.eval.drift import DriftReport, DriftStatus, QueryDrift, drift_notes

_YES: Final = "yes"
_OPEN: Final = "unresolved there too"


def read_main_report(path: Path, kernel_class: str | None) -> DriftReport | None:
    """The report that a run on ``main`` wrote to ``path``; ``None`` when there is none to
    compare with on ``kernel_class``."""
    try:
        report = msgspec.json.decode(path.read_bytes(), type=DriftReport)
    except (OSError, msgspec.DecodeError, UnicodeDecodeError):
        return None
    usable = report.unknown is None and report.kernel_class == kernel_class
    return report if usable else None


def _on_main(report: DriftReport, main: DriftReport) -> dict[str, str]:
    """How the affected queries for which ``main`` sends the same stand there, by id. ``_YES``:
    this change is not what affected it. ``_OPEN``: both lack the same decision, and only that
    is known, because this change may use Jev's answer in another way."""
    there = {q.query_id: q.requests for q in main.affected}
    undecided = {m.query_id for m in report.missing}
    return {
        q.query_id: _OPEN if q.query_id in undecided else _YES
        for q in report.affected
        if q.requests is not None and there.get(q.query_id) == q.requests
    }


def summary(
    report: DriftReport, *, main: DriftReport | None, compared: bool, run_id: str | None
) -> str:
    """The report in Markdown. ``compared`` says that ``main``'s report was asked for, ``main``
    is ``None`` when there is none. ``run_id`` is the GitHub Actions run, whose artifact holds
    this report's ``--output``."""
    head = f"## Prompt Drift\n\nKernel Class `{report.kernel_class}`"
    if report.unknown is not None:
        return (
            f"{head}. **Unknown**, because {report.unknown}.\n\n"
            "Any query may be affected. Preview a full Live Tier run, without calls:\n\n"
            f"{_code('lattice-rag eval --plan')}\n"
        )
    affected = report.affected
    on_main = _on_main(report, main) if main else {}
    inherited = [q for q, how in on_main.items() if how == _YES]
    undecided = len(on_main) - len(inherited)
    counts = ", ".join(f"{len(report.with_status(s))} {s}" for s in DriftStatus)
    total = len(report.queries)
    parts = [f"{head}. **{len(affected)} of {total} generated queries affected** ({counts})."]
    if affected and main:
        at = f" (at `{main.commit[:7]}`)" if main.commit else ""
        parts.append(
            f"{len(inherited)} already on `main`{at}, {len(affected) - len(on_main)} from this "
            "change or from commits merged since."
        )
        if undecided:
            parts.append(
                f"{undecided} unresolved on `main` too: until the missing decisions are filled in, "
                "what this change does to them is unknown."
            )
    elif affected and compared:
        parts.append(
            "Some of these may already be on `main`: it has no result for this Kernel Class to "
            "compare with."
        )
    if affected:
        parts.append(_table(affected, on_main if main else None))
        parts.append("\n".join(f"- {note}" for note in drift_notes(report)))
    parts.append(_next(report, [q for q in affected if q.query_id not in inherited], run_id))
    return "\n\n".join(parts) + "\n"


def _table(affected: list[QueryDrift], on_main: dict[str, str] | None) -> str:
    header = ["Query", "Slice", "Route", "Status", "Tokens"]
    rows = [
        [q.query_id, str(q.slice), q.route or "-", str(q.status), f"~{q.tokens:,}"]
        for q in affected
    ]
    if on_main is not None:
        header.append("Already on `main`")
        for row in rows:
            row.append(on_main.get(row[0], ""))
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def _next(report: DriftReport, own: list[QueryDrift], run_id: str | None) -> str:
    """The command to run next about the queries this change affects."""
    if not report.affected:
        return (
            "**Next:** nothing, every recorded answer still applies. Changes to the judge or to "
            "scoring do not show here."
        )
    if not own:
        return "**Next:** nothing for this change."
    ids = {q.query_id for q in own}
    if any(m.query_id in ids for m in report.missing):
        artifact = f"prompt-drift-{report.kernel_class}"
        run = run_id or "<run id>"
        return (
            "**Next:** ask Jev the missing decisions, on any CPU (needs `TYPESAFE_API_KEY`), and "
            "commit the Decision Ledger. For a fork's PR, run it from your own checkout and never "
            "from the fork's code (docs/production-readiness.md, section 6):\n\n"
            + _code(
                f"gh run download {run} --name {artifact} --dir drift/{run}\n"
                f"lattice-rag fill-ledger drift/{run}/drift.json"
            )
        )
    if all(q.failed or q.no_entry for q in own):
        return "**Next:** see the notes above."
    return (
        "**Next:** judge this change. Unchanged queries replay for free, and only a run of all of "
        "them gives a verdict. This previews the run; leave out `--plan` to make it:\n\n"
        + _code(
            "lattice-rag fetch-recording --output eval_recording.jsonl\nlattice-rag eval --plan"
        )
    )


def _code(commands: str) -> str:
    return f"```bash\n{commands}\n```"
