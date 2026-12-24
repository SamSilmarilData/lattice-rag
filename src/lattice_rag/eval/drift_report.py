"""Prompt Drift as a PR shows it: a Markdown summary, with the drift that ``main`` already has
told apart from the PR's own (#84)."""

from __future__ import annotations

from pathlib import Path

import msgspec

from lattice_rag.eval.drift import DriftReport, DriftStatus, QueryDrift, drift_notes


def read_main_report(path: Path, kernel_class: str | None) -> DriftReport | None:
    """The report that a run on ``main`` wrote to ``path``; ``None`` when there is none to
    compare with on ``kernel_class``."""
    try:
        report = msgspec.json.decode(path.read_bytes(), type=DriftReport)
    except (OSError, msgspec.DecodeError):
        return None
    usable = report.unknown is None and report.kernel_class == kernel_class
    return report if usable else None


def _inherited(report: DriftReport, main: DriftReport) -> set[str]:
    """The affected queries for which ``main`` sends exactly the same, so that this change is
    not what affected them. Nothing is known of what a failed one would send."""
    there = {q.query_id: q.requests for q in main.affected if not q.failed}
    return {
        q.query_id for q in report.affected if not q.failed and there.get(q.query_id) == q.requests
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
    inherited = _inherited(report, main) if main else set()
    counts = ", ".join(f"{len(report.with_status(s))} {s}" for s in DriftStatus)
    total = len(report.queries)
    parts = [f"{head}. **{len(affected)} of {total} generated queries affected** ({counts})."]
    if affected and main:
        at = f" (at `{main.commit[:7]}`)" if main.commit else ""
        parts.append(
            f"{len(inherited)} already on `main`{at}, {len(affected) - len(inherited)} from this "
            "change or from commits merged since."
        )
    elif affected and compared:
        parts.append(
            "Some of these may already be on `main`: it has no result for this Kernel Class to "
            "compare with."
        )
    if affected:
        parts.append(_table(affected, inherited if main else None))
        parts.append("\n".join(f"- {note}" for note in drift_notes(report)))
    parts.append(_next(report, [q for q in affected if q.query_id not in inherited], run_id))
    return "\n\n".join(parts) + "\n"


def _table(affected: list[QueryDrift], inherited: set[str] | None) -> str:
    header = ["Query", "Slice", "Route", "Status", "Tokens"]
    rows = [
        [q.query_id, str(q.slice), q.route or "-", str(q.status), f"~{q.tokens:,}"]
        for q in affected
    ]
    if inherited is not None:
        header.append("Already on `main`")
        for row in rows:
            row.append("yes" if row[0] in inherited else "")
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
        return (
            "**Next:** ask Jev the missing decisions, on any CPU (needs `TYPESAFE_API_KEY`), and "
            "commit the Decision Ledger:\n\n"
            + _code(
                f"gh run download {run_id or '<run id>'} --name {artifact} --dir drift\n"
                "lattice-rag fill-ledger drift/drift.json"
            )
        )
    judge = [q.query_id for q in own if not (q.failed or q.no_entry)]
    if not judge:
        return "**Next:** see the notes above."
    chosen = "" if len(judge) == len(report.queries) else "".join(f" --query {q}" for q in judge)
    return (
        "**Next:** judge the queries this changes. This previews the run; leave out `--plan` to "
        f"make it:\n\n{_code(f'lattice-rag eval --plan{chosen}')}"
    )


def _code(commands: str) -> str:
    return f"```bash\n{commands}\n```"
