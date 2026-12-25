"""The `lattice-rag accept-baseline` and `prune-ledger` commands (#85).

Beside ``cli.py`` for the same reason as ``eval_command.py``: importing ``lattice_rag.eval`` is
slow, so it happens inside the functions.
"""

from __future__ import annotations

from pathlib import Path

import click

from lattice_rag.eval_command import DEFAULT_EVAL_RECORDING, baseline_option, echo_exclusions

_baseline_option = baseline_option(
    "The version 3 baseline to update; its Decision Ledger lies beside it"
)


@click.command(name="accept-baseline")
@click.argument("report", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@_baseline_option
@click.option(
    "--recording",
    default=DEFAULT_EVAL_RECORDING,
    show_default=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="The Eval Recording the run used: a copy of the baseline's, with the new entries added",
)
@click.option(
    "--dataset",
    default="eval_dataset.json",
    show_default=True,
    type=click.Path(path_type=Path),
    help="The Gold Set the run used, which must be the baseline's",
)
@click.option(
    "--reason",
    default=None,
    help="Why the change is right although the gate fails; kept in the baseline's notes",
)
def accept_baseline(
    report: Path, baseline: Path, recording: Path, dataset: Path, reason: str | None
) -> None:
    """Accept a deliberate change: `eval --samples 2 --output REPORT`, made after it.

    Run that eval on a copy of the baseline's recording, over the whole Gold Set: only the
    queries the change affects are paid for, and only their results are replaced here. Refuses a
    partial or incomplete run, and one that fails the gate unless you give a reason. Another
    pinned model, Gold Set or Route set needs a full re-measure.

    The noise and tolerance stay. Other Kernel Classes lose their results for the affected
    queries, and get no verdict until they are added again. Commit the baseline and its Decision
    Ledger together.
    """
    from datetime import UTC, datetime

    from lattice_rag.eval.gate import BaselineError, format_metric, load_baseline
    from lattice_rag.eval.gold_set import GoldSetError, load_gold_set
    from lattice_rag.eval.measurement import accept_change, read_reports

    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        before = load_baseline(baseline)
        reports = read_reports(report)
        done = accept_change(baseline, reports, recording, load_gold_set(dataset), stamp, reason)
    except (BaselineError, GoldSetError, FileNotFoundError) as e:
        raise click.ClickException(str(e)) from e
    sampled = done.baseline.sampled
    assert sampled is not None, "only a version 3 baseline is accepted into"
    click.echo(
        f"Accepted {len(done.queries)} of {len(sampled.queries)} queries: {', '.join(done.queries)}"
    )
    for metric, mean in done.baseline.metrics.items():
        was = format_metric(before.metrics.get(metric))
        click.echo(f"{metric:<20} mean {was} -> {format_metric(mean)}")
    then, now = before.known_good or [], done.baseline.known_good or []
    for label, ids in (
        ("Known-Good now", [q for q in now if q not in then]),
        ("Known-Good no longer", [q for q in then if q not in now]),
    ):
        if ids:
            click.echo(f"{label}: {', '.join(ids)}")
    echo_exclusions(done.baseline)
    if done.other_classes:
        left = [
            f"{k} ({n} of {len(sampled.queries)} queries left)"
            for k, n in done.other_classes.items()
        ]
        click.echo(f"Kernel Classes without a verdict until added again: {', '.join(left)}")
        click.echo(
            f"  Run on each with a copy of {recording}, then `lattice-rag measure-baseline "
            "--add-kernel-class`, before you publish that recording"
        )
    click.echo(f"{baseline} is version {done.baseline.version} and names {recording.name}")


@click.command(name="prune-ledger")
@_baseline_option
def prune_ledger(baseline: Path) -> None:
    """Remove Decision Ledger entries that no Kernel Class of the baseline uses, and list them.

    Accepted changes leave the decisions they replaced, which Prompt Drift does not read. It does
    read the ones `fill-ledger` added: a query that still needs one is unresolved again.
    """
    from lattice_rag.eval.gate import BaselineError
    from lattice_rag.eval.ledger import DecisionLedger, ledger_beside
    from lattice_rag.eval.measurement import prune_ledger as prune

    ledger = ledger_beside(baseline)
    try:
        removed = prune(baseline)
    except (BaselineError, FileNotFoundError) as e:
        raise click.ClickException(str(e)) from e
    if not removed:
        click.echo(f"{ledger}: every decision is in use, nothing to remove")
        return
    for entry in removed:
        filled = "  filled" if entry.filled else ""
        click.echo(f"{entry.query_id:<12} {entry.kind:<6} {entry.key}{filled}")
    held = len(removed) + len(DecisionLedger.load(ledger))
    click.echo(f"Removed {len(removed)} of {held} decisions from {ledger}")
