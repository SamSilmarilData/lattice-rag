"""The `lattice-rag drift` command: Prompt Drift from the command line.

It sits beside ``cli.py`` for the reason ``eval_command.py`` does: heavy imports stay inside.
"""

from __future__ import annotations

from pathlib import Path

import click

from lattice_rag.harness import build_harness, close_harness


@click.command(name="drift")
@click.option(
    "--dataset",
    default="eval_dataset.json",
    show_default=True,
    type=click.Path(path_type=Path),
    help="Path to the Gold Set",
)
@click.option(
    "--baseline",
    default="eval_baseline.json",
    show_default=True,
    type=click.Path(path_type=Path),
    help="Version 3 baseline to compare with; its Decision Ledger lies beside it",
)
@click.option(
    "--graph-context",
    type=click.Choice(["on", "off", "relational"], case_sensitive=False),
    default=None,
    help="Compare as if GRAPH_CONTEXT_IN_PROMPT were this. When the environment or the code turns "
    "graph context on by default, the result is unknown unless you name a mode here.",
)
def run_drift(dataset: Path, baseline: Path, graph_context: str | None) -> None:
    """Show which Gold Set queries this checkout affects, without keys or provider calls.

    A query is unchanged when the Pinned Eval Model would get the request the baseline
    recorded, changed when it would get another one, and unresolved when the change asks Jev
    something the Decision Ledger does not hold. The last two are affected, and are listed with
    the generation tokens that answering them again would probably cost.

    \b
    Exit codes: 0 whatever the drift, also when it is unknown
                1 the baseline, its Decision Ledger or the Gold Set is missing or malformed
    """
    import asyncio
    import os
    import tempfile

    from lattice_rag.config import load_config
    from lattice_rag.eval.drift import (
        DriftReport,
        UnknownDriftError,
        drift_lines,
        find_drift,
        load_reference,
        seed_corpus,
    )
    from lattice_rag.eval.gate import BaselineError
    from lattice_rag.eval.gold_set import GoldSetError, load_gold_set
    from lattice_rag.eval.pinned_model import pinned_eval_model
    from lattice_rag.storage.extract import EntityExtractor
    from lattice_rag.vocabulary import GraphContextMode

    forced = GraphContextMode(graph_context) if graph_context else None
    configured = load_config(require_typesafe=False).graph_context_in_prompt
    try:
        gold_set = load_gold_set(dataset)
        measured, reference = load_reference(
            baseline, gold_set, configured if forced is None else GraphContextMode.OFF
        )
    except (BaselineError, GoldSetError, FileNotFoundError) as e:
        raise click.ClickException(str(e)) from e
    except UnknownDriftError as e:
        click.echo(f"Prompt Drift: unknown, because {e}.")
        return

    async def _run(scratch: str) -> DriftReport:
        recording = reference.recording()
        h = await build_harness(
            graph_context=forced,
            pinned=pinned_eval_model(measured, os.environ),
            recording=recording,
            db_path=Path(scratch) / "drift.db",
            embedded_redis=True,
        )
        try:
            await seed_corpus(h["store"], h["embed_svc"], EntityExtractor(), gold_set)
            return await find_drift(
                h["orchestrator"], h["pinned"], recording, reference, gold_set.queries
            )
        finally:
            await close_harness(h)

    click.echo(f"Prompt Drift against {baseline} (Kernel Class {reference.kernel_class})\n")
    with tempfile.TemporaryDirectory(prefix="drift_") as scratch:
        report = asyncio.run(_run(scratch))
    for line in drift_lines(report):
        click.echo(line)
