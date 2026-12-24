"""The `lattice-rag drift` and `fill-ledger` commands: Prompt Drift (#82, #84).

It sits beside ``cli.py`` for the reason ``eval_command.py`` does: heavy imports stay inside.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import click

from lattice_rag.eval_command import baseline_option
from lattice_rag.harness import build_harness, close_harness

if TYPE_CHECKING:
    from lattice_rag.eval.drift import DriftReport
    from lattice_rag.vocabulary import GraphContextMode


@click.command(name="drift")
@click.option(
    "--dataset",
    default="eval_dataset.json",
    show_default=True,
    type=click.Path(path_type=Path),
    help="Path to the Gold Set",
)
@baseline_option("Version 3 baseline to compare with; its Decision Ledger lies beside it")
@click.option(
    "--graph-context",
    type=click.Choice(["on", "off", "relational"], case_sensitive=False),
    default=None,
    help="Compare as if GRAPH_CONTEXT_IN_PROMPT were this. When the environment or the code turns "
    "graph context on by default, the result is unknown unless you name a mode here.",
)
@click.option(
    "--output",
    default=None,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write the whole result as JSON, with each decision the ledger lacks as a complete "
    "request, for `lattice-rag fill-ledger`",
)
@click.option(
    "--summary",
    default=None,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Append a Markdown report to this file, such as $GITHUB_STEP_SUMMARY",
)
@click.option(
    "--main-result",
    default=None,
    type=click.Path(dir_okay=False, path_type=Path),
    help="The --output of a run on main. The --summary tells the drift that is already there "
    "from this checkout's own, or says that it cannot if the file is missing",
)
def run_drift(
    dataset: Path,
    baseline: Path,
    graph_context: str | None,
    output: Path | None,
    summary: Path | None,
    main_result: Path | None,
) -> None:
    """Show which Gold Set queries this checkout affects, without keys or provider calls.

    A query is unchanged when the Pinned Eval Model would get the request the baseline
    recorded, changed when it would get another one, and unresolved when the change asks Jev
    something the Decision Ledger does not hold. The last two are affected, and are listed with
    the generation tokens that answering them again would probably cost.

    \b
    Exit codes: 0 whatever the drift, also when it is unknown
                1 the baseline, its Decision Ledger or the Gold Set is missing or malformed
    """
    import os

    import msgspec

    from lattice_rag.eval.drift import UnknownDriftError, drift_lines, unknown_drift
    from lattice_rag.eval.drift_report import read_main_report
    from lattice_rag.eval.drift_report import summary as drift_summary
    from lattice_rag.eval.gate import BaselineError
    from lattice_rag.eval.gold_set import GoldSetError
    from lattice_rag.vocabulary import GraphContextMode

    forced = GraphContextMode(graph_context) if graph_context else None
    try:
        report = _find(dataset, baseline, forced)
        click.echo(f"Prompt Drift against {baseline} (Kernel Class {report.kernel_class})\n")
        for line in drift_lines(report):
            click.echo(line)
    except (BaselineError, GoldSetError, FileNotFoundError) as e:
        raise click.ClickException(str(e)) from e
    except UnknownDriftError as e:
        report = unknown_drift(str(e))
        click.echo(f"Prompt Drift: unknown, because {e}.")
    report = msgspec.structs.replace(report, commit=os.environ.get("GITHUB_SHA"))
    if output is not None:
        output.write_bytes(msgspec.json.encode(report))
    if summary is not None:
        main = read_main_report(main_result, report.kernel_class) if main_result else None
        run_id = os.environ.get("GITHUB_RUN_ID")
        text = drift_summary(report, main=main, compared=main_result is not None, run_id=run_id)
        with summary.open("a", encoding="utf-8") as f:
            f.write(text)


def _find(dataset: Path, baseline: Path, forced: GraphContextMode | None) -> DriftReport:
    """Seed a scratch database and rebuild every query's prompt with it."""
    import asyncio
    import os
    import tempfile

    from lattice_rag.config import load_config
    from lattice_rag.eval.drift import (
        UnknownDriftError,
        find_drift,
        load_reference,
        seed_corpus,
    )
    from lattice_rag.eval.gold_set import load_gold_set
    from lattice_rag.eval.pinned_model import pinned_eval_model
    from lattice_rag.security import sanitize_error_detail
    from lattice_rag.storage.extract import EntityExtractor
    from lattice_rag.vocabulary import GraphContextMode

    configured = load_config(require_typesafe=False).graph_context_in_prompt
    gold_set = load_gold_set(dataset)
    measured, reference = load_reference(
        baseline, gold_set, configured if forced is None else GraphContextMode.OFF
    )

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

    try:
        with tempfile.TemporaryDirectory(prefix="drift_") as scratch:
            return asyncio.run(_run(scratch))
    except Exception as e:
        # Drift never fails a PR's checks (#71 §9). The canary in tests/hermetic does, if drift
        # itself is broken
        raise UnknownDriftError(
            f"it could not be computed ({type(e).__name__}: {sanitize_error_detail(str(e))})"
        ) from e


@click.command(name="fill-ledger")
@click.argument("result", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@baseline_option("The version 3 baseline whose Decision Ledger to fill")
@click.option(
    "--dataset",
    default="eval_dataset.json",
    show_default=True,
    type=click.Path(path_type=Path),
    help="The Gold Set the drift was computed on",
)
def fill_ledger(result: Path, baseline: Path, dataset: Path) -> None:
    """Ask Jev the decisions the Decision Ledger lacks: RESULT is a `drift --output` file.

    Works on any CPU, also for a RESULT from the PR gate, and needs only TYPESAFE_API_KEY. Run
    `drift` again afterwards: a new Route can lead to a Noul decision nobody has asked for.

    RESULT may come from someone else's pull request, so it is checked before anything is sent:
    its size, that each request is one the router or guardrail would make about a Gold Set
    query, and the Jev model. Exits 1 if it is refused or a decision is still missing. Those Jev
    made are kept, and the same command asks for the rest.
    """
    import asyncio

    from typesafe_sdk import AsyncTypeSafeClient

    from lattice_rag.config import load_config
    from lattice_rag.eval import ledger_fill
    from lattice_rag.eval.gate import BaselineError
    from lattice_rag.eval.gold_set import GoldSetError, load_gold_set
    from lattice_rag.eval.ledger import ledger_beside

    config = load_config(require_typesafe=False)

    async def _run(missing: list[ledger_fill.Request]) -> ledger_fill.Filled:
        key = config.typesafe_api_key.get_secret_value()
        client = AsyncTypeSafeClient(api_key=key) if key else None
        try:
            return await ledger_fill.fill_ledger(missing, baseline, client)
        finally:
            if client is not None:
                await client.aclose()

    try:
        missing = ledger_fill.read_missing(result, load_gold_set(dataset), config.jev_model)
        done = asyncio.run(_run(missing))
    except (BaselineError, GoldSetError, FileNotFoundError, ledger_fill.FillError) as e:
        raise click.ClickException(str(e)) from e
    reused = f", and {done.reused} answered before an accepted change" if done.reused else ""
    click.echo(f"Added to {ledger_beside(baseline)}: {done.asked} decisions from Jev{reused}")
    if done.failures:
        raise click.ClickException(
            f"{done.left} of {done.left + done.asked} decisions are still missing. Jev failed on:\n"
            + "\n".join(done.failures)
        )
