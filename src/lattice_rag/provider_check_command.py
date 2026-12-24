"""The `lattice-rag check-providers` command (#88).

It sits beside ``cli.py`` for the reason ``eval_command.py`` does: heavy imports stay inside.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final

import click

from lattice_rag.eval_command import EXIT_NOT_DECIDED, baseline_option, crash_is_no_result

if TYPE_CHECKING:
    from lattice_rag.config import AppConfig, ModelSpec
    from lattice_rag.eval.gate import Baseline
    from lattice_rag.eval.gold_set import GoldSet
    from lattice_rag.eval.provider_check import Outcome
    from lattice_rag.eval.recording import EvalRecording

# Generation tokens one check may spend. The ten answers cost about 12,000 when they were recorded
TOKEN_CAP: Final = 20_000


@click.command(name="check-providers")
@baseline_option("The version 3 baseline whose published recording to ask again")
@click.option(
    "--dataset",
    default="eval_dataset.json",
    show_default=True,
    type=click.Path(path_type=Path),
    help="The Gold Set the baseline was measured on",
)
@click.option(
    "--summary",
    default=None,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Append the report to this file, such as $GITHUB_STEP_SUMMARY",
)
@crash_is_no_result
def check_providers(baseline: Path, dataset: Path, summary: Path | None) -> None:
    """Ask Jev and the Pinned Eval Model some recorded questions again, and compare.

    Finds out whether a provider changed a model under the same name, which replayed results
    would hide. Spends quota: at most 20,000 generation tokens, usually about 12,000. Changes no
    file. Uses the published recording. Does nothing for a version 2 baseline, which has none.

    \b
    Exit codes: 0 no change, or a version 2 baseline
                1 a provider moved: another model name, or scores beyond the limit
                2 the check was refused: a missing key, no published recording, or a
                  file it cannot use
                3 incomplete: a quota, the token cap or a failing provider stopped it, or no
                  query of some Route could be asked
                4 the check crashed
    """
    import asyncio
    import os
    import tempfile

    from lattice_rag.config import load_config
    from lattice_rag.eval.gate import BaselineError, load_baseline
    from lattice_rag.eval.gold_set import GoldSetError, load_gold_set
    from lattice_rag.eval.pinned_model import named_eval_model
    from lattice_rag.eval.provider_check import NothingToCheckError, Outcome
    from lattice_rag.eval.publishing import FetchError, fetch_recording
    from lattice_rag.eval.recording import EvalRecording

    def tell(text: str) -> None:
        click.echo(text, nl=False)
        if summary is not None:
            with summary.open("a", encoding="utf-8") as f:
                f.write(text)

    try:
        measured = load_baseline(baseline)
        if measured.sampled is None:
            tell(
                "# Provider check: nothing to check yet\n\n"
                f"`{baseline.name}` is a version 2 baseline, which has no recording to ask again.\n"
            )
            return
        if measured.sampled.recording.published is None:
            raise click.UsageError(
                f"{baseline} names no published recording, so there is nothing to ask again. "
                "Publish it with `lattice-rag publish-recording`, then commit the updated baseline."
            )
        config = load_config(require_typesafe=False)
        model = named_eval_model(measured.sampled.pinned_model, os.environ)
        missing = [] if config.typesafe_api_key else ["TYPESAFE_API_KEY"]
        if missing := missing + config.missing_credentials(model.provider):
            raise click.UsageError(
                f"The check needs {', '.join(missing)}: set it in the environment or .env (in CI, "
                "as a repository secret)."
            )
        gold_set = load_gold_set(dataset)
        with tempfile.TemporaryDirectory() as scratch:
            fetched, _ = fetch_recording(baseline, Path(scratch) / "recording.jsonl")
            recording = EvalRecording(fetched, may_call=frozenset())
        text, outcome = asyncio.run(_ask_again(measured, recording, gold_set, model, config))
    except (BaselineError, GoldSetError, FetchError, NothingToCheckError, FileNotFoundError) as e:
        raise click.UsageError(str(e)) from e
    tell(text)
    codes = {Outcome.UNCHANGED: 0, Outcome.MOVED: 1, Outcome.INCOMPLETE: EXIT_NOT_DECIDED}
    sys.exit(codes[outcome])


async def _ask_again(
    measured: Baseline,
    recording: EvalRecording,
    gold_set: GoldSet,
    model: ModelSpec,
    config: AppConfig,
) -> tuple[str, Outcome]:
    """The report and the outcome of asking the providers again."""
    from typesafe_sdk import AsyncTypeSafeClient

    from lattice_rag.eval import provider_check
    from lattice_rag.eval.cost import TokenBudget
    from lattice_rag.eval.pinned_model import PinnedModel
    from lattice_rag.generation.model_pool import ADAPTERS

    sampled = measured.sampled
    assert sampled is not None, "checked before the recording was fetched"
    queries = await provider_check.choose_queries(
        sampled, measured.known_good or [], recording, gold_set
    )
    noise = provider_check.decision_noise(sampled, recording)
    budget = TokenBudget(TOKEN_CAP, recording.token_estimator(model.provider, model.model))
    adapter = ADAPTERS[model.provider](model, config)
    pinned = PinnedModel(model.provider, model.model, adapter, budget=budget)
    jev = AsyncTypeSafeClient(api_key=config.typesafe_api_key.get_secret_value())
    try:
        results = await provider_check.check_providers(queries, sampled, noise, pinned, jev)
    finally:
        await jev.aclose()
    text = provider_check.report(results, queries, budget.spent)
    return text, provider_check.overall(results, queries)
