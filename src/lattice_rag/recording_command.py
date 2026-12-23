"""The `lattice-rag publish-recording` and `fetch-recording` commands (#81).

Beside ``cli.py`` for the same reason as ``eval_command.py``: importing ``lattice_rag.eval`` is
slow, so it happens inside the functions.
"""

from __future__ import annotations

from pathlib import Path

import click

from lattice_rag.eval_command import DEFAULT_EVAL_RECORDING

_baseline_option = click.option(
    "--baseline",
    default="eval_baseline.json",
    show_default=True,
    type=click.Path(path_type=Path),
    help="The version 3 baseline whose recording this is",
)


@click.command(name="publish-recording")
@_baseline_option
@click.option(
    "--recording",
    default=DEFAULT_EVAL_RECORDING,
    show_default=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="The Eval Recording the baseline was measured from",
)
@click.option(
    "--dataset",
    default="eval_dataset.json",
    show_default=True,
    type=click.Path(path_type=Path),
    help="The Gold Set the baseline was measured on",
)
def publish_recording(baseline: Path, recording: Path, dataset: Path) -> None:
    """Publish the baseline's Eval Recording on GitHub, for anyone to fetch.

    Creates a public pre-release tagged eval-baseline-<version> with only the entries the
    baseline needs, and stores its name and hash in the baseline file, which you then commit.
    Refuses a tag that exists and a recording that seems to hold secrets. Needs GH_TOKEN or
    `gh auth login`.
    """
    from lattice_rag.config import load_config
    from lattice_rag.eval.gate import BaselineError
    from lattice_rag.eval.gold_set import GoldSetError, load_gold_set
    from lattice_rag.eval.publishing import PublishError, github_token
    from lattice_rag.eval.publishing import publish_recording as publish

    try:
        done = publish(
            baseline,
            recording,
            load_gold_set(dataset),
            token=github_token(),
            credentials=load_config(require_typesafe=False).credentials(),
        )
    except (BaselineError, GoldSetError, FileNotFoundError, PublishError) as e:
        raise click.ClickException(str(e)) from e
    click.echo(
        f"Published {done.published.tag}: {done.entries} entries, {len(done.content):,} bytes "
        f"({done.dropped} entries the baseline does not need were left out)"
    )
    click.echo(f"{baseline} now names {done.published.asset}: commit it")
    click.echo("To add a Kernel Class later, continue from a copy of the fetched recording")


@click.command(name="fetch-recording")
@_baseline_option
@click.option(
    "--output",
    default=None,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Where to write it  [default: the name the baseline gives it, in this folder]",
)
def fetch_recording(baseline: Path, output: Path | None) -> None:
    """Download the baseline's published Eval Recording and verify it. Needs no credentials.

    A missing or altered file is an error (exit 1) and writes nothing.
    """
    from lattice_rag.eval.gate import BaselineError
    from lattice_rag.eval.publishing import FetchError
    from lattice_rag.eval.publishing import fetch_recording as fetch

    try:
        path, downloaded = fetch(baseline, output)
    except (BaselineError, FileNotFoundError, FetchError) as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"{path}: {'fetched and verified' if downloaded else 'already here, verified'}")
    click.echo(f"Replay it: lattice-rag eval --samples 2 --replay only --recording {path}")
    click.echo("(without --samples 2 on a Kernel Class added later: that has one Sample)")
