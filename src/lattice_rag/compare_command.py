"""The `lattice-rag compare-arms` command: two recorded Experiment Arms, without any calls."""

from __future__ import annotations

from pathlib import Path

import click


@click.command(name="compare-arms")
@click.argument("first", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("second", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--baseline",
    default="eval_baseline.json",
    show_default=True,
    type=click.Path(path_type=Path),
    help="The version 3 baseline that holds the noise and the tolerance",
)
@click.option(
    "--dataset",
    default="eval_dataset.json",
    show_default=True,
    type=click.Path(path_type=Path),
    help="The Gold Set both arms used; it says which Slice each query is in",
)
@click.option(
    "--exclude-vetoed",
    is_flag=True,
    help="Leave out faithfulness scores that a Noul contradiction veto zeroed (ADR-0005)",
)
def compare_arms_command(
    first: Path, second: Path, baseline: Path, dataset: Path, exclude_vetoed: bool
) -> None:
    """Say per Slice and metric whether the arm in report SECOND is better than FIRST.

    Both are `eval --output` reports. Makes no calls and needs no keys. Exits 2 when the arms
    cannot be compared, and 0 whatever the verdicts are.
    """
    from lattice_rag.eval.arms import ArmsNotComparableError, compare_arms, comparison_lines
    from lattice_rag.eval.gate import BaselineError, load_baseline
    from lattice_rag.eval.gold_set import GoldSetError, load_gold_set
    from lattice_rag.eval.measurement import read_reports

    try:
        comparison = compare_arms(
            read_reports(first),
            read_reports(second),
            load_baseline(baseline),
            load_gold_set(dataset),
            exclude_vetoed=exclude_vetoed,
        )
    except (ArmsNotComparableError, BaselineError, GoldSetError, FileNotFoundError) as e:
        raise click.UsageError(str(e)) from e
    for line in comparison_lines(comparison, (str(first), str(second))):
        click.echo(line)
