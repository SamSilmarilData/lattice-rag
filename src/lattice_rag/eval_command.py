"""The `lattice-rag eval` command: the Live Tier from the command line.

It sits beside ``cli.py``, not in ``lattice_rag.eval``: importing that package loads the runner,
which would slow every other command down. Heavy imports stay inside the functions.
"""

from __future__ import annotations

import functools
import sys
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

import click

from lattice_rag.harness import build_harness, close_harness

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from lattice_rag.api.dtos import EvalRunResponse
    from lattice_rag.eval.gate import Baseline

# `lattice-rag eval` exit code for a run whose gate was not decided: it did not finish, or its
# baseline does not cover it. 1 is a failed gate, and Click's 2 any refusal to start
EXIT_NOT_DECIDED = 3
# Its exit code for an unexpected exception, which Python would report as 1: a failed gate
EXIT_CRASHED = 4
# The working Eval Recording of `lattice-rag eval`; gitignored
DEFAULT_EVAL_RECORDING = "eval_recording.jsonl"
# Generation tokens one `lattice-rag eval` may spend: enough for a full pass (#71)
DEFAULT_TOKEN_CAP = 100_000


def baseline_option[**P, R](purpose: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """``--baseline`` of a command that works on a version 3 baseline; ``purpose`` is its help."""
    return click.option(
        "--baseline",
        default="eval_baseline.json",
        show_default=True,
        type=click.Path(path_type=Path),
        help=purpose,
    )


def echo_exclusions(baseline: Baseline) -> None:
    """Name each query that a person took off Known-Good, and why, if there is any."""
    for q, why in baseline.known_good_exclusions.items():
        click.echo(f"Kept off Known-Good: {q} ({why})")


def crash_is_no_result[**P](command: Callable[P, None]) -> Callable[P, None]:
    """Exit with ``EXIT_CRASHED`` and a redacted traceback when ``command`` raises."""

    @functools.wraps(command)
    def run(*args: P.args, **kwargs: P.kwargs) -> None:
        try:
            command(*args, **kwargs)
        except click.ClickException:
            raise
        except Exception:
            from lattice_rag.security import sanitize_error_detail

            click.echo(sanitize_error_detail(traceback.format_exc()), err=True)
            sys.exit(EXIT_CRASHED)

    return run


def _print_results(resp: EvalRunResponse, pinned: str) -> None:
    """Print one Sample's scores per query, its means and tokens, and whether the gate passed."""
    from lattice_rag.api.dtos import BaselineComparison, EvalCompletion
    from lattice_rag.eval.gate import format_metric
    from lattice_rag.eval.runner import (
        INCOMPLETE_REASONS,
        NOT_COMPARABLE_REASONS,
        answer_origin,
        difference_lines,
        missing_summary,
        replay_summary,
        token_summary,
        unresolved_lines,
    )

    click.echo("\n=================== Evaluation Results ===================")
    click.echo(
        f"{'Query ID':<10} {'Faithfulness':<15} {'Precision':<15} {'Relevance':<15} "
        f"{'Correctness':<15} {'Answer':<10} {'Status':<10}"
    )
    click.echo("-" * 91)
    for idx, r in enumerate(resp.results):
        status_str = "✓ PASS" if r.passed else f"✗ FAIL {r.error or ''}".rstrip()
        q_id = r.query_id or f"eval_{idx + 1:02d}"
        click.echo(
            f"{q_id:<10} {format_metric(r.faithfulness):<15} "
            f"{format_metric(r.context_precision):<15} "
            f"{format_metric(r.answer_relevance):<15} "
            f"{format_metric(r.answer_correctness):<15} {answer_origin(r):<10} {status_str:<10}"
        )

    click.echo("=" * 91)
    click.echo(f"Total Evaluated Queries: {resp.total_queries}")
    click.echo(f"Failed (not judged):     {resp.failed_queries}")
    click.echo(f"Mean Faithfulness:       {format_metric(resp.mean_faithfulness)}")
    click.echo(f"Mean Context Precision:  {format_metric(resp.mean_context_precision)}")
    click.echo(f"Mean Answer Relevance:   {format_metric(resp.mean_answer_relevance)}")
    click.echo(f"Mean Answer Correctness: {format_metric(resp.mean_answer_correctness)}")
    if resp.regression_delta is not None:
        click.echo(f"Max Regression Delta:    {resp.regression_delta:+.4f}")
    if resp.comparison != BaselineComparison.VALID:
        click.echo(
            f"The baseline comparison is not valid: {NOT_COMPARABLE_REASONS[resp.comparison]}"
        )
    elif differences := difference_lines(resp):
        click.echo("Difference from the baseline (mean ± standard error):")
        for line in differences:
            click.echo(f"  {line}")
    if resp.floor_failures:
        click.echo(f"Below the query floor: {', '.join(resp.floor_failures)}")
    tokens, tokens_per_model = token_summary(resp)
    click.echo(f"Tokens: {tokens}")
    for line in tokens_per_model:
        click.echo(f"  {line}")
    if (answers := replay_summary(resp)) is not None:
        click.echo(f"Answers: {answers}")

    if resp.completion != EvalCompletion.COMPLETE:
        click.echo(
            f"\n✗ INCOMPLETE ({pinned}: {INCOMPLETE_REASONS[resp.completion]}): {missing_summary(resp)}"
        )
        for line in unresolved_lines(resp):
            click.echo(f"  {line}")
    elif resp.partial:
        click.echo("\nPARTIAL RUN: only the chosen queries ran, so there is no gate verdict")
    elif resp.passed_gate is None:
        click.echo("\nGATE NOT DECIDED: this run cannot be compared with the baseline")
    elif resp.passed_gate:
        click.echo("\n✓ CI/CD QUALITY GATE PASSED (No regression detected)")
    else:
        click.echo(
            "\n✗ CI/CD QUALITY GATE FAILED (failed query, floor violation, or regression; "
            "thresholds are in the baseline file)"
        )


@click.command(name="eval")
@click.option("--dataset", default="eval_dataset.json", help="Path to evaluation dataset")
@click.option("--baseline", default="eval_baseline.json", help="Path to baseline scores")
@click.option(
    "--fail-on-regression/--no-fail-on-regression",
    default=True,
    help="Exit with 1 if regression occurs",
)
@click.option(
    "--output",
    default=None,
    help="Write the full run report (JSON) here, whether or not the gate passes",
)
@click.option(
    "--force-hops",
    type=click.IntRange(1, 2),
    default=None,
    help="Route ablation (#46): queries routed to the retrieval Route (hybrid) walk this "
    "many graph hops instead of 1; massive_context keeps its own. Route Accuracy still scores "
    "the router's own pick.",
)
@click.option(
    "--graph-context",
    type=click.Choice(["on", "off", "relational"], case_sensitive=False),
    default=None,
    help="Graph-context arm (#47): overrides GRAPH_CONTEXT_IN_PROMPT for this run.",
)
@click.option(
    "--recording",
    default=DEFAULT_EVAL_RECORDING,
    show_default=True,
    type=click.Path(dir_okay=False),
    help="Eval Recording: answers, Route decisions, Noul decisions and judgments already made "
    "are replayed from this file instead of being asked for again, and new ones are added to "
    "it. A run that stopped early continues where it stopped when started again.",
)
@click.option(
    "--replay",
    type=click.Choice(["auto", "only", "refresh"]),
    default="auto",
    show_default=True,
    help="auto: replay what is recorded and call for the rest, with only the keys that needs. "
    "only: make no calls, so no keys or network; what is missing is listed as unresolved. "
    "refresh: ignore the recording, leave it as it is and write a new one beside it.",
)
@click.option(
    "--plan",
    "plan_only",
    is_flag=True,
    help="Make no calls: list what the run would ask Jev and the pinned model for, with the "
    "generation tokens it would probably spend. Needs no keys.",
)
@click.option(
    "--token-cap",
    type=click.IntRange(min=1),
    default=DEFAULT_TOKEN_CAP,
    show_default=True,
    help="Generation tokens this run may spend. It stops, incomplete, before a call that could "
    "exceed them; run it again to continue. Replayed answers cost nothing.",
)
@click.option(
    "--query",
    "query_ids",
    multiple=True,
    metavar="ID",
    help="Run only this Gold Set query (repeatable). With --slice, runs both. The report is "
    "partial: it has no gate verdict and cannot become a baseline.",
)
@click.option(
    "--slice",
    "slices",
    multiple=True,
    metavar="SLICE",
    help="Run only this Slice (repeatable); partial, as with --query.",
)
@click.option(
    "--samples",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Draw this many Samples: each asks again for every Route, Noul decision and answer. "
    "Samples already recorded are replayed, so raising the number pays only for the new ones. "
    "Each is gated on its own, and --output becomes a list with one report per Sample.",
)
@click.option(
    "--model",
    "named_model",
    default=None,
    metavar="PROVIDER:MODEL",
    help="Experiment Arm of another model: every answer comes from this one, written as in "
    "LLM_POOL. The baseline and the model it pins stay as they are. Use the other arm's "
    "--recording, so that both replay the same Route and Noul decisions.",
)
@click.option(
    "--differs-from",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    metavar="REPORT",
    help="Draw the Samples after the first only for the queries that differ from this other "
    "Experiment Arm's --output report; the rest would add no information. Needs --samples 2 or "
    "more. See `lattice-rag compare-arms`.",
)
@crash_is_no_result
def run_eval(
    dataset: str,
    baseline: str,
    fail_on_regression: bool,
    output: str | None,
    force_hops: int | None,
    graph_context: str | None,
    recording: str,
    replay: str,
    plan_only: bool,
    token_cap: int,
    query_ids: tuple[str, ...],
    slices: tuple[str, ...],
    samples: int,
    named_model: str | None,
    differs_from: str | None,
) -> None:
    """Run the Live Tier: Jev-judged metrics over the Gold Set, compared with the baseline.

    \b
    Exit codes: 0 the gate passed for every Sample (or failed, with
                  --no-fail-on-regression), or a partial run or a plan finished
                1 the gate failed
                2 the run was refused: a bad option, file or missing key
                3 the gate was not decided: the run is incomplete, or the baseline
                  does not cover it (another model, Kernel Class or Gold Set)
                4 the run crashed
    """
    import asyncio
    import os
    import tempfile
    from dataclasses import replace
    from datetime import UTC, datetime

    import msgspec

    from lattice_rag.api.dtos import EvalCompletion
    from lattice_rag.config import load_config
    from lattice_rag.eval import EvalRunner, JevEvaluator
    from lattice_rag.eval.access import (
        ReplayMode,
        RunRefusedError,
        missing_answers_warning,
        open_recording,
    )
    from lattice_rag.eval.arms import (
        ArmsNotComparableError,
        differing_queries,
        experiment_arm,
        refuse_unless_alike,
    )
    from lattice_rag.eval.cost import TokenBudget
    from lattice_rag.eval.gate import BaselineError, load_baseline
    from lattice_rag.eval.gold_set import (
        GoldSetError,
        gold_set_sha256,
        load_gold_set,
        select_queries,
    )
    from lattice_rag.eval.hermetic import detect_kernel_class
    from lattice_rag.eval.measurement import read_reports
    from lattice_rag.eval.pinned_model import named_eval_model, pinned_eval_model
    from lattice_rag.eval.plan import RunPlan
    from lattice_rag.storage.extract import EntityExtractor
    from lattice_rag.vocabulary import GraphContextMode, RecordKind

    if differs_from and samples < 2:
        raise click.UsageError(
            "--differs-from limits the Samples after the first: add --samples 2."
        )

    # Every answer comes from the baseline's Pinned Eval Model, whatever LLM_POOL says, or from
    # the model an Experiment Arm names
    try:
        compared_with = load_baseline(baseline)
        baseline_model = pinned_eval_model(compared_with, os.environ)
        pinned = (
            baseline_model if named_model is None else named_eval_model(named_model, os.environ)
        )
        other_arm = read_reports(Path(differs_from)) if differs_from else []
    except (BaselineError, FileNotFoundError) as e:
        raise click.UsageError(str(e)) from e
    except ValueError as e:
        raise click.UsageError(f"--model: {e}") from e

    if differs_from and not other_arm:
        raise click.UsageError(f"{differs_from} holds no report.")

    if plan_only and replay == "only":
        raise click.UsageError("--replay only makes no calls, so there is nothing to --plan.")
    if plan_only and output:
        raise click.UsageError("--output is for a run's report, which a --plan does not have.")

    # Before the run, which may pay for calls, and not after it
    if output:
        target = Path(output)
        writable = os.access(target if target.exists() else target.parent, os.W_OK)
        if target.is_dir() or not writable:
            raise click.UsageError(f"--output {output} is not a file that can be written.")
        read = {"--recording": recording, "--baseline": baseline, "--dataset": dataset}
        for option, name in read.items():
            if target.resolve() == Path(name).resolve():
                raise click.UsageError(
                    f"--output {output} is the run's {option} file, which it would overwrite."
                )

    keys = load_config(require_typesafe=False)
    graph_mode = GraphContextMode(graph_context) if graph_context else None
    arm_config = keys if graph_mode is None else replace(keys, graph_context_in_prompt=graph_mode)
    arm = experiment_arm(
        arm_config, pinned, model_named=named_model is not None, force_hops=force_hops
    )
    if other_arm:
        try:
            gold_set = gold_set_sha256(load_gold_set(dataset))
            refuse_unless_alike(arm, detect_kernel_class(), gold_set, other_arm[0])
        except (ArmsNotComparableError, GoldSetError, FileNotFoundError) as e:
            raise click.UsageError(str(e)) from e

    def differing(first_sample: EvalRunResponse) -> set[str]:
        own = msgspec.structs.replace(first_sample, arm=arm)
        return differing_queries(own, other_arm[0])

    try:
        access = open_recording(
            Path(recording),
            ReplayMode(replay),
            missing_jev=[] if keys.typesafe_api_key else ["TYPESAFE_API_KEY"],
            missing_model=keys.missing_credentials(pinned.provider),
            now=datetime.now(UTC),
            planning=plan_only,
        )
    except RunRefusedError as e:
        raise click.UsageError(str(e)) from e
    eval_recording = access.recording
    estimator = access.history.token_estimator(pinned.provider, pinned.model)
    budget = TokenBudget(token_cap, estimator)

    click.echo(f"Evaluating dataset: {dataset} against baseline: {baseline}")
    if named_model is not None:
        click.echo(
            f"Model of this arm: {pinned.label} (the baseline pins {baseline_model.label})\n"
        )
    else:
        click.echo(f"Pinned Eval Model: {pinned.label}\n")
    if force_hops is not None or graph_mode is not None:
        click.echo(
            f"Experiment arm: force_hops={force_hops or 'per-route'} "
            f"graph_context={graph_mode or 'from config'}\n"
        )

    async def _plan(run: Callable[[], Awaitable[list[EvalRunResponse]]]) -> list[EvalRunResponse]:
        gold_queries = load_gold_set(dataset).queries
        plan = RunPlan({q.id: q.expected_route for q in gold_queries}, estimator)
        with eval_recording.planning(plan):
            planned = await run()
        left = access.history.requests_left(pinned.provider, pinned.model)
        for line in plan.lines(planned, cap=token_cap, requests_left=left):
            click.echo(line)
        return planned

    def _warn_of_missing_answers() -> None:
        # A refresh or another model's arm is meant to draw its own
        if compared_with.sampled is None or replay == "refresh" or named_model is not None:
            return
        chosen = [q.id for q in select_queries(load_gold_set(dataset), query_ids, slices)]
        warning = missing_answers_warning(
            eval_recording,
            compared_with,
            detect_kernel_class(),
            chosen,
            samples,
            mode=ReplayMode(replay),
            planning=plan_only,
        )
        if warning is not None:
            click.echo(f"{warning}\n")

    async def _run(scratch: str) -> list[EvalRunResponse]:
        # The run seeds its own database, so the harness gets an empty one: the served one
        # may be locked by a server or another eval
        h = await build_harness(
            force_hops=force_hops,
            graph_context=graph_mode,
            pinned=pinned,
            recording=eval_recording,
            budget=budget,
            db_path=Path(scratch) / "unused.db",
        )
        judge_client = h["jev_client_for"](RecordKind.JUDGMENT)
        evaluator = JevEvaluator(client=judge_client)
        runner = EvalRunner(
            orchestrator=h["orchestrator"],
            evaluator=evaluator,
            embedding_service=h["embed_svc"],
            extractor=EntityExtractor(),
            degraded_retry_delay=h["config"].eval_degraded_retry_delay,
            pinned=h["pinned"],
            recorded_answers=eval_recording.answered_queries(pinned.provider, pinned.model),
        )

        async def evaluate() -> list[EvalRunResponse]:
            reports = await runner.run_samples(
                dataset_path=dataset,
                baseline_path=baseline,
                use_temp_db=True,
                query_ids=query_ids,
                slices=slices,
                samples=samples,
                further_queries=differing if other_arm else None,
            )
            return [msgspec.structs.replace(r, arm=arm) for r in reports]

        try:
            if plan_only:
                return await _plan(evaluate)
            reports = await access.evaluate(evaluate, click.echo)
            if output:
                Path(output).write_bytes(
                    msgspec.json.encode(reports if samples > 1 else reports[0])
                )
                click.echo(f"Report written to {output}")

            for resp in reports:
                if samples > 1:
                    click.echo(f"\nSample {resp.sample}")
                _print_results(resp, pinned.label)
            if len(reports) < samples:
                click.echo(
                    f"\nNo query differs from {differs_from}, so no further Sample was drawn"
                )
            if budget.refused_call is not None:
                needed = budget.refused_call
                # Another refresh would open a new, empty recording
                how = "without --replay refresh and with" if replay == "refresh" else "with"
                click.echo(
                    f"  Spent {budget.spent:,} of {token_cap:,} tokens; the next call could use "
                    f"{needed:,}"
                )
                click.echo(
                    f"  To continue, run the same command {how} --recording {eval_recording.path}"
                    if needed <= token_cap
                    else f"  Raise --token-cap to at least {needed:,}"
                )
            return reports
        finally:
            await judge_client.aclose()
            await close_harness(h)

    click.echo(f"Eval Recording: {eval_recording.path} ({len(eval_recording)} recorded calls)")
    if replay == "refresh" and not plan_only:
        click.echo(f"If this run stops early, resume it with --recording {eval_recording.path}")
    click.echo("")
    try:
        _warn_of_missing_answers()
        with tempfile.TemporaryDirectory() as scratch:
            reports = asyncio.run(_run(scratch))
    except (GoldSetError, RunRefusedError, ArmsNotComparableError, FileNotFoundError) as e:
        if isinstance(e, FileNotFoundError) and Path(dataset).exists():
            raise
        raise click.UsageError(str(e)) from e
    finally:
        eval_recording.close()
    if plan_only:
        # A query that failed is missing from the plan
        sys.exit(EXIT_NOT_DECIDED if any(r.failed_queries for r in reports) else 0)
    if any(r.completion != EvalCompletion.COMPLETE for r in reports):
        sys.exit(EXIT_NOT_DECIDED)
    if fail_on_regression and any(r.passed_gate is False for r in reports):
        sys.exit(1)
    if any(r.passed_gate is None and not r.partial for r in reports):
        sys.exit(EXIT_NOT_DECIDED)
