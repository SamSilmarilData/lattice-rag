from __future__ import annotations

import functools
import sys
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

if TYPE_CHECKING:
    from collections.abc import Callable

    from typesafe_sdk import AsyncTypeSafeClient

    from lattice_rag.config import AppConfig, ModelSpec
    from lattice_rag.eval.recording import EvalRecording
    from lattice_rag.vocabulary import GraphContextMode, RecordKind

# `lattice-rag eval` exit code for a run that did not reach every query. 1 is a failed gate,
# and Click's 2 any refusal to start
EXIT_INCOMPLETE = 3
# Its exit code for an unexpected exception, which Python would report as 1: a failed gate
EXIT_CRASHED = 4
# The working Eval Recording of `lattice-rag eval`; gitignored
DEFAULT_EVAL_RECORDING = "eval_recording.jsonl"


def _crash_is_no_gate_result[**P](command: Callable[P, None]) -> Callable[P, None]:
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


@click.group()
def main() -> None:
    """lattice-rag: In-process Hybrid GraphRAG engine."""
    from lattice_rag.security import configure_logging

    configure_logging()


@main.command()
def setup_keys() -> None:
    """Migrate apikeys.md to secure .env file."""
    from lattice_rag.security import migrate_apikeys_to_dotenv

    project_root = Path.cwd()
    apikeys_path = project_root / "apikeys.md"
    dotenv_path = project_root / ".env"

    if not apikeys_path.exists():
        click.echo("No apikeys.md found. Nothing to migrate.")
        return

    result = migrate_apikeys_to_dotenv(apikeys_path, dotenv_path)
    if result:
        click.echo("✓ API keys migrated to .env (permissions: 600)")
        click.echo("✓ apikeys.md has been securely deleted")
    else:
        click.echo("No keys found in apikeys.md")


@main.command()
@click.option("--host", default=None, help="Server host (default: HOST env or 0.0.0.0)")
@click.option("--port", default=None, type=int, help="Server port (default: PORT env or 8000)")
def serve(host: str | None, port: int | None) -> None:
    """Start the Granian ASGI server."""
    from lattice_rag.server import main as server_main

    server_main(host=host, port=port)


async def _build_harness(
    *,
    force_hops: int | None = None,
    graph_context: GraphContextMode | None = None,
    pinned: ModelSpec | None = None,
    recording: EvalRecording | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Build unified CLI service harness with all dependencies wired.

    Mirrors ``app.py`` ``lifespan()``. The keyword arguments are Live Tier experiment arms
    (``lattice-rag eval``): ``force_hops`` is eval-only and has no app counterpart;
    ``graph_context`` overrides ``GRAPH_CONTEXT_IN_PROMPT`` for one run. ``pinned`` is the
    Pinned Eval Model: the pool becomes that one member, built as production builds it and
    wrapped in a :class:`PinnedModel` (``harness["pinned"]``), and LLM_POOL is ignored.
    ``recording`` replays Route and Noul decisions, and the pinned model's answers, from an
    Eval Recording (eval only); its TypeSafe client factory is ``harness["jev_client_for"]``,
    for the judge. ``db_path`` opens another database than ``LATTICEDB_PATH``.
    """
    import dataclasses

    from lattice_rag.caching.fallback_cache import FallbackCache
    from lattice_rag.caching.semantic_cache import SemanticCache
    from lattice_rag.config import get_config, load_config
    from lattice_rag.eval.pinned_model import PinnedModel
    from lattice_rag.generation.chitchat import ChitchatHandler
    from lattice_rag.generation.model_pool import ADAPTERS, build_model_pool
    from lattice_rag.orchestration.graph import RAGOrchestrator
    from lattice_rag.retrieval.embeddings import EmbeddingService
    from lattice_rag.retrieval.pipeline import RetrievalPipeline
    from lattice_rag.routing.guardrail import ContextGuardrail, build_route_guardrails
    from lattice_rag.routing.router import QueryRouter
    from lattice_rag.storage.db import LatticeStore
    from lattice_rag.vocabulary import RecordKind

    # A recording can answer every request, so it decides which keys a run needs
    config = get_config() if recording is None else load_config(require_typesafe=False)
    if graph_context is not None:
        config = dataclasses.replace(config, graph_context_in_prompt=graph_context)
    store = LatticeStore(db_path or config.latticedb_path)
    embed_svc = EmbeddingService(
        config.embed_model,
        config.reranker_model,
        onnx_reranker_repo=config.reranker_onnx_repo,
        onnx_reranker_revision=config.reranker_onnx_revision,
    )
    jev_client_for = None if recording is None else _recorded_jev(recording, config)
    router = (
        QueryRouter()
        if jev_client_for is None
        else QueryRouter(ts_client=jev_client_for(RecordKind.ROUTE))
    )
    guardrail = build_route_guardrails(
        lambda threshold: ContextGuardrail(
            threshold=threshold,
            ts_client=None if jev_client_for is None else jev_client_for(RecordKind.NOUL),
        ),
        skip_rerank_score=config.guardrail_skip_rerank_score,
        massive_context_threshold=config.guardrail_massive_context_threshold,
        skip_massive_context=config.guardrail_skip_massive_context,
    )
    sem_cache = SemanticCache()
    fb_cache = FallbackCache(config.redis_url)
    await fb_cache.connect()

    pinned_model = (
        None
        if pinned is None
        else PinnedModel(pinned.provider, pinned.model, ADAPTERS[pinned.provider](pinned, config))
    )
    if pinned_model is None:
        pool = build_model_pool(config)
    elif recording is None:
        pool = (pinned_model.member,)
    else:
        pool = (recording.pool_member(pinned_model),)
    cc = ChitchatHandler()
    pipeline = RetrievalPipeline(store, embed_svc, guardrail, forced_hops=force_hops)
    orchestrator = RAGOrchestrator(
        router=router,
        semantic_cache=sem_cache,
        fallback_cache=fb_cache,
        retrieval_pipeline=pipeline,
        pool=pool,
        synthesizer=(
            None
            if pinned_model is None
            else pinned_model.synthesizer(fb_cache, config.llm_max_tokens, member=pool[0])
        ),
        chitchat=cc,
        embedding_service=embed_svc,
        answer_max_tokens=config.llm_max_tokens,
        graph_context_in_prompt=config.graph_context_in_prompt,
    )
    return {
        "config": config,
        "store": store,
        "embed_svc": embed_svc,
        "router": router,
        "guardrail": guardrail,
        "sem_cache": sem_cache,
        "fb_cache": fb_cache,
        "pipeline": pipeline,
        "orchestrator": orchestrator,
        "pinned": pinned_model,
        "jev_client_for": jev_client_for,
    }


def _recorded_jev(
    recording: EvalRecording, config: AppConfig
) -> Callable[[RecordKind], AsyncTypeSafeClient]:
    """Builds, per caller, a TypeSafe client that replays ``recording`` before asking Jev.

    Each caller gets its own client, since closing a router or guardrail closes its client.
    Without a TypeSafe key there is no client behind the recording, only replay.
    """
    from typing import cast

    from typesafe_sdk import AsyncTypeSafeClient

    def jev(kind: RecordKind) -> AsyncTypeSafeClient:
        key = config.typesafe_api_key.get_secret_value()
        client = AsyncTypeSafeClient(api_key=key) if key else None
        # The adapter offers the same system_one and aclose the callers use
        recorded = recording.typesafe_client(client, kind, model=config.jev_model)
        return cast("AsyncTypeSafeClient", recorded)

    return jev


async def _close_harness(harness: dict[str, Any]) -> None:
    """Gracefully close harness connections."""
    await harness["fb_cache"].close()
    await harness["sem_cache"].close()
    await harness["router"].close()
    await harness["guardrail"].close()
    harness["store"].close()


@main.command()
@click.argument("text")
@click.option(
    "--stream", is_flag=True, default=False, help="Stream generated tokens via SSE events"
)
def query(text: str, stream: bool) -> None:
    """Run a single query through the GraphRAG pipeline."""
    import asyncio

    from lattice_rag.vocabulary import answered_by

    async def _run() -> None:
        h = await _build_harness()
        try:
            await _query(h["orchestrator"])
        finally:
            await _close_harness(h)

    async def _query(orchestrator: Any) -> None:
        click.echo(f"Query: {text}\n")
        if stream:
            click.echo("--- Streaming Response ---")
            async for evt in orchestrator.stream_query(text):
                if evt["event"] == "stage":
                    stage_name = evt["data"].get("stage")
                    click.echo(f"[{stage_name.upper()}] ", nl=False)
                elif evt["event"] == "token":
                    click.echo(evt["data"].get("delta", ""), nl=False)
                elif evt["event"] == "done":
                    click.echo("\n--- Done ---")
                    click.echo(f"Total Latency: {evt['data']['latency_ms']:.1f}ms")
        else:
            state = await orchestrator.run(text)
            click.echo(f"Route: {state.route}")
            click.echo(f"Answer: {state.answer}")
            who = answered_by(state.provider, state.model)
            if who is not None:
                click.echo(f"Answered by: {who}")
            click.echo(
                f"Latency: {state.total_latency_ms:.1f}ms (Cached: {state.cache_hit}, Degraded: {state.degraded})"
            )

    asyncio.run(_run())


@main.command()
@click.argument("filepath", type=click.Path(exists=True))
@click.option("--doc-id", default=None, help="Document ID")
@click.option("--title", default=None, help="Document title")
@click.option(
    "--replace",
    is_flag=True,
    default=False,
    help="Atomically replace an existing document with this doc_id",
)
def ingest(filepath: str, doc_id: str | None, title: str | None, replace: bool) -> None:
    """Ingest a text file into the knowledge graph."""
    import asyncio

    from lattice_rag.config import load_config
    from lattice_rag.ingestion import DocumentIngester
    from lattice_rag.ingestion.ingester import DocumentExistsError
    from lattice_rag.retrieval.embeddings import EmbeddingService
    from lattice_rag.storage.db import IngestValidationError, LatticeStore
    from lattice_rag.storage.extract import EntityExtractor

    path = Path(filepath)
    click.echo(f"Ingesting: {path.name} as doc_id='{doc_id or path.stem}'")

    async def _ingest() -> None:
        config = load_config(require_typesafe=False)
        store = LatticeStore(config.latticedb_path)
        embed_svc = EmbeddingService(
            config.embed_model,
            config.reranker_model,
            onnx_reranker_repo=config.reranker_onnx_repo,
            onnx_reranker_revision=config.reranker_onnx_revision,
        )
        extractor = EntityExtractor()
        ingester = DocumentIngester(store=store, embedding_service=embed_svc, extractor=extractor)

        try:
            stats = await ingester.ingest_file(path, doc_id=doc_id, title=title, replace=replace)
        except DocumentExistsError as e:
            raise click.ClickException(f"{e}. Use a different --doc-id, or --replace.") from e
        except IngestValidationError as e:
            raise click.ClickException(f"Ingest rejected, nothing was written: {e}") from e
        finally:
            store.close()
        click.echo(
            f"✓ Ingestion complete: {stats.chunk_count} chunks, {stats.entity_count} entities, {stats.relation_count} relations."
        )

    asyncio.run(_ingest())


@main.command()
@click.option("--dataset", default="eval_dataset.json", help="Path to dataset containing corpus")
def seed(dataset: str) -> None:
    """Pre-seed LatticeDB with the corpus of a validated Gold Set."""
    import asyncio

    from lattice_rag.config import load_config
    from lattice_rag.eval.gold_set import GoldSetError, load_gold_set
    from lattice_rag.ingestion import DocumentIngester
    from lattice_rag.ingestion.ingester import DocumentExistsError
    from lattice_rag.retrieval.embeddings import EmbeddingService
    from lattice_rag.storage.db import LatticeStore
    from lattice_rag.storage.extract import EntityExtractor

    path = Path(dataset)
    if not path.exists():
        click.echo(f"Error: Dataset {dataset} not found.")
        return

    try:
        corpus = load_gold_set(path).corpus
    except GoldSetError as e:
        raise click.ClickException(str(e)) from e
    if not corpus:
        click.echo("No corpus documents found in dataset.")
        return

    click.echo(f"Seeding LatticeDB with {len(corpus)} corpus documents from {dataset}...")

    async def _seed() -> None:
        config = load_config(require_typesafe=False)
        store = LatticeStore(config.latticedb_path)
        embed_svc = EmbeddingService(
            config.embed_model,
            config.reranker_model,
            onnx_reranker_repo=config.reranker_onnx_repo,
            onnx_reranker_revision=config.reranker_onnx_revision,
        )
        extractor = EntityExtractor()
        ingester = DocumentIngester(store=store, embedding_service=embed_svc, extractor=extractor)

        for doc in corpus:
            d_id, d_title, d_text = doc.document_id, doc.title, doc.text
            try:
                await ingester.ingest(d_id, d_title, d_text)
                click.echo(f"  Ingested '{d_title}' ({len(d_text)} chars)")
            except DocumentExistsError:
                click.echo(f"  Skipped '{d_title}' (already seeded)")

        click.echo("✓ LatticeDB pre-seeding complete!")
        store.close()

    asyncio.run(_seed())


@main.command()
@click.option("--dataset", default="eval_dataset.json", help="Path to the Gold Set")
@click.option(
    "--thresholds",
    default="hermetic_thresholds.json",
    help="Path to the versioned recall/MRR floors",
)
@click.option(
    "--output",
    default=None,
    type=click.Path(writable=True),
    help="Export the full report to a JSON file",
)
def hermetic(dataset: str, thresholds: str, output: str | None) -> None:
    """Run the key-free Hermetic Tier: Gold Passage recall and MRR per Slice (the PR gate)."""
    import asyncio

    import msgspec

    from lattice_rag.config import load_config
    from lattice_rag.eval.gold_set import GoldSetError, load_gold_set
    from lattice_rag.eval.hermetic import HermeticError, load_thresholds, run_hermetic_tier
    from lattice_rag.retrieval.embeddings import EmbeddingService

    try:
        gold_set = load_gold_set(dataset)
        gate = load_thresholds(thresholds)
    except (FileNotFoundError, GoldSetError, HermeticError) as e:
        raise click.ClickException(str(e)) from e

    config = load_config(require_typesafe=False)
    embed_svc = EmbeddingService(
        config.embed_model,
        config.reranker_model,
        onnx_reranker_repo=config.reranker_onnx_repo,
        onnx_reranker_revision=config.reranker_onnx_revision,
    )
    click.echo(f"Hermetic Tier: {len(gold_set.queries)} queries from {dataset}\n")
    try:
        report = asyncio.run(run_hermetic_tier(gold_set, gate, embed_svc))
    except HermeticError as e:
        raise click.ClickException(str(e)) from e

    def fmt(value: float | None) -> str:
        return "-" if value is None else f"{value:.3f}"

    click.echo(
        f"{'Query ID':<12} {'Slice':<14} {'Case':<23} {'Recall':>7} {'RR':>7} "
        f"{'Top score':>10}  Status"
    )
    click.echo("-" * 88)
    for q in report.queries:
        status = "FAIL" if q.problems else "ok"
        click.echo(
            f"{q.id:<12} {q.slice:<14} {q.case:<23} {fmt(q.recall):>7} "
            f"{fmt(q.reciprocal_rank):>7} {fmt(q.top_rerank_score):>10}  {status}"
        )
    click.echo("")
    click.echo(f"{'Group':<14} {'Queries':>7} {'Recall':>7} {'MRR':>7} {'Floor R/MRR':>14}")
    click.echo("-" * 54)
    for m in [report.overall, *report.slices]:
        floor = f"{m.floor.recall:.2f}/{m.floor.mrr:.2f}" if m.floor else "none"
        click.echo(f"{m.slice:<14} {m.queries:>7} {m.recall:>7.3f} {m.mrr:>7.3f} {floor:>14}")
    click.echo("")
    click.echo(f"{'Case':<23} {'Queries':>7} {'Recall':>7} {'MRR':>7}  (reported, not gated)")
    click.echo("-" * 47)
    for c in report.cases:
        click.echo(f"{c.case:<23} {c.queries:>7} {c.recall:>7.3f} {c.mrr:>7.3f}")

    kernel = report.kernel_class or "unknown"
    if report.moved is None:
        click.echo(f"\nKernel Class {kernel}: no measurement in {thresholds} to compare with")
    elif report.moved:
        click.echo(f"\nKernel Class {kernel}: moved from the measurement in {thresholds}")
        for change in report.moved:
            click.echo(f"  - {change}")
    else:
        click.echo(f"\nKernel Class {kernel}: matches the measurement in {thresholds}")

    if output:
        Path(output).write_bytes(msgspec.json.encode(report))
        click.echo(f"\nReport written to {output}")

    if report.passed:
        click.echo("\n✓ HERMETIC TIER PASSED")
        return
    click.echo("\n✗ HERMETIC TIER FAILED")
    for failure in report.failures:
        click.echo(f"  - {failure}")
    sys.exit(1)


@main.command()
@click.option(
    "--dataset",
    default="eval_dataset.json",
    help="Path to evaluation dataset containing benchmark queries",
)
@click.option(
    "--iterations", default=6, type=int, help="Sample iterations per benchmarked component"
)
@click.option("--warmup", default=2, type=int, help="Warmup iterations before sampling")
@click.option(
    "--live",
    is_flag=True,
    default=False,
    help="Execute live Groq LLM generation (default: zero-cost CPU hybrid)",
)
@click.option(
    "--sla-check",
    is_flag=True,
    default=False,
    help="Enforce Dual SLA gating (exit 1 if E2E p95 >= 1000ms or Cache p95 >= 25ms)",
)
@click.option(
    "--output",
    default=None,
    type=click.Path(writable=True),
    help="Export benchmark metrics to JSON file",
)
def benchmark(
    dataset: str,
    iterations: int,
    warmup: int,
    live: bool,
    sla_check: bool,
    output: str | None,
) -> None:
    """Run statistical latency benchmarks and SLA validation across the pipeline."""
    import asyncio
    import json
    from pathlib import Path

    from lattice_rag.benchmark import BenchmarkEngine

    click.echo("================================================================================")
    click.echo("  lattice-rag Statistical Latency Benchmark Engine")
    click.echo(
        f"  Mode: {'Live GroqCloud LLM' if live else 'Zero-Cost CPU Hybrid'} | Iterations: {iterations} | Warmup: {warmup}"
    )
    click.echo("================================================================================\n")

    queries: list[str] = []
    dataset_path = Path(dataset)
    if dataset_path.exists():
        try:
            raw_data = json.loads(dataset_path.read_text(encoding="utf-8"))
            queries = [q["query"] for q in raw_data.get("queries", [])]
        except Exception as e:
            click.echo(f"Warning: Failed to load queries from {dataset}: {e}")

    async def _run() -> None:
        h = await _build_harness()
        engine = BenchmarkEngine(
            store=h["store"],
            embedding_service=h["embed_svc"],
            semantic_cache=h["sem_cache"],
            orchestrator=h["orchestrator"],
        )

        click.echo("Profiling pipeline stages (p50, p90, p95, p99, throughput)...")
        report = await engine.run_full_suite(
            queries=queries or None,
            iterations=iterations,
            warmup=warmup,
            live_llm=live,
        )

        table_str = BenchmarkEngine.format_ascii_table(report)
        click.echo(table_str)

        if output:
            out_dict = {
                "totalDurationSec": report.total_duration_sec,
                "subSecondSlaMet": report.sub_second_sla_met,
                "tier1CacheSlaMet": report.tier1_cache_sla_met,
                "stages": {
                    k: {
                        "stage": s.stage,
                        "samples": s.samples_count,
                        "meanMs": s.mean_ms,
                        "p50Ms": s.p50_ms,
                        "p90Ms": s.p90_ms,
                        "p95Ms": s.p95_ms,
                        "p99Ms": s.p99_ms,
                        "maxMs": s.max_ms,
                        "qps": s.qps,
                    }
                    for k, s in report.stages.items()
                },
            }
            Path(output).write_text(json.dumps(out_dict, indent=2), encoding="utf-8")
            click.echo(f"✓ Exported benchmark metrics to {output}")

        await _close_harness(h)

        if sla_check:
            if not report.sub_second_sla_met or not report.tier1_cache_sla_met:
                click.echo(
                    "❌ SLA Violation: One or more latency SLA targets exceeded threshold.",
                    err=True,
                )
                sys.exit(1)
            else:
                click.echo("✓ Dual SLA targets verified successfully.")

    asyncio.run(_run())


@main.command(name="eval")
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
@_crash_is_no_gate_result
def run_eval(
    dataset: str,
    baseline: str,
    fail_on_regression: bool,
    output: str | None,
    force_hops: int | None,
    graph_context: str | None,
    recording: str,
    replay: str,
) -> None:
    """Run the Live Tier: Jev-judged metrics over the Gold Set, compared with the baseline.

    \b
    Exit codes: 0 the gate passed (or failed, with --no-fail-on-regression)
                1 the gate failed
                2 the run was refused: a bad option, file or missing key
                3 the run is incomplete, so the gate was not decided
                4 the run crashed
    """
    import asyncio
    import os
    import tempfile
    from datetime import UTC, datetime

    from lattice_rag.api.dtos import EvalCompletion, EvalRunResponse
    from lattice_rag.config import load_config
    from lattice_rag.eval import EvalRunner, JevEvaluator
    from lattice_rag.eval.gate import BaselineError, format_metric, load_baseline
    from lattice_rag.eval.gold_set import GoldSetError
    from lattice_rag.eval.pinned_model import pinned_eval_model
    from lattice_rag.eval.recording import EVERY_KIND, EvalRecording, new_recording_path
    from lattice_rag.eval.runner import (
        INCOMPLETE_REASONS,
        answer_origin,
        replay_summary,
        token_summary,
        unresolved_lines,
    )
    from lattice_rag.storage.extract import EntityExtractor
    from lattice_rag.vocabulary import GraphContextMode, RecordKind

    # Every answer comes from the baseline's Pinned Eval Model, whatever LLM_POOL says
    try:
        pinned = pinned_eval_model(load_baseline(baseline), os.environ)
    except (BaselineError, FileNotFoundError) as e:
        raise click.UsageError(str(e)) from e

    # Before the run, which may pay for calls, and not after it
    if output:
        target = Path(output)
        writable = os.access(target if target.exists() else target.parent, os.W_OK)
        if target.is_dir() or not writable:
            raise click.UsageError(f"--output {output} is not a file that can be written.")

    keys = load_config(require_typesafe=False)
    no_jev = [] if keys.typesafe_api_key else ["TYPESAFE_API_KEY"]
    no_model = keys.missing_credentials(pinned.provider)

    def refuse(missing: list[str], why: str) -> click.UsageError:
        return click.UsageError(
            f"This run needs {', '.join(missing)}: {why}. Set it in the environment or .env (in "
            "CI, as a repository secret). Refusing to run a skipped or degraded evaluation."
        )

    recording_path = Path(recording)
    if replay == "only" and not recording_path.exists():
        raise click.UsageError(f"There is no Eval Recording at {recording} to replay.")
    if replay == "refresh":
        if no_jev or no_model:
            raise refuse(no_jev + no_model, "--replay refresh asks for everything again")
        recording_path = new_recording_path(recording_path, datetime.now(UTC))
    # A kind without its key is never called, so a missing request of it is unresolved
    # instead of falling back to an unverified Route or unchecked Chunks
    may_call = frozenset[RecordKind]() if replay == "only" else EVERY_KIND
    if no_jev:
        may_call &= {RecordKind.GENERATION}
    if no_model:
        may_call -= {RecordKind.GENERATION}
    try:
        eval_recording = EvalRecording(recording_path, may_call=may_call)
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    # Without every key, `auto` first has to see what the recording leaves to ask
    check_first = replay == "auto" and bool(no_jev or no_model)
    if check_first and not len(eval_recording):
        raise refuse(no_jev + no_model, f"nothing is recorded in {recording_path}")

    click.echo(f"Evaluating dataset: {dataset} against baseline: {baseline}")
    click.echo(f"Pinned Eval Model: {pinned.label}\n")
    graph_mode = GraphContextMode(graph_context) if graph_context else None
    if force_hops is not None or graph_mode is not None:
        click.echo(
            f"Experiment arm: force_hops={force_hops or 'per-route'} "
            f"graph_context={graph_mode or 'from config'}\n"
        )

    async def _evaluate(runner: EvalRunner) -> EvalRunResponse:
        async def evaluate() -> EvalRunResponse:
            return await runner.run_evaluation(
                dataset_path=dataset, baseline_path=baseline, use_temp_db=True
            )

        if not check_first:
            return await evaluate()
        click.echo(
            f"{', '.join(no_jev + no_model)} not set: replaying first, without calls, to see "
            "whether the recording leaves anything that needs it\n"
        )
        with eval_recording.replay_only():
            replayed = await evaluate()
        if not replayed.unresolved:
            return replayed
        # Only a missing judgment is sure to need no answer: a new decision can change the
        # prompt, and finding out would already be a paid call. A new answer is judged anew
        only_judging = all(u.kind is RecordKind.JUDGMENT for u in replayed.unresolved)
        needed = no_jev if only_judging else no_jev + no_model
        if needed:
            raise refuse(needed, "; ".join(["not recorded", *unresolved_lines(replayed)]))
        return await evaluate()

    async def _run(scratch: str) -> EvalRunResponse:
        # The run seeds its own database, so the harness gets an empty one: the served one
        # may be locked by a server or another eval
        h = await _build_harness(
            force_hops=force_hops,
            graph_context=graph_mode,
            pinned=pinned,
            recording=eval_recording,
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

        try:
            resp = await _evaluate(runner)
            if output:
                import msgspec

                Path(output).write_bytes(msgspec.json.encode(resp))
                click.echo(f"Report written to {output}")

            click.echo("\n=================== Evaluation Results ===================")
            click.echo(
                f"{'Query ID':<10} {'Faithfulness':<15} {'Precision':<15} {'Relevance':<15} "
                f"{'Correctness':<15} {'Answer':<10} {'Status':<10}"
            )
            click.echo("-" * 91)
            for idx, r in enumerate(resp.results):
                status_str = "✓ PASS" if r.passed else f"✗ FAIL {r.error or ''}".rstrip()
                q_id = f"eval_{idx + 1:02d}"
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
            click.echo(f"Max Regression Delta:    {resp.regression_delta:+.4f}")
            tokens, tokens_per_model = token_summary(resp)
            click.echo(f"Tokens: {tokens}")
            for line in tokens_per_model:
                click.echo(f"  {line}")
            if (answers := replay_summary(resp)) is not None:
                click.echo(f"Answers: {answers}")

            if resp.completion != EvalCompletion.COMPLETE:
                click.echo(
                    f"\n✗ INCOMPLETE ({pinned.label}: {INCOMPLETE_REASONS[resp.completion]}): "
                    f"{len(resp.not_reached)} queries not reached: {', '.join(resp.not_reached)}"
                )
                for line in unresolved_lines(resp):
                    click.echo(f"  {line}")
            elif resp.passed_gate:
                click.echo("\n✓ CI/CD QUALITY GATE PASSED (No regression detected)")
            else:
                click.echo(
                    "\n✗ CI/CD QUALITY GATE FAILED (failed query, floor violation, or regression; "
                    "thresholds are in the baseline file)"
                )
            return resp
        finally:
            await judge_client.aclose()
            await _close_harness(h)

    click.echo(f"Eval Recording: {recording_path} ({len(eval_recording)} recorded calls)")
    if replay == "refresh":
        click.echo(f"If this run stops early, resume it with --recording {recording_path}")
    click.echo("")
    try:
        with tempfile.TemporaryDirectory() as scratch:
            resp = asyncio.run(_run(scratch))
    except (GoldSetError, FileNotFoundError) as e:
        if isinstance(e, FileNotFoundError) and Path(dataset).exists():
            raise
        raise click.UsageError(str(e)) from e
    finally:
        eval_recording.close()
    if resp.completion != EvalCompletion.COMPLETE:
        sys.exit(EXIT_INCOMPLETE)
    if fail_on_regression and not resp.passed_gate:
        sys.exit(1)


@main.command(name="measure-baseline")
@click.argument("reports", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--baseline", default="eval_baseline.json", help="Baseline file to update")
def measure_baseline(reports: tuple[str, ...], baseline: str) -> None:
    """Set baseline means and tolerance from repeated `eval --output` reports.

    Run the Live Tier three times on unchanged code, each time with its own new --recording
    file, then pass the three reports here. Runs that share a recording replay the same
    answers and measure no variance, so they are refused.
    Also records known_good: the Gold Set ids that cleared min_query_floor in every run.
    """
    from datetime import UTC, datetime

    import msgspec

    from lattice_rag.api.dtos import EvalRunResponse
    from lattice_rag.eval.gate import (
        BaselineError,
        format_metric,
        known_good_queries,
        load_baseline,
        measure,
        write_measurement,
    )

    runs = [msgspec.json.decode(Path(p).read_bytes(), type=EvalRunResponse) for p in reports]
    sizes = {r.total_queries for r in runs}
    if len(sizes) != 1:
        raise click.ClickException(f"Reports cover different query counts: {sorted(sizes)}")
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        floor = load_baseline(baseline).gate_thresholds.min_query_floor
        measurement = measure(runs, measured_at=stamp)
        known_good = known_good_queries(runs, floor)
        total = sizes.pop()
        write_measurement(baseline, measurement, total_queries=total, known_good=known_good)
    except BaselineError as e:
        raise click.ClickException(str(e)) from e

    for metric, mean in measurement.means.items():
        click.echo(
            f"{metric:<20} mean {format_metric(mean)}  sd {format_metric(measurement.stdev[metric])}"
        )
    click.echo(f"max_regression_delta -> {measurement.tolerance:.2f} (written to {baseline})")
    if known_good is None:
        click.echo(
            "known_good not recorded: the reports carry no query ids, "
            "so any query below the floor fails the gate"
        )
    else:
        click.echo(
            f"known_good -> {len(known_good)} of {total} queries cleared the floor every run"
        )


if __name__ == "__main__":
    main()
