from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import click

from lattice_rag.accept_command import accept_baseline, prune_ledger
from lattice_rag.compare_command import compare_arms_command
from lattice_rag.drift_command import fill_ledger, run_drift
from lattice_rag.eval_command import DEFAULT_EVAL_RECORDING, echo_exclusions, run_eval
from lattice_rag.harness import build_harness, close_harness
from lattice_rag.provider_check_command import check_providers
from lattice_rag.recording_command import fetch_recording, publish_recording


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
        h = await build_harness()
        try:
            await _query(h["orchestrator"])
        finally:
            await close_harness(h)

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
        h = await build_harness()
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

        await close_harness(h)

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


main.add_command(run_eval)
main.add_command(run_drift)
main.add_command(fill_ledger)
main.add_command(publish_recording)
main.add_command(fetch_recording)
main.add_command(compare_arms_command)
main.add_command(accept_baseline)
main.add_command(prune_ledger)
main.add_command(check_providers)


@main.command(name="measure-baseline")
@click.argument("report", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--baseline",
    default="eval_baseline.json",
    type=click.Path(path_type=Path),
    help="Baseline file to update",
)
@click.option(
    "--recording",
    default=DEFAULT_EVAL_RECORDING,
    show_default=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="The Eval Recording the run used; the baseline names it and stores its hash",
)
@click.option(
    "--dataset",
    default="eval_dataset.json",
    show_default=True,
    type=click.Path(path_type=Path),
    help="The Gold Set the run used; the Samples must cover all of it",
)
@click.option(
    "--add-kernel-class",
    "add_class",
    is_flag=True,
    help="Only add the prompt hashes of the CPU the run was made on; its Sample 0 is enough",
)
def measure_baseline(
    report: Path, baseline: Path, recording: Path, dataset: Path, add_class: bool
) -> None:
    """Set the baseline from two Samples: `eval --samples 2 --output REPORT`.

    Writes a version 3 baseline: per-query scores, each metric's noise between the Samples, the
    means and tolerance derived from them, Known-Good Queries and prompt hashes. Beside it goes
    the Decision Ledger, which `lattice-rag drift` needs: commit both. Refuses partial,
    incomplete or mixed-model input. The floors, pass thresholds and known_good_exclusions are
    kept.
    """
    from datetime import UTC, datetime

    from lattice_rag.eval.gate import BaselineError, format_metric
    from lattice_rag.eval.gold_set import GoldSetError, load_gold_set
    from lattice_rag.eval.ledger import DecisionLedger, ledger_beside
    from lattice_rag.eval.measurement import add_kernel_class, read_reports
    from lattice_rag.eval.measurement import measure_baseline as measure

    try:
        reports = read_reports(report)
        if add_class:
            measured, kernel = add_kernel_class(baseline, reports, recording)
        else:
            stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            measured = measure(baseline, reports, recording, load_gold_set(dataset), stamp)
    except (BaselineError, GoldSetError, FileNotFoundError) as e:
        raise click.ClickException(str(e)) from e

    sampled = measured.sampled
    assert sampled is not None, "both write a version 3 baseline"
    ledger = ledger_beside(baseline)
    click.echo(f"{len(DecisionLedger.load(ledger))} decisions -> {ledger}")
    echo_exclusions(measured)
    if add_class:
        added = sampled.prompts(kernel)
        click.echo(f"Kernel Class {kernel} added to {baseline}: {len(added)} prompts")
        for other in sampled.requests:
            if other != kernel:
                prompts = sampled.prompts(other)
                known = sampled.requests[other]
                differ = [q for q in added if q in known and added[q] != prompts.get(q)]
                click.echo(f"  {len(differ)} differ from {other}: {', '.join(differ) or '-'}")
        return
    for metric, mean in measured.metrics.items():
        click.echo(
            f"{metric:<20} mean {format_metric(mean)}  noise {format_metric(sampled.noise[metric])}"
        )
    tolerance = measured.gate_thresholds.max_regression_delta
    click.echo(f"max_regression_delta -> {tolerance:.2f} (written to {baseline})")
    click.echo(
        f"known_good -> {len(measured.known_good or [])} of {len(sampled.queries)} queries "
        "cleared the floor in both Samples"
    )


if __name__ == "__main__":
    main()
