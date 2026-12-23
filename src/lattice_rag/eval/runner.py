from __future__ import annotations

import asyncio
import contextlib
import tempfile
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from typing import cast

import msgspec
import structlog

from lattice_rag.api.dtos import (
    BaselineComparison,
    EvalCompletion,
    EvalQueryError,
    EvalQueryResult,
    EvalRunResponse,
    FloorRule,
    UnresolvedRequest,
)
from lattice_rag.eval.current_query import working_on
from lattice_rag.eval.gate import (
    NOT_ANSWERS,
    Baseline,
    apply_gate,
    comparability,
    load_baseline,
    metrics_for_slice,
    model_mix,
    queries_to_redraw,
)
from lattice_rag.eval.gate import format_metric as _fmt
from lattice_rag.eval.gold_set import (
    GoldQuery,
    GoldSetError,
    gold_set_sha256,
    load_gold_set,
    select_queries,
)
from lattice_rag.eval.hermetic import detect_kernel_class
from lattice_rag.eval.pinned_model import PinnedModel, QueryWatch
from lattice_rag.eval.triage_gate import JevEvaluator
from lattice_rag.orchestration.graph import RAGOrchestrator
from lattice_rag.retrieval.embeddings import EmbeddingService
from lattice_rag.security import query_fingerprint, sanitize_error_detail
from lattice_rag.storage.db import LatticeStore, normalize_entity_name
from lattice_rag.storage.extract import EntityExtractor
from lattice_rag.token_usage import TokenUsage, UsageByModel, merge_usage, total_usage
from lattice_rag.vocabulary import GenerationProvider, RecordKind, Route, answered_by

logger = structlog.get_logger(__name__)

# Fixed failure codes on EvalQueryResult.error; exception text stays in the logs
PIPELINE_ERROR = EvalQueryError.PIPELINE_ERROR
JUDGE_ERROR = EvalQueryError.JUDGE_ERROR
# Why an incomplete pinned run stopped, in the words of its reports
INCOMPLETE_REASONS: dict[EvalCompletion, str] = {
    EvalCompletion.DAILY_LIMIT: "daily limit",
    EvalCompletion.SHORT_OF_REQUESTS: "too few requests left",
    EvalCompletion.PROVIDER_DOWN: "provider down",
    EvalCompletion.TOKEN_CAP: "token cap",
    EvalCompletion.UNRESOLVED: "unresolved requests",
}
# A pinned run stops as PROVIDER_DOWN after this many provider_degraded queries in a row
PROVIDER_DOWN_AFTER = 3
# Why a run cannot be compared with its baseline, in the words of its reports
NOT_COMPARABLE_REASONS: dict[BaselineComparison, str] = {
    BaselineComparison.OTHER_MODEL: (
        "the baseline was measured with another model (or thinking setting)"
    ),
    BaselineComparison.UNKNOWN_KERNEL_CLASS: (
        "the baseline does not cover this CPU's Kernel Class (add it with "
        "`measure-baseline --add-kernel-class`)"
    ),
    BaselineComparison.PARTIAL_KERNEL_CLASS: (
        "the baseline lacks results on this CPU's Kernel Class for the queries an accepted change "
        "affected (add the class again with `measure-baseline --add-kernel-class`)"
    ),
    BaselineComparison.OTHER_GOLD_SET: "the baseline was measured on another Gold Set",
}
# How many changed queries a report names
CHANGED_SHOWN = 10
# Further Samples a Known-Good Query gets before it can fail the gate, on the median of all
REDRAWS = 2


@dataclass(frozen=True)
class _Drawn:
    """One Sample of some queries."""

    # Each query's result; None when the pinned run stopped or lacked a request before it
    outcomes: list[tuple[GoldQuery, EvalQueryResult | None]]
    unresolved: list[UnresolvedRequest]


class EvalRunner:
    """Orchestrator for Golden Dataset execution, Jev evaluation, and regression gating."""

    def __init__(
        self,
        orchestrator: RAGOrchestrator,
        evaluator: JevEvaluator,
        embedding_service: EmbeddingService | None = None,
        extractor: EntityExtractor | None = None,
        degraded_retry_delay: float = 5.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        pinned: PinnedModel | None = None,
        recorded_answers: Collection[tuple[int, str]] = (),
    ) -> None:
        """Initialize EvalRunner with orchestrator, Jev evaluator, and optional support services.

        ``pinned`` is the Pinned Eval Model the orchestrator's one-member pool wraps
        (``lattice-rag eval``); ``None`` keeps the production pool (Eval Jobs).
        ``recorded_answers`` are the Samples and Gold Set ids an Eval Recording holds an answer
        for: they may need no request, so they never stop a pinned run as short of requests.
        """
        self.orchestrator = orchestrator
        self.evaluator = evaluator
        self.embedding_service = embedding_service
        self.extractor = extractor
        self.degraded_retry_delay = degraded_retry_delay
        self._sleep = sleep
        self.pinned = pinned
        self.recorded_answers = frozenset(recorded_answers)

    async def run_evaluation(
        self,
        dataset_path: str | Path = "eval_dataset.json",
        baseline_path: str | Path = "eval_baseline.json",
        use_temp_db: bool = False,
        max_concurrency: int = 2,
        limit: int | None = None,
        query_ids: Collection[str] = (),
        slices: Collection[str] = (),
    ) -> EvalRunResponse:
        """The report of one Sample; see :meth:`run_samples`."""
        [report] = await self.run_samples(
            dataset_path=dataset_path,
            baseline_path=baseline_path,
            use_temp_db=use_temp_db,
            max_concurrency=max_concurrency,
            limit=limit,
            query_ids=query_ids,
            slices=slices,
        )
        return report

    async def run_samples(
        self,
        dataset_path: str | Path = "eval_dataset.json",
        baseline_path: str | Path = "eval_baseline.json",
        use_temp_db: bool = False,
        max_concurrency: int = 2,
        limit: int | None = None,
        query_ids: Collection[str] = (),
        slices: Collection[str] = (),
        *,
        samples: int = 1,
        further_queries: Callable[[EvalRunResponse], Collection[str]] | None = None,
    ) -> list[EvalRunResponse]:
        """Run the golden benchmark dataset ``samples`` times and compare each Sample with the
        baseline on its own; one report per Sample, in order.

        The corpus is seeded once. A pinned run that stops reaches no query of the later
        Samples, and their reports say so. ``query_ids`` and ``slices`` limit the run to the
        queries either names; its reports are ``partial`` and have no gate verdict.
        ``further_queries`` limits the Samples after the first to the ids it picks from the first
        one's report. Those reports are ``partial`` too, and picking none draws no more Samples.

        Raises:
            GoldSetError: The Gold Set is invalid or has no such query or Slice.
        """
        ds_file = Path(dataset_path)
        if not ds_file.exists():
            raise FileNotFoundError(f"Evaluation dataset not found at: {ds_file}")

        gold_set = load_gold_set(ds_file)
        baseline = load_baseline(baseline_path)

        queries_data = select_queries(gold_set, query_ids, slices)
        corpus_data = gold_set.corpus

        if not queries_data:
            raise GoldSetError(f"No queries found in dataset: {ds_file}")

        if limit is not None and limit > 0:
            queries_data = queries_data[:limit]

        active_orchestrator = self.orchestrator
        temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
        temp_store: LatticeStore | None = None

        try:
            if use_temp_db and corpus_data:
                logger.info("seeding_ephemeral_eval_database", doc_count=len(corpus_data))
                temp_dir_obj = tempfile.TemporaryDirectory()
                temp_db_path = Path(temp_dir_obj.name) / "eval_ephemeral.db"
                temp_store = LatticeStore(temp_db_path)

                embed_svc = self.embedding_service or self.orchestrator.retrieval.embedding_service
                extractor = self.extractor or EntityExtractor()

                from lattice_rag.ingestion.ingester import DocumentIngester

                ingester = DocumentIngester(
                    store=temp_store,
                    embedding_service=embed_svc,
                    extractor=extractor,
                )

                # Seed documents using batched DocumentIngester
                for doc in corpus_data:
                    await ingester.ingest(doc_id=doc.document_id, title=doc.title, text=doc.text)

                # Same pipeline and orchestrator settings (guardrails, forced hops, graph
                # context in the prompt, answer budget) over the ephemeral store
                active_orchestrator = self.orchestrator.with_retrieval(
                    self.orchestrator.retrieval.with_store(temp_store)
                )

            partial = bool(query_ids or slices)
            used = gold_set_sha256(gold_set)
            reports: list[EvalRunResponse] = []
            for sample in range(samples):
                if sample == 1 and further_queries is not None:
                    chosen = further_queries(reports[0])
                    queries_data = [q for q in queries_data if q.id in chosen]
                    partial = True
                    if not queries_data:
                        break
                reports.append(
                    await self._draw(
                        sample,
                        queries_data,
                        active_orchestrator,
                        baseline,
                        max_concurrency,
                        partial,
                        used,
                    )
                )
            return reports
        finally:
            # Clean up ephemeral resources
            if temp_store is not None:
                with contextlib.suppress(Exception):
                    temp_store.close()

            if temp_dir_obj is not None:
                with contextlib.suppress(Exception):
                    temp_dir_obj.cleanup()

    async def _draw(
        self,
        sample: int,
        queries_data: list[GoldQuery],
        orchestrator: RAGOrchestrator,
        baseline: Baseline,
        max_concurrency: int,
        partial: bool,
        gold_set: str,
    ) -> EvalRunResponse:
        """Run the queries as Sample ``sample``, redraw the Known-Good Queries that need it and
        gate the results. ``gold_set`` is the content hash of the whole Gold Set."""
        pinned = self.pinned
        logger.info("running_eval_suite", total_queries=len(queries_data))
        drawn = await self._answer(sample, queries_data, orchestrator, baseline, max_concurrency)
        reached = [(item, r) for item, r in drawn.outcomes if r is not None]
        not_reached = [item.id for item, r in drawn.outcomes if r is None]
        results = [r for _, r in reached]
        kernel_class = detect_kernel_class()

        # Eval Jobs (no pinned model) draw once: they have no token cap for a redraw to respect
        redraws: list[EvalQueryResult] = []
        pending: list[str] = []
        unresolved = drawn.unresolved
        if (
            pinned is not None
            and not partial
            and not not_reached
            and comparability(results, baseline, kernel_class=kernel_class, gold_set=gold_set)
            is BaselineComparison.VALID
        ):
            again = set(queries_to_redraw(results, baseline, kernel_class))
            items = [q for q in queries_data if q.id in again]
            for further in range(sample + 1, sample + 1 + REDRAWS if items else 0):
                more = await self._answer(further, items, orchestrator, baseline, max_concurrency)
                redraws += [r for _, r in more.outcomes if r is not None]
                pending += [item.id for item, r in more.outcomes if r is None]
                unresolved = unresolved + more.unresolved

        report = apply_gate(
            [item for item, _ in reached],
            results,
            baseline,
            partial=partial,
            kernel_class=kernel_class,
            gold_set=gold_set,
            redraws=redraws,
        )
        if pinned is None:
            return report
        # A stop after the last query (three degraded at the end) missed nothing
        completion = EvalCompletion.COMPLETE
        if not_reached or pending:
            completion = pinned.stopped_for or EvalCompletion.UNRESOLVED
        passed = report.passed_gate
        return msgspec.structs.replace(
            report,
            # Only answers: a blank one or the FAQ/offline fallback is no model's answer
            answers_by_model=model_mix(
                [r for r in [*results, *redraws] if r.error not in NOT_ANSWERS]
            ),
            pinned_model=pinned.member.label,
            completion=completion,
            not_reached=not_reached,
            unresolved=unresolved,
            redraws_pending=list(dict.fromkeys(pending)),
            sample=sample,
            # Stays None for a run without a verdict
            passed_gate=passed and completion is EvalCompletion.COMPLETE,
        )

    async def _answer(
        self,
        sample: int,
        queries_data: list[GoldQuery],
        orchestrator: RAGOrchestrator,
        baseline: Baseline,
        max_concurrency: int,
    ) -> _Drawn:
        """Answer and judge the queries as Sample ``sample``."""
        pinned = self.pinned
        pass_thresholds = baseline.gate_thresholds.pass_thresholds
        # For suites with >5 queries, enforce concurrency 1 and inter-query pacing
        # to avoid Groq 1000 OTPM rate limits
        # A pinned run goes one query at a time, so its pacing sees every call in order
        sequential = pinned is not None or len(queries_data) > 5
        effective_concurrency = 1 if sequential else max_concurrency
        semaphore = asyncio.Semaphore(effective_concurrency)

        # Generation calls the queries from each index on need at least: none for chitchat
        # or a recorded answer
        needed_from_end = accumulate(
            q.slice != "chitchat" and (sample, q.id) not in self.recorded_answers
            for q in reversed(queries_data)
        )
        calls_left = list(needed_from_end)[::-1]
        degraded_in_a_row = 0
        unresolved: list[UnresolvedRequest] = []

        async def _eval_single(item: GoldQuery, idx: int) -> EvalQueryResult | None:
            """The query's result; ``None`` when the pinned run stopped before this query
            was answered."""
            nonlocal degraded_in_a_row
            async with semaphore:
                if pinned is None:
                    if idx > 0 and len(queries_data) > 5:
                        await asyncio.sleep(1.8)
                    return await _evaluate(item, None)
                # The pinned model paces its own calls
                if pinned.stopped_for is not None or pinned.short_of_requests(calls_left[idx]):
                    return None
                with pinned.watch() as watch:
                    result = await _evaluate(item, watch)
                if watch.unresolved is not None:
                    unresolved.append(UnresolvedRequest(item.id, watch.unresolved))
                    return None
                if watch.stopped or result is None:
                    return None
                degraded = result.error == EvalQueryError.PROVIDER_DEGRADED
                # A replayed answer says nothing about the provider, so it leaves the count
                if not watch.replayed:
                    degraded_in_a_row = degraded_in_a_row + 1 if degraded else 0
                if degraded_in_a_row >= PROVIDER_DOWN_AFTER:
                    pinned.stop(EvalCompletion.PROVIDER_DOWN)
                return msgspec.structs.replace(
                    result,
                    replayed=watch.replayed,
                    saved_usage=watch.saved,
                    generation_key=watch.generation_key,
                    judgment_key=watch.judgment_key,
                    decision_keys=watch.decision_keys,
                    prompt_key=watch.prompt_key,
                )

        async def _evaluate(item: GoldQuery, watch: QueryWatch | None) -> EvalQueryResult | None:
            """The query's result; ``None`` when it needs a request that may not be made."""
            query = item.query
            usage: UsageByModel = {}

            try:
                # Bypass Tier 1 so every query is freshly evaluated and eval
                # answers (possibly from the ephemeral corpus) never reach users
                pipeline_state = await orchestrator.run(query, use_cache=False)
                usage = pipeline_state.usage_by_model
                if pipeline_state.degraded and (watch is None or watch.retryable):
                    # No pool member answered: one retry after a pause; a still
                    # degraded answer fails the query.
                    # The pause keeps the semaphore slot on purpose: releasing it would
                    # let the next query call Groq inside the same rate-limit window
                    # the pause is waiting out.
                    await self._sleep(self.degraded_retry_delay)
                    pipeline_state = await orchestrator.run(query, use_cache=False)
                    usage = merge_usage([usage, pipeline_state.usage_by_model])
            except Exception as e:
                # A pipeline error fails the query; it is never judged as an answer
                logger.error(
                    "eval_query_execution_failed",
                    **query_fingerprint(query),
                    error=sanitize_error_detail(str(e)),
                )
                return EvalQueryResult(
                    query=query,
                    passed=False,
                    error=PIPELINE_ERROR,
                    usage_by_model=usage,
                )

            if watch is not None and watch.unresolved is not None:
                return None
            chosen_route = cast("Route", pipeline_state.route)
            route_verified = pipeline_state.route_verified
            provider = pipeline_state.provider
            model = pipeline_state.model
            graph_recall = graph_recall_of(item.expected_entities, pipeline_state.graph_context)

            def failed(
                error: EvalQueryError,
                *,
                by_provider: GenerationProvider | None = provider,
                by_model: str | None = model,
            ) -> EvalQueryResult:
                """A failed, unjudged result for a query whose pipeline ran, attributed to
                the pipeline's provider and model unless ``by_provider``/``by_model`` say."""
                return EvalQueryResult(
                    query=query,
                    passed=False,
                    error=error,
                    chosen_route=chosen_route,
                    route_verified=route_verified,
                    provider=by_provider,
                    model=by_model,
                    graph_recall=graph_recall,
                    usage_by_model=usage,
                )

            if pipeline_state.degraded and watch is not None and watch.no_answer_text:
                # The pinned model answered, without text: not the provider being down
                logger.error(
                    "eval_query_no_answer_text", **query_fingerprint(query), model=watch.model
                )
                return failed(
                    EvalQueryError.NO_ANSWER_TEXT,
                    by_provider=watch.provider,
                    by_model=watch.model,
                )
            if pipeline_state.degraded:
                logger.error(
                    "eval_query_provider_degraded",
                    **query_fingerprint(query),
                    provider=provider,
                    model=model,
                )
                return failed(EvalQueryError.PROVIDER_DEGRADED)

            try:
                judged = await self.evaluator.evaluate_query(
                    query=query,
                    retrieved_chunks=pipeline_state.filtered_chunks,
                    generated_answer=pipeline_state.answer,
                    ground_truth=item.reference_answer,
                    metrics=metrics_for_slice(item.slice),
                    thresholds=pass_thresholds,
                    # Judge the graph the generator received, not the whole traversal
                    graph_context=pipeline_state.prompt_graph_context,
                )
                return msgspec.structs.replace(
                    judged,
                    chosen_route=chosen_route,
                    route_verified=route_verified,
                    provider=provider,
                    model=model,
                    graph_recall=graph_recall,
                    usage_by_model=usage,
                    unverified=pipeline_state.unverified,
                )
            except Exception as e:
                if watch is not None and watch.unresolved is not None:
                    return None
                # Fail the query rather than aborting the run
                logger.error(
                    "eval_query_scoring_failed",
                    **query_fingerprint(query),
                    error=sanitize_error_detail(str(e)),
                )
                return failed(JUDGE_ERROR)

        async def _eval_labelled(item: GoldQuery, idx: int) -> EvalQueryResult | None:
            # Each query's calls carry its id and Sample, for an Eval Recording to label its entries
            with working_on(item.id, sample):
                return await _eval_single(item, idx)

        tasks = [_eval_labelled(q, idx) for idx, q in enumerate(queries_data)]
        outcomes = [
            (item, None if r is None else msgspec.structs.replace(r, query_id=item.id))
            for item, r in zip(queries_data, await asyncio.gather(*tasks), strict=True)
        ]
        return _Drawn(outcomes, unresolved)

    @staticmethod
    def format_markdown_report(report: EvalRunResponse) -> str:
        """Format an evaluation run response into a clean Markdown audit summary."""
        status_badge = "✅ PASSED" if report.passed_gate else "❌ REGRESSION DETECTED"
        gate_status = "PASSED" if report.passed_gate else "FAILED"
        if report.partial:
            status_badge = "PARTIAL"
            gate_status = "NOT DECIDED (partial run)"
        elif report.passed_gate is None:
            status_badge = "⚠️ NOT COMPARABLE"
            gate_status = "NOT DECIDED (not comparable with the baseline)"
        if report.completion != EvalCompletion.COMPLETE:
            status_badge = "⚠️ INCOMPLETE"
            gate_status = "NOT DECIDED (incomplete run)"
        lines = [
            f"# Evaluation Gate Audit Report: {status_badge}",
            "",
            f"- **Total Queries**: {report.total_queries}",
            f"- **Failed Queries** (not judged): {report.failed_queries}",
            f"- **Mean Faithfulness**: {_fmt(report.mean_faithfulness)}",
            f"- **Mean Context Precision**: {_fmt(report.mean_context_precision)}",
            f"- **Mean Answer Relevance**: {_fmt(report.mean_answer_relevance)}",
            f"- **Mean Answer Correctness**: {_fmt(report.mean_answer_correctness)}",
            *_route_accuracy_lines(report),
            *_graph_recall_lines(report),
            *_pinned_lines(report),
            *_model_mix_lines(report),
            *_token_lines(report),
            *_regression_lines(report),
            *_comparison_lines(report),
            *_floor_lines(report),
            f"- **Gate Status**: {gate_status}",
            "",
            "## Query Breakdown",
            "",
            "| Query | Model | Answer | Faithfulness | Precision | Relevance | Correctness | Tokens | Passed |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for res in report.results:
            q_short = (res.query[:50] + "...") if len(res.query) > 50 else res.query
            status = "✅" if res.passed else f"❌ {res.error or ''}".rstrip()
            lines.append(
                f"| {q_short} | {answered_by(res.provider, res.model) or '-'} | {answer_origin(res)} "
                f"| {_fmt(res.faithfulness, 3)} | {_fmt(res.context_precision, 3)} "
                f"| {_fmt(res.answer_relevance, 3)} | {_fmt(res.answer_correctness, 3)} "
                f"| {_format_total(total_usage(res.usage_by_model), '-')} | {status} |"
            )
        return "\n".join(lines)

    @staticmethod
    def export_report_json(
        report: EvalRunResponse, output_path: str | Path = "eval_run_report.json"
    ) -> Path:
        """Export evaluation report to JSON file."""
        import msgspec

        out = Path(output_path)
        payload = msgspec.json.encode(report)
        out.write_bytes(payload)
        logger.info("eval_report_exported", path=str(out))
        return out


def graph_recall_of(expected: list[str], graph_context: object) -> float | None:
    """Share of ``expected`` entity names among the graph context's Entity names.

    ``None`` when the query lists no expected entities. A missing or malformed graph
    context surfaced no Entities, so its recall is 0.0.
    """
    wanted = {normalize_entity_name(e) for e in expected}
    if not wanted:
        return None
    nodes = graph_context.get("nodes") if isinstance(graph_context, dict) else None
    surfaced = {
        normalize_entity_name(str(n["name"]))
        for n in nodes or []
        if isinstance(n, dict) and n.get("name")
    }
    return round(len(wanted & surfaced) / len(wanted), 4)


def replay_summary(report: EvalRunResponse) -> str | None:
    """How many answers were replayed and the tokens that saved; ``None`` when the run
    answered nothing through an Eval Recording."""
    drawn = [*report.results, *report.redraws]
    replayed = [r.replayed for r in drawn if r.replayed is not None]
    if not replayed:
        return None
    saved = _format_total(report.saved_usage, "n/a" if any(replayed) else "0")
    return f"{sum(replayed)} replayed, {len(replayed) - sum(replayed)} fresh; tokens saved: {saved}"


def answer_origin(result: EvalQueryResult) -> str:
    """``replayed`` or ``fresh``; ``-`` when no answer came through an Eval Recording."""
    return "-" if result.replayed is None else "replayed" if result.replayed else "fresh"


def _pinned_lines(report: EvalRunResponse) -> list[str]:
    if report.pinned_model is None:
        return []
    lines = [f"- **Pinned Eval Model**: {report.pinned_model}"]
    if report.completion != EvalCompletion.COMPLETE:
        lines.append(
            f"- **Incomplete** ({INCOMPLETE_REASONS[report.completion]}): {missing_summary(report)}"
        )
        lines += [f"  - {line}" for line in unresolved_lines(report)]
    return lines


def missing_summary(report: EvalRunResponse) -> str:
    """The queries an incomplete run never answered, or did not finish redrawing."""
    missing = [
        (report.not_reached, "query", "queries", "not reached"),
        (report.redraws_pending, "redraw", "redraws", "not finished"),
    ]
    return "; ".join(
        f"{_plural(len(ids), one, many)} {what}: {', '.join(ids)}"
        for ids, one, many, what in missing
        if ids
    )


def unresolved_lines(report: EvalRunResponse) -> list[str]:
    """One line per kind of request that was missing, naming the queries that needed it."""
    by_kind: dict[RecordKind, list[str]] = {}
    for request in report.unresolved:
        by_kind.setdefault(request.kind, []).append(request.query_id)
    return [f"unresolved {kind}: {', '.join(ids)}" for kind, ids in by_kind.items()]


def _model_mix_lines(report: EvalRunResponse) -> list[str]:
    if not report.answers_by_model:
        return ["- **Model Mix** (answers per model): none generated"]
    return ["- **Model Mix** (answers per model):"] + [
        f"  - {who}: {n}" for who, n in report.answers_by_model.items()
    ]


def _format_count(tokens: int | None) -> str:
    return "n/a" if tokens is None else f"{tokens:,}"


def _format_total(usage: TokenUsage | None, missing: str = "n/a") -> str:
    return _format_count(usage.total) if usage else missing


def token_summary(report: EvalRunResponse) -> tuple[str, list[str]]:
    """The run's total tokens and one line per model.

    Notes the answers whose own model reported no usage. A failed call that reported none (a
    timeout) is not noted, so the total can be slightly low.
    """
    unreported = sum(
        not r.replayed
        and r.model is not None
        and answered_by(r.provider, r.model) not in r.usage_by_model
        for r in [*report.results, *report.redraws]
    )
    note = f" ({_plural(unreported, 'answer')} reported no usage)" if unreported else ""
    per_model = []
    for who, usage in report.usage_by_model.items():
        detail = (
            f"prompt {_format_count(usage.prompt)}, completion {_format_count(usage.completion)}"
        )
        if usage.reasoning is not None:
            detail += f", of which reasoning {_format_count(usage.reasoning)}"
        per_model.append(f"{who}: {_format_total(usage)} ({detail})")
    return f"{_format_total(report.total_usage)}{note}", per_model


def _token_lines(report: EvalRunResponse) -> list[str]:
    total, per_model = token_summary(report)
    lines = [f"- **Tokens**: {total}", *(f"  - {line}" for line in per_model)]
    if (replay := replay_summary(report)) is not None:
        lines.append(f"- **Answers**: {replay}")
    return lines


def _plural(n: int, noun: str, plural: str | None = None) -> str:
    return f"{n} {noun if n == 1 else plural or noun + 's'}"


def _graph_recall_lines(report: EvalRunResponse) -> list[str]:
    scored = report.graph_recall_scored
    lines = [
        f"- **Graph Recall** (advisory, unjudged): {_fmt(report.graph_recall)} over "
        f"{_plural(scored, 'query', 'queries')} with expected entities"
    ]
    lines += [
        f"  - {name}: {_fmt(rec)}" for name, rec in sorted(report.graph_recall_by_slice.items())
    ]
    return lines


def _regression_lines(report: EvalRunResponse) -> list[str]:
    if report.regression_delta is None:
        return []
    return [f"- **Regression Delta**: {report.regression_delta:+.4f}"]


def difference_lines(report: EvalRunResponse) -> list[str]:
    """Each metric's mean difference from a version 3 baseline, and the queries behind it."""
    lines = [
        f"{metric}: {d.mean:+.4f} ± {d.standard_error:.4f} "
        f"({d.changed} of {_plural(d.queries, 'query', 'queries')} changed)"
        for metric, d in report.metric_differences.items()
    ]
    drops = [
        (min(r.differences.values()), r.query_id)
        for r in report.results
        if r.changed and r.differences
    ]
    if lines and drops:
        named = [f"{q} ({drop:+.4f})" for drop, q in sorted(drops, key=lambda d: d[0])]
        more = len(named) - CHANGED_SHOWN
        lines.append(
            f"changed, largest drop first: {', '.join(named[:CHANGED_SHOWN])}"
            f"{f' and {more} more' if more > 0 else ''}"
        )
    return lines


def _comparison_lines(report: EvalRunResponse) -> list[str]:
    if report.comparison is not BaselineComparison.VALID:
        reason = NOT_COMPARABLE_REASONS[report.comparison]
        return [f"- **The baseline comparison is not valid**: {reason}"]
    lines = difference_lines(report)
    if not lines:
        return []
    return [
        "- **Difference from the baseline** (mean ± standard error):",
        *(f"  - {line}" for line in lines),
    ]


def _floor_lines(report: EvalRunResponse) -> list[str]:
    if report.floor_rule == FloorRule.KNOWN_GOOD:
        rule = "Known-Good Queries only (others below it are Known-Weak, reported)"
    else:
        rule = "any query (baseline has no known_good)"
    lines = [f"- **Query Floor Rule**: {rule}"]
    if report.floor_failures:
        # Only a complete run that is compared with the baseline fails on them
        decided = report.passed_gate is not None and report.completion is EvalCompletion.COMPLETE
        failing = "below the floor, failing" if decided else "below the floor"
        lines.append(f"  - {failing}: {', '.join(report.floor_failures)}")
    if report.redraws:
        redrawn = dict.fromkeys(r.query_id or r.query for r in report.redraws)
        lines.append(
            "  - redrawn twice, judged on the median of three Samples: "
            f"{', '.join(q for q in redrawn if q not in report.redraws_pending) or 'none finished'}"
        )
    if report.known_weak:
        lines.append(f"  - Known-Weak, not failing: {', '.join(report.known_weak)}")
    return lines


def _route_accuracy_lines(report: EvalRunResponse) -> list[str]:
    excluded = [
        _plural(report.route_accuracy_unverified, "unverified fallback route"),
        _plural(report.route_accuracy_errored, "pipeline error"),
    ]
    lines = [
        f"- **Route Accuracy**: {_fmt(report.route_accuracy)} over "
        f"{report.route_accuracy_scored} routed "
        f"{'query' if report.route_accuracy_scored == 1 else 'queries'}"
        f" (not scored: {', '.join(excluded)}; chitchat Slice excluded)"
    ]
    floor = report.route_accuracy_floor
    if floor is not None and report.route_accuracy is not None:
        status = "met" if report.route_accuracy >= floor else "MISSED"
        lines.append(f"  - advisory floor {floor:.2f}: {status}")
    lines += [
        f"  - {name}: {_fmt(acc)}" for name, acc in sorted(report.route_accuracy_by_slice.items())
    ]
    lines += [
        f"  - misroute {m.query_id} ({m.slice}): chose {m.chosen_route}, expected {m.expected_route}"
        for m in report.misroutes
    ]
    return lines
