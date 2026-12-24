"""Prompt Drift: which Gold Set queries would send the Pinned Eval Model another request than
their baseline recorded, found without keys or calls (#82, ADR-0007).

Each query runs through the real pipeline as a planning pass (``eval/plan.py``) over a stand-in
recording: the Decision Ledger's Route and Noul decisions, and the baseline's Sample 0 prompts.
A decision the ledger lacks is assumed so that the pass can go on and estimate the cost, but its
query is *unresolved*, whatever prompt the assumption leads to.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final, cast

import msgspec
import structlog

from lattice_rag.api.dtos import BaselineComparison
from lattice_rag.eval.cost import TokenEstimator
from lattice_rag.eval.current_query import working_on
from lattice_rag.eval.gate import Baseline, load_baseline
from lattice_rag.eval.gold_set import GoldQuery, GoldSet, gold_set_sha256
from lattice_rag.eval.hermetic import detect_kernel_class
from lattice_rag.eval.ledger import DecisionLedger, LedgerEntry, load_ledger_of
from lattice_rag.eval.pinned_model import PinnedModel
from lattice_rag.eval.plan import MissingDecision, RunPlan
from lattice_rag.eval.recording import Entry, EvalRecording
from lattice_rag.eval.runner import NOT_COMPARABLE_REASONS
from lattice_rag.ingestion.ingester import DocumentIngester
from lattice_rag.security import query_fingerprint, sanitize_error_detail
from lattice_rag.vocabulary import GraphContextMode, RecordKind, Route, Slice

if TYPE_CHECKING:
    from lattice_rag.orchestration.graph import RAGOrchestrator
    from lattice_rag.orchestration.state import PipelineState
    from lattice_rag.retrieval.embeddings import EmbeddingService
    from lattice_rag.storage.db import LatticeStore
    from lattice_rag.storage.extract import EntityExtractor

logger = structlog.get_logger(__name__)

# Stands in for a recorded answer, whose text drift does not need
_RECORDED: Final = "(recorded)"


class DriftStatus(StrEnum):
    """How a query's generation request compares with the one the baseline recorded."""

    UNCHANGED = "unchanged"
    CHANGED = "changed"
    # It needs a decision the Decision Ledger lacks, its pipeline failed or fell back, or the
    # baseline has no results for it on this Kernel Class
    UNRESOLVED = "unresolved"


class QueryDrift(msgspec.Struct, frozen=True):
    """One generated query. ``tokens`` estimates what answering it again would cost."""

    query_id: str
    slice: Slice
    # The Route taken: the Expected Route where Jev's is unknown, None where the pipeline failed
    route: Route | None
    status: DriftStatus
    tokens: int
    failed: bool = False
    # The baseline has no results for it on this Kernel Class since a change was accepted
    no_entry: bool = False
    # Keys of the decisions it lacks and of the generation request it leads to: none where no
    # model is asked, and None if it failed. While a decision is lacking, that generation request
    # is a guess: the real one depends on the decision and on how the code uses it
    requests: list[str] | None = None


class DriftReport(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """The queries that a model answers or answered in the baseline, in Gold Set order.
    ``lattice-rag drift --output`` writes it."""

    kernel_class: str | None
    queries: list[QueryDrift] = []
    # Every decision the Decision Ledger lacks, for `lattice-rag fill-ledger`
    missing: list[MissingDecision] = []
    # Why nothing can be said about any query, if so
    unknown: str | None = None
    # The commit it is about, where the environment names one (GitHub Actions)
    commit: Annotated[str, msgspec.Meta(pattern="^[0-9a-f]{40}$")] | None = None

    def with_status(self, *wanted: DriftStatus) -> list[QueryDrift]:
        return [q for q in self.queries if q.status in wanted]

    @property
    def affected(self) -> list[QueryDrift]:
        """Everything not known to be unchanged."""
        return self.with_status(DriftStatus.CHANGED, DriftStatus.UNRESOLVED)

    @property
    def tokens(self) -> int:
        """Estimated generation tokens to answer the affected queries again, once each."""
        return sum(q.tokens for q in self.affected)


class DriftReference(msgspec.Struct, frozen=True):
    """What the code is compared with: a baseline on one Kernel Class, and its ledger."""

    kernel_class: str
    ledger: DecisionLedger
    # Gold Set id -> key of the generation request its Sample 0 sent
    prompts: dict[str, str]
    # Gold Set ids the baseline has no entry for on this class
    missing: frozenset[str] = frozenset()

    def recording(self) -> EvalRecording:
        """The ledger's decisions and the baseline's prompts as a recording to plan over."""
        decisions = [_decision(e) for e in self.ledger.entries()]
        return EvalRecording.standing_in([*decisions, *map(_prompt, self.prompts.values())])


class UnknownDriftError(Exception):
    """Nothing can be said about any query. This is a result, not a failure."""


def unknown_drift(reason: str) -> DriftReport:
    """The report when nothing can be said about any query."""
    return DriftReport(detect_kernel_class(), unknown=reason)


def load_reference(
    baseline_path: Path, gold_set: GoldSet, configured: GraphContextMode
) -> tuple[Baseline, DriftReference]:
    """The baseline at ``baseline_path``, and what to compare this checkout with on this CPU.

    ``configured`` is the graph context mode this checkout runs with by default. Pass ``OFF``
    when the caller forces a mode instead.

    Raises:
        BaselineError: The baseline or its ledger is malformed (or they do not match).
        FileNotFoundError: There is no baseline.
        UnknownDriftError: No comparison is possible.
    """
    baseline = load_baseline(baseline_path)
    # Before any reason for "unknown": a malformed ledger is an error on every machine
    ledger = load_ledger_of(baseline_path, baseline)
    kernel_class = detect_kernel_class()
    prompts = _prompts(baseline, gold_set, kernel_class)
    # Decided in #71 §9: a new default needs its own look (#65), not a list of changed prompts
    if configured is not GraphContextMode.OFF:
        raise UnknownDriftError(
            f"GRAPH_CONTEXT_IN_PROMPT is `{configured}`; name a mode with --graph-context to "
            "compare it"
        )
    assert kernel_class is not None and baseline.sampled is not None, "the baseline covers it"
    missing = frozenset(baseline.sampled.missing(kernel_class))
    return baseline, DriftReference(kernel_class, ledger, prompts, missing)


def _prompts(baseline: Baseline, gold_set: GoldSet, kernel_class: str | None) -> dict[str, str]:
    sampled = baseline.sampled
    if sampled is None:
        raise UnknownDriftError(
            f"the baseline is version {baseline.version}, which records no prompts; it takes a version 3 "
            "one from `lattice-rag measure-baseline`"
        )
    if baseline.pinned_model != sampled.pinned_model:
        raise UnknownDriftError(NOT_COMPARABLE_REASONS[BaselineComparison.OTHER_MODEL])
    if gold_set_sha256(gold_set) != sampled.gold_set_sha256:
        raise UnknownDriftError(NOT_COMPARABLE_REASONS[BaselineComparison.OTHER_GOLD_SET])
    if kernel_class not in sampled.requests:
        reason = NOT_COMPARABLE_REASONS[BaselineComparison.UNKNOWN_KERNEL_CLASS]
        raise UnknownDriftError(f"{reason}; this CPU's is {kernel_class or 'not a known one'}")
    return sampled.prompts(kernel_class)


async def seed_corpus(
    store: LatticeStore,
    embedding_service: EmbeddingService,
    extractor: EntityExtractor,
    gold_set: GoldSet,
) -> None:
    """Seed ``store`` exactly as the eval that measured the baseline did.

    Entities matter even while graph context is off: LatticeDB's BM25 finds other Chunks in a
    database without them. Seeded without, 2 of the Gold Set's 80 generated queries came out
    unresolved on unmodified code (2026-12-23, ARM).
    """
    ingester = DocumentIngester(
        store=store, embedding_service=embedding_service, extractor=extractor
    )
    for doc in gold_set.corpus:
        await ingester.ingest(doc_id=doc.document_id, title=doc.title, text=doc.text)


async def find_drift(
    orchestrator: RAGOrchestrator,
    pinned: PinnedModel,
    recording: EvalRecording,
    reference: DriftReference,
    queries: Sequence[GoldQuery],
) -> DriftReport:
    """Rebuild each query's prompt and compare it with ``reference``.

    ``orchestrator`` and ``pinned`` were built over ``recording``
    (:meth:`DriftReference.recording`). No provider is called.
    """
    plan = RunPlan({q.id: q.expected_route for q in queries}, TokenEstimator())
    with recording.planning(plan):
        found = [await _query_drift(q, orchestrator, pinned, plan, reference) for q in queries]
    drifts = [q for q in found if q is not None]
    return DriftReport(reference.kernel_class, drifts, plan.decisions)


async def _query_drift(
    q: GoldQuery,
    orchestrator: RAGOrchestrator,
    pinned: PinnedModel,
    plan: RunPlan,
    reference: DriftReference,
) -> QueryDrift | None:
    """The query's drift; ``None`` when no model answered it in the baseline or would now."""
    before = plan.tokens
    route: Route | None = None
    failed = True
    with working_on(q.id), pinned.watch() as watch:
        try:
            state = await orchestrator.run(q.query, use_cache=False)
            route = cast("Route", state.route)
            failed = state.degraded or _fell_back(state, orchestrator)
        except Exception as e:
            logger.error(
                "drift_query_failed",
                **query_fingerprint(q.query),
                error=sanitize_error_detail(str(e)),
            )
    recorded = reference.prompts.get(q.id)
    asks_anew = q.id in plan.missing().get(RecordKind.GENERATION, ())
    no_entry = q.id in reference.missing
    if no_entry or failed or q.id in plan.approximate_for:
        status = DriftStatus.UNRESOLVED
    elif asks_anew or watch.generation_key != recorded:
        status = DriftStatus.CHANGED
    elif recorded is None:
        return None
    else:
        status = DriftStatus.UNCHANGED
    requests = list(plan.requests.get(q.id, ()))
    if watch.generation_key is not None:
        requests.append(watch.generation_key)
    return QueryDrift(
        query_id=q.id,
        slice=q.slice,
        route=route,
        status=status,
        tokens=plan.tokens - before,
        failed=failed,
        no_entry=no_entry,
        requests=None if failed else requests,
    )


def _fell_back(state: PipelineState, orchestrator: RAGOrchestrator) -> bool:
    """Whether a Route or Noul decision could not be made, so the pipeline went on with its
    fallback: `hybrid`, or every candidate Chunk. That can lead to the baseline's prompt and is
    still no answer from Jev. A Route configured to skip the guardrail did not fall back."""
    if not state.route_verified:
        return True
    guardrails = orchestrator.retrieval.guardrails
    return state.unverified and guardrails.for_route(cast("Route", state.route)) is not None


def _decision(entry: LedgerEntry) -> Entry:
    """A ledger entry in an Eval Recording's shape, with Jev's answers as it sent them."""
    kind = RecordKind(entry.kind)
    answers: dict[str, Any] = {
        name: (
            {"type": "noul", "noul": a}
            if isinstance(a, float)
            else {"type": "choice", **msgspec.structs.asdict(a)}
        )
        for name, a in entry.answers.items()
    }
    return _stand_in(entry.key, kind, answers, {"input_tokens": 0, "output_tokens": 0})


def _prompt(key: str) -> Entry:
    return _stand_in(key, RecordKind.GENERATION, {"answer": _RECORDED}, {})


def _stand_in(
    key: str, kind: RecordKind, response: dict[str, Any], usage: dict[str, int | None]
) -> Entry:
    return Entry(
        key=key,
        kind=kind,
        requested_model="",
        response_model="",
        response=response,
        usage=usage,
        time="",
        latency_ms=0.0,
    )


def drift_lines(report: DriftReport) -> list[str]:
    """The report in words: the affected queries, then what they come to."""
    lines = []
    affected = report.affected
    if affected:
        lines += [f"{'Query ID':<12} {'Slice':<14} {'Route':<16} {'Status':<11} Tokens", "-" * 62]
    lines += [
        f"{q.query_id:<12} {q.slice:<14} {q.route or '-':<16} {q.status:<11} ~{q.tokens:,}"
        for q in affected
    ]
    if affected:
        lines.append("")
    changed, unresolved = (
        report.with_status(s) for s in (DriftStatus.CHANGED, DriftStatus.UNRESOLVED)
    )
    lines.append(
        f"Affected: {len(affected)} of {len(report.queries)} generated queries "
        f"({len(changed)} changed, {len(unresolved)} unresolved)"
    )
    return lines + drift_notes(report)


def drift_notes(report: DriftReport) -> list[str]:
    """What the affected queries come to, and why some are unresolved."""
    affected = report.affected
    notes = []
    if affected:
        notes.append(f"Answering them again: ~{report.tokens:,} generation tokens per Sample")
    unresolved = report.with_status(DriftStatus.UNRESOLVED)
    if any(not (q.no_entry or q.failed) for q in unresolved):
        notes.append(
            "Unresolved: the prompt depends on a decision Jev has not been asked for. Tokens "
            "assume the Expected Route, and every candidate Chunk kept"
        )
    if no_entry := ", ".join(q.query_id for q in affected if q.no_entry):
        notes.append(
            f"No results on this Kernel Class since a change was accepted: {no_entry} (add the "
            "class again with `lattice-rag measure-baseline --add-kernel-class`)"
        )
    if failed := ", ".join(q.query_id for q in affected if q.failed):
        notes.append(f"Pipeline failed for: {failed} (see the log)")
    return notes
