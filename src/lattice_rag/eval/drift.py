"""Prompt Drift: which Gold Set queries would send the Pinned Eval Model another request than
their baseline recorded, found without keys or calls (#82, ADR-0007).

Each query runs through the real pipeline as a planning pass (``eval/plan.py``) over a stand-in
recording: the Decision Ledger's Route and Noul decisions, and the baseline's Sample 0 prompts.
A decision the ledger lacks is assumed so that the pass can go on and estimate the cost, but its
query is *unresolved*, whatever prompt the assumption leads to.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import msgspec
import structlog

from lattice_rag.api.dtos import BaselineComparison
from lattice_rag.eval.cost import TokenEstimator
from lattice_rag.eval.current_query import working_on
from lattice_rag.eval.gate import Baseline, SampledMeasurement, load_baseline
from lattice_rag.eval.gold_set import GoldQuery, GoldSet, gold_set_sha256
from lattice_rag.eval.hermetic import NoEntities, detect_kernel_class
from lattice_rag.eval.ledger import DecisionLedger, LedgerEntry, load_ledger_of
from lattice_rag.eval.pinned_model import PinnedModel
from lattice_rag.eval.plan import RunPlan
from lattice_rag.eval.recording import Entry, EvalRecording
from lattice_rag.eval.runner import NOT_COMPARABLE_REASONS
from lattice_rag.ingestion.ingester import DocumentIngester
from lattice_rag.security import query_fingerprint, sanitize_error_detail
from lattice_rag.vocabulary import GraphContextMode, RecordKind, Route, Slice

if TYPE_CHECKING:
    from lattice_rag.orchestration.graph import RAGOrchestrator
    from lattice_rag.retrieval.embeddings import EmbeddingService
    from lattice_rag.storage.db import LatticeStore

logger = structlog.get_logger(__name__)

# Stands in for a recorded answer, whose text drift does not need
_RECORDED: Final = "(recorded)"


class DriftStatus(StrEnum):
    """How a query's generation request compares with the one the baseline recorded."""

    UNCHANGED = "unchanged"
    CHANGED = "changed"
    # It needs a decision the Decision Ledger lacks, or its pipeline failed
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


class DriftReport(msgspec.Struct, frozen=True):
    """The queries that a model answers or answered in the baseline, in Gold Set order."""

    kernel_class: str
    queries: list[QueryDrift]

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

    def recording(self) -> EvalRecording:
        """The ledger's decisions and the baseline's prompts as a recording to plan over."""
        decisions = [_decision(e) for e in self.ledger.entries()]
        return EvalRecording.standing_in([*decisions, *map(_prompt, self.prompts.values())])


class UnknownDriftError(Exception):
    """Nothing can be said about any query. This is a result, not a failure."""


def load_reference(
    baseline_path: Path,
    gold_set: GoldSet,
    *,
    graph_context: GraphContextMode,
    forced: bool,
) -> tuple[Baseline, DriftReference]:
    """The baseline at ``baseline_path``, and what to compare this checkout with on this CPU.

    ``graph_context`` is the mode that applies, and ``forced`` whether it was asked for on the
    command line instead of coming from the configuration.

    Raises:
        BaselineError: The baseline or its ledger is malformed (or they do not match).
        FileNotFoundError: There is no baseline.
        UnknownDriftError: No comparison is possible.
    """
    baseline = load_baseline(baseline_path)
    # Before any reason for "unknown": a malformed ledger is an error on every machine
    ledger = load_ledger_of(baseline_path, baseline)
    kernel_class = detect_kernel_class()
    prompts = _prompts(baseline.sampled, baseline.version, gold_set, kernel_class)
    # `on` adds its rule to every prompt, whatever the graph. In every other case only the graph
    # itself tells whether a prompt moved
    if graph_context is not GraphContextMode.OFF and not (
        forced and graph_context is GraphContextMode.ON
    ):
        raise UnknownDriftError(
            f"graph context is `{graph_context}`, and this check seeds no entities, so it cannot "
            "build those prompts"
        )
    assert kernel_class is not None, "the baseline covers it"
    return baseline, DriftReference(kernel_class, ledger, prompts)


def _prompts(
    sampled: SampledMeasurement | None, version: str, gold_set: GoldSet, kernel_class: str | None
) -> dict[str, str]:
    if sampled is None:
        raise UnknownDriftError(
            f"the baseline is version {version}, which records no prompts; it takes a version 3 "
            "one from `lattice-rag measure-baseline`"
        )
    if gold_set_sha256(gold_set) != sampled.gold_set_sha256:
        raise UnknownDriftError(NOT_COMPARABLE_REASONS[BaselineComparison.OTHER_GOLD_SET])
    if kernel_class not in sampled.requests:
        reason = NOT_COMPARABLE_REASONS[BaselineComparison.UNKNOWN_KERNEL_CLASS]
        raise UnknownDriftError(f"{reason}; this CPU's is {kernel_class or 'not a known one'}")
    return sampled.prompts(kernel_class)


async def seed_corpus(
    store: LatticeStore, embedding_service: EmbeddingService, gold_set: GoldSet
) -> None:
    """Seed ``store`` without entities, as the Hermetic Tier does: they change no Chunk, and
    reach no prompt while graph context is off."""
    ingester = DocumentIngester(
        store=store, embedding_service=embedding_service, extractor=NoEntities()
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
    return DriftReport(reference.kernel_class, [q for q in found if q is not None])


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
    with working_on(q.id), pinned.watch() as watch:
        try:
            state = await orchestrator.run(q.query, use_cache=False)
            route, failed = cast("Route", state.route), state.degraded
        except Exception as e:
            logger.error(
                "drift_query_failed",
                **query_fingerprint(q.query),
                error=sanitize_error_detail(str(e)),
            )
            failed = True
    recorded = reference.prompts.get(q.id)
    asks_anew = q.id in plan.missing().get(RecordKind.GENERATION, ())
    if failed or q.id in plan.approximate_for:
        status = DriftStatus.UNRESOLVED
    elif asks_anew or watch.generation_key != recorded:
        status = DriftStatus.CHANGED
    elif recorded is None:
        return None
    else:
        status = DriftStatus.UNCHANGED
    return QueryDrift(q.id, q.slice, route, status, plan.tokens - before, failed)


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


def drift_lines(report: DriftReport, *, graph_forced_on: bool = False) -> list[str]:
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
    if affected:
        without = ", without the graph's own" if graph_forced_on else ""
        lines.append(
            f"Answering them again: ~{report.tokens:,} generation tokens per Sample{without}"
        )
    if unresolved:
        lines.append(
            "Unresolved: the prompt depends on a decision Jev has not been asked for. Tokens "
            "assume the Expected Route, and every candidate Chunk kept"
        )
    lines += _failed_line(q.query_id for q in affected if q.failed)
    return lines


def _failed_line(ids: Iterable[str]) -> list[str]:
    names = ", ".join(ids)
    return [f"Pipeline failed for: {names} (see the log)"] if names else []
