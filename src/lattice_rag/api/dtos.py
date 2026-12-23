from __future__ import annotations

from datetime import datetime  # noqa: TC003  (msgspec resolves annotations at runtime)
from enum import StrEnum
from typing import Annotated, Any

import msgspec

from lattice_rag.token_usage import TokenUsage  # noqa: TC001  (msgspec, at runtime)

# Lives in ``vocabulary`` so generation never imports the API layer; re-exported for the
# wire DTOs that carry it.
from lattice_rag.vocabulary import GenerationProvider as GenerationProvider
from lattice_rag.vocabulary import (  # noqa: TC001  (msgspec resolves annotations at runtime)
    RecordKind,
    Route,
    Slice,
)

# Request size bounds: keep user-supplied text small enough that embedding,
# GLiNER extraction, and LLM prompts stay bounded per request.
MAX_QUERY_CHARS = 2_000
MAX_DOCUMENT_CHARS = 200_000

QueryText = Annotated[str, msgspec.Meta(min_length=1, max_length=MAX_QUERY_CHARS)]
DOCUMENT_ID_PATTERN = r"^[\w.-]{1,128}$"
DocumentId = Annotated[str, msgspec.Meta(pattern=DOCUMENT_ID_PATTERN)]

# ADR-0001: the deployed instance serves a Seeded Database from ephemeral disk
RUNTIME_DOCUMENT_PERSISTENCE = (
    "ephemeral: on the deployed instance, documents ingested at runtime do not survive "
    "a restart or redeploy; durable content is added with `lattice-rag seed` at build time"
)
Title = Annotated[str, msgspec.Meta(min_length=1, max_length=512)]
DocumentText = Annotated[str, msgspec.Meta(min_length=1, max_length=MAX_DOCUMENT_CHARS)]
Tag = Annotated[str, msgspec.Meta(min_length=1, max_length=64)]


class QueryRequest(msgspec.Struct, rename="camel"):
    """Request DTO for queries."""

    query: QueryText


class SourceChunk(msgspec.Struct, rename="camel"):
    """DTO representing a chunk of text from a source document."""

    chunk_id: int
    text: str
    score: float
    document_id: str
    position: int

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_index: int = 0) -> SourceChunk:
        return cls(
            chunk_id=int(data.get("node_id") or data.get("chunk_id") or default_index),
            text=str(data.get("text", "")),
            score=float(data.get("rerank_score") or data.get("score") or 0.0),
            document_id=str(data.get("doc_id") or data.get("document_id") or "unknown"),
            position=int(data.get("position", default_index)),
        )


class GraphNode(msgspec.Struct, rename="camel"):
    """DTO representing a graph node."""

    node_id: int
    label: str
    name: str
    properties: dict[str, Any] = {}

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_id: int = 0) -> GraphNode:
        raw_props = data.get("properties")
        return cls(
            node_id=int(data.get("node_id") or data.get("id") or default_id),
            label=str(data.get("label", "Entity")),
            name=str(data.get("name") or f"node_{default_id}"),
            properties=dict(raw_props) if isinstance(raw_props, dict) else {},
        )


class GraphEdge(msgspec.Struct, rename="camel"):
    """DTO representing an edge in a graph."""

    source_id: int
    target_id: int
    relation_type: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraphEdge:
        return cls(
            source_id=int(data.get("source_id") or data.get("source") or 0),
            target_id=int(data.get("target_id") or data.get("target") or 0),
            relation_type=str(data.get("relation_type") or data.get("type", "RELATION")),
        )


class SubgraphDTO(msgspec.Struct, rename="camel"):
    """DTO representing a subgraph."""

    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []

    @classmethod
    def from_subgraph(cls, subgraph: object) -> SubgraphDTO:
        if not subgraph:
            return cls(nodes=[], edges=[])
        raw_nodes = (
            subgraph.get("nodes", [])
            if isinstance(subgraph, dict)
            else getattr(subgraph, "nodes", [])
        )
        raw_edges = (
            subgraph.get("edges", [])
            if isinstance(subgraph, dict)
            else getattr(subgraph, "edges", [])
        )
        nodes = [
            GraphNode.from_dict(n, default_id=i)
            if isinstance(n, dict)
            else GraphNode(node_id=i, label="Entity", name=str(n))
            for i, n in enumerate(raw_nodes)
        ]
        edges = [
            GraphEdge.from_dict(e)
            if isinstance(e, dict)
            else GraphEdge(source_id=0, target_id=0, relation_type="RELATION")
            for e in raw_edges
        ]
        return cls(nodes=nodes, edges=edges)


class StageTiming(msgspec.Struct, rename="camel"):
    """Timing information for a pipeline stage."""

    stage: str
    duration_ms: float


class QueryResponse(msgspec.Struct, rename="camel"):
    """Response DTO for queries."""

    answer: str
    route: str
    cached: bool
    latency_ms: float
    sources: list[SourceChunk] = []
    graph_path: SubgraphDTO | None = None
    timings: list[StageTiming] = []
    # True only when no Model Pool member gave a complete answer (FAQ / offline message)
    degraded: bool = False
    low_grounding: bool = False
    # Unverified Answer: a Jev check (routing or guardrail) could not run; never cached
    unverified: bool = False
    # Who answered: a Model Pool member (provider + model), the FAQ (model null), or
    # nobody (null: chitchat, cache hit)
    provider: GenerationProvider | None = None
    model: str | None = None


# ── Server-Sent Event payloads for POST /api/v1/query/stream ─────────────────


class StreamStage(msgspec.Struct, rename="camel", omit_defaults=True):
    """`stage` event: a pipeline stage started (triage, cache_hit, chitchat, retrieval,
    generation)."""

    stage: str
    status: str | None = None
    route: str | None = None
    chunks_count: int | None = None


class StreamToken(msgspec.Struct, rename="camel"):
    """`token` event: the next piece of answer text."""

    delta: str


class StreamDone(msgspec.Struct, rename="camel"):
    """`done` event: the final answer with the same fields as QueryResponse."""

    answer: str
    route: str
    cached: bool
    latency_ms: float
    sources: list[SourceChunk] = []
    graph_path: SubgraphDTO | None = None
    timings: list[StageTiming] = []
    degraded: bool = False
    low_grounding: bool = False
    # Unverified Answer: a Jev check (routing or guardrail) could not run; never cached
    unverified: bool = False
    provider: GenerationProvider | None = None
    model: str | None = None


class StreamError(msgspec.Struct, rename="camel"):
    """`error` event: generation stopped early; the stream still ends with `done`, or ends here."""

    detail: str


class IngestRequest(msgspec.Struct, rename="camel"):
    """Request DTO for document ingestion."""

    document_id: DocumentId
    title: Title
    text: DocumentText
    tags: Annotated[list[Tag], msgspec.Meta(max_length=32)] = []
    # Atomically replace an existing document with this id instead of returning 409
    replace: bool = False


class IngestResponse(msgspec.Struct, rename="camel"):
    """Response DTO for document ingestion."""

    document_id: str
    chunk_count: int
    entity_count: int
    relation_count: int
    persistence: str = RUNTIME_DOCUMENT_PERSISTENCE


class CacheStatsResponse(msgspec.Struct, rename="camel"):
    """Response DTO for cache statistics.

    ``tier2_circuit_status`` combines the Model Pool's per-member circuit breakers (shared
    by /query and /query/stream): ``closed`` when every breaker is closed, ``open`` when
    every one is open, and ``partially_open`` when they disagree (some members are being
    skipped while others still answer).
    """

    tier1_hits: int
    tier1_misses: int
    tier1_cached_queries: int
    tier2_circuit_status: str
    tier2_cached_queries: int


class EvalQueryError(StrEnum):
    """Why a Gold Set query failed; a fixed code, never exception text."""

    PIPELINE_ERROR = "pipeline_error"
    JUDGE_ERROR = "judge_error"
    PROVIDER_DEGRADED = "provider_degraded"
    # The Pinned Eval Model finished without answer text (e.g. a prompt it blocked); a
    # one-model run has no next member to try, and asking again would not help
    NO_ANSWER_TEXT = "no_answer_text"


class EvalQueryResult(msgspec.Struct, rename="camel"):
    """Result of one Gold Set query in the Live Tier.

    A metric is ``None`` when it was not judged: either it does not apply to the
    query's Slice, or the query failed (``error`` is set) and was never judged.
    """

    query: str
    passed: bool
    faithfulness: float | None = None
    context_precision: float | None = None
    answer_relevance: float | None = None
    answer_correctness: float | None = None
    error: EvalQueryError | None = None
    # The Route the pipeline chose; None when the pipeline failed before answering
    chosen_route: Route | None = None
    # False when chosen_route is the System 1 fallback because Jev could not route
    route_verified: bool = True

    # Provider that generated the answer; None when nothing was generated
    # (pipeline error, chitchat, cache hit)
    provider: GenerationProvider | None = None
    # Model Pool member's model that answered; None for the FAQ or when nothing was generated
    model: str | None = None
    # Graph Recall: share of the query's expected entities among the graph context's
    # Entities. None when the query lists none or the pipeline failed. Never judged.
    graph_recall: float | None = None
    # The Gold Set query's id, filled by the runner; keys Known-Good Queries.
    # None only in reports written before ids were recorded.
    query_id: str | None = None
    # Tokens per Model Pool member (``provider:model``) over every generation call this query
    # made, failed and retried ones included. A model that reported no usage is absent, and a
    # count its provider left out is ``None``: never zero.
    usage_by_model: dict[str, TokenUsage] = {}
    # True when the answer was replayed from an Eval Recording, False when the Pinned Eval
    # Model generated it in this run. None when nothing was answered (chitchat, a failure) or
    # the run had no recording (Eval Jobs)
    replayed: bool | None = None
    # What a replayed answer cost when it was recorded; this run did not spend it, so it is
    # not in usage_by_model. None for any other answer, or when its provider reported none
    saved_usage: TokenUsage | None = None
    # The Eval Recording key of the generation request behind the answer: a hash of everything
    # sent and the Sample. None whenever ``replayed`` is
    generation_key: str | None = None
    # The key of the judge's request, which holds the context, the answer and the reference
    # answer. None when the query was not judged or the run had no recording
    judgment_key: str | None = None
    # The keys of the Route and Noul decisions its prompt was built from, in the order they were
    # needed. Empty when it needed none (pure small talk) or the run had no recording
    decision_keys: list[str] = []
    # A hash of the prompt behind the answer without the model it went to, so arms of two models
    # can show that they asked the same. None whenever ``replayed`` is
    prompt_key: str | None = None
    # Whether the judge's Noul contradiction veto set ``faithfulness`` to zero
    faithfulness_vetoed: bool = False
    # An Unverified Answer: Jev could not route the query or check its Chunks
    unverified: bool = False
    # Whether anything sent for this query differs from what the baseline recorded: its
    # generation request, context or judge request. None when the run is not compared query by
    # query (a version 2 baseline, ``comparison`` is not valid) or the query was not judged
    changed: bool | None = None
    # Per judged metric, this query's mean score minus the baseline's; exactly 0 when not
    # ``changed``. Empty when ``changed`` is None
    differences: dict[str, float] = {}
    # How many Samples the differences and the floor rest on: 3 for a query that was redrawn
    # (``EvalRunResponse.redraws``). The scores above are always this report's own Sample
    sample_count: int = 1


class Misroute(msgspec.Struct, rename="camel"):
    """A Gold Set query whose chosen Route differs from its Expected Route."""

    query_id: str
    slice: Slice
    chosen_route: Route
    expected_route: Route


class EvalCompletion(StrEnum):
    """Whether a Live Tier run reached every Gold Set query."""

    COMPLETE = "complete"
    # The Pinned Eval Model's provider refused for longer than a per-minute wait: the run
    # stopped, and ``not_reached`` lists the queries it never answered
    DAILY_LIMIT = "daily_limit"
    # The provider reported fewer requests left than the remaining queries need: the run
    # stopped before spending them on a run that could not finish
    SHORT_OF_REQUESTS = "short_of_requests"
    # Several queries in a row got no answer from the pinned model (timeouts, 5xx): the
    # provider is down, and waiting out every query's timeouts would outlast the run's job
    PROVIDER_DOWN = "provider_down"
    # The next call could have taken the run past its token cap (``--token-cap``)
    TOKEN_CAP = "token_cap"
    # Some queries needed a request that the Eval Recording lacks and the run might not make;
    # ``unresolved`` lists them
    UNRESOLVED = "unresolved"


class UnresolvedRequest(msgspec.Struct, rename="camel"):
    """The first request a query needed that was neither recorded nor allowed to be made.

    What the query would have asked next depends on that answer, so it is not listed.
    """

    query_id: str
    kind: RecordKind


class FloorRule(StrEnum):
    """Which queries the Live Tier's per-query floor fails the gate for."""

    # Only Known-Good Queries (the baseline's ``known_good``) fail; others are Known-Weak
    KNOWN_GOOD = "known_good"
    # Legacy: any query below the floor fails (a baseline without ``known_good``)
    ANY_QUERY = "any_query"


class BaselineComparison(StrEnum):
    """Whether a run's scores can be compared with the baseline's."""

    VALID = "valid"
    # Some answer came from another model than the baseline was measured with, or the baseline's
    # ``pinned_model`` was edited since then
    OTHER_MODEL = "other_model"
    # The baseline has no requests recorded on this CPU's Kernel Class
    UNKNOWN_KERNEL_CLASS = "unknown_kernel_class"
    # A change was accepted on another Kernel Class, and this one has no results since for the
    # queries it affected
    PARTIAL_KERNEL_CLASS = "partial_kernel_class"
    # The baseline was measured on another Gold Set
    OTHER_GOLD_SET = "other_gold_set"


class MetricDifference(msgspec.Struct, rename="camel"):
    """How one metric's mean differs from the baseline's, over the queries both judged."""

    # Queries that did not change count as exactly 0
    mean: float
    standard_error: float
    queries: int
    changed: int


class ExperimentArm(msgspec.Struct, rename="camel"):
    """What a Live Tier run was configured with, so two runs can be compared as arms."""

    # The model every answer came from (``provider:model``), and its Gemini thinking setting
    model: str
    thinking: str | None = None
    # The run named its model itself (``--model``) instead of using the baseline's
    model_named: bool = False
    # Every other setting that can change a score, by its option or environment variable
    settings: dict[str, str] = {}


class EvalRunResponse(msgspec.Struct, rename="camel"):
    """Response DTO for an evaluation run.

    Means are over the queries where the metric was judged (``None`` if none were).
    Route Accuracy is the share of scored queries whose chosen Route equals the Expected
    Route (``None`` if none were scored). Scored means: outside the chitchat Slice (routed
    deterministically), the pipeline ran, and Jev chose the Route. Unverified fallback
    routes and pipeline errors are counted, not scored. Its floor is advisory only.
    Graph Recall is the mean per-query Graph Recall over the ``graph_recall_scored``
    queries that list expected entities and whose pipeline ran (``None`` if none). It is
    unjudged and advisory: it never fails the gate.
    """

    total_queries: int
    # None when there is no verdict: a ``partial`` run, or one that a version 3 baseline cannot
    # be compared with (``comparison``) and in which no query failed
    passed_gate: bool | None
    # The largest drop of any metric's mean, or the smallest rise; None when not compared
    regression_delta: float | None
    mean_faithfulness: float | None = None
    mean_context_precision: float | None = None
    mean_answer_relevance: float | None = None
    mean_answer_correctness: float | None = None
    failed_queries: int = 0
    results: list[EvalQueryResult] = []
    route_accuracy: float | None = None
    route_accuracy_by_slice: dict[str, float] = {}
    route_accuracy_floor: float | None = None
    route_accuracy_scored: int = 0
    route_accuracy_unverified: int = 0
    route_accuracy_errored: int = 0
    misroutes: list[Misroute] = []
    graph_recall: float | None = None
    graph_recall_by_slice: dict[str, float] = {}
    graph_recall_scored: int = 0
    # Model mix: answers per Model Pool member (``provider:model``), plus the FAQ /
    # offline fallback under its provider name. Queries with no generation are not counted.
    answers_by_model: dict[str, int] = {}
    # Generation tokens this run spent, as the providers reported them: per model, and over
    # the whole run (``None`` when none reported any). Jev's tokens are not included.
    usage_by_model: dict[str, TokenUsage] = {}
    total_usage: TokenUsage | None = None
    # Generation tokens replayed answers saved; None when none was replayed
    saved_usage: TokenUsage | None = None
    # The per-query floor rule this run was gated on, the Gold Set query ids whose
    # floor miss failed the gate, and (known_good rule only) the ids below the floor
    # that are not Known-Good Queries: reported, never gating
    floor_rule: FloorRule = FloorRule.ANY_QUERY
    floor_failures: list[str] = []
    known_weak: list[str] = []
    # The one model (``provider:model``) every answer came from: the Pinned Eval Model, or the
    # one an Experiment Arm named. None when the run used the production Model Pool (Eval Jobs
    # over the HTTP API)
    pinned_model: str | None = None
    # The run's settings (``lattice-rag eval`` only)
    arm: ExperimentArm | None = None
    # An incomplete run never passes the gate; ``not_reached`` holds the Gold Set ids it did
    # not answer, which are not in ``results`` or any mean
    completion: EvalCompletion = EvalCompletion.COMPLETE
    # The run was limited to chosen queries or Slices (``lattice-rag eval --query/--slice``), so
    # its means are not comparable with the baseline's and it can never become one
    partial: bool = False
    not_reached: list[str] = []
    # Why each of the ``not_reached`` queries of an ``unresolved`` run has no result
    unresolved: list[UnresolvedRequest] = []
    # Which Sample this report is of; a run of several (``--samples``) has one report for each
    sample: int = 0
    # The Kernel Class the prompts were built on; None when unknown
    kernel_class: str | None = None
    # Which Gold Set the run used, by a hash of its content
    gold_set_sha256: str | None = None
    # Whether the scores can be compared with the baseline's. With a version 2 baseline only the
    # model is checked, and the verdict does not depend on it
    comparison: BaselineComparison = BaselineComparison.VALID
    # Version 3 baselines: each metric's mean difference from the baseline, query by query.
    # Empty for a ``partial`` run or a comparison that is not valid
    metric_differences: dict[str, MetricDifference] = {}
    # The two further Samples of each changed Known-Good Query that fell below the floor. They
    # are in no mean score, but their tokens are in the run's totals
    redraws: list[EvalQueryResult] = []
    # Known-Good Queries whose redraws the run could not finish, which leaves it incomplete
    redraws_pending: list[str] = []


class EvalJobStatus(StrEnum):
    """Lifecycle of an Eval Job."""

    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class EvalJobResponse(msgspec.Struct, rename="camel"):
    """Handle and state of an Eval Job; ``report`` is set once it has succeeded."""

    job_id: str
    status: EvalJobStatus
    started_at: datetime
    finished_at: datetime | None = None
    report: EvalRunResponse | None = None
    error: str | None = None


class HealthResponse(msgspec.Struct, rename="camel"):
    """Response DTO for health checks."""

    status: str
    latticedb_connected: bool
    redis_connected: bool
    typesafe_configured: bool
    groq_configured: bool
    gemini_configured: bool
    cloudflare_configured: bool


class StageBenchmarkDTO(msgspec.Struct, rename="camel"):
    """DTO representing latency metrics for a benchmarked stage."""

    stage: str
    samples_count: int
    mean_ms: float
    min_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    qps: float


class BenchmarkRunResponse(msgspec.Struct, rename="camel"):
    """Response DTO for an end-to-end performance benchmark run."""

    total_duration_sec: float
    sub_second_sla_met: bool
    tier1_cache_sla_met: bool
    stages: list[StageBenchmarkDTO] = []
