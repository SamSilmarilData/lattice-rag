# API & DTO Contract Reference

`lattice-rag` provides a high-throughput REST and Server-Sent Events (SSE) streaming API built on **Litestar 2.24+** and **Granian**.

---

## 1. Interactive Documentation

An interactive Scalar OpenAPI documentation portal is automatically served at:
```
http://localhost:8000/schema/scalar
```

---

## 2. Endpoints Overview

| Method | Path | Auth | Request | Response Body | Description |
|---|---|---|---|---|---|
| `GET` | `/` | — | — | `text/html` | Studio SPA (or fallback landing page). |
| `POST` | `/api/v1/query` | rate-limited | `QueryRequest` | `QueryResponse` | Synchronous RAG query. |
| `POST` | `/api/v1/query/stream` | rate-limited | `QueryRequest` | `text/event-stream` | SSE stream of stage, token, error and done events. |
| `POST` | `/api/v1/ingest` | **admin** | `IngestRequest` | `IngestResponse` | Ingest a document. `409` if `documentId` already exists, unless `replace` is `true`: then the old version is deleted and the new one inserted in one transaction (a failed replace leaves the old version intact) and Tier 1 is cleared; `422` if the payload fails ingest validation (embedding dimension mismatch, unresolved chunk reference), in which case nothing is written. Runtime documents are ephemeral on the deployed instance (see §2.2). |
| `DELETE` | `/api/v1/documents/{documentId}` | **admin** | — | `204`, no body | Delete a document, its chunks and their edges, and every entity no remaining chunk references; then clear Tier 1. `404` if `documentId` is not stored. |
| `GET` | `/api/v1/graph/subgraph` | **admin** | query `limit` (1–500, default 50) | `SubgraphDTO` | Knowledge graph snapshot for the visualizer. |
| `GET` | `/api/v1/cache/stats` | **admin** | — | `CacheStatsResponse` | Tier 1 hit/miss counts and generation circuit-breaker state. |
| `POST` | `/api/v1/eval/jobs` | **admin** | query `dataset`, `baseline` (bare `*.json` names in the project root), `limit`, `use_temp_db` (default `true`) | `202` `EvalJobResponse` | Start an evaluation run in the background and return its handle immediately. `409` if a run is already in progress. |
| `GET` | `/api/v1/eval/jobs/{jobId}` | **admin** | — | `EvalJobResponse` | Status of an Eval Job and, once it has succeeded, its `EvalRunResponse` report. `404` for an unknown or expired handle. |
| `POST` | `/api/v1/benchmark/run` | **admin** | — | `BenchmarkRunResponse` | Retrieval-only latency benchmark (6 iterations, 2 warmup) with SLA checks. |
| `GET` | `/health` | — | — | `HealthResponse` | Health and configuration status. |

### 2.1 Authentication & Limits
- **Public endpoints** (no key): `/`, `/health`, `POST /api/v1/query` and `POST /api/v1/query/stream`.
- **Admin-only endpoints**: `POST /api/v1/ingest`, `GET /api/v1/graph/subgraph`, `GET /api/v1/cache/stats`, `POST /api/v1/eval/jobs`, `GET /api/v1/eval/jobs/{jobId}` and `POST /api/v1/benchmark/run`.
- **Admin endpoints** require `X-Admin-Key: <ADMIN_API_KEY>`. A missing or wrong key returns `401`; if `ADMIN_API_KEY` is unset on the server, these endpoints are disabled. After 5 wrong keys within 5 minutes a client gets `429` for the rest of that window.
- **Query endpoints** are rate-limited per client (`QUERY_RATE_LIMIT_PER_MINUTE`, default 60) and return `429` when exceeded. Clients are identified by the socket peer, or by `X-Forwarded-For` when `TRUSTED_PROXY_HOPS` is set (see `docs/deployment.md`).
- **Validation** failures return `400` problem details: `query` must be 1–2,000 characters, `text` 1–200,000, `documentId` must match `[A-Za-z0-9_.-]{1,128}`, and request bodies are capped at 1 MB.
- **Eval runs are serialized.** Only one Eval Job runs at a time per server process; a start request while one is running is rejected with `409` (it is not queued), so parallel requests cannot multiply judge and LLM API cost. Poll `GET /api/v1/eval/jobs/{jobId}` until `status` leaves `running`. The 20 most recent jobs are kept in memory and are lost on restart. A failed job's `error` carries only a reference id for the server logs. The `lattice-rag eval` CLI runs in its own process and does not go through this queue.
- **Unexpected errors** return `500` with a generic `detail` and a `requestId` to correlate with server logs; exception text is never returned.

### 2.2 Runtime Documents Are Ephemeral
The deployed instance serves a **Seeded Database** from the container's ephemeral disk ([ADR-0001](adr/0001-seeded-database-single-instance.md)). Documents added with `POST /api/v1/ingest` (and removals made with `DELETE /api/v1/documents/{documentId}`) apply only to the running instance and are lost on restart or redeploy. Durable content goes through `lattice-rag seed` at build time. Every `IngestResponse` repeats this in its `persistence` field.

---

## 3. Data Transfer Objects (DTOs)

All DTOs are declared as `msgspec.Struct` with `rename="camel"` for zero-copy JSON parsing.

### 3.1 `QueryRequest`
```typescript
interface QueryRequest {
  query: string;           // The natural language question (1–2,000 chars)
}
```

### 3.2 `QueryResponse`
```typescript
interface QueryResponse {
  answer: string;                  // Synthesized LLM response
  route: string;                   // 'hybrid' | 'massive_context' | 'chitchat'
  cached: boolean;                 // Whether Tier 1 semantic cache was hit
  latencyMs: number;               // Total execution latency in milliseconds
  sources: SourceChunk[];          // Attributed source text chunks
  graphPath?: SubgraphDTO;         // Traversed entity graph nodes and edges
  timings: StageTiming[];          // Stage latency breakdown (triage, retrieval, generation)
  degraded: boolean;               // True only if no Model Pool member answered (FAQ / offline message); never cached
  lowGrounding: boolean;           // True if no retrieved chunk passed the relevance guardrail
  unverified: boolean;             // True if routing, the guardrail or cache verification could not run (Unverified Answer); never cached
  provider: "groq" | "gemini" | "cloudflare" | "redis_faq" | "offline" | null;  // Who answered; null for chitchat and cache hits
  model: string | null;            // Model Pool member's model (e.g. "openai/gpt-oss-120b"); null for the FAQ, chitchat, cache hits
}
```

### 3.3 `SourceChunk` & `SubgraphDTO`
```typescript
interface SourceChunk {
  chunkId: number;         // LatticeDB node id
  text: string;
  score: number;           // Cross-encoder score (fused RRF score if not reranked)
  documentId: string;
  position: number;        // Chunk position within its document
}
// The answer cites sources as [Chunk N], where N is the index in `sources`.

interface SubgraphDTO {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

interface GraphNode {
  nodeId: number;
  label: string;
  name: string;
  properties?: Record<string, unknown>;
}

interface GraphEdge {
  sourceId: number;
  targetId: number;
  relationType: string;
}
```

### 3.4 `IngestRequest` & `IngestResponse`
```typescript
interface IngestRequest {
  documentId: string;      // Unique identifier for the document
  title: string;           // Document title
  text: string;            // Raw document text content
  tags?: string[];         // Up to 32 tags (1–64 chars), stored on the Document node
  replace?: boolean;       // Default false. True replaces an existing document atomically
}

interface IngestResponse {
  documentId: string;
  chunkCount: number;      // Number of chunks stored in LatticeDB
  entityCount: number;     // Number of entities extracted by GLiNER
  relationCount: number;   // Number of relationships established
  persistence: string;     // States that runtime documents are ephemeral on the deployed instance
}
```

### 3.5 `CacheStatsResponse` & `HealthResponse`
```typescript
interface CacheStatsResponse {
  tier1Hits: number;
  tier1Misses: number;
  tier1CachedQueries: number;
  tier2CircuitStatus: "closed" | "open" | "partially_open";  // Model Pool breakers (one per member, shared by /query and /query/stream): all closed, all open, or mixed
  tier2CachedQueries: number;
}
// tier2CircuitStatus is "partially_open" when some Model Pool members' breakers are open and
// others are not: requests skip the open members and are answered by the rest of the pool.

interface HealthResponse {
  status: "healthy" | "degraded" | "unhealthy";
  latticedbConnected: boolean;
  redisConnected: boolean;
  typesafeConfigured: boolean;
  groqConfigured: boolean;
  geminiConfigured: boolean;
  cloudflareConfigured: boolean;
}
```

### 3.6 `EvalJobResponse`, `EvalRunResponse`, `EvalQueryResult` & `Misroute`
```typescript
interface EvalJobResponse {
  jobId: string;                           // Handle for GET /api/v1/eval/jobs/{jobId}
  status: "running" | "succeeded" | "failed";
  startedAt: string;                       // ISO 8601, UTC
  finishedAt: string | null;               // Set once the job is no longer running
  report: EvalRunResponse | null;          // Set when status is "succeeded"
  error: string | null;                    // Generic message with a log reference when status is "failed"
}

// Each metric is a Jev Score normalized to [0.0, 1.0], or null when it was not judged:
// it does not apply to the query's Slice (chitchat: relevance + correctness only;
// unanswerable: faithfulness + correctness only), or the query failed and was never judged.
interface EvalQueryResult {
  queryId: string | null;            // Gold Set id
  query: string;                     // Evaluated benchmark query
  passed: boolean;                   // Judged, and every judged metric >= its pass threshold
  faithfulness: number | null;       // Answer vs retrieved context; 0.0 on a contradiction veto
  contextPrecision: number | null;   // Retrieved context vs what the reference answer needs
  answerRelevance: number | null;    // Answer vs the query
  answerCorrectness: number | null;  // Answer vs the Gold Set reference answer
  // Set when the query failed; it is then not judged. provider_degraded: no Model Pool member
  // answered, even after one retry. no_answer_text: the pinned model answered without text
  // (`lattice-rag eval` only)
  error: "pipeline_error" | "judge_error" | "provider_degraded" | "no_answer_text" | null;
  // Provider that generated the answer; null when nothing was generated
  // (pipeline error, chitchat, cache hit)
  provider: "groq" | "gemini" | "cloudflare" | "redis_faq" | "offline" | null;
  model: string | null;              // Model Pool member's model; null for the FAQ or no generation
  chosenRoute: Route | null;         // Route the pipeline took; null on a pipeline error
  routeVerified: boolean;            // false when chosenRoute is the System 1 fallback (Jev could not route)
  graphRecall: number | null;        // Graph Recall; null when the query lists no expected entities or the pipeline failed
  usageByModel: Record<string, TokenUsage>;  // Keyed "provider:model"; {} when no provider reported usage
  replayed: boolean | null;          // `lattice-rag eval` only: answer replayed from its Eval Recording (true) or generated (false)
  savedUsage: TokenUsage | null;     // What a replayed answer cost when recorded; not in usageByModel
  generationKey: string | null;      // Eval Recording key of the generation request behind the answer; null whenever replayed is
  judgmentKey: string | null;        // Eval Recording key of the judge's request (context, answer, reference answer); null when not judged or without a recording
  decisionKeys: string[];            // Eval Recording keys of the Route and Noul decisions behind the prompt; [] when it needed none or without a recording
  promptKey: string | null;          // Hash of the prompt behind the answer, without the model it went to; null whenever replayed is
  faithfulnessVetoed: boolean;       // The judge's Noul contradiction veto set faithfulness to zero
  unverified: boolean;               // Unverified Answer: Jev could not route the query or check its Chunks
  changed: boolean | null;           // Whether anything sent for the query differs from what a version 3 baseline recorded; null when not compared
  differences: Record<string, number>;  // Per metric ("answer_correctness"): mean score minus the baseline's; exactly 0 when not changed
  sampleCount: number;               // Samples behind differences and the floor: 3 for a redrawn query
}

// Generation tokens as the provider reported them; null where it gave no number, never 0.
// completion includes reasoning, so one call's prompt + completion is its total.
interface TokenUsage {
  prompt: number | null;
  completion: number | null;
  reasoning: number | null;
  total: number | null;
}

type Route = "hybrid" | "massive_context" | "chitchat";  // ADR-0003: three Routes
type Slice = "factoid" | "multihop" | "unanswerable" | "chitchat" | "long_context";

// A scored query whose chosen Route differs from its Expected Route
interface Misroute {
  queryId: string;                   // Gold Set query id
  slice: Slice;
  chosenRoute: Route;
  expectedRoute: Route;
}

interface EvalRunResponse {
  totalQueries: number;                // Total evaluated queries
  passedGate: boolean | null;          // See the gate rules below; null for a partial run or one the baseline does not cover
  regressionDelta: number | null;      // Worst drop of a metric vs the baseline; null whenever they are not compared
  meanFaithfulness: number | null;     // Means are over queries where the metric was judged
  meanContextPrecision: number | null;
  meanAnswerRelevance: number | null;
  meanAnswerCorrectness: number | null;
  failedQueries: number;               // Queries with an error (not judged, excluded from means)
  results: EvalQueryResult[];          // Granular query evaluation results
  routeAccuracy: number | null;        // Share of scored queries on their Expected Route; null if none scored
  routeAccuracyBySlice: Record<Slice, number>;  // Same, per Slice (only Slices with a scored query)
  routeAccuracyFloor: number | null;   // Advisory floor from gate_thresholds; never fails the gate
  routeAccuracyScored: number;         // The denominator of routeAccuracy
  routeAccuracyUnverified: number;     // Not scored: Jev could not route, the fallback Route was used
  routeAccuracyErrored: number;        // Not scored: the pipeline failed, no Route was chosen
  misroutes: Misroute[];               // Scored queries off their Expected Route
  answersByModel: Record<string, number>;  // Model Mix: answers per model ("provider:model"), most first
  pinnedModel: string | null;          // The one model of a `lattice-rag eval` run; null for Eval Jobs
  floorRule: "known_good" | "any_query";  // Which queries fail the gate below the floor
  floorFailures: string[];             // Gold Set ids that failed the floor
  knownWeak: string[];                 // Below the floor but not Known-Good; reported, never fail
  graphRecall: number | null;          // Mean per-query Graph Recall; null if no query was scored
  graphRecallBySlice: Record<Slice, number>;  // Same, per Slice (only Slices with a scored query)
  graphRecallScored: number;           // Queries with expected entities whose pipeline ran
  usageByModel: Record<string, TokenUsage>;  // Summed over results, keyed "provider:model"
  totalUsage: TokenUsage | null;       // Spent by this run, over every model; null when no provider reported usage
  savedUsage: TokenUsage | null;       // Saved by replayed answers; null when none was replayed (always for Eval Jobs)
  arm: ExperimentArm | null;           // `lattice-rag eval` only: { model, thinking, modelNamed, settings } the run was configured with
  completion: "complete" | "daily_limit" | "short_of_requests" | "provider_down" | "token_cap" | "unresolved";  // Always "complete" for Eval Jobs
  partial: boolean;                    // `lattice-rag eval --query/--slice`: no gate verdict; always false for Eval Jobs
  notReached: string[];                // Gold Set ids an incomplete run has no result for
  unresolved: { queryId: string; kind: "route" | "noul" | "generation" | "judgment" }[];  // `lattice-rag eval` only: requests neither recorded nor allowed
  sample: number;                      // Which Sample the report is of (`lattice-rag eval --samples`); always 0 for Eval Jobs
  kernelClass: string | null;          // Kernel Class the prompts were built on; null when unknown
  goldSetSha256: string | null;        // Hash of the Gold Set's content
  comparison: "valid" | "other_model" | "unknown_kernel_class" | "partial_kernel_class" | "other_gold_set";  // Whether the baseline's scores apply to this run
  metricDifferences: Record<string, MetricDifference>;  // Version 3 baselines: per metric ("answer_correctness"); empty when not compared
  redraws: EvalQueryResult[];          // Further Samples of changed Known-Good Queries below the floor; always empty for Eval Jobs, so confirm a job that fails only on floorFailures with `lattice-rag eval`
  redrawsPending: string[];            // Known-Good Queries an incomplete run did not finish redrawing; always empty for Eval Jobs
}

// A metric's mean difference from the baseline; queries that did not change count as exactly 0
interface MetricDifference {
  mean: number;
  standardError: number;
  queries: number;                     // Judged in this run and in the baseline
  changed: number;                     // Of those, how many the change touched
}
```

**Graph Recall** is the share of a query's `expected_entities` that appear among the
Entities of its graph context (the nodes `GraphTraverser` surfaced), matched by name with
whitespace collapsed and case folded, as `entity_key()` does. It is computed from the
pipeline's output, not judged by Jev, and is advisory: it never affects `passedGate`.

**Token usage** covers every generation call a query made: a member that failed after
spending tokens and a retried query both count. Calls that returned no usage cannot be
counted. The Markdown report says how many answers came without usage; a failed call without
it, such as a timeout, is not noted, so totals can be slightly low. Jev's routing, guardrail and judge calls are not included.

**Route Accuracy** scores only router decisions. A query is scored when it is outside the
`chitchat` Slice (chitchat is routed deterministically, never by Jev; this matches the 17/27
baseline definition), its pipeline ran, and Jev chose the Route. Unverified fallback routes
and pipeline errors are counted in `routeAccuracyUnverified` and `routeAccuracyErrored`
instead, so a Jev outage or a broken pipeline shows as `null` or a small denominator, never
as accurate routing.

The gate rules live in `eval_baseline.json` under `gate_thresholds`. All are required except
`route_accuracy_floor`, which is optional and advisory (reported, never gates):
`passedGate` is false when any query failed, when a judged metric of a Known-Good Query (any
query, if the baseline has no `known_good`) is below `min_query_floor`, or when a metric drops by
more than `max_regression_delta`. Against a version 2 baseline that drop is the mean's distance
below its value in `metrics`, and a metric absent there is not checked. Against a version 3
baseline it is the mean of the per-query differences, and a run with another `comparison` than
`valid` has no verdict (`null`) unless a query failed
([production-readiness §6](production-readiness.md#what-the-gate-decides)). `metrics`
and `max_regression_delta` are measured, not chosen: `lattice-rag measure-baseline` derives
them from two Samples (two standard errors of the noisiest metric) and records each query's
scores under `sampled`. The committed baseline is still version 2, measured from three runs and
kept under `measurement`, until #83.
`pass_thresholds` sets the per-query, per-metric threshold behind `passed`.

### 3.7 `StageBenchmarkDTO` & `BenchmarkRunResponse`
```typescript
interface StageBenchmarkDTO {
  stage: string;          // Name of the pipeline stage profiled
  samplesCount: number;   // Number of iterations executed
  meanMs: number;         // Arithmetic mean latency (ms)
  minMs: number;          // Minimum latency recorded (ms)
  p50Ms: number;          // 50th percentile (median) latency (ms)
  p90Ms: number;          // 90th percentile latency (ms)
  p95Ms: number;          // 95th percentile latency (ms)
  p99Ms: number;          // 99th percentile latency (ms)
  maxMs: number;          // Maximum latency recorded (ms)
  qps: number;            // Queries / Operations per second throughput
}

interface BenchmarkRunResponse {
  totalDurationSec: number;     // Total benchmark suite execution time
  subSecondSlaMet: boolean;     // Retrieval-only E2E p95 < 1,000ms (no routing, guardrail or LLM)
  tier1CacheSlaMet: boolean;    // Tier 1 exact-hit p95 < 25ms
  stages: StageBenchmarkDTO[];  // Stage-by-stage latency percentiles
}
```

---

## 4. Server-Sent Events (SSE) Protocol

When querying `/api/v1/query/stream`, events are streamed in standard SSE format:

```http
POST /api/v1/query/stream HTTP/1.1
Content-Type: application/json

{"query": "What is the relation between LatticeDB and FastEmbed?"}
```

**Stream Event Structure:** every `data:` line is a camelCase JSON object matching one of the `Stream*` DTOs in `api/dtos.py` (mirrored in `frontend/src/types.ts`).

```
event: stage
data: {"stage":"triage","status":"started"}

event: stage
data: {"stage":"retrieval","route":"hybrid"}

event: stage
data: {"stage":"generation","chunksCount":5}

event: token
data: {"delta":"LatticeDB"}

event: token
data: {"delta":" unites HNSW and BM25 in a single binary [Chunk 0]."}

event: done
data: {"answer":"LatticeDB unites ...","route":"hybrid","cached":false,"latencyMs":528.2,"sources":[...],"graphPath":{...},"timings":[...],"degraded":false,"lowGrounding":false,"unverified":false}
```

| Event | Payload | When |
|---|---|---|
| `stage` | `{stage, status?, route?, chunksCount?}` | A pipeline stage starts (`triage`, `cache_hit`, `chitchat`, `retrieval`, `generation`). |
| `token` | `{delta}` | Next piece of answer text. |
| `error` | `{detail}` | Generation stopped early (the provider failed after its first token), or the request failed (`detail` carries a reference id). |
| `done` | Same fields as `QueryResponse` | Final event of a completed stream. |
