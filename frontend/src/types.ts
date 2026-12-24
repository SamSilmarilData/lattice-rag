export interface SourceChunk {
  chunkId: number;
  text: string;
  score: number;
  documentId: string;
  position: number;
}

export interface GraphNode {
  nodeId: number;
  label: string;
  name: string;
  properties?: Record<string, unknown>;
  // UI Simulation properties
  x?: number;
  y?: number;
  vx?: number;
  vy?: number;
  fx?: number | null;
  fy?: number | null;
}

export interface GraphEdge {
  sourceId: number;
  targetId: number;
  relationType: string;
  // UI Simulation references (can be populated by d3-force with node references)
  source?: GraphNode | number;
  target?: GraphNode | number;
}

export interface SubgraphDTO {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface StageTiming {
  stage: string;
  durationMs: number;
}

export interface QueryRequest {
  query: string;
}

export interface QueryResponse {
  answer: string;
  route: string;
  cached: boolean;
  latencyMs: number;
  sources: SourceChunk[];
  graphPath?: SubgraphDTO | null;
  timings: StageTiming[];
  // True only when no Model Pool member gave a complete answer (FAQ / offline message)
  degraded: boolean;
  lowGrounding: boolean;
  // Unverified Answer: a Jev check (routing or guardrail) could not run; never cached
  unverified: boolean;
  // Who answered: a Model Pool member (provider + model), the FAQ (model null), or nobody
  // (both null: chitchat, cache hit)
  provider: GenerationProvider | null;
  model: string | null;
}

export interface IngestRequest {
  documentId: string;
  title: string;
  text: string;
  tags?: string[];
  replace?: boolean;
}

export interface IngestResponse {
  documentId: string;
  chunkCount: number;
  entityCount: number;
  relationCount: number;
  persistence: string;
}

export interface CacheStatsResponse {
  tier1Hits: number;
  tier1Misses: number;
  tier1CachedQueries: number;
  tier2CircuitStatus: string;
  tier2CachedQueries: number;
}

export interface HealthResponse {
  status: string;
  latticedbConnected: boolean;
  redisConnected: boolean;
  typesafeConfigured: boolean;
  groqConfigured: boolean;
  geminiConfigured: boolean;
  cloudflareConfigured: boolean;
}

// A metric is null when it was not judged: it does not apply to the query's
// Slice, or the query failed (error is set) and was never sent to the judge.
export type EvalQueryError =
  | 'pipeline_error'
  | 'judge_error'
  | 'provider_degraded'
  // The Pinned Eval Model answered without text (e.g. a prompt it blocked)
  | 'no_answer_text';

export type GenerationProvider = 'groq' | 'gemini' | 'cloudflare' | 'redis_faq' | 'offline';

// Mirror the Route and Slice Literals in src/lattice_rag/vocabulary.py
export type Route = 'hybrid' | 'massive_context' | 'chitchat';
export type Slice = 'factoid' | 'multihop' | 'unanswerable' | 'chitchat' | 'long_context';

// Tokens of one or more provider calls; null where the provider gave no number.
// completion includes reasoning, so one call's prompt + completion is its total.
export interface TokenUsage {
  prompt: number | null;
  completion: number | null;
  reasoning: number | null;
  total: number | null;
}

export interface EvalQueryResult {
  query: string;
  passed: boolean;
  faithfulness: number | null;
  contextPrecision: number | null;
  answerRelevance: number | null;
  answerCorrectness: number | null;
  error: EvalQueryError | null;
  // null when the pipeline failed; routeVerified is false for the System 1 fallback route
  chosenRoute: Route | null;
  routeVerified: boolean;
  // Provider that generated the answer; null when nothing was generated
  // (pipeline error, chitchat, cache hit)
  provider: GenerationProvider | null;
  // Model Pool member's model that answered; null for the FAQ or when nothing was generated
  model: string | null;
  // Graph Recall: share of the query's expected entities among the graph context's Entities;
  // null when the query lists none or the pipeline failed. Unjudged and advisory.
  graphRecall: number | null;
  // Gold Set query id; null only in reports written before ids were recorded
  queryId: string | null;
  // Generation tokens per Model Pool member ('provider:model'), failed and retried calls
  // included. A model that reported no usage is absent, never zero.
  usageByModel?: Record<string, TokenUsage>;
  // true: answer replayed from an Eval Recording; false: generated in this run; null: nothing
  // was answered, or the run had no recording (Eval Jobs)
  replayed?: boolean | null;
  // What a replayed answer cost when it was recorded; not spent, so not in usageByModel
  savedUsage?: TokenUsage | null;
  // Eval Recording key of the generation request behind the answer; null whenever replayed is
  generationKey?: string | null;
  // Eval Recording key of the judge's request (context, answer and reference answer); null when
  // the query was not judged or the run had no recording
  judgmentKey?: string | null;
  // Eval Recording keys of the Route and Noul decisions behind its prompt; empty when it needed
  // none or the run had no recording
  decisionKeys?: string[];
  // Hash of the prompt behind the answer, without the model it went to; null whenever replayed is
  promptKey?: string | null;
  // Whether the judge's Noul contradiction veto set faithfulness to zero
  faithfulnessVetoed?: boolean;
  // Unverified Answer: Jev could not route the query or check its Chunks
  unverified?: boolean;
  // Whether anything sent for this query differs from what a version 3 baseline recorded. null
  // when the run is not compared query by query, or the query was not judged
  changed?: boolean | null;
  // Per judged metric (snake_case name), the query's mean score minus the baseline's; exactly 0
  // when not changed, empty when changed is null
  differences?: Record<string, number>;
  // Samples behind the differences and the floor: 3 for a redrawn query
  sampleCount?: number;
}

// What a `lattice-rag eval` run was configured with
export interface ExperimentArm {
  model: string;
  // Gemini thinking setting
  thinking: string | null;
  // The run named its model (--model) instead of using the baseline's
  modelNamed: boolean;
  // Every other setting that can change a score, by option or environment variable
  settings: Record<string, string>;
}

// Whether a run's scores can be compared with the baseline's
export type BaselineComparison =
  | 'valid'
  | 'other_model'
  | 'unknown_kernel_class'
  | 'partial_kernel_class'
  | 'other_gold_set';

// How one metric's mean differs from the baseline's; unchanged queries count as exactly 0
export interface MetricDifference {
  mean: number;
  standardError: number;
  queries: number;
  changed: number;
}

// A query whose chosen Route differs from its Expected Route
export interface Misroute {
  queryId: string;
  slice: Slice;
  chosenRoute: Route;
  expectedRoute: Route;
}

// Means are over the queries where the metric was judged (null if none were).
// routeAccuracy is over routeAccuracyScored queries: outside the chitchat Slice, pipeline ran,
// and Jev chose the Route. Unverified fallbacks and pipeline errors are counted, not scored.
// Its floor is advisory and never fails the gate.
// graphRecall is the mean per-query Graph Recall over graphRecallScored queries (those with
// expected entities whose pipeline ran). Unjudged and advisory: it never fails the gate.
export interface EvalRunResponse {
  totalQueries: number;
  // null without a verdict: a partial run (never for Eval Jobs), or one that a version 3
  // baseline cannot be compared with (see comparison) and in which no query failed
  passedGate: boolean | null;
  // The largest drop of any metric's mean, or the smallest rise; null when not compared
  regressionDelta: number | null;
  meanFaithfulness: number | null;
  meanContextPrecision: number | null;
  meanAnswerRelevance: number | null;
  meanAnswerCorrectness: number | null;
  failedQueries: number;
  results: EvalQueryResult[];
  routeAccuracy: number | null;
  routeAccuracyBySlice: Record<string, number>;
  routeAccuracyFloor: number | null;
  routeAccuracyScored: number;
  routeAccuracyUnverified: number;
  routeAccuracyErrored: number;
  misroutes: Misroute[];
  graphRecall: number | null;
  graphRecallBySlice: Record<string, number>;
  graphRecallScored: number;
  // Model mix: answers per Model Pool member ('provider:model'), plus the FAQ / offline
  // fallback under its provider name
  answersByModel: Record<string, number>;
  // Generation tokens this run spent, as providers reported them, per model and in total
  // (null when none reported any). Jev's tokens are not included.
  usageByModel?: Record<string, TokenUsage>;
  totalUsage?: TokenUsage | null;
  // Generation tokens that replayed answers saved; null when none was replayed
  savedUsage?: TokenUsage | null;
  // Per-query floor rule the gate applied: 'known_good' fails only Known-Good Queries
  // below the floor (others are reported in knownWeak); 'any_query' is the legacy rule
  floorRule: FloorRule;
  // Gold Set ids whose floor miss failed the gate
  floorFailures: string[];
  // Gold Set ids below the floor that are not Known-Good Queries: reported, never gating
  knownWeak: string[];
  // The Pinned Eval Model ('provider:model') of a `lattice-rag eval` run; null for Eval
  // Jobs, which use the production Model Pool
  pinnedModel: string | null;
  // The settings of a `lattice-rag eval` run, for comparing Experiment Arms; null for Eval Jobs
  arm?: ExperimentArm | null;
  // 'daily_limit', 'short_of_requests' (fewer requests left than the rest needed),
  // 'provider_down' (three provider_degraded queries in a row) or 'token_cap': the
  // run stopped; notReached lists the Gold Set ids it never answered, in no result or mean
  completion: EvalCompletion;
  // `lattice-rag eval` limited to chosen queries or Slices; always false for Eval Jobs
  partial: boolean;
  notReached: string[];
  // For completion 'unresolved': the first request each unreached query needed that its Eval
  // Recording lacks and the run could not make. Always empty for Eval Jobs
  unresolved: UnresolvedRequest[];
  // Which Sample this report is of; always 0 for Eval Jobs
  sample: number;
  // The Kernel Class the prompts were built on; null when unknown
  kernelClass: string | null;
  // Hash of the Gold Set's content
  goldSetSha256: string | null;
  // With a version 2 baseline only the model is checked, and the verdict does not depend on it
  comparison: BaselineComparison;
  // Version 3 baselines: each metric's mean difference from the baseline, by snake_case name.
  // Empty when the comparison is not valid
  metricDifferences: Record<string, MetricDifference>;
  // Further Samples of the changed Known-Good Queries that fell below the floor; always empty
  // for Eval Jobs
  redraws: EvalQueryResult[];
  // Known-Good Queries whose redraws the run could not finish; always empty for Eval Jobs
  redrawsPending: string[];
}

export type EvalCompletion =
  | 'complete'
  | 'daily_limit'
  | 'short_of_requests'
  | 'provider_down'
  | 'token_cap'
  | 'unresolved';

export interface UnresolvedRequest {
  queryId: string;
  kind: 'route' | 'noul' | 'generation' | 'judgment';
}

export type FloorRule = 'known_good' | 'any_query';

export type EvalJobStatus = 'running' | 'succeeded' | 'failed';

// POST /api/v1/eval/jobs (202) and GET /api/v1/eval/jobs/{jobId}
export interface EvalJobResponse {
  jobId: string;
  status: EvalJobStatus;
  startedAt: string;
  finishedAt: string | null;
  report: EvalRunResponse | null;
  error: string | null;
}

// SSE payloads of POST /api/v1/query/stream (mirror the Stream* DTOs in api/dtos.py)
export interface StreamStage {
  stage: string;
  status?: string;
  route?: string;
  chunksCount?: number;
}

export interface StreamToken {
  delta: string;
}

export type StreamDone = QueryResponse;

export interface StreamError {
  detail: string;
}

export type StreamEvent =
  | { event: 'stage'; data: StreamStage }
  | { event: 'token'; data: StreamToken }
  | { event: 'done'; data: StreamDone }
  | { event: 'error'; data: StreamError };

export interface StageBenchmarkDTO {
  stage: string;
  samplesCount: number;
  meanMs: number;
  minMs: number;
  p50Ms: number;
  p90Ms: number;
  p95Ms: number;
  p99Ms: number;
  maxMs: number;
  qps: number;
}

export interface BenchmarkRunResponse {
  totalDurationSec: number;
  subSecondSlaMet: boolean;
  tier1CacheSlaMet: boolean;
  stages: StageBenchmarkDTO[];
}
