# Query flow

How one query runs, from the Tiered Cache through routing, retrieval and generation, with the settings and invariants of each stage.

## The pipeline core (`orchestration/graph.py`, `RAGOrchestrator._pipeline`)

There is no LangGraph. `_pipeline(query, *, use_cache, streaming)` is an async generator of stream event dicts. `stream_query()` passes those events through. `run()` drains them and builds `PipelineState` from the `done` event. Only the generation step differs between the two.

```
_triage: exact-match cache (O(1)) ──hit──> done
   │  else embed_query (thread) → semantic cache lookup ──hit──> done
   │  else (miss only) Jev router.route_query()
   └─> chitchat        → ChitchatHandler (deterministic, no LLM) → done
       massive_context → retrieve (top_k=12) → generate → done
        hybrid (the one retrieval Route, ADR-0003) → retrieve → generate → done

generate: Model Pool member 1 → member 2 → … (breaker each; 429/5xx/timeout → next)
          ──all failed──> Redis FAQ (degraded)
```

The cache is consulted before routing, so a hit makes no Jev call. A failed embedding never starts a routing task.

- **Routing** (`routing/router.py`): `is_pure_chitchat()` (in `generation/chitchat.py`) short-circuits only messages made *entirely* of small talk; anything else goes to a Jev `Choice` across 3 routes (`hybrid`, `massive_context`, `chitchat`; ADR-0003 collapsed `vector_exact` and `graph_relational` into `hybrid`, and those old names now count as unknown). Any failure or unknown route degrades to `hybrid` with confidence 0.5 and `RouteDecision(verified=False)`. These "System 1 fallbacks" are intentional, and every external call is expected to degrade like this rather than raise. A fallback marks the answer **Unverified** (see below).
- **Retrieval** (`retrieval/pipeline.py`, `RetrievalPipeline`, also exported as `HybridRetriever`) runs in this order:
  1. `HybridSearcher`: HNSW + BM25 with RRF fusion into `top_k + RERANK_HEADROOM` candidates, reusing the triage `query_embedding`. Vector search over-fetches, so legacy DBs that still hold entity vectors return chunks. The BM25 any-word fallback is a single query, and its failures are logged.
  2. `PrecisionReranker`: cross-encoder reranking of *every* candidate on its chunk text. Each candidate costs ~100 ms on CPU, so raising the headroom or `top_k` moves the retrieval SLA (`lattice-rag benchmark`). Headroom stays at 3; lower values cost multihop recall in the Hermetic Tier.
  3. `ContextGuardrail` (Jev Noul) prunes irrelevant chunks and returns a per-call `GuardrailResult`. The threshold is 0.50, except 0.35 on `massive_context` (`GUARDRAIL_MASSIVE_CONTEXT_THRESHOLD`, #48). An optional `RerankScoreGate` (`GUARDRAIL_SKIP_RERANK_SCORE`, off by default) keeps high-scoring chunks without asking Noul. Enable it only after the Live Tier procedure in `docs/production-readiness.md` §6.
  4. `GraphTraverser`: a 1-hop in-process walk (not Cypher; `lattice-rag eval --force-hops 2` forces 2 on `hybrid` for the Route ablation), starting only from the entities of the *final* chunks. The `budget` caps nodes and edges and stops the whole traversal. The subgraph feeds the API's graph path (studio view) and Graph Recall; it is **not** sent to the generator by default (`GRAPH_CONTEXT_IN_PROMPT=off`, #47 found no gain; `on`/`relational` remain for experiments).

  `retrieval/retriever.py` is only a backward-compat re-export.
- **Generation** goes through `ResilientSynthesizer` (`generation/resilient_synthesizer.py`) on both entry points. It tries the **Model Pool** (ADR-0004) in order, then the Redis FAQ. `LLM_POOL` (`provider:model[@thinking]`, comma separated) sets the members; without it the pool is `GEMINI_MODEL` (default `gemini-3.5-flash-lite`), Cloudflare's `@cf/openai/gpt-oss-120b`, `gemini-3.1-flash-lite`, then Groq as the backup: `GROQ_MODEL` (default `qwen/qwen3.8-27b`), `openai/gpt-oss-120b` and `openai/gpt-oss-20b` (each has its own free daily quota). `generation/model_pool.py` `build_model_pool(config)` turns the config into `PoolMember`s, and both composition roots pass them as `pool=`. Every Route uses the same order. Each member has its own `pybreaker` breaker (`fail_max=3`, `reset_timeout=30`, cancellation excluded). A 429, quota error, 5xx or timeout moves to the next member at once: neither the Groq SDK (`max_retries=0`) nor the adapters retry. The Cloudflare adapter asks for `rejectIfBusy`, drops the model's separate reasoning field, and treats an answer with reasoning but no text as a failure. **Any member's answer is a normal answer**, judged and cacheable, and carries `provider` and `model` on `QueryResponse`, the stream `done` event, `PipelineState` and `EvalQueryResult`. `degraded` means no member gave a complete answer (FAQ/offline, or a stream cut off after its first token). Gemini members send the lowest thinking setting the model accepts (`config.default_gemini_thinking`: no thinking config for Flash-Lite, which rejects `thinking_budget=0`; `low` for other Gemini 3). Override it with `@<budget|level|none>` or `GEMINI_THINKING`. The answer budget is `LLM_MAX_TOKENS` (default 768); `massive_context` gets max(1536, that value). Each member call is bounded by `LLM_TIMEOUT_SECONDS` (default 30; per streamed chunk, first included). A length stop is logged once, as `generation_truncated`, by the synthesizer. Each adapter also records the call's token usage and finish reason on its `ProviderOutcome`, and the provider's rate-limit state in `rate_limit`: Groq sends limits with every response and a retry delay on a 429, Gemini only a retry delay on a 429, and Cloudflare sent none on a successful answer when checked on 2026-12-18. Streamed usage is recorded when the provider sends it; no request asks for it; nothing acts on the rate limits yet (#74). Usage reaches `PipelineState.usage_by_model` and the eval report, not `QueryResponse`. All members share the prompt in `generation/prompt.py`; its graph rule and `<graph>` block appear only when graph context is sent, and the Live Tier judge gets only the graph context the generator saw (`prompt_graph_context`). The two orchestrator entry points must stay behaviorally equivalent, and `test_orchestrator_unified.py` checks this:
  - `RAGOrchestrator.run()` returns the buffered result. `run(use_cache=False)` bypasses Tier 1 (eval uses this).
  - `stream_query()` yields event dicts; the query controller converts them to the camelCase `Stream*` DTOs. Streaming passes a per-call `StreamOutcome`; a member failing after its first token ends the stream with an `error` event instead of falling through.
  - Only answers that are not degraded, not low-grounding and not **Unverified** are written to Tier 1, on every route including `massive_context`. Answers from any pool member qualify. An answer is Unverified when routing, the guardrail or cache verification could not run. It carries `unverified: true` on `QueryResponse` and on the stream `done` event.
- **Caching**:
  - Tier 1, `caching/semantic_cache.py`, is an in-process exact + cosine-similarity cache.
  - Tier 2, `caching/fallback_cache.py`, is a Redis hash seeded from `fallback_queries.json` at startup. `REDIS_URL=embedded`, the default in `AppConfig`, uses in-process `fakeredis`, so a real Redis is optional.
