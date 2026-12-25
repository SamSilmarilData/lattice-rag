---
status: accepted
---

# Generate from a free-tier Model Pool, attributed rather than degraded

The project must run entirely on free tiers, and free quotas are per model: on 2026-10-27 Groq gave about 200k tokens a day, with separate request counters, to each of `qwen/qwen3.8-27b`, `openai/gpt-oss-120b` and `openai/gpt-oss-20b`. The same day `gemini-3.8-flash` returned 503 "high demand" on most free-tier calls and once hung for 6.5 minutes, while `gemini-3.5-flash-lite` answered normally. One primary model with every other answer marked degraded used a third of the free capacity, and failed Live Tier queries as `provider_degraded` whenever the primary was throttled.

So generation goes through a **Model Pool**: an ordered list of (provider, model) members set by `LLM_POOL` (for example `groq:qwen/qwen3.8-27b,groq:openai/gpt-oss-120b,gemini:gemini-3.5-flash-lite`). Without `LLM_POOL` the pool is `GROQ_MODEL`, `openai/gpt-oss-120b`, then `GEMINI_MODEL` (default `gemini-3.5-flash-lite`, because of the 3.8-flash outage above). Each member has its own circuit breaker. A rate limit, quota exhaustion, 5xx or timeout moves to the next member at once: neither the Groq SDK nor our adapter retries, since waiting out a 429 stalls a query that another member could answer now. Every Route uses the same order, including `massive_context`, which keeps only its larger answer budget; this replaces the earlier Gemini-first order for that Route.

**An answer from any pool member is a normal answer**: judged by the Live Tier, eligible for Tier 1, and attributed with its provider and model on `QueryResponse`, the stream `done` event, the studio and the eval report. `degraded` now means no pool member gave a complete answer (the Redis FAQ, the offline message, or a stream cut off after its first token), and `provider_degraded` in the Live Tier means the same. Each Live Tier report counts answers per model (the Model Mix), and `measure-baseline` wrote the mix into the baseline notes, so a baseline says which models produced it (since #79 it accepts only one model).

Gemini members send the lowest thinking setting each model accepts, so thinking does not eat the answer budget. Flash-Lite gets no thinking config at all: a probe on 2026-10-27 showed `gemini-3.5-flash-lite` rejects `thinking_budget=0` with a 400 INVALID_ARGUMENT, and without a config it answers with no thought tokens. 2.5 Flash gets a zero `thinking_budget`. Other Gemini 3 models get `thinking_level=low`, because `gemini-3.8-flash` rejects `minimal` with a 400; `low` itself is unverified, since 3.8-flash was returning 503s when it was probed. A rejected value is fixed without code, with `@<budget|level|none>` on the member in `LLM_POOL` or `GEMINI_THINKING` for the default pool (`none` sends no thinking config).

## Considered Options

- Keep one primary and mark everything else degraded: uses a third of the free capacity, and turns ordinary throttling into failed eval queries.
- Pool, but keep later members degraded: the same eval failures. A judged, attributed answer from a smaller model is more honest than an unjudged one.
- Retry a throttled member with backoff before moving on: per-day quotas do not clear in seconds, and the wait adds latency for every query in the window.
- Round-robin across members: spreads load, but makes a run's model mix depend on timing; a fixed order is reproducible, and the Model Mix still shows how much each member answered.

## Consequences

(Replaced for the Live Tier by the amendment of 2026-12-18.) A Live Tier run may judge answers from several models. Compare runs only when their Model Mix is similar, and re-measure the baseline (`docs/production-readiness.md` §6) when the pool changes. The phase 5 Experiment Arms that depend on generation (#47, #48, #49) are re-run on the pool configuration.

## Amendment (2026-12-17): Groq allows 100 requests a day per model

On 2026-12-14 Groq cut its free tier to 10 requests a minute and 100 a day for each model. Token limits stay at 8k a minute and 200k a day. The `x-ratelimit-limit-requests` header and Groq's rate-limit page both show it. Requests refill continuously, one every 14 min 24 s. So requests, not tokens, are now the limit: an eval pass over the 80 generated queries uses 80 of one model's 100 requests.

**Groq is now the backup.** The default pool is, in order:

1. `gemini-3.5-flash-lite` (`GEMINI_MODEL`)
2. Cloudflare's `@cf/openai/gpt-oss-120b` (#108)
3. `gemini-3.1-flash-lite`, which Google shuts down on 2027-05-07
4. Groq: `qwen/qwen3.8-27b` (`GROQ_MODEL`), `openai/gpt-oss-120b`, then `openai/gpt-oss-20b`

The first two were each run alone over Gold Set 3.0.0 on 2026-12-17 (one Live Tier run each, 80 generated answers, no failures):

| | Faithfulness | Context precision | Answer relevance | Answer correctness | Run |
|---|---|---|---|---|---|
| `gemini-3.5-flash-lite` | **0.914** | 0.723 | 0.826 | 0.755 | 10 min |
| Cloudflare `gpt-oss-120b` | 0.766 | 0.740 | **0.850** | 0.746 | 12 min |
| Difference, with 2 standard errors | 0.148 ± 0.049 | 0.017 ± 0.016 | 0.025 ± 0.023 | 0.009 ± 0.029 | |

Gemini leads because the faithfulness gap is large and the others are small. `gemini-3.1-flash-lite` and `gpt-oss-20b` were only checked on six queries each.

A third run, on Groq's `qwen3.8-27b` alone, was stopped: 5 of its first 20 calls were refused at 10 requests a minute. So there is no score for it on the current code, and Groq is the backup because of its limits, not because its answers were measured as worse. The baseline in `eval_baseline.json` was answered by Groq models and an older judge question, so it needs re-measuring on this pool (#49).

Other providers, from their own documentation on 2026-12-17:

| Provider | Free API capacity | Verdict |
|---|---|---|
| Cloudflare Workers AI | 10,000 neurons a day, 300 requests a minute | **In the pool (#108).** Hosts both of our Groq models. Measured on six Gold Set queries with five Chunks each: 40 neurons an answer on `gpt-oss-120b` (about 250 a day) and 103 on `qwen3.8-27b` (about 97 a day). The allowance is shared by all its models |
| OpenRouter `:free` models | 50 requests a day, or 1,000 once 10 credits have ever been bought | Second choice. The model list changes often and has neither of our Groq models |
| Gemini API | Per project and model; Google shows the numbers only in AI Studio | **Leads the pool.** 80 answers in one run without a refusal. `gemini-3.8-flash` and the Gemma 4 models returned 503 when probed |
| SambaNova | 20 requests a day per model | Too small |
| Cerebras | None. One-time $5 trial credit for 30 days, needs a card | Not a free tier, though it hosts `qwen-3.8-27b` with no daily cap |
| Mistral | None. API calls return 402 without a paid plan or credits | Ruled out |
| GitHub Models | None. Retired 2026-07-30 | Ruled out |

A local model was not tested. An 8 GB Mac fits about 4B parameters, and the 2 GiB Cloud Run instance fits none, so it could not stand in for the model being measured.

For scale, Groq's paid tier would cost about $0.11 per `qwen3.8-27b` eval pass, or $0.03 on `gpt-oss-120b` (same token estimate). This ADR still holds to free tiers; spending money is the maintainer's decision.

The same model on another host is not assumed to answer the same, so an eval run should name one member and not mix hosts. The model to pin (#74) is the first pool member, which is now `gemini-3.5-flash-lite`. Cloudflare returns a model's reasoning in its own field and counts it against the token budget; the adapter drops it and treats a reply without answer text as a failure.

## Amendment (2026-12-18): evals use one pinned model

Built in #74 (the waiting, pacing and daily limit). ADR-0007 has the reasons, and the recording that goes with it. Production is unchanged: the pool, its order and its fallback stay as above.

- **A Live Tier run uses only the Pinned Eval Model**, the one its baseline names, and ignores `LLM_POOL`. If the baseline names none, that is the first member of the default pool.
- **A rate-limited eval call waits for that model** instead of moving to the next member. This ADR rejects waiting for production because a user is kept waiting; in an eval, moving on changes what is measured. A daily limit stops the run as incomplete.
- **Later members are no longer judged routinely.** This narrows "judged by the Live Tier" above: their answers are still normal answers to users, but their quality is measured only when one is run as its own Experiment Arm, which should happen when the pool changes.
- **The pinned model's limits** (this project's AI Studio page, read 2026-12-19): `gemini-3.5-flash-lite` on the free tier allows 15 requests a minute, 250K tokens a minute and 500 requests a day, and sends no rate-limit headers. The eval paces it at one call every 4.5 s, and a pass of 83 queries uses about a sixth of the daily requests.
- **A run's Model Mix holds one model**, so "compare runs only when their Model Mix is similar" becomes "only when they used the same model". The one exception is a pair of Experiment Arms that differ in nothing but the model (#86), which is how a pool change is judged.

Eval Jobs over the HTTP API keep the production pool. The Live Tier stays advisory (ADR-0002).
