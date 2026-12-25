# Production Readiness & Operator Runbook

This guide provides operational guidance for deploying, maintaining, monitoring, and scaling `lattice-rag` in production environments.

---

## 1. System Architecture & Lifecycle

`lattice-rag` is packaged as a single self-contained application service powered by:
- **Rust ASGI Server**: Granian running HTTP/1.1 and SSE streaming.
- **Web Framework**: Litestar 2.24+ with `msgspec` DTOs.
- **Embedded Database**: LatticeDB 0.15+ (in-process SQLite-based property graph + HNSW + BM25).
- **Embedded ML Inferences**: FastEmbed (`bge-small-en-v1.5`), INT8 ONNX GLiNER (`gliner_small-v2.1`), and INT8 ONNX Cross-Encoder (`bge-reranker-v2-m3`).
- **Orchestration**: a single pipeline core behind the buffered `run()` and streaming `stream_query()` entry points, with TypeSafe AI front-door decision triage and context guardrailing.

### 1.1 Single-Container Production Deployment Topology

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/d9-deployment-topology-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="diagrams/d9-deployment-topology-light.svg">
  <img alt="Single-Container Production Deployment Topology" src="diagrams/d9-deployment-topology-dark.svg" width="100%">
</picture>

<sub>Interactive &amp; High-Resolution Inspection: <a href="diagrams/d9-deployment-topology-dark.html">Dark Specimen</a> | <a href="diagrams/d9-deployment-topology-light.html">Light Specimen</a></sub>

### 1.2 ApplicationCore Lifecycle & State Machine

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/d8-core-lifespan-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="diagrams/d8-core-lifespan-light.svg">
  <img alt="ApplicationCore Lifespan & Service State Machine" src="diagrams/d8-core-lifespan-dark.svg" width="100%">
</picture>

<sub>Interactive &amp; High-Resolution Inspection: <a href="diagrams/d8-core-lifespan-dark.html">Dark Specimen</a> | <a href="diagrams/d8-core-lifespan-light.html">Light Specimen</a></sub>

---

## 2. Health Monitoring & Container Probes

The service exposes an unauthenticated health probe at `/health`. `status` is `degraded` when the database or Redis is unavailable, or when the server booted without `TYPESAFE_API_KEY` (hermetic mode, `typesafeConfigured: false`). The container image also declares a Docker `HEALTHCHECK` against this endpoint.

```bash
curl -f http://localhost:8000/health
```

### Response Schema:
```json
{
  "status": "healthy",
  "latticedbConnected": true,
  "redisConnected": true,
  "typesafeConfigured": true,
  "groqConfigured": true,
  "geminiConfigured": true,
  "cloudflareConfigured": true
}
```

### 2.1 Kubernetes Probes

```yaml
livenessProbe:
  httpGet:
    path: /health
    port: 8000
  initialDelaySeconds: 15
  periodSeconds: 10
  timeoutSeconds: 3
  failureThreshold: 3

readinessProbe:
  httpGet:
    path: /health
    port: 8000
  initialDelaySeconds: 5
  periodSeconds: 5
  timeoutSeconds: 2
  failureThreshold: 2
```

### 2.2 Google Cloud Run Probes

Cloud Run automatically probes container ports. For startup probes:
```bash
gcloud run services update lattice-rag \
  --startup-probe-path=/health \
  --startup-probe-initial-delay=10s \
  --startup-probe-timeout=3s
```

---

## 3. Database Backup, Restore & Disaster Recovery

LatticeDB persists all entities, relation edges, chunk texts, HNSW vector graphs, and BM25 inverted indices into a single binary file located at `data/lattice_rag.db`.

### 3.1 Hot Backup Procedure

Because LatticeDB uses transactional locking, safe backups can be taken while the service is operating:

1. **Filesystem Snapshot (Recommended)**:
   If using cloud persistent volumes (e.g. AWS EBS, GCP Persistent Disk, DigitalOcean Volumes), snapshot the volume directly:
   ```bash
   # GCP Persistent Disk Snapshot
   gcloud compute disks snapshot lattice-rag-data --snapshot-names=lattice-rag-backup-$(date +%Y%m%d%H%M)
   ```

2. **Atomic File Copy**:
   ```bash
   # Copy database to backup target
   cp data/lattice_rag.db data/lattice_rag.db.backup-$(date +%Y%m%d_%H%M%S)
   ```

3. **Subgraph Snapshot Export**:
   Export graph knowledge as JSON via the REST API:
   ```bash
   curl -s -H "X-Admin-Key: $ADMIN_API_KEY" "http://localhost:8000/api/v1/graph/subgraph?limit=500" > backup_graph.json
   ```

### 3.2 Restoration Procedure

1. Stop the `lattice-rag` process or scale container replicas to 0.
2. Replace `data/lattice_rag.db` with the backup copy:
   ```bash
   cp data/lattice_rag.db.backup-20261006_000000 data/lattice_rag.db
   chmod 644 data/lattice_rag.db
   ```
3. Restart the service:
   ```bash
   lattice-rag serve --port 8000
   ```
4. Verify integrity via the benchmark tool:
   ```bash
   lattice-rag benchmark --iterations 2 --warmup 1 --sla-check
   ```

---

## 4. Security Hardening & Zero-Leakage Protections

`lattice-rag` includes multi-layered native security defenses verified by automated security audit test suites (`tests/unit/test_security_audit.py`):

1. **`SecretStr` Memory Wrapping**:
   - `TYPESAFE_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY` and `CLOUDFLARE_API_TOKEN` are wrapped in `SecretStr`.
   - `__str__` and `__repr__` automatically redact the value (`sk-****1234` or `[REDACTED]`).
   - Plaintext keys can only be retrieved by calling `.get_secret_value()`.

2. **Log Redaction**:
   - `RedactingFormatter` redacts every rendered log line, tracebacks included. structlog is routed through stdlib logging so its events are covered too.
   - The pattern masks API keys (`sk-`, `gsk_`, `AIza`), `Bearer <token>`, `token=` and URI credentials (`://user:pass@host`, `://:pass@host`).

3. **RFC 9457 Problem Details Error Shielding**:
   - Production error handlers redact internal tracebacks, OS file paths, and database errors into client-safe problem JSON objects:
     ```json
     {
       "type": "https://api.lattice-rag.io/errors/internal",
       "title": "Internal Server Error",
       "status": 500,
       "detail": "An internal error occurred. Reference: 3f2c…",
       "requestId": "3f2c…"
     }
     ```
   - The sanitized exception is logged server-side under the same `requestId`.

4. **Access Control**:
   - Ingest, graph snapshot, cache stats, eval and benchmark require `X-Admin-Key` (`ADMIN_API_KEY`); query endpoints are rate-limited per client; request sizes are bounded. See `docs/security.md` §3.4.

5. **Static Secret Scanning in CI/CD**:
   - Automated git test scans all tracked repository files to guarantee no accidental commits of `apikeys.md`, `.env`, or hardcoded API tokens.

---

## 5. Scaling Strategy

### 5.1 Vertical Scaling (Single Node)
- **CPU**: Allocate at least 2 vCPUs (recommended: 4 vCPUs). ONNX runtime uses `intra_op_num_threads=4` for cross-encoder reranking.
- **RAM**: Allocate at least 1 GB (recommended: 2 GB) to provide comfortable headroom for concurrent FastEmbed embedding batches and graph traversals.

### 5.2 Horizontal Scaling
LatticeDB is an embedded, single-file database, so each process owns its own copy of the graph. Run **one** writable instance (the Cloud Run script pins `--max-instances 1`). Scaling out needs extra work that is not built in:
- **Read replicas**: copy a seeded `lattice_rag.db` into each replica and route `/api/v1/ingest` to a single writer. Replicas only see new documents after the file is redistributed.
- **Per-process state**: the Tier 1 semantic cache, the Model Pool circuit breakers and the rate-limit counters are in-memory per process.
- **Shared FAQ store**: set `REDIS_URL=redis://redis-cluster:6379/0` so every instance serves the same Tier 2 fallback answers.

---

## 6. Continuous Integration & Quality Gates Pipeline

`lattice-rag` runs key-free quality gates on every push and pull request (`.github/workflows/eval-gate.yml`) and an advisory, Jev-judged Live Tier on demand (`.github/workflows/live-tier.yml`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/d10-cicd-pipeline-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="diagrams/d10-cicd-pipeline-light.svg">
  <img alt="CI Quality Gates & Live Tier" src="diagrams/d10-cicd-pipeline-dark.svg" width="100%">
</picture>

<sub>Interactive &amp; High-Resolution Inspection: <a href="diagrams/d10-cicd-pipeline-dark.html">Dark Specimen</a> | <a href="diagrams/d10-cicd-pipeline-light.html">Light Specimen</a></sub>

### Gate Execution Sequence:
1. **Parallel Quality Gates** (all actions pinned to commit SHAs):
   - **`lint`**: `scripts/check.sh`, which you can run locally too. It stops at the first failure: `ruff check src tests scripts` (rules `E,F,W,I,N,UP,B,A,C4,SIM`, plus `TID251`, which bans `structlog.testing.capture_logs` in favour of the `structlog_lines` fixture; comments and docstrings wrap at 100 characters), `ruff format --check src tests scripts` (ruff version pinned in `pyproject.toml`), and `mypy src scripts` in strict mode. It then runs `pip-audit` on the installed environment and fails on any advisory not listed in `.github/pip-audit-ignore.txt`. `.github/workflows/audit.yml` runs the same audit daily, so a new advisory shows up there and not first on an unrelated PR.
   - **`unit-tests`**: the hermetic `pytest tests/unit/` suite with mock keys, no models, no network (a test that tries to leave the machine fails; `tests/unit/conftest.py`) and no real waiting (a test over 10 s fails; `tests/conftest.py`; the step prints the 10 slowest). It includes the security audit (`test_security_audit.py`: secret scan of tracked files, `SecretStr` masking, DTO field audit, log redaction, error shielding).
   - **`frontend`**: `npm ci && npm run build` (`tsc -b` type-checks the studio against `types.ts`, then Vite builds it).
   - **`hermetic-tier`** (the required PR gate, ADR-0002): `lattice-rag hermetic` validates the Gold Set and checks retrieval recall and MRR per Slice against Gold Passages with the real local models and no API keys, so it runs for fork PRs too. It is skipped when a PR changes only Markdown or files under `docs/`, which retrieval never reads; pushes to `main` always run it. The job then runs `tests/hermetic/`: the real INT8 reranker at its pinned revision, the canary that proves a broken retriever fails the gate, and the one that proves it shows as Prompt Drift. Last, it shows the PR's Prompt Drift (below), which never fails the job.

   A ruleset on `main` requires all four jobs to pass before a merge. GitHub counts a skipped job as passed.

### Two tiers: Hermetic gates, Live advises

| | Hermetic Tier | Live Tier |
| :--- | :--- | :--- |
| Workflow | `eval-gate.yml`, every push and PR | `live-tier.yml`, `workflow_dispatch` only |
| Needs keys | No | Only for calls its Eval Recording lacks: `TYPESAFE_API_KEY` and the Pinned Eval Model's key (`GEMINI_API_KEY` for the pinned `gemini-3.5-flash-lite`); the other providers' keys are unused |
| Measures | Gold Set validity, retrieval recall and MRR per Slice (gated for Slices of at least 10 queries) and per Case (reported) | Jev-judged faithfulness, context precision, answer relevance, answer correctness; Route Accuracy and Graph Recall (advisory) |
| Blocks merges | Yes | No: it never runs on PRs |
| Missing secret | n/a | If the run needs it, the run fails with an error annotation naming the secret; it is never skipped |

**Hermetic Tier and the runner's CPU.** The INT8 reranker's logits depend on which onnxruntime kernel the CPU selects. On GitHub's `ubuntu-latest` pool, x86 AVX-512 VNNI runners (AMD EPYC 9V74/9V45, Intel Xeon 8573C/6973P) and AVX2-only runners (AMD EPYC 7763) score the same Gold Set query/Chunk pairs up to 0.90 logits apart (mean 0.16). Scores are bit-identical on any two machines of the same kernel class, and the FP32 export agrees across every CPU. The runner pool is mixed, so the gate:
- never compares a raw rerank score against a fixed value: the old `unanswerable_max_rerank_score` ceiling flaked on eval_22 (-0.146 on AVX2, +0.080 on VNNI, against a ceiling of 0.0);
- sets each floor from the lowest kernel class: rankings flip between classes (on Gold Set 3.0.0, eval_42's recall is 1.0 on VNNI and 0.5 on AVX2 and ARM; eval_10's reciprocal rank is 1.0 on VNNI and ARM and 0.5 on AVX2). The `Log reranker kernel class` step in the job's log shows which class ran.

**Hermetic floors** (`hermetic_thresholds.json`, #44). Each floor is the lowest value measured across the CPU kernel classes, rounded down to two decimals, with no extra slack: the tier is deterministic within a kernel class. The measured values sit next to the floors under `measured`, and `load_thresholds` refuses a file whose floor is above any kernel class's measured value. Measured on Gold Set 3.0.0 (recall / MRR):

| Group (queries) | AVX2 (EPYC 7763) | AVX-512 VNNI (EPYC 9V45) | ARM (Apple Silicon, local) | Floor |
| :--- | :--- | :--- | :--- | :--- |
| overall (66) | 0.6774 / 0.6625 | 0.6850 / 0.6665 | 0.6774 / 0.6716 | 0.67 / 0.66 |
| factoid (41) | 0.7317 / 0.6524 | 0.7317 / 0.6484 | 0.7317 / 0.6524 | 0.73 / 0.64 |
| multihop (15) | 0.6778 / 0.7667 | 0.7111 / 0.7667 | 0.6778 / 0.7667 | 0.67 / 0.76 |
| long_context (10) | 0.4544 / 0.5478 | 0.4544 / 0.5908 | 0.4544 / 0.6075 | 0.45 / 0.54 |

Recall is below 1.0 on every gated Slice, so the tier discriminates; the weakest Cases are `paraphrase` and `ambiguity` (recall about 0.36). Each run ends by listing every metric that differs from the `measured` value for its CPU's Kernel Class; that list is advisory and never fails the gate. To re-measure, run `lattice-rag hermetic --output` locally and read the per-query table from the `hermetic-tier` job log on at least one AVX2 and one VNNI runner (re-run the job until both classes have appeared), then take the lowest value per group. A floor that proves flaky is re-measured and the reason recorded, not padded with slack.

**Gold Set provenance.** Before 3.0.0 the corpus was assembled arbitrarily: five short hand-written Documents (10 Chunks) chosen for convenience, not drawn from any defined source or sized to make retrieval rank. It was imperfect: Hermetic recall was 1.0 on every Slice, some reference answers claimed behaviour the code does not have, and several `expected_entities` never appeared in it. Numbers measured on it (the 2026-10-25 audit, the #38 checkpoint's 92.6% Route Accuracy) are not comparable with 3.0.0 results. Gold Set 3.0.0 adds the repo's six long-form docs, split into Documents and snapshotted into the file (47 Documents, 169 Chunks), but it keeps the five original Documents, so some of that arbitrariness carries over. Treat the corpus as a test fixture, not a sample of real traffic.

**Live Tier** (`lattice-rag eval --dataset eval_dataset.json --baseline eval_baseline.json --output live_tier_report.json`, on an ephemeral database; to run it on GitHub, see [below](#running-the-live-tier-on-github)):
- **One Pinned Eval Model** (#74, ADR-0007). Every answer comes from the model `pinned_model` in `eval_baseline.json` names (`gemini:gemini-3.5-flash-lite`), or from the default pool's first member when it names none; `LLM_POOL` is ignored and the generation parameters are production's. Queries run one at a time.
  - A rate-limited call waits for the provider's retry delay (a minute when a 429 names none, as Gemini's may) and asks the same model again. The wait is outside the per-call timeout and the circuit breaker, and the pinned member's breaker never opens: with no next member, skipping the model would only turn queries into the fallback.
  - Calls are paced from the limits the provider reports: with no requests left, or fewer tokens left than the last call spent, the next call waits for that window to reset. Providers that report no per-minute limit get a fixed pace: Groq one call every 6 s (10 requests a minute); Gemini 4.5 s, about 13 a minute, under the 15 that this project's AI Studio page gives `gemini-3.5-flash-lite` (read 2026-12-19, with 250K tokens a minute and 500 requests a day; a peak of 16 a minute had already been hit); Cloudflare 4 s, an unmeasured assumption. At 500 requests a day, one Gemini project allows about six full passes. Before each query the run checks the remaining requests the provider last reported (Groq does), and stops as incomplete (`completion: short_of_requests`, exit 3) when some but fewer are left than the remaining queries need (not counting chitchat, or queries the Eval Recording holds an answer for), instead of spending them on a run that cannot finish. With none left, the reset time decides: a short wait, or the daily limit. A pinned Gemini model without its own `@thinking` gets the setting production sends it, `GEMINI_THINKING` included.
  - A stated wait over two minutes is the daily limit, and so are assumed one-minute waits that add up to more than two minutes for one call: the run stops, reports `completion: daily_limit` with the ids it did not reach under `notReached` (they are in no result or mean), and exits 3. Run the same command again on the next day's quota: it continues where it stopped, from the Eval Recording. On GitHub, resume the stopped run instead ([below](#running-the-live-tier-on-github)).
  - Three `provider_degraded` queries in a row stop the run as incomplete (`completion: provider_down`, exit 3). The pinned model's breaker never opens, so a hung provider would otherwise cost every query two full timeouts (about 65 s), and 83 queries would outlast the job's 60 minutes with no report written. A fresh answer in between starts the count again; a replayed one says nothing about the provider and does not.
  - An answer without text (a prompt the provider blocked) is not retried and does not stop the run: the query fails as `no_answer_text`, and its tokens still count.
- **Eval Recording** (#75, #76, ADR-0007). Every successful call is saved to `eval_recording.jsonl` (gitignored; `--recording` names another file) as it returns, and an identical request is replayed instead of sent. So a repeated run makes no generation calls and reports the same answers and scores, a change pays only for the queries whose prompt it alters, and a run that was killed or hit a limit continues where it stopped.
  - An answer's key covers the provider and everything sent: model, messages, answer budget, thinking setting and any other parameter, plus the Sample number. An entry keeps the full request, the answer, usage, finish reason, rate-limit state and, when sent, `system_fingerprint`; never keys or other headers.
  - Answers cut off by the length limit are recorded and marked `truncated`, because users would get them too. Errors, degraded answers and answers without text are not recorded.
  - Replayed queries do not wait for pacing. The report marks each query `replayed` or fresh. `usageByModel` and `totalUsage` hold only what this run spent; `savedUsage` holds what the replayed answers cost when they were recorded.
  - **`--replay` chooses how the recording is used** (#77):

    | Mode | Recorded request | Missing request | Keys |
    | :--- | :--- | :--- | :--- |
    | `auto` (default) | replayed | asked and recorded | only those its missing requests need |
    | `only` | replayed | listed as unresolved; the run is incomplete | none, and no network once the local models are downloaded |
    | `refresh` | ignored | asked and recorded in a new file | `TYPESAFE_API_KEY` and the pinned model's |

    - `auto` with a key absent first replays without making calls. If nothing is missing, that is the run. Otherwise it refuses, before any paid call, when a missing request needs the absent key. Missing judgments need only `TYPESAFE_API_KEY`. A missing Route, Noul decision or answer needs both, because a new decision can change the prompt and a new answer must be judged. When the keys it has are enough, it seeds and runs again, so that run takes about twice as long locally.
    - `only` lists, per query, the first request it lacks (`unresolved` in the report: query id and kind). What the query would ask after that depends on the missing answer, so it is not listed.
    - `refresh` never opens the recording it ignores. It writes to a new file beside it, `<name>-<UTC time>.jsonl`, or to the `--recording` path itself when no file is there. It prints the name: resume an interrupted refresh with `--recording <that file>`, not with another `refresh`.
  - **A replayed run is not a new measurement.** For independent draws, use `--samples N`: it draws Samples 0 to N-1, replays those already recorded, and so pays only for the new ones. Judgments are shared between Samples. The corpus is seeded once. Each Sample is reported and gated on its own; the run fails if any Sample fails, and is incomplete if any is. `--output` then holds a list, one report per Sample (`sample`). `--token-cap` covers the whole run, so two Samples may need a higher cap or a second start. The check for too few requests left looks at one Sample at a time. `--replay refresh`, or a new `--recording` file (named `eval_recording*.jsonl`, so git ignores it), starts over from Sample 0.
- **Cost before and during a run** (#78):
  - **`--plan`** makes no calls and needs no keys or recording. It runs the real pipeline over the recording and lists the missing Route, Noul, generation and judgment calls by query id, with the generation tokens they would probably cost. Where Jev has not decided yet it assumes the Expected Route and that Noul keeps every candidate Chunk, and marks the estimate *approximate*; the real run can then ask for more or fewer calls. Token estimates are fitted to the usage recorded for the same model, or use 4 characters per token and 150 answer tokens when there is none. It also prints the remaining requests the provider last reported, if a recorded answer has them (Groq does, Gemini does not), and says when they are fewer than the run needs. With `--replay refresh` it still estimates from the recording that run would ignore. A query that fails in the plan is named, and the plan exits 3.
  - **`--token-cap`** (default 100,000) limits the generation tokens one run spends. Before each call the run adds the prompt's estimate and the whole answer budget to what it has spent; if that passes the cap it stops as incomplete (`completion: token_cap`, exit 3). The same command continues it, with a new cap, because replayed answers cost nothing. After `--replay refresh`, drop that option and continue with the `--recording` file it names. An answer that reports no usage counts as its worst case; a failed call that reports none (a timeout) is not counted. Jev's tokens are not capped.
  - **`--query ID`** and **`--slice SLICE`** (both repeatable) run only the queries either one names; an unknown id or Slice is refused. The report is `partial`: `passedGate` and `regressionDelta` are null, a finished run exits 0 whatever it scored, and `measure-baseline` refuses it.
- **A recording without the baseline's answers.** Against a version 3 baseline, `eval` and `eval --plan` say first how many of the answers the baseline was measured from the recording lacks, and how to get them (`lattice-rag fetch-recording` once it is published). It is only a warning: drawing fresh Samples is legitimate.
- **Exit codes** (#77): 0 the gate passed, or a partial run or a plan finished; 1 the gate failed; 2 the run was refused (a bad option, an unusable Gold Set, baseline or recording, or a missing key); 3 the gate was not decided: the run is incomplete (`completion` says why: `daily_limit`, `short_of_requests`, `provider_down`, `token_cap` or `unresolved`), or the baseline does not cover it (`comparison`, below); 4 the run crashed, with a traceback. `--no-fail-on-regression` turns only 1 into 0. The run never opens the database at `LATTICEDB_PATH`, so it can run beside a server or another eval.
- A degraded answer (the pinned model failed, for a timeout or a 5xx, so the FAQ or offline message was served) is retried once after `EVAL_DEGRADED_RETRY_DELAY` seconds (default 5). If the retry is still degraded, the query fails as `provider_degraded` and is not judged. Each result records its `provider` and `model`; the report counts answers per model (`answersByModel`, the Model Mix), and `measure-baseline` refuses a mixed one. Compare runs only when they used the same model. In a pinned run the Model Mix counts answers only, so a `provider_degraded` or `no_answer_text` query adds nothing to it. Eval Jobs over the HTTP API keep the production Model Pool and report no `pinnedModel`.
- **Token usage** is what the providers reported, not an estimate: per query and for the run, per model, split into prompt, completion and reasoning (`usageByModel`, `totalUsage`, and the `Tokens` lines of the Markdown summary). Failed and retried generation calls count too. Jev's tokens are not included. It is not the whole quota picture: Groq's free tier runs out of requests before tokens, and Cloudflare counts neurons (ADR-0004).
- Fails on new failures, not on every hard query. It fails when any query's pipeline or judge errors or is `provider_degraded` (such a query is never judged), a metric regresses by more than `max_regression_delta`, or a **Known-Good Query** has a judged metric below `min_query_floor`. Known-Good Queries are the ids in `known_good` in `eval_baseline.json`: the queries that cleared the floor in every run or Sample of the last measurement. A query outside `known_good` that falls below the floor is a **Known-Weak Query**: it is listed under `knownWeak` in the report and in the Markdown summary, but does not fail the run. Gold Set 3.0.0 is hard on purpose; under the old rule (any query below the floor fails) the 2026-10-28 confirmation run had 0 errors and means within tolerance, yet 15 queries below the floor kept the run red. A baseline without `known_good` keeps that old any-query rule; the report's `floorRule` (`known_good` or `any_query`) says which rule applied, and `floorFailures` lists the ids that failed it. The thresholds are read from `eval_baseline.json` (`gate_thresholds`) and are not relaxed by this rule. A Noul contradiction veto zeroes that query's faithfulness, so it trips the floor. A red Live Tier run is a signal to investigate, not a merge block. Latency SLAs are not part of either tier; check them with `lattice-rag benchmark --sla-check`.
- **Per-query comparison** (#80, ADR-0007), against a version 3 baseline. Until #83 commits one, the version 2 rules apply: a metric regresses when the run's mean is lower than the baseline's mean, and nothing is redrawn.
  - **Unchanged queries count as exactly 0.** The baseline stores the keys of every query's generation request and judge request, which holds the context and the answer. A query whose keys match has `changed: false`. Any other query differs by its mean score minus its baseline mean over both Samples. So new Samples, fresh answers to an old prompt, and a new judge question all count as changed. A change that edits only how recorded answers are scored (score normalization, the veto threshold) changes no request, so these differences do not show it; the reported means do, and so does the floor.
  - **Each metric's mean difference is reported with its standard error** (`metricDifferences`), `s x sqrt(sum over changed queries (1/k_baseline + 1/k_run)) / n`: *s* is the metric's `noise` in the baseline, *k* the number of Samples and *n* the judged queries. The gate compares the mean difference with `max_regression_delta`; the standard error is for the reader. The report names the changed queries, largest drop first.
  - **A changed Known-Good Query below the floor is redrawn twice**, as the next two Samples, and fails only if the median of the three is below the floor on some metric. All three count in its difference. A redraw that fails does not clear the query. Redraws are under `redraws`, are recorded, and obey the token cap: a run stopped during them is incomplete and lists the queries under `redrawsPending`. Partial runs redraw nothing. Neither do Eval Jobs, decided 2026-12-24: they have no token cap, and their Model Pool could answer a redraw with another model. So an Eval Job that fails only on `floorFailures` rests on one draw per query: confirm it with `lattice-rag eval`.
  - **A run the baseline does not cover gets no verdict**: `comparison` is `unknown_kernel_class`, `partial_kernel_class` (a change was accepted on another class, see below), `other_gold_set` or `other_model`, `passedGate` is null (false if a query failed), and the command exits 3. The last one happens in Eval Jobs, whose production Model Pool can answer from any member, with `--model`, and after `pinned_model` in the baseline is edited, until a new baseline is measured with the new model; against a version 2 baseline the report says so too, but its verdict keeps the old rules.
- **Route Accuracy** is reported overall and per Slice, with every Misrouted query listed, and is compared with the optional `route_accuracy_floor` in `gate_thresholds` (0.80). The floor is advisory: a miss is reported as `MISSED` but never fails the run. The denominator is the scored queries only: the `chitchat` Slice is excluded (routed deterministically), and queries whose pipeline errored or whose Route was the unverified System 1 fallback (Jev unavailable) are counted separately in the report, not scored. Many unverified or errored queries mean the number says little about the router; read those counts first.
  - **Route set change (ADR-0003, #46).** Collapsing `vector_exact`, `graph_relational` and `hybrid` into the one retrieval Route `hybrid` (Routes: `hybrid`, `massive_context`, `chitchat`) moves Route Accuracy from **0.7375** (5 Routes) to an expected **~0.975** (3 Routes) on the 2026-10-27 default run. The jump comes only from the smaller Route set, since confusions among the three retrieval Routes are no longer misroutes. It is not a router improvement, so do not compare Route Accuracy across the change.
- **Graph Recall** is reported overall and per Slice: for each query with `expected_entities`, the share of them found among the Entities of the query's graph context, matched by name ignoring case and whitespace. It is computed, not judged, and advisory: it never fails the run. It lives in the Live Tier, not the Hermetic Tier, because it needs real entity extraction: the Hermetic Tier seeds with no entity extractor to stay fast, so its graph is empty. Queries without expected entities and queries whose pipeline errored are not scored. `load_gold_set` rejects any expected entity that the corpus never mentions as a whole term (case-insensitive), so a miss means extraction or traversal did not surface it, not that the Gold Set asked for something absent.
- **Measuring a baseline from two Samples** (#79, ADR-0007). A Sample is one independent draw of every Route, Noul decision and answer, so the noise includes Noul changing its mind.
  1. Record both Samples: `lattice-rag eval --samples 2 --recording eval_recording-baseline.jsonl --output samples.json --no-fail-on-regression`. Use a recording file of its own: the baseline stores the file's hash, which any later run that adds to it changes. Preview with `--plan` first; if the run stops as incomplete, the same command continues it. When the committed baseline is version 3, its rules apply to this run too: it exits 3 if the Gold Set changed, and otherwise may redraw a few Known-Good Queries.
  2. Measure: `lattice-rag measure-baseline samples.json --recording eval_recording-baseline.jsonl`. It refuses anything but Samples 0 and 1 of the whole Gold Set, complete, without a failed query, or an answer Jev could not check, answered by the one model the baseline pins, made with the shipped defaults, and with every answer it scored in the recording (after `--replay refresh`, name the new file that run printed). The Gold Set is `eval_dataset.json` unless `--dataset` names another, and must not have changed since the run.
  3. Confirm it with an independent Sample, on a throwaway copy of the recording so the hashed file stays as it was: `lattice-rag eval --samples 3 --recording <copy> --output confirm.json`. It replays Samples 0 and 1, draws Sample 2 and gates each on its own (exit 1 if one fails). Replaying the measured Samples confirms nothing, so read Sample 2's verdict. Do this before the next step: a baseline that does not hold has to be measured again, and so would its other classes.
  4. Publish the recording: `lattice-rag publish-recording --recording eval_recording-baseline.jsonl` (#81). It checks the file for secrets first. Then commit the baseline, which now names the published file, and its Decision Ledger.
  5. To cover another Kernel Class, put a copy of the fetched recording (`lattice-rag fetch-recording`) on that CPU, run `lattice-rag eval --recording <copy> --output class.json` there, then `lattice-rag measure-baseline class.json --recording <copy> --add-kernel-class`. That run exits 3, because the baseline does not cover the class yet; it is usable unless it is INCOMPLETE or a query failed. Identical requests are replayed, so only prompts that CPU changes are paid for. A recording that does not start with the measured one is refused, so for a third class continue from the second's. The class's request hashes are added, and its decisions go into the Decision Ledger, with its own Sample 0 scores for the queries that got another request there, and the baseline now names `<copy>` as its recording; everything measured stays. On that class, those queries are compared with its own scores, and are not Known-Good if they missed the floor there. The command prints how many prompts differ between classes. For the two x86 classes, GitHub's runners can stand in for `that CPU`: see [below](#adding-the-x86-kernel-classes). Publish again once every class is added: the baseline is then version 3.1.0.
  - **Published recordings.** `publish-recording` creates one public pre-release per baseline, tagged `eval-baseline-<version>` and never marked "latest". Its one asset, attached while the release is a draft, is a compressed copy of the recording with only the requests the baseline names. The baseline stores the tag, the asset's name and its SHA-256 under `sampled.recording.published`. It needs a token that may write releases (`GH_TOKEN`, or `gh auth login`).
    - It refuses a file other than the one the baseline was measured from, a tag that already exists, and a recording that seems to hold a secret: one of this machine's own credentials, or anything shaped like a key, token or password that the public Gold Set does not also contain. It names the entry, never the secret. The scan cannot recognise a key of unknown shape that is neither configured on the machine nor written behind a name such as `api_key`, and it takes the `--dataset` file for public, so publish only with the committed Gold Set.
    - If the file was added to after it was measured, for instance because the confirming Sample was not drawn on a copy, the refusal gives a `head` command that copies out the measured part; publish that.
    - `lattice-rag fetch-recording` downloads it without credentials, as `eval-baseline-<version>.jsonl`, and checks both hashes. A missing or altered asset is an error (exit 1) that writes nothing, and a file that is not the baseline's recording is never replaced. Replay it with `lattice-rag eval --samples 2 --replay only --recording eval-baseline-<version>.jsonl`; without `--replay only`, run on a copy, because new calls are added to the file.
    - From then on `sampled.recording` describes the published file, not the longer one it was made from. So a Kernel Class added after publishing continues from a copy of the **fetched** recording. Any baseline written over a published one gets the next minor version (3.1.0) and is published again under its own tag.
    - If publishing fails halfway, the draft is deleted. If that is impossible, or GitHub's answer to creating it was lost, the message says what to look for. If the release is public but the baseline could not be updated, because it was edited meanwhile or the disk is full, the message holds the reference to add by hand.
  - **Shipped defaults only.** A baseline describes what the code does by default, so `measure-baseline`, `--add-kernel-class` and `accept-baseline` refuse a run made with `--graph-context`, `--force-hops`, `GEMINI_THINKING` or any other variable that changes one of the run's recorded settings, and name each one. The default is the code's, not the environment's. To adopt an Experiment Arm, change the default in the code, then run again: recorded calls replay.
  - **What it writes** (version 3.0.0): `pinned_model`, `metrics` (means over both Samples), `max_regression_delta`, `known_good` (the queries with every judged metric at or above `min_query_floor` in both Samples) and `sampled`: the recording's name and SHA-256, the Gold Set's version and content hash, each query's score per Sample, the hash of each query's generation request, judge request, and Route and Noul decisions per Sample and Kernel Class (`requests`), each metric's `noise`, the pinned model and Route set it was measured with, and Route Accuracy per Sample (advisory, never part of the tolerance). The floors and `pass_thresholds` are policy and are edited by hand. Beside the baseline it writes the **Decision Ledger**, `decision_ledger.jsonl`: the Route and Noul decisions of Sample 0, for every covered Kernel Class. Commit both files together.
  - **Noise and tolerance.** A metric's `noise` is the standard deviation *s* of one query's score between the Samples (the root mean square over its *n* judged queries). The tolerance is two standard errors of a mean difference when every query is redrawn once, `2 x s x sqrt((1/2 + 1/1) / n)`, for the metric where that is largest, rounded up to 0.01, at least 0.01.
  - Version 2 baselines, the committed one included, still load and gate by their old rules. #83 measures and commits the first version 3 baseline. Re-measure when the pinned model, the Gold Set or the Route set changes. Any other change that moves the metrics on purpose (prompt, retrieval) can be accepted into a version 3 baseline instead.
- **Accepting a deliberate change** (#85, ADR-0007) into a version 3 baseline, by paying only for the queries it affects. `lattice-rag drift` previews them.
  1. Copy the baseline's recording (the fetched one, once it is published): `cp <baseline's recording> eval_recording-accept.jsonl`. Run both Samples over the whole Gold Set, on the Kernel Class the baseline was measured on: `lattice-rag eval --samples 2 --recording eval_recording-accept.jsonl --output accept.json`. Every query the change does not reach is replayed. A run on any other recording is refused, because it answers those queries again. So is one joined from two files that answer the same request differently. If the run stops as incomplete, the same command continues it.
  2. `lattice-rag accept-baseline accept.json --recording eval_recording-accept.jsonl`. For each query whose generation request, judge request, or Route or Noul decision differs from the recorded one in either Sample, it replaces the scores and request hashes, decides again whether it is Known-Good, and adds its decisions to the Decision Ledger. Every other query's entry stays as it is. The means and Route Accuracy follow; `notes` gets a line that names the queries.
  3. `lattice-rag drift` now reports 0 affected. Add the other Kernel Classes again (step 5 of measuring, above), publish the new recording, then commit the baseline and its ledger together. To add the x86 classes on GitHub's runners, publish and commit first, as [below](#adding-the-x86-kernel-classes), and again once they are added.
  - **The gate decides.** `accept-baseline` applies the baseline's gate to both Samples itself. If either fails, it says why and changes nothing, unless `--reason "..."` says why the change is right; the reason is kept in `notes`.
  - **The noise and the tolerance stay** those of the last full measure, so accepting a change never loosens the gate it was judged by.
  - **Other Kernel Classes keep only the unaffected queries.** What they send for the affected ones is out of date, so those entries go; what they sent for the others stays true. Until such a class is added again (`--add-kernel-class`, which replaces all of it), `drift` there counts a query without an entry as unresolved, and a run gets no verdict (`partial_kernel_class`, exit 3). A class with nothing left is removed and reads as unknown. If you have such a CPU, add the class again before publishing: the accepted recording still holds what the class was answered, and publishing keeps only what the baseline names. GitHub's runners need the published file, so for them publish first; at worst that pays again for some of the affected queries.
  - **Refused**, with nothing changed: a partial or incomplete run, anything but Samples 0 and 1, a run on another Kernel Class than the measured one, a run with other settings than the shipped defaults (above), a run in which nothing changed, and one in which a query that sent nothing new scored differently (the scoring code changed). A different pinned model, Gold Set or Route set needs a full re-measure, and the message says so.
- **Pruning the Decision Ledger** (#85): `lattice-rag prune-ledger` removes the decisions that no covered Kernel Class uses, such as those an accepted change replaced, and lists them. `drift` never reads those, so its results are the same before and after. It also removes the decisions `fill-ledger` added (below) that no class uses; a query that still needs one is unresolved again.

### Running the Live Tier on GitHub

`live-tier.yml` (#87) runs `lattice-rag eval` when a person starts it, from the Actions page or with `gh`. It never runs by itself. Runs wait for each other, and for the weekly provider check, in the order they were started. It uses the code, baseline and workflow of the branch it is started on.

```bash
gh workflow run live-tier.yml --ref <branch>                                 # the whole Gold Set
gh workflow run live-tier.yml --ref <branch> -f queries="eval_01 eval_02"    # a partial run, no verdict
gh workflow run live-tier.yml --ref <branch> -f resume_run=<run id>          # continue a run
```

| Input | Effect |
| :--- | :--- |
| `token_cap` | `--token-cap` (default 100000) |
| `queries`, `slices` | `--query`, `--slice`: several values, separated by spaces or commas |
| `replay` | `--replay`: `auto`, `only` or `refresh` |
| `resume_run` | the number of an earlier Live Tier run, from its URL: continue its recording |
| `guardrail_skip_rerank_score` | a trial value for `GUARDRAIL_SKIP_RERANK_SCORE` (below) |
| `publish` | run no eval, publish the baseline's recording instead |

- **What it starts from**, the first of these that exists: the recording of `resume_run`; the baseline's published recording, fetched and verified; nothing. With `replay=refresh` it always starts from nothing; to continue an interrupted refresh, resume it with `auto`. Only a Live Tier run that a person started in this repository can be resumed.
- **What it keeps**, whether it passed, failed, was cancelled or hit its 60-minute limit: the artifact `live-tier-recording` (`eval_recording.jsonl`, with everything it paid for) and, if the eval got that far, `live-tier-report` (`live_tier_report.json`). GitHub deletes artifacts after 90 days, and anyone signed in to GitHub can download them, as the repository is public.
- **The job summary** starts with the outcome: passed, gate failed, incomplete and why, no verdict, refused, cancelled or crashed. Then come the CPU's Kernel Class, the tokens spent and saved, the command that continues an unfinished run, and the full report. The job is green only when `eval` exits 0, so a run without a verdict (exit 3) is red.
- **Do not use "Re-run jobs"**: it is refused, because it would start without what the first attempt recorded. Dispatch again, with `resume_run` if that run uploaded a recording.
- **Publishing** is a separate job, the only one that can write to the repository. `gh workflow run live-tier.yml --ref <branch> -f publish=true -f resume_run=<run id>` runs `publish-recording` on that run's recording, which must be the one the branch's committed baseline names. It commits nothing: download the artifact `published-baseline` and commit its `eval_baseline.json`. Its secret scan also looks for the repository's own secrets.

#### Adding the x86 Kernel Classes

The baseline is measured on an ARM Mac. GitHub's runners then cover AVX2 and AVX-512 VNNI, starting from the published recording. Publishing and dispatching each need the maintainer's go-ahead.

1. Publish the ARM baseline (step 4 of measuring, above), commit it with its Decision Ledger to a branch, and push the branch.
2. Dispatch that branch: `gh workflow run live-tier.yml --ref <branch>`. The run fetches the published recording and pays only for prompts its CPU changes.
3. Read the Kernel Class in the job summary: GitHub picks the CPU. The run ends red, with "No verdict: the baseline does not cover this CPU's Kernel Class". If it is incomplete, resume it. Then add the class:

   ```bash
   gh run download <run id> --name live-tier-recording --name live-tier-report --dir class-1
   lattice-rag measure-baseline class-1/live-tier-report/live_tier_report.json --recording class-1/live-tier-recording/eval_recording.jsonl --add-kernel-class
   ```

   Do not push this baseline yet: it names a recording that is not published, so a run on it would have none to fetch.
4. For the other class, continue from that run's recording: `gh workflow run live-tier.yml --ref <branch> -f resume_run=<run id>`. If it lands on the first class again, it replays everything and spends nothing; start another. Add the second class in the same way.
5. Publish the second class's recording as 3.1.0: `lattice-rag publish-recording --recording <its eval_recording.jsonl>`. Then commit the baseline and its ledger.

### The weekly provider check

`provider-check.yml` (#88) runs `lattice-rag check-providers` every Monday, and whenever a person starts it (`gh workflow run provider-check.yml`). Replayed results are only valid while the providers still answer alike, and a provider can change a model under the same name. It is the only scheduled workflow that spends quota: about 12,000 generation tokens in 10 requests, and never more than 20,000. It takes turns with the Live Tier, can only read the repository, and never changes the baseline, the Decision Ledger or the published recording.

**What it asks.** It fetches the baseline's published recording and asks 10 of its queries again: the first 8 on `hybrid` and the first 2 on `massive_context`, in Gold Set order, that are Known-Good, sent the same prompt in both Samples, and had every candidate Chunk kept by Noul (the recording does not hold the text of a dropped one). They stay the same until the baseline changes. If fewer qualify, it asks fewer: the report starts with how many it asked on each Route, and the check is incomplete when a Route has none.
- **Jev** gets both Samples' judgments of each query (20), its Route request and its Noul request.
- **The Pinned Eval Model** gets the recorded request of each query, exactly as it was sent. Jev judges the new answer. It is compared with the recorded answers *as Jev scores them today*, so a change in Jev does not show up as a change in this model.

Nothing is retrieved, so it needs no local models, and the runner's CPU does not matter.

**What the result means.** The job summary has a section for Jev and one for the Pinned Eval Model.

| Job summary | Exit | Meaning |
| :--- | :--- | :--- |
| no change | 0 | No new model name, and every shift is within its limit |
| nothing to check yet | 0 | The baseline is version 2 (the committed one, until #83). Nothing was asked |
| *provider* moved | 1 | A response named another model, or the mean of a score shifted, up or down, by more than 3 × its expected standard error |
| no summary | 2 | Refused: a secret is missing, the baseline's recording is not published (run `publish-recording` and commit the updated baseline) or could not be fetched, or no recorded question can be asked again because the prompts, the questions to Jev or the Gold Set changed. The reason is in the log |
| *provider* incomplete | 3 | A quota, the token cap or a failing provider stopped it. This says nothing about drift. Start it again later |
| incomplete, no *Route* query | 3 | No query on that Route qualifies any more, so this check cannot see a change there. Starting it again does not help; the next accepted or measured baseline can |
| no summary | 4 | The check crashed. See the log |

A changed `system_fingerprint`, or a response that no longer names its model, is reported and never fails the check. A name proves less for Gemini, which names `gemini-3.5-flash-lite` without a version: it can change behind that name, and then only the scores show it.

**The limits.** The expected standard error uses the baseline's noise per query for the Pinned Eval Model, how much the two Samples differ for Route and Noul decisions, and 0.005 for Jev's scores (ADR-0007).
- **Ten queries reveal only large shifts in generation.** With the noise measured for #83, the mean has to move by 0.12 on faithfulness, 0.045 on context precision, and 0.067 on answer relevance and answer correctness. A smaller change goes unnoticed, and one of just that size shows only about half the time. The Jev limits are much tighter, 0.005 on the judge's scores.
- **Check Jev's 0.005 against the first real run.** It comes from only 20 answers. **Spread of single changes** shows how much single scores varied, with what the noise figure predicts in brackets. If the spread of Jev's scores is well above that and nothing else points to a change, correct `JUDGE_NOISE` in `eval/provider_check.py`; until then, do not rely on a red Jev result. If the real figure were 0.010, Jev would be red in 44% of weeks without a real change. A wide spread with a mean near 0 can also be a real change that raises some scores and lowers others.
- **False alarms are rare but possible:** about one a year with no real change, if the noise figures are right. One new answer that Jev vetoes for a contradiction moves faithfulness by about 0.095, which is not enough alone. The limit was 2 × the standard error at first, which gave 15 to 19 a year; #88 has the calculation and the decision.

**The schedule can stop.** GitHub disables scheduled workflows in a public repository after 60 days without activity. If no check has run for some weeks, enable it again on the Actions page.

**When a provider moved:**
1. Read its section. Another **model name** is certain: go to step 3.
2. If only scores shifted, look at **Largest single change** and at the spread. If one query explains most of the shift, it is probably noise. Start the check once more. If the shift does not come back, stop here. If it does, a real change is more likely but not proven: both runs compare with the same recorded answers, so a false Jev alarm comes back in the same score and direction about 6% of the time.
3. Until this is settled, do not trust a Live Tier result that mixes replayed and new answers. If Jev moved, that is any run with a new judgment or decision.
4. Decide whether to **measure the baseline again from scratch** ("Measuring a baseline from two Samples", above). It is the only remedy, because recorded and new answers now come from different models. `accept-baseline` does not fit: it keeps the old results of unaffected queries.
5. Write on an issue what moved and what was decided. The check stays red until the new baseline's recording is published.

### Prompt Drift

`lattice-rag drift` (#82, ADR-0007) shows which Gold Set queries a change affects before any quota is spent. It needs no keys, and no network once the local models are cached. It rebuilds each query's generation request from the code and the Decision Ledger, and compares its hash with the one the baseline recorded on this Kernel Class:

- **unchanged**: the Pinned Eval Model would get the same request, so the recorded answer still applies;
- **changed**: it would get another request, or none;
- **unresolved**: the change asks Jev something the ledger does not hold, so the prompt is unknown (or a change was accepted on another Kernel Class and this one has no results for the query since, or its pipeline failed, or fell back because a Route or Noul decision could not be made, which is said separately). Most retrieval changes show up here, because other candidate Chunks make another Noul request.

**Affected** is changed plus unresolved. Each affected query is listed with its Slice, Route and estimated generation tokens; for an unresolved one the Route and tokens assume the Expected Route and that Noul keeps every candidate. Queries without a prompt, such as greetings, are not counted.

The result is **unknown**, never unchanged, when the baseline is version 2 (the committed one, until #83), does not cover this Kernel Class, was measured on another Gold Set or with another model than `pinned_model` now names, and when graph context is enabled by configuration (#71 §9; #65 decides what to do if it changes that default). `--graph-context on` or `relational` compares as if that mode were enabled; with `on` every prompt differs, so no query is unchanged.

The command seeds its database with entities, as the Live Tier does and unlike the Hermetic Tier. Entities reach no prompt while graph context is off, but LatticeDB's BM25 returns other Chunks in a database without them: seeded that way, unmodified code showed 2 of 80 queries as unresolved (measured 2026-12-23 on ARM).

Drift is information: the command exits 0 whatever it finds. It exits 1 when the baseline, the ledger or the Gold Set is missing or malformed, or when the ledger lacks a decision the baseline used. If it cannot be computed for another reason, such as a model that does not load, the result is unknown.

**On every PR** (#84), the `hermetic-tier` job runs it after the gate. It needs no secrets, so it runs for forks too, and it posts no comment.
- **The job summary** shows the counts, the affected queries, the estimated tokens, the Kernel Class and the command to run next. To judge the affected queries of a branch in this repository, you can also start the Live Tier on GitHub.
- **Drift that is already on `main`** shows too, because the baseline is the reference. Every push to `main` uploads its result. The PR job compares with the newest of the last 10 pushes that has one for the same Kernel Class: a changed query is already on `main` if `main` sends exactly the same request for it. If both lack the same decision, the summary says so and still asks for it to be filled in: the PR may use Jev's answer in another way, so its effect is not known yet. Changes merged after that push count as the PR's own. Without such a result, the summary says that inherited drift may be included.
- **The artifact** `prompt-drift-<kernel class>` holds `drift.json` (`drift --output`), with every decision the ledger lacks as a complete request.

**Filling in missing decisions** turns unresolved queries into changed or unchanged ones. It works on any CPU and needs only `TYPESAFE_API_KEY`:
1. `gh run download <run id> --name prompt-drift-<kernel class> --dir drift/<run id>`
2. `lattice-rag fill-ledger drift/<run id>/drift.json` asks Jev and adds the answers to the Decision Ledger, marked `"filled": true`. It leaves out a request that Jev cannot answer, and stops at any other failure; both exit 1 with the reason, and the same command asks for what is left.
3. Commit the ledger to the PR and look at its next run. A new Route can need a Noul decision that nobody has asked for yet, so a second round is possible.

`drift` counts filled decisions beside the ones the baseline used. They never replace a measured one: `accept-baseline` and `measure-baseline` ask again, and what they record wins. Filling does not cover a new Kernel Class, which needs scores as well (`--add-kernel-class`).

**A result from a fork's PR is untrusted input**, and its requests are sent with your key. So `fill-ledger` refuses the whole file, before it asks anything, unless:
- it is at most 4 MiB. That is at most 4.2 million input tokens, about $0.18 at the $0.042 per million that #71 quotes;
- it asks for at most one Route and one Noul decision per Gold Set query, with that query's own text, and the questions in the router's or guardrail's shape and order;
- it names this checkout's Jev model;
- each key is the hash of its request, so an altered request cannot pass for another one in the ledger. The hash ignores order, which is why the order is checked as well.

It does not check the Chunk texts or the wording of the questions, because a PR may change both. Run `fill-ledger` from your own checkout, with `--baseline` pointing at the PR's file. Do not run a fork's code with your key in the environment.

### Rerank-score Noul skip (off by default)

`GUARDRAIL_SKIP_RERANK_SCORE` lets chunks the cross-encoder already rates clearly relevant skip the Jev Noul context guardrail (`RerankScoreGate` in `routing/guardrail.py`). A chunk whose `rerank_score` (the raw bge-reranker logit, not a probability) is at or above the value is kept without a Noul question; the others are still judged by Noul, and the reranker's order is kept. When every chunk clears the value no Noul call is made, which is the only case that saves a network round-trip; otherwise it only shrinks the Noul request. The setting ships **unset (off)**, and the code default must stay off. It is enabled per deployment, through the environment, and only with Live Tier evidence:

1. **Pick a candidate from the Hermetic Tier.** `lattice-rag hermetic --output h.json` lists each query's top rerank score. The candidate must sit well above every `unanswerable` query's top score on every CPU the deployment can land on (at the time of writing the highest is eval_22: -0.15 on AVX2 and +0.08 on AVX-512 VNNI; see the Hermetic Tier note above), so unanswerable queries still go to Noul; 3.0 is a reasonable first trial.
2. **Measure with the gate on.** Run the Live Tier three times with the candidate: `GUARDRAIL_SKIP_RERANK_SCORE=<value> lattice-rag eval --dataset eval_dataset.json --baseline eval_baseline.json --output on-rN.json --recording eval_recording-on-rN.jsonl`, or dispatch `live-tier.yml` with the `guardrail_skip_rerank_score` input (left empty, the gate stays off). `eval` reuses the served guardrail, so the setting applies to the ephemeral pipeline too.
3. **Compare against the measured baseline** (`measurement` in `eval_baseline.json`, three gate-off runs) and enable only if all of these hold:
   - every metric mean, above all `faithfulness` and `context_precision` (the two the guardrail protects), is within `max_regression_delta` (0.03 since the #49 re-baseline) of the baseline mean;
   - no query that passes in the baseline runs fails in all three gate-on runs;
   - the Noul contradiction vetoes on `long_context` (baseline: 1, 1 and 2 per run) do not increase, and every `unanswerable` query that passes in the baseline still passes.
4. **Record and enable.** Put the three run means and the veto counts in the PR that sets the variable in the deployment environment (for example the Cloud Run service's env vars), and keep the reports. Re-run this procedure when the reranker model, `top_k`, the Gold Set or the threshold changes.

### Experiment Arms (spec #22)

Three switches let the phase 5 experiments run as Experiment Arms of the Live Tier without code edits. Each default is the configuration the experiment kept (results below), so the baseline describes the unconfigured system once it is re-measured on these defaults. Each arm is one `lattice-rag eval` run with its own `--output`. The shell environment takes precedence over `.env`, so an arm set inline does not need `.env` edited. The decision rules are in the tickets and in ADR-0003. #46's outcome is recorded in ADR-0003; #47 and #48 are summarised below. An arm that adds graph triples to every prompt can need more than the default token cap: on 2026-12-22 `--plan` estimated 119,000 tokens for `--graph-context on --force-hops 2`, against 87,000 for the shipped defaults. Check an arm with `--plan` first and raise `--token-cap`, or run it again after it stops (exit 3) to finish it. Each result's `queryId` is its Gold Set id, which gives its Slice.

Common arguments: `ARGS="--dataset eval_dataset.json --baseline eval_baseline.json --no-fail-on-regression"`.

**Comparing two arms** (#86). `lattice-rag compare-arms FIRST SECOND` takes two `--output` reports and says, per Slice and metric, whether the second arm is better than the first. It makes no calls and needs no keys. It takes the noise and the tolerance (`max_regression_delta`) from a **version 3** baseline, so it refuses the committed version 2 file until #83 replaces it.

| Verdict | When (*d* is the mean difference, SE its standard error) |
| :--- | :--- |
| better, worse | *d* is larger than both the tolerance and 2 x SE |
| no meaningful difference | the whole range *d* ± 2 x SE lies inside the tolerance |
| inconclusive | anything else |

- Each row shows *d*, SE, the judged queries and how many of them changed. The formula is the gate's (Per-query comparison, above), over one Slice: a query that sent the same in both arms counts as exactly 0. The gate's redraws are left out, because only low scores are redrawn.
- **Adding a Sample.** Run each arm's command again with `--samples 2` (then 3, ...) and `--differs-from <the other arm's report>`. Recorded Samples replay, and the new one is drawn only for the queries whose requests differ between the arms in Sample 0. Its report is `partial`. ADR-0005's rule of three Live Tier runs per arm means three Samples.
- **`--exclude-vetoed`** leaves out each faithfulness score that a Noul contradiction veto zeroed, as ADR-0003's amendment and ADR-0005 require. The report always names the vetoed queries and says whether they are included.
- **Refused** (exit 2): an unfinished arm, and arms with different Gold Sets, Kernel Classes or queries. Arms scored by different judge questions or another veto threshold are refused too. Failed queries are not compared: they are named, and each verdict says how many of the Slice's queries are not in it, so read a verdict that rests on few of them with care. Reports made before #86 do not hold their settings; make them again from the recording.
- **Another model** (ADR-0004). `eval --model provider:model` answers every query with that model. The baseline keeps its pinned model, and `measure-baseline` refuses such a run. Against a version 3 baseline a finished run exits 3, because the gate does not cover another model. Against a version 2 baseline the old rules still give a verdict, which says nothing about the arm. Two models are compared only if every other setting is the same (the message names one that is not) and every query got the same Route and prompt. So give both arms the same `--recording`: the second then replays the first's Route and Noul decisions. The noise was measured on the pinned model, so the other model's uncertainty is an estimate, and the report says so.

**#46 Route ablation (ADR-0003): forced hop count.** `--force-hops 1|2` makes every query the router sends to the retrieval Route (`hybrid`) walk that many graph hops instead of the default 1. The ablation itself ran before the collapse, when the flag covered `vector_exact`, `hybrid` and `graph_relational` alike. `massive_context` keeps its own hop count (1) in both arms, and `chitchat` never retrieves. It is an eval-only CLI option: the app, the API and `.env` have no equivalent. The router still runs, so Route Accuracy reports the router's real pick. There are two arms (before the collapse `vector_exact` and `hybrid` already ran identically):

```bash
lattice-rag eval $ARGS --force-hops 1 --output ablation-1hop.json
lattice-rag eval $ARGS --force-hops 2 --output ablation-2hop.json
```

**#47 Graph context in the prompt: `GRAPH_CONTEXT_IN_PROMPT=on|off|relational`** (default `off`, the kept configuration). The setting decides which part of the traversed subgraph reaches the generation prompt:
- `on`: the whole subgraph, on `hybrid` and `massive_context`.
- `off`: none.
- `relational`: only on the retrieval Route (`hybrid`), capped at the first 10 edges and the Entities they connect.

Traversal runs in every mode, so Graph Recall and the UI's graph path do not change. The Live Tier judge receives exactly the triples the generator received, so `off` is never judged against evidence the answer lacked. `eval --graph-context` overrides the variable for a single run:

```bash
# A copy of the baseline's recording, because the baseline stores that file's hash
cp eval_recording-baseline.jsonl eval_recording-graph.jsonl
ARM="$ARGS --recording eval_recording-graph.jsonl"

lattice-rag eval $ARM --graph-context on --plan        # what the new arm would cost
lattice-rag eval $ARM --graph-context off --output graph-off.json
lattice-rag eval $ARM --graph-context on  --output graph-on.json
lattice-rag compare-arms graph-off.json graph-on.json  # better: `on` beats `off`

# only if a row that matters is inconclusive: one more Sample of the queries that differ
lattice-rag eval $ARM --graph-context off --samples 2 --differs-from graph-on.json  --output graph-off.json
lattice-rag eval $ARM --graph-context on  --samples 2 --differs-from graph-off.json --output graph-on.json
lattice-rag compare-arms graph-off.json graph-on.json

# only if the outcome rule calls for the restricted configuration:
lattice-rag eval $ARM --graph-context relational --output graph-relational.json
```

`off` is the default, so while the code and Gold Set are the baseline's, its first two Samples replay from the baseline's recording and only `on` is paid for. Without a recorded baseline both arms are paid for: #86 puts that at about 150k tokens. The arms have not been repeated this way yet; the result below is from before Eval Recordings.

Result (2026-10-27, Model Pool led by `openai/gpt-oss-120b`, 83 queries, 0 errors; faithfulness / context precision / answer relevance / answer correctness):

| Slice | `on` | `off` |
|---|---|---|
| all | 0.774 / 0.728 / 0.850 / 0.759 | 0.793 / 0.746 / 0.854 / 0.750 |
| factoid | 0.770 / 0.761 / 0.889 / 0.782 | 0.813 / 0.783 / 0.885 / 0.769 |
| multihop | 0.738 / 0.726 / 0.809 / 0.698 | 0.754 / 0.732 / 0.821 / 0.710 |
| long_context | 0.629 / 0.593 / 0.718 / 0.525 | 0.577 / 0.614 / 0.742 / 0.519 |
| unanswerable (faith / corr) | 0.926 / 0.871 | 0.931 / 0.849 |

`on` does not beat `off` by more than 0.06 on `multihop`, so under the tie rule graph context is **dropped**: the default is `off` in `AppConfig`, and so in both composition roots. With `off` the prompt carries no `<graph>` block and no graph rule (`generation/prompt.py` adds both only when graph context is sent), and the judge gets no triples. Traversal still runs for the API's graph path and Graph Recall. `on` and `relational` stay for future experiments.

**#48 Noul on `massive_context`.** Compare the arms on the `long_context` Slice, and within it only the queries whose chosen Route (`chosen_route` in each report result) was `massive_context` in every arm being compared: the switches change nothing on the other Routes, so a `long_context` query routed elsewhere only adds judge noise.
- `GUARDRAIL_MASSIVE_CONTEXT_THRESHOLD` sets the Noul threshold used by `massive_context` retrieval only. It defaults to 0.35 (the kept variant, below), and the other Routes always keep 0.50.
- `GUARDRAIL_SKIP_MASSIVE_CONTEXT=true` sends no `massive_context` chunk to Noul. Those answers are Unverified (`unverified: true`) and never written to Tier 1. The skip wins over the threshold.

```bash
GUARDRAIL_MASSIVE_CONTEXT_THRESHOLD=0.50 lattice-rag eval $ARGS --output noul-050.json
GUARDRAIL_MASSIVE_CONTEXT_THRESHOLD=0.35 lattice-rag eval $ARGS --output noul-035.json
GUARDRAIL_SKIP_MASSIVE_CONTEXT=true      lattice-rag eval $ARGS --output noul-skip.json
```

Result (2026-10-27, Model Pool, `long_context` Slice, 10 queries, 0 errors; faithfulness / context precision / answer relevance / answer correctness):

| Arm | Scores |
|---|---|
| 0.50 | 0.577 / 0.598 / 0.726 / 0.536 |
| 0.35 | 0.624 / 0.592 / 0.727 / 0.533 |
| skip | 0.471 / 0.595 / 0.719 / 0.557 |

0.50 and 0.35 are within the 0.06 tolerance, a tie, so the per-route threshold is kept: **`GUARDRAIL_MASSIVE_CONTEXT_THRESHOLD=0.35`** is the default. Skip does not beat the best threshold by more than 0.06 on any metric, so `GUARDRAIL_SKIP_MASSIVE_CONTEXT` stays `false` (a skipped guardrail would leave every `massive_context` answer Unverified and out of Tier 1; `test_phase5_switches.py` checks this). Caveat: the arms were answered by a mix of pool models, and only 2 of 10 queries had the same model in all three arms, so this comparison is noisier than #47's.

The kept configuration of #47 and #48 is the `AppConfig` default, which `app.py` `lifespan()` and `harness.py` `build_harness()` both read, and is recorded in `.env.example`. An arm overrides it through the environment.

Container images are built by Cloud Run from source at deploy time (`scripts/deploy_cloud_run.sh`); CI neither builds nor publishes them. Run `scripts/check_image.sh` on a Mac before deploying a change to the `Dockerfile` or the dependencies: it builds the image with Apple's `container`, checks its dependency versions against `pyproject.toml`, and boots the server.
