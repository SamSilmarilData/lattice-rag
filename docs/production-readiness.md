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

## 6. Continuous Integration & Evaluation

Every push and pull request runs key-free quality gates (`eval-gate.yml`). Answers are judged by the **Live Tier**, which a person starts (`live-tier.yml`, or `lattice-rag eval` on your machine). It replays recorded provider calls and pays only for new ones. A small weekly check (`provider-check.yml`) looks for models that changed under the same name. Terms such as Sample, Eval Recording and Kernel Class are in [`GLOSSARY.md`](../GLOSSARY.md); the reasons are in ADR-0002 and ADR-0007.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/d10-cicd-pipeline-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="diagrams/d10-cicd-pipeline-light.svg">
  <img alt="CI Quality Gates & Evaluation" src="diagrams/d10-cicd-pipeline-dark.svg" width="100%">
</picture>

<sub>Interactive &amp; High-Resolution Inspection: <a href="diagrams/d10-cicd-pipeline-dark.html">Dark Specimen</a> | <a href="diagrams/d10-cicd-pipeline-light.html">Light Specimen</a></sub>

### Which task do you have?

| You want to | Do this | Generation tokens |
| :--- | :--- | :--- |
| See which queries a change affects | [Check what a change affects](#check-what-a-change-affects) | 0 |
| Know whether the answers got worse | [Judge a change](#judge-a-change) | 0 if no prompt changed, else about 650 per `hybrid` query and 2,060 per `massive_context` query |
| Choose between two settings or models | [Compare two arms](#compare-two-arms) | One Sample of the queries that differ; 0 for the comparison |
| Keep a change that moves the scores on purpose | [Accept a deliberate change](#accept-a-deliberate-change) | Two Samples of the affected queries |
| Start over after a new pinned model, Gold Set or Route set | [Make a new baseline](#make-a-new-baseline) | 126,410 to measure, 63,264 to confirm |
| Act on a red weekly check | [The weekly provider check](#the-weekly-provider-check) | About 12,000 a week |

**Where the figures come from.** They were measured on 2026-12-24 and 2026-12-25 with `gemini-3.5-flash-lite` (#83): two Samples for the baseline and one to confirm it, of 80 answers each. The averages per query are over these 240 answers: 216 on `hybrid` (649 tokens) and 24 on `massive_context` (2,059). A Sample took six to seven minutes. Jev's tokens are not counted: TypeSafe bills them separately, at $0.042 per million input tokens (#71).

**Requests can run out before tokens.** Gemini's free tier allows 500 requests a day, which is about six full Samples; Groq's allows 100 (ADR-0004).

### Check what a change affects

```bash
lattice-rag drift
```

**Cost: no tokens**, and under two minutes: 105 s on an Apple M2, where unmodified code showed 0 of 80 queries affected (#84). Prompt Drift needs no keys, and no network once the local models are cached. It rebuilds each query's generation request from the code and the committed Decision Ledger, and compares it with the one the baseline recorded on this CPU's Kernel Class:

- **unchanged**: the Pinned Eval Model would get the same request, so the recorded answer still applies;
- **changed**: it would get another request, or none;
- **unresolved**: the prompt is unknown. Usually the change asks Jev something the ledger does not hold, because other candidate Chunks make another Noul request. The command says so separately when a query's pipeline failed or fell back, or when an accepted change left this Kernel Class without an entry for it.

**Affected** is changed plus unresolved. Each affected query is listed with its Slice, Route and estimated tokens. For an unresolved one the estimate assumes the Expected Route and that Noul keeps every candidate. Queries without a prompt, such as greetings, are not counted.

| Result | What to do |
| :--- | :--- |
| 0 affected | Nothing: the recorded answers still apply. A change to the judge or to the scoring does not show here, so [judge](#judge-a-change) that |
| Some changed | [Judge them](#judge-a-change) |
| Some unresolved | [Fill in the missing decisions](#fill-in-missing-decisions), or judge them directly |
| Unknown | The reason is printed: no version 3 baseline, a Kernel Class or Gold Set it does not cover, another `pinned_model` than the measured one, graph context turned on by configuration, or a failure such as a model that does not load. It never means unchanged |

Drift is information: the command exits 0 whatever it finds. It exits 1 only when the baseline, the ledger or the Gold Set is missing or malformed, or when the ledger lacks a decision the baseline used. `--graph-context on` or `relational` compares as if that mode were the default; with `on` every prompt differs, so nothing is unchanged. A new graph-context default needs its own decision (#65).

**On every PR** the `hermetic-tier` job runs this after the gate, also when the gate failed and for forks, and posts no comment. Its job summary has the counts, the affected queries, the Kernel Class and the command to run next.
- **Drift that is already on `main`** shows too, because the baseline is the reference. The job compares with the newest result among the last 10 pushes to `main` on the same Kernel Class. A changed query is marked as already on `main` if `main` sends exactly the same request. A query that is unresolved on both is not: the PR may use Jev's answer in another way. Changes merged after that push count as the PR's own. Without a result to compare with, the summary says that inherited drift may be included.
- **The artifact** `prompt-drift-<kernel class>` holds `drift.json` (`drift --output`), with every missing decision as a complete request.

The command seeds its database with entities, as the Live Tier does and the Hermetic Tier does not. They reach no prompt while graph context is off, but LatticeDB's BM25 finds other Chunks without them: seeded that way, unmodified code showed 2 of 80 queries as unresolved (2026-12-23, ARM).

#### Fill in missing decisions

This turns unresolved queries into changed or unchanged ones. It costs no generation tokens, needs only `TYPESAFE_API_KEY`, and works on any CPU. It can save some: when a trial change to `RERANK_HEADROOM` left 58 queries unresolved, filling showed that 16 of them kept their prompt (#84).

1. `gh run download <run id> --name prompt-drift-<kernel class> --dir drift/<run id>` (or `lattice-rag drift --output drift.json` for your own checkout)
2. `lattice-rag fill-ledger drift/<run id>/drift.json` asks Jev and adds the answers to the Decision Ledger, marked `"filled": true`. It leaves out a request that Jev cannot answer and stops at any other failure. Both exit 1 with the reason, and the same command asks for what is left.
3. Commit the ledger to the PR and look at its next run. A new Route can need a Noul decision nobody has asked for yet, so a second round is possible.

A filled decision never replaces a measured one: `accept-baseline` and `measure-baseline` ask again, and what they record wins. Filling does not add a Kernel Class, which needs scores too.

**A result from a fork's PR is untrusted input**, and its requests are sent with your key. Run `fill-ledger` from your own checkout, with `--baseline` pointing at the PR's file, and never run a fork's code with your key in the environment. The command refuses the whole file, before it asks anything, unless:
- it is at most 4 MiB, which is at most 4.2 million input tokens or about $0.18;
- it asks for at most one Route and one Noul decision per Gold Set query, with that query's own text, and the questions in the router's or guardrail's shape and order;
- it names this checkout's Jev model;
- each key is the hash of its request. The hash ignores order, which is why the order is checked as well.

It does not check the Chunk texts or the wording of the questions, because a PR may change both.

### Judge a change

```bash
lattice-rag fetch-recording --output eval_recording.jsonl
lattice-rag eval --plan
lattice-rag eval --output run.json
```

The first command gets the baseline's recorded calls; run it once. The second shows what the run would ask for and roughly spend, without keys or calls. The third is the run. New calls need `TYPESAFE_API_KEY` and, for new answers, the pinned model's key (`GEMINI_API_KEY`).

**Cost: only what is not recorded.** A change that alters no prompt spends 0 tokens. Ten changed `hybrid` queries cost about 6,500, or 10,700 if they are the ten most expensive ones (worked out from #83's recording; no such run has been made yet). A fresh Sample of everything costs about 63,000. A changed judge question costs only Jev calls.

- **Start from the baseline's recording**, as above. Without it the run draws new answers for unchanged queries too, and warns you. `fetch-recording` does not overwrite another file: move an old `eval_recording.jsonl` away first.
- **Leave the filters off if you want a verdict.** Unchanged queries replay for free, so a full run costs no more than the affected ones. `--query ID` and `--slice SLICE` (both repeatable; an unknown one is refused) give a **partial** report without a verdict, which cannot become a baseline.
- **The verdict needs a covered CPU.** On a Kernel Class the baseline does not cover, the run has no verdict (exit 3).
- **If it stops early** (exit 3), run the same command again. It continues where it stopped.

| Exit | Meaning |
| :--- | :--- |
| 0 | The gate passed, or a partial run or a plan finished |
| 1 | The gate failed ([rules](#what-the-gate-decides)). `--no-fail-on-regression` turns this into 0 |
| 2 | Refused: a bad option, an unusable file or a missing key |
| 3 | Not decided. Either the run is incomplete, and `completion` in the report says [why](#why-a-run-stops-early), or the baseline does not cover it (`comparison`). A plan exits 3 when a query in it failed |
| 4 | It crashed, with a traceback |

**If the gate fails**, decide between fixing the change and [accepting it](#accept-a-deliberate-change). It is a signal to investigate, not a merge block (ADR-0002). The report lists the changed queries, largest drop first.

#### Running it on GitHub

`live-tier.yml` runs the same command when a person starts it, from the Actions page or with `gh`, on the code, baseline and workflow of the branch you name. It fetches the recording itself.

```bash
gh workflow run live-tier.yml --ref <branch>
gh workflow run live-tier.yml --ref <branch> -f queries="eval_01 eval_02"
gh workflow run live-tier.yml --ref <branch> -f resume_run=<run id>
```

These judge the whole Gold Set, judge two queries (partial, no verdict), and continue an earlier run. A run on GitHub draws Sample 0 only. Accepting a change, further Samples of an arm and the evidence for the [rerank-score skip](#rerank-score-noul-skip-off-by-default) need local runs.

| Input | Effect |
| :--- | :--- |
| `token_cap` | `--token-cap` (default 100000) |
| `queries`, `slices` | `--query`, `--slice`: several values, separated by spaces or commas |
| `replay` | `--replay`: `auto`, `only` or `refresh` |
| `resume_run` | the number of an earlier Live Tier run, from its URL: continue its recording |
| `guardrail_skip_rerank_score` | a trial value for [`GUARDRAIL_SKIP_RERANK_SCORE`](#rerank-score-noul-skip-off-by-default) |
| `publish` | run no eval, [publish](#published-recordings) the baseline's recording instead |

- **It starts from** the first of these that exists: the recording of `resume_run`, the baseline's published recording, nothing. With `replay=refresh` it always starts from nothing; to continue an interrupted refresh, resume it with `auto`. Only a Live Tier run that a person started in this repository can be resumed.
- **It keeps** two artifacts, also when it failed, was cancelled or hit its 60-minute limit: `live-tier-recording` with everything it paid for and, if the eval got that far, `live-tier-report`. GitHub deletes them after 90 days. Anyone signed in to GitHub can download them, because the repository is public.
- **The job summary** gives the outcome, the Kernel Class, the tokens spent and saved, the command that continues an unfinished run, and the report. The job is green only when `eval` exits 0, so a run without a verdict is red. A missing secret fails the run, by name, only when the run needs it.
- **Do not use "Re-run jobs"**: it is refused, because it would start without what the first attempt recorded. Dispatch again, with `resume_run` if that run uploaded a recording.
- Runs wait for each other and for the weekly check, in the order they were started.

### Compare two arms

An **Experiment Arm** is a run with one switch changed. `compare-arms` says, per Slice and metric, whether the second arm is better than the first. Example, for `GRAPH_CONTEXT_IN_PROMPT`:

```bash
lattice-rag fetch-recording --output eval_recording-graph.jsonl
ARM=(--recording eval_recording-graph.jsonl --no-fail-on-regression)

lattice-rag eval "${ARM[@]}" --graph-context on --plan
lattice-rag eval "${ARM[@]}" --graph-context off --output graph-off.json
lattice-rag eval "${ARM[@]}" --graph-context on  --output graph-on.json
lattice-rag compare-arms graph-off.json graph-on.json
```

`--plan` shows what the new arm would cost. In the comparison, *better* means that `on` beats `off`. Only if a row that matters is inconclusive, draw one more Sample of the queries that differ (in the same shell, which still has `ARM`):

```bash
lattice-rag eval "${ARM[@]}" --graph-context off --samples 2 --differs-from graph-on.json  --output graph-off.json
lattice-rag eval "${ARM[@]}" --graph-context on  --samples 2 --differs-from graph-off.json --output graph-on.json
lattice-rag compare-arms graph-off.json graph-on.json
```

**Cost: one Sample of the queries that differ, and nothing for `compare-arms`**, which makes no calls and needs no keys. The default arm replays from the baseline's recording. No arm has been run this way yet, so there is no measured figure: for the most expensive one, `--graph-context on --force-hops 2`, `--plan` estimated 119,000 tokens (2026-12-22). That is over the default cap, so raise `--token-cap` or run it again after it stops.

| Verdict | When (*d* is the mean difference, SE its standard error) |
| :--- | :--- |
| better, worse | *d* is larger than both the tolerance and 2 x SE |
| no meaningful difference | the whole range *d* ± 2 x SE lies inside the tolerance |
| inconclusive | anything else: add a Sample |

- **The numbers** are the [gate's](#what-the-gate-decides), over one Slice: the noise and the tolerance come from the baseline, and a query that sent the same in both arms counts as exactly 0. Redraws are left out, because only low scores are redrawn.
- **Adding a Sample.** `--samples N` with `--differs-from <the other arm's report>` draws further Samples only for the queries whose requests differ in Sample 0. That report is partial. Where ADR-0005 asks for three Live Tier runs per arm, take three Samples.
- **`--exclude-vetoed`** leaves out each faithfulness score that a Noul contradiction veto zeroed, as ADR-0003's amendment and ADR-0005 require. The report always names the vetoed queries.
- **Refused** (exit 2): an unfinished arm; arms with different Gold Sets, Kernel Classes, queries, judge questions or veto thresholds; and reports from before #86, which do not hold their settings (make them again from the recording). Failed queries are named and left out, and each verdict says how many of the Slice's queries are not in it.
- **Another model.** `eval --model provider:model` answers every query with that model; the baseline keeps its own, and the run exits 3, because the gate does not cover it. Two models are compared only if every other setting is the same and every query got the same Route and prompt. So give both arms the same `--recording`: the second replays the first's Route and Noul decisions. The noise was measured on the pinned model, so for another one the uncertainty is an estimate, and the report says so.

**The switches.** An environment variable set on the command line wins over `.env`.

| Switch | Values | Default |
| :--- | :--- | :--- |
| `--graph-context`, or `GRAPH_CONTEXT_IN_PROMPT` | Which part of the traversed subgraph the prompt gets. `on`: all of it, on `hybrid` and `massive_context`. `relational`: only on `hybrid`, the first 10 edges and the Entities they connect. `off`: none. The judge always gets exactly what the generator got | `off` (#47) |
| `--force-hops 1\|2` | Graph hops for queries the router sends to `hybrid`; `massive_context` keeps 1. Only `eval` has it | 1 (#46) |
| `GUARDRAIL_MASSIVE_CONTEXT_THRESHOLD` | The Noul threshold on `massive_context`; the other Routes keep 0.50 | 0.35 (#48) |
| `GUARDRAIL_SKIP_MASSIVE_CONTEXT` | `true` sends no `massive_context` Chunk to Noul and wins over the threshold. Those answers are Unverified and never written to Tier 1 | `false` (#48) |
| `GUARDRAIL_SKIP_RERANK_SCORE` | See [Rerank-score Noul skip](#rerank-score-noul-skip-off-by-default) | unset |
| `--model` | See above | the pinned model |

The `massive_context` switches change nothing on other Routes. Judge them on the `long_context` Slice, and there only on queries whose `chosen_route` was `massive_context` in both arms.

To adopt an arm, change the default in the code (`AppConfig`, which both composition roots read) and in `.env.example`, then [accept the change](#accept-a-deliberate-change).

### Accept a deliberate change

Use this when a prompt or retrieval change moves the scores on purpose. Only the affected queries are paid for and replaced. A new pinned model, Gold Set or Route set needs a [new baseline](#make-a-new-baseline).

1. Run both Samples over the whole Gold Set, on the Kernel Class the baseline was measured on (the first class in `sampled.requests`; ARM so far, so an Apple Silicon Mac) and on a copy of its recording:

   ```bash
   lattice-rag fetch-recording --output eval_recording-accept.jsonl
   lattice-rag eval --samples 2 --recording eval_recording-accept.jsonl --output accept.json
   ```

   If it stops early, the same command continues it.

2. Replace the affected results:

   ```bash
   lattice-rag accept-baseline accept.json --recording eval_recording-accept.jsonl
   ```

3. `lattice-rag drift` now reports 0 affected.
4. [Publish](#published-recordings) the new recording, and commit the baseline and its Decision Ledger together.
5. [Add the x86 Kernel Classes](#adding-the-x86-kernel-classes) again, and publish and commit once more. (If you have such a CPU yourself, add its class before step 4 and publish once: the accepted recording still holds what the class was answered, while publishing keeps only what the baseline names. Waiting costs at most some of the affected queries again.)

**Cost: two Samples of the affected queries**, about 1,300 tokens for a `hybrid` one and 4,100 for a `massive_context` one (from the averages above; no change has been accepted yet).

- **What it replaces.** A query is affected when its generation request, judge request, or Route or Noul decision differs from the recorded one in either Sample. Its scores and request hashes are replaced, it is decided again whether it is Known-Good, and its decisions go into the ledger. Every other entry stays. The means and Route Accuracy follow, and `notes` names the queries.
- **The gate decides.** `accept-baseline` applies the baseline's gate to both Samples. If either fails, it says why and changes nothing, unless `--reason "..."` says why the change is right; the reason is kept in `notes`.
- **The noise and the tolerance stay** those of the last full measure, so accepting a change never loosens the gate it was judged by.
- **Other Kernel Classes lose the affected queries**, whose entries are out of date. Until such a class is added again, which replaces all of it, `drift` there counts those queries as unresolved and a run gets no verdict (`partial_kernel_class`). A class with nothing left is removed and reads as unknown.
- **Refused**, with nothing changed: a partial or incomplete run; anything but Samples 0 and 1; another Kernel Class than the measured one; settings other than the [shipped defaults](#make-a-new-baseline); a recording that is not a continued copy of the baseline's, or that joins two files with different answers to one request; a run in which nothing changed; and one in which a query that sent nothing new scored differently, because then the scoring code changed.

`lattice-rag prune-ledger` removes and lists the decisions no covered Kernel Class uses, such as those an accepted change replaced. `drift` does not read those, so its results stay the same. It also removes unused decisions that `fill-ledger` added; a query that still needs one is unresolved again.

### Make a new baseline

Needed for a new pinned model, Gold Set or Route set, and when the [weekly check](#the-weekly-provider-check) confirms that a provider changed a model. A baseline is measured from two Samples, so its noise includes Noul and the router changing their minds. For a new pinned model, first edit `pinned_model` in `eval_baseline.json`: a run with `--model` never becomes a baseline.

1. **Record two Samples** in a file of their own, because the baseline stores the file's hash. Preview with `--plan` first. Two Samples exceed the default cap of 100,000 tokens. If the run stops early, the same command continues it.

   ```bash
   lattice-rag eval --samples 2 --token-cap 250000 --recording eval_recording-baseline.jsonl \
     --output samples.json --no-fail-on-regression
   ```

   The rules of the baseline it replaces still apply to this run: it exits 3 if the Gold Set or the pinned model changed, and otherwise may redraw a few Known-Good Queries.
2. **Measure.** This writes `eval_baseline.json` and `decision_ledger.jsonl`.

   ```bash
   lattice-rag measure-baseline samples.json --recording eval_recording-baseline.jsonl
   ```

3. **Confirm it with an independent Sample**, on a throwaway copy, so that the measured file keeps its hash:

   ```bash
   cp eval_recording-baseline.jsonl eval_recording-confirm.jsonl
   lattice-rag eval --samples 3 --recording eval_recording-confirm.jsonl --output confirm.json
   ```

   Samples 0 and 1 replay, which proves nothing. Read the verdict of Sample 2, not the exit code, which is 1 if any of the three fails. If Sample 2 fails, go to [If the confirming Sample fails](#if-the-confirming-sample-fails).
4. **[Publish](#published-recordings)** the recording, then commit the baseline, which now names the published file, and its ledger together.
5. **[Add the x86 Kernel Classes](#adding-the-x86-kernel-classes)**, so that Prompt Drift and the Live Tier work on GitHub.

**Cost: 126,410 tokens for steps 1 and 2 and 63,264 for step 3** (#83; `--plan` had estimated about 174,000 for the first), in 160 and 80 requests. A confirming Sample that has to redraw weak answers costs more: the first one in #83 redrew four queries and used 66,443. That fits into one day of Gemini's free tier.

**What `measure-baseline` refuses:** anything but Samples 0 and 1 of the whole Gold Set, complete, without a failed query or an answer Jev could not check, all from the one model the baseline pins, with every scored answer in `--recording` (after `--replay refresh`, name the new file that run printed), and a Gold Set that changed since the run. It also refuses a run with settings other than the **shipped defaults**, and names each one. A baseline describes what the code does by default, so unset overrides such as `GEMINI_THINKING` in `.env` first. `accept-baseline` and `--add-kernel-class` have the same rule.

#### If the confirming Sample fails

**If a query only errored** (`provider_degraded`, `no_answer_text`, or a pipeline or judge error), run the same command again. Failures are not recorded, so only those queries are asked again.

If every query was judged and the gate still failed, find the cause first, in the recordings and reports, and write it on an issue. Never loosen a threshold to make it pass.

1. **One query, never reliably above the floor.** You may take it off the Known-Good list if its own draws show why it passed both baseline Samples and fails in others. In `eval_baseline.json`, move its id from `known_good` to `known_good_exclusions`, with the date and the reason: `"known_good_exclusions": {"eval_71": "<date and reason>"}`. The query is still judged and still counts in the means.
2. **Draw a new confirming Sample**, on a fresh copy of the measured recording. The one that failed cannot confirm anything.
3. **If another query fails that one, or the cause is anything else**, measure again from step 1 of [Make a new baseline](#make-a-new-baseline). Do not take off a second query.

An excluded query stays off whatever it scores: `measure-baseline` and `accept-baseline` keep the entry and print it. Only a person removes it, by editing the file. Look at each entry again when you make a new baseline, because its reason was found on the old one. A baseline that lists a query in both fields, or excludes one it does not measure, is refused. If a new Gold Set lacks an excluded query, `measure-baseline` refuses until you remove the entry.

**How this went for the current baseline** (3.0.0, published again as 3.1.0 with the x86 classes; #83). The first confirming Sample failed only on `eval_71`, "What are all the fallbacks?". Jev's Route for it is close to a coin flip: the two Routes were never more than 0.07 apart in six draws. On `massive_context` it cleared the floor in all three draws, and both baseline Samples were among them. On `hybrid`, with fewer Chunks, it missed in all three. No other query changed its Route. It was taken off the list, and a new Sample passed with nothing redrawn. That Sample would have passed with `eval_71` on the list too.

**Before you investigate a later red run**, know that `eval_47`, `eval_57` and `eval_63` are Known-Good but missed the floor in one of six draws each. If that is their true rate, redraws included, each fails a fresh Sample about 5% of the time, and at least one of them about 14%. Six draws make this a rough figure.

#### Adding the x86 Kernel Classes

The baseline is measured on an ARM Mac. GitHub's runners cover AVX2 and AVX-512 VNNI, starting from the published recording. Publishing and dispatching each need the maintainer's go-ahead.

1. Push the branch with the published baseline and its ledger.
2. Dispatch it: `gh workflow run live-tier.yml --ref <branch>`. It pays only for prompts its CPU changes.
3. Read the Kernel Class in the job summary: GitHub picks the CPU. The run ends red, with "No verdict: the baseline does not cover this CPU's Kernel Class". If it is incomplete, resume it. A failed query makes it unusable too. Then add the class:

   ```bash
   gh run download <run id> --name live-tier-recording --name live-tier-report --dir class-1
   lattice-rag measure-baseline class-1/live-tier-report/live_tier_report.json \
     --recording class-1/live-tier-recording/eval_recording.jsonl --add-kernel-class
   ```

   Do not push this baseline yet: it names a recording that is not published, so a run on it could not fetch one.
4. For the other class, continue from that run: `gh workflow run live-tier.yml --ref <branch> -f resume_run=<run id>`. If it lands on the first class again, it replays everything and spends nothing; start another. Add the second class in the same way.
5. Publish the second class's recording, and commit the baseline and its ledger. After a 3.0.0 published in step 1 this is 3.1.0.

On a machine of your own the same works with `lattice-rag eval --recording <copy of the fetched recording> --output class.json`. A recording that does not start with the measured one is refused, so continue each class from the one before.

**Cost:** for baseline 3.1.0 (#83), AVX-512 VNNI took 29,271 tokens for 27 new answers, and then AVX2 took 22,403 for 16. The second class is cheaper, because it can reuse answers of the first. Of the 80 prompts, 27 differ between ARM and AVX-512 VNNI, 25 between ARM and AVX2, and 23 between the two x86 classes; 32 differ on at least one. That is more than the 11 that differ between two Samples on one CPU, which is why results are only compared within a Kernel Class.

The command prints how many prompts differ between the classes. A query that got another request on the new class keeps its own scores there: runs on that class are compared with those, and it is not Known-Good there if it missed the floor. Everything measured stays.

### The weekly provider check

Replayed results are only valid while the providers still answer alike, and a provider can change a model under the same name. So `provider-check.yml` runs `lattice-rag check-providers` every Monday, or when you start it (`gh workflow run provider-check.yml`). It can only read the repository, and never changes the baseline, the ledger or the recording.

**Cost: about 12,000 generation tokens in 10 requests, at most 20,000.** The first real check, on 2026-12-25, used 11,966 (#88). It is the only scheduled workflow that spends quota.

**When it is red,** find the title of the job summary here:

| Job summary | Exit | Meaning and what to do |
| :--- | :--- | :--- |
| no change | 0 | No new model name, and every shift is within its limit |
| nothing to check yet | 0 | The baseline is version 2, so nothing was asked |
| *provider* moved | 1 | A response named another model, or the mean of a score shifted, up or down, by more than 3 × its expected standard error. Follow the steps below |
| no summary | 2 | Refused, with the reason in the log: a secret is missing; the baseline's recording is not published (run `publish-recording` and commit the updated baseline) or could not be fetched; or no recorded question can be asked again, because the prompts, the questions to Jev or the Gold Set changed |
| *provider* incomplete | 3 | A quota, the token cap or a failing provider stopped it. This says nothing about drift. Start it again later |
| incomplete, no *Route* query | 3 | No query on that Route qualifies any more. Starting it again does not help; the next accepted or measured baseline can |
| no summary | 4 | It crashed. See the log |

**When a provider moved:**
1. Read its section: Jev and the Pinned Eval Model have one each. Another **model name** is certain: go to step 3.
2. If only scores shifted, look at **Largest single change** and at the spread. If one query explains most of the shift, it is probably noise. Start the check once more. If the shift does not come back, stop here. If it does, a real change is more likely but not proven: both runs compare with the same recorded answers, so a false Jev alarm comes back in the same score and direction about 6% of the time.
3. Until this is settled, do not trust a Live Tier result that mixes replayed and new answers. If Jev moved, that is any run with a new judgment or decision.
4. Decide whether to [make a new baseline](#make-a-new-baseline). It is the only remedy, because recorded and new answers now come from different models. `accept-baseline` does not fit: it keeps the old results of unaffected queries.
5. Write on an issue what moved and what was decided. The check stays red until the new baseline's recording is published.

**What it asks.** The first 8 queries on `hybrid` and the first 2 on `massive_context`, in Gold Set order, that are Known-Good, sent the same prompt in both Samples, and had every candidate Chunk kept by Noul (the recording does not hold the text of a dropped one). They stay the same until the baseline changes. If fewer qualify it asks fewer, and the report starts with how many it asked on each Route.
- **Jev** gets both Samples' judgments of each query (20), its Route request and its Noul request.
- **The Pinned Eval Model** gets each recorded request exactly as it was sent. Jev judges the new answer, which is compared with the recorded answers *as Jev scores them today*. So a change in Jev does not show up as a change in this model.

Nothing is retrieved, so it needs no local models, and the CPU does not matter.

**What it cannot see.**
- **Ten queries reveal only large shifts in generation.** With the noise measured for #83, the mean has to move by 0.12 on faithfulness, 0.045 on context precision, and 0.067 on answer relevance and answer correctness. A shift of just that size shows only about half the time. The limits on Jev's judge scores are much tighter, 0.007.
- **A name proves less for Gemini**, which names `gemini-3.5-flash-lite` without a version. It can change behind that name, and then only the scores show it. A changed `system_fingerprint`, or a response that no longer names its model, is reported and never fails the check.
- **Jev's noise figure comes from one run.** The limits use the baseline's noise for the Pinned Eval Model, the difference between the two Samples for Route and Noul decisions, and 0.007 per judgment for Jev's scores. The first real check measured 0.0067, on 20 judgments (#88). **Spread of single changes** shows how much single scores varied, with what the noise figure predicts in brackets (0.0099 for Jev's scores). If Jev's spread stays well above that over several runs and nothing else points to a change, correct `JUDGE_NOISE` in `eval/provider_check.py`. A wide spread with a mean near 0 can also be a real change that raises some scores and lowers others.
- **False alarms** should come about once a year, if the noise figures are right. One new answer that Jev vetoes moves faithfulness by about 0.095, which is not enough alone (calculation on #88).

**The schedule can stop.** GitHub disables scheduled workflows in a public repository after 60 days without activity. If no check has run for some weeks, enable it again on the Actions page.

### Reference: the PR gate

A ruleset on `main` requires all four jobs of `eval-gate.yml` to pass. All actions are pinned to commit SHAs.

- **`lint`**: `scripts/check.sh`, which you can run locally too. It stops at the first failure: `ruff check src tests scripts` (rules `E,F,W,I,N,UP,B,A,C4,SIM`, plus `TID251`, which bans `structlog.testing.capture_logs` in favour of the `structlog_lines` fixture; comments and docstrings wrap at 100 characters), `ruff format --check src tests scripts` (ruff version pinned in `pyproject.toml`), and `mypy src scripts` in strict mode. It then runs `pip-audit` on the installed environment and fails on any advisory not listed in `.github/pip-audit-ignore.txt`. `audit.yml` runs the same audit daily, so a new advisory shows up there and not first on an unrelated PR.
- **`unit-tests`**: `pytest tests/unit/` with mock keys, no models, no network (a test that tries to leave the machine fails; `tests/unit/conftest.py`) and no real waiting (a test over 10 s fails; `tests/conftest.py`; the step prints the 10 slowest). It includes the security audit (`test_security_audit.py`: secret scan of tracked files, `SecretStr` masking, DTO field audit, log redaction, error shielding).
- **`frontend`**: `npm ci && npm run build` (`tsc -b` type-checks the studio against `types.ts`, then Vite builds it).
- **`hermetic-tier`** (ADR-0002): `lattice-rag hermetic` validates the Gold Set and checks retrieval recall and MRR per Slice against Gold Passages, with the real local models and no keys. The job then runs `tests/hermetic/`: the real INT8 reranker at its pinned revision, the canary that proves a broken retriever fails the gate, and the one that proves it shows as Prompt Drift. Last, it shows the PR's [Prompt Drift](#check-what-a-change-affects), which fails the job only for a malformed baseline, ledger or Gold Set. The job is skipped when a PR changes only Markdown or files under `docs/`, which retrieval never reads; GitHub counts a skipped job as passed. Pushes to `main` always run it.

| | Hermetic Tier | Live Tier |
| :--- | :--- | :--- |
| Runs | on every push and PR | when a person starts it |
| Needs keys | No | Only for calls its recording lacks: `TYPESAFE_API_KEY` and the Pinned Eval Model's key (`GEMINI_API_KEY` for `gemini-3.5-flash-lite`) |
| Measures | Gold Set validity; recall and MRR per Slice (gated for Slices of at least 10 queries) and per Case (reported) | Jev-judged faithfulness, context precision, answer relevance and answer correctness; Route Accuracy and Graph Recall (advisory) |
| Blocks merges | Yes | No |

Latency SLAs are part of neither; check them with `lattice-rag benchmark --sla-check`.

**The runner's CPU matters.** The INT8 reranker's logits depend on which onnxruntime kernel the CPU selects. On GitHub's `ubuntu-latest` pool, x86 AVX-512 VNNI runners (AMD EPYC 9V74/9V45, Intel Xeon 8573C/6973P) and AVX2-only runners (AMD EPYC 7763) score the same query/Chunk pairs up to 0.90 logits apart (mean 0.16). Scores are bit-identical on any two machines of the same Kernel Class, and the FP32 export agrees across every CPU. The pool is mixed, so the gate:
- never compares a raw rerank score against a fixed value: the old `unanswerable_max_rerank_score` ceiling flaked on eval_22 (-0.146 on AVX2, +0.080 on VNNI, against a ceiling of 0.0);
- sets each floor from the lowest Kernel Class, because rankings flip between classes (on Gold Set 3.0.0, eval_42's recall is 1.0 on VNNI and 0.5 on AVX2 and ARM; eval_10's reciprocal rank is 1.0 on VNNI and ARM and 0.5 on AVX2). The `Log reranker kernel class` step shows which class ran.

**Hermetic floors** (`hermetic_thresholds.json`, #44). Each floor is the lowest value measured across the Kernel Classes, rounded down to two decimals, with no extra slack: the tier is deterministic within a class. The measured values sit next to the floors under `measured`, and `load_thresholds` refuses a floor above any class's measured value. Measured on Gold Set 3.0.0 (recall / MRR):

| Group (queries) | AVX2 (EPYC 7763) | AVX-512 VNNI (EPYC 9V45) | ARM (Apple Silicon, local) | Floor |
| :--- | :--- | :--- | :--- | :--- |
| overall (66) | 0.6774 / 0.6625 | 0.6850 / 0.6665 | 0.6774 / 0.6716 | 0.67 / 0.66 |
| factoid (41) | 0.7317 / 0.6524 | 0.7317 / 0.6484 | 0.7317 / 0.6524 | 0.73 / 0.64 |
| multihop (15) | 0.6778 / 0.7667 | 0.7111 / 0.7667 | 0.6778 / 0.7667 | 0.67 / 0.76 |
| long_context (10) | 0.4544 / 0.5478 | 0.4544 / 0.5908 | 0.4544 / 0.6075 | 0.45 / 0.54 |

Recall is below 1.0 on every gated Slice, so the tier discriminates; the weakest Cases are `paraphrase` and `ambiguity` (recall about 0.36). Each run ends by listing every metric that differs from the `measured` value for its Kernel Class; that list never fails the gate. To re-measure, run `lattice-rag hermetic --output` locally and read the per-query table from the job log on at least one AVX2 and one VNNI runner (re-run the job until both classes have appeared), then take the lowest value per group. A floor that proves flaky is re-measured and the reason recorded, not padded with slack.

**Gold Set provenance.** Gold Set 3.0.0 holds the repo's six long-form docs, split into Documents and snapshotted into the file (47 Documents, 169 Chunks). Five of the Documents are short hand-written ones kept from the earlier corpus, which was chosen for convenience. Treat the corpus as a test fixture, not a sample of real traffic. Numbers measured before 3.0.0 (the 2026-10-25 audit, the #38 checkpoint's 92.6% Route Accuracy) are not comparable: retrieval did not have to rank then, and Hermetic recall was 1.0 on every Slice.

### Reference: how a Live Tier run behaves

**One Pinned Eval Model** (#74). Every answer comes from the model `pinned_model` in the baseline names, or from the default pool's first member when it names none. `LLM_POOL` is ignored, and the generation parameters are production's, `GEMINI_THINKING` included unless the pinned model has its own `@thinking`. Queries run one at a time, on an ephemeral database: the run never opens the one at `LATTICEDB_PATH`, so it can run beside a server or another eval.

- **Rate limits.** A rate-limited call waits for the provider's retry delay (a minute when the 429 names none, as Gemini's may) and asks the same model again. The wait is outside the per-call timeout and the circuit breaker, and this model's breaker never opens: with no next member, skipping it would only turn queries into the fallback.
- **Pacing** follows the limits the provider reports: with no requests left, or fewer tokens left than the last call spent, the next call waits for that window to reset. A fixed pace covers per-minute limits that are not reported: Groq one call every 6 s (10 requests a minute); Gemini 4.5 s, about 13 a minute, under the 15 that this project's AI Studio page gives (read 2026-12-19, with 250K tokens a minute); Cloudflare 4 s, an unmeasured assumption.
- **A degraded answer** (a timeout or a 5xx, so the FAQ or offline message was served) is retried once after `EVAL_DEGRADED_RETRY_DELAY` seconds (default 5). If it is still degraded, the query fails as `provider_degraded` and is not judged. An answer without text, because the provider blocked the prompt, is not retried: the query fails as `no_answer_text`, and its tokens count. Neither appears in the Model Mix (`answersByModel`). `no_answer_text` never stops the run; three `provider_degraded` in a row [do](#why-a-run-stops-early).

**The Eval Recording** (#75, #76). Every successful call is saved to `eval_recording.jsonl` as it returns (gitignored; `--recording` names another file, and `eval_recording*.jsonl` is ignored too). An identical request is replayed instead of sent.

- **The key** covers everything sent: for an answer the provider, model, messages, answer budget, thinking setting and any other parameter, plus the Sample number. An entry keeps the response, its usage and, for an answer, the full request, finish reason, rate-limit state and `system_fingerprint`; never keys or other headers.
- **Recorded:** answers cut off by the length limit too, marked `truncated`, because users would get them. **Not recorded:** errors, degraded answers and answers without text.
- **In the report**, each query is `replayed` or fresh. `usageByModel` and `totalUsage` hold what this run spent, failed and retried calls included, as the provider reported it; `savedUsage` holds what the replayed answers cost when they were recorded.
- **`--samples N`** draws Samples 0 to N-1, replays those already recorded and pays only for the new ones. Judgments are shared between Samples. Each Sample is reported and gated on its own, and `--output` holds a list. The run fails if any Sample fails, and is incomplete if any is. A replayed run is not a new measurement.

**`--replay` chooses how the recording is used** (#77):

| Mode | Recorded request | Missing request | Keys |
| :--- | :--- | :--- | :--- |
| `auto` (default) | replayed | asked and recorded | only those its missing requests need |
| `only` | replayed | listed as unresolved; the run is incomplete | none, and no network once the local models are downloaded |
| `refresh` | ignored | asked and recorded in a new file | `TYPESAFE_API_KEY` and the pinned model's |

- `auto` with a key absent first replays without calls, so it takes about twice as long. If something is missing that needs the key, it refuses before any paid call. A missing judgment needs only `TYPESAFE_API_KEY`. A missing Route, Noul decision or answer needs both keys, because a new decision can change the prompt and a new answer must be judged.
- `only` lists the first request each query lacks (`unresolved`). What the query would ask next depends on the answer, so it is not listed.
- `refresh` writes `<name>-<UTC time>.jsonl` beside the recording it ignores, or to the `--recording` path itself when no file is there, and prints the name. Resume an interrupted refresh with `--recording <that file>`, not with another `refresh`.

**Previewing and capping a run** (#78):
- **`--plan`** runs the real pipeline over the recording and lists the missing calls by kind and query id, with the tokens they would probably cost. Where Jev has not decided yet it assumes the Expected Route and that Noul keeps every Chunk, and marks the estimate *approximate*: the real run can ask for more or fewer. Estimates are fitted to the usage recorded for the same model, or use 4 characters per token and 150 answer tokens when there is none. It also prints the remaining requests the provider last reported (Groq does, Gemini does not), and says when they are fewer than the run needs. With `--replay refresh` it estimates from the recording that run would ignore.
- **`--token-cap`** (default 100,000) covers the whole run, all Samples and redraws. Before each call the run adds the prompt's estimate and the whole answer budget to what it has spent, and stops if that passes the cap. An answer that reports no usage counts as its worst case; a failed call that reports none, such as a timeout, is not counted. Jev's tokens are not capped.

#### Why a run stops early

The run exits 3 and lists the queries it did not reach under `notReached`; they are in no mean. Run the same command again, or resume it on GitHub.

| `completion` | Cause | Before you continue |
| :--- | :--- | :--- |
| `daily_limit` | A stated wait over two minutes, or assumed one-minute waits that add up to more than two minutes for one call | Wait for the next day's quota |
| `short_of_requests` | Before a query: the provider last reported some requests left, but fewer than the rest of the Sample needs. Chitchat and queries with a recorded answer are not counted | Wait until enough are back |
| `provider_down` | Three fresh `provider_degraded` queries in a row. A replayed one does not count. A hung provider would otherwise cost about 65 s a query and outlast the job's 60 minutes | Check the provider |
| `token_cap` | The next call could pass `--token-cap` | Nothing: every start has the whole cap again. After `--replay refresh`, use the `--recording` file it named instead. If one call alone needs more than the cap, raise it |
| `unresolved` | A request is missing that the run may not make, as with `--replay only` | Run with `--replay auto` |

### Reference: baselines and the gate

#### What the gate decides

The rules are in `eval_baseline.json` under `gate_thresholds`. The gate **fails** when any of these holds:
- a query's pipeline or judge errored, or no model answered it;
- a metric's mean difference from the baseline is worse than `max_regression_delta` (the tolerance);
- a **Known-Good Query** ([on the baseline's list](#what-a-baseline-holds)) has a judged metric below `min_query_floor`, and two redraws do not clear it.

**Per query** (#80). The baseline holds the keys of each query's generation request and judge request, which includes the context and the answer.
- **Unchanged queries count as exactly 0.** A query whose keys match has `changed: false`. Any other one differs by its mean score minus its baseline mean. So new Samples, fresh answers to an old prompt and a new judge question all count as changed. A change only to how recorded answers are scored (normalization, the veto threshold) changes no request and does not show here; the reported means and the floor do show it.
- **Each metric's mean difference comes with its standard error** (`metricDifferences`): `s x sqrt(sum over changed queries (1/k_baseline + 1/k_run)) / n`, where *s* is the metric's noise in the baseline, *k* the number of Samples and *n* the judged queries. The gate compares only the mean; the standard error is for the reader.
- **A changed Known-Good Query below the floor is redrawn twice**, as the next two Samples, and fails only if the median of the three is below the floor on some metric. All three count in its difference. A redraw that fails does not clear it. A run stopped during redraws is incomplete and lists them under `redrawsPending`. Partial runs redraw nothing.
- **Known-Weak Queries** are the others below the floor. They are listed (`knownWeak`) and fail nothing, because the Gold Set is hard on purpose. A Noul contradiction veto zeroes a query's faithfulness, so it trips the floor.

**No verdict.** `comparison` says when the baseline does not cover a run: `unknown_kernel_class`, `partial_kernel_class`, `other_gold_set` or `other_model` (with `--model`, or after `pinned_model` was edited without a new measurement). `passedGate` is then null, or false if a query failed. It is null for a partial run too.

**Eval Jobs** over the HTTP API use the production Model Pool, no recording and no redraws, because they have no token cap and the pool could answer a redraw with another model. So a job can come out as `other_model`, and one that fails only on `floorFailures` rests on one draw per query: confirm it with `lattice-rag eval`.

**Advisory numbers**, which never fail a run:
- **Route Accuracy**, overall and per Slice, with every Misroute, against `route_accuracy_floor` (0.80). Only scored queries count: `chitchat` is excluded, and errored queries and unverified fallback Routes are counted separately. Many of those mean the number says little about the router, so read their counts first. Do not compare it across a change of the Route set: ADR-0003's collapse from five Routes to three raised it without any change to the router.
- **Graph Recall**, overall and per Slice: the share of a query's `expected_entities` among the Entities of its graph context, matched by name ignoring case and whitespace. It is computed, not judged. Queries without expected entities, or whose pipeline errored, are not scored. It needs real entity extraction, so the Hermetic Tier cannot have it. `load_gold_set` rejects an expected entity that the corpus never mentions as a whole term, so a miss means extraction or traversal did not surface it.

**Version 2 baselines** still load and keep their old rules: a metric regresses when the run's mean is below the baseline's mean by more than the tolerance, and nothing is redrawn. Without `known_good`, any query below the floor fails; the report's `floorRule` says which rule applied.

#### What a baseline holds

`measure-baseline` writes `metrics` (means over both Samples), `max_regression_delta`, `known_good` (every judged metric at or above the floor in both Samples, less those in `known_good_exclusions`), `pinned_model`, and `sampled`: the recording's name and SHA-256, the Gold Set's version and hash, each query's score per Sample, the hashes of what each query sent per Sample and Kernel Class, each metric's `noise`, the model and Route set it was measured with, and Route Accuracy. The floors, `pass_thresholds` and [`known_good_exclusions`](#if-the-confirming-sample-fails) are edited by hand, and every command keeps them. The **Decision Ledger**, `decision_ledger.jsonl` beside it, holds the Route and Noul decisions of Sample 0 for every covered Kernel Class. Commit both files together.

**Noise and tolerance.** A metric's `noise` is the standard deviation *s* of one query's score between the Samples (the root mean square over its *n* judged queries). The tolerance is two standard errors of a mean difference when every query is redrawn once, `2 x s x sqrt((1/2 + 1/1) / n)`, for the metric where that is largest, rounded up to 0.01, at least 0.01.

#### Published recordings

```bash
lattice-rag publish-recording --recording <file>
lattice-rag fetch-recording
```

Publishing takes the baseline's recording, is public, and needs `GH_TOKEN` or `gh auth login`. Anyone can fetch, without credentials.

- **`publish-recording`** creates one public pre-release, tagged `eval-baseline-<version>` and never marked "latest". Its asset is a compressed copy with only the requests the baseline names, attached while the release is a draft. The baseline then stores the tag, the asset's name and its SHA-256: commit it.
- **On GitHub:** `gh workflow run live-tier.yml --ref <branch> -f publish=true -f resume_run=<run id>` does the same with that run's recording, which must be the one the branch's committed baseline names. It is a job of its own, the only one that can write to the repository. It commits nothing: download the artifact `published-baseline` and commit its `eval_baseline.json`.
- **It refuses** a file other than the one the baseline was measured from, a tag that exists, and a recording that seems to hold a secret: one of this machine's own credentials (on GitHub, the repository's), or anything shaped like a key, token or password that the Gold Set does not also contain. It names the entry, never the secret. The scan cannot recognise a key of unknown shape that is neither configured on the machine nor written behind a name such as `api_key`. It takes the `--dataset` file for public, so publish only with the committed Gold Set.
- **If the file was added to after it was measured**, the refusal gives a `head` command that copies out the measured part; publish that.
- **If publishing fails halfway**, the draft is deleted. If that is impossible, or GitHub's answer was lost, the message says what to look for. If the release is public but the baseline could not be updated, the message holds the reference to add by hand.
- **`fetch-recording`** checks both hashes. A missing or altered asset is an error (exit 1) that writes nothing, and a file that is not the baseline's recording is never replaced. To check that it replays: `lattice-rag eval --samples 2 --replay only --recording eval-baseline-<version>.jsonl`.
- **Afterwards** the baseline names the published file, not the longer one it was made from, so whatever continues it starts from a **fetched** copy. A baseline written over a published one gets the next minor version, such as 3.1.0, and is published under its own tag.

### Rerank-score Noul skip (off by default)

`GUARDRAIL_SKIP_RERANK_SCORE` lets Chunks the cross-encoder already rates clearly relevant skip the Noul context guardrail (`RerankScoreGate` in `routing/guardrail.py`). A Chunk whose `rerank_score` (the raw bge-reranker logit, not a probability) is at or above the value is kept without a Noul question; the others are still judged, and the reranker's order is kept. Only when every Chunk clears the value is a network round-trip saved. The code default must stay **off**. Enable it per deployment, through the environment, and only with this evidence:

1. **Pick a candidate from the Hermetic Tier.** `lattice-rag hermetic --output h.json` lists each query's top rerank score. The candidate must sit well above every `unanswerable` query's top score on every CPU the deployment can land on, so that those queries still go to Noul. At the time of writing the highest is eval_22: -0.15 on AVX2 and +0.08 on AVX-512 VNNI. 3.0 is a reasonable first trial.
2. **Run it as an [arm](#compare-two-arms) with three Samples**, beside the default with three. Preview both with `--plan` and set `--token-cap` to match.

   ```bash
   lattice-rag fetch-recording --output eval_recording-skip.jsonl
   ARM=(--samples 3 --recording eval_recording-skip.jsonl --no-fail-on-regression)
   lattice-rag eval "${ARM[@]}" --output skip-off.json
   GUARDRAIL_SKIP_RERANK_SCORE=<value> lattice-rag eval "${ARM[@]}" --output skip-on.json
   lattice-rag compare-arms skip-off.json skip-on.json
   ```

3. **Enable it only if all of these hold:**
   - every metric mean, above all faithfulness and context precision (the two the guardrail protects), is within `max_regression_delta` of the baseline's;
   - no query that passes in every Sample with the skip off fails in all three with it on;
   - the Noul contradiction vetoes on `long_context` do not increase, and every `unanswerable` query that passes with the skip off still passes.
4. **Record and enable.** Put the means and the veto counts in the PR that sets the variable in the deployment environment (for example the Cloud Run service's env vars), and keep the reports. Repeat this when the reranker model, `top_k`, the Gold Set or the value changes.

### History: the phase 5 experiments

These arms ran on 2026-10-27, before evals were pinned to one model and recorded. The Model Pool answered them, led by `openai/gpt-oss-120b`, and the tolerance was 0.06. They explain today's defaults; do not compare their scores with later ones. The Route ablation (#46) is in ADR-0003.

**#47, graph context in the prompt** (83 queries, 0 errors; faithfulness / context precision / answer relevance / answer correctness):

| Slice | `on` | `off` |
|---|---|---|
| all | 0.774 / 0.728 / 0.850 / 0.759 | 0.793 / 0.746 / 0.854 / 0.750 |
| factoid | 0.770 / 0.761 / 0.889 / 0.782 | 0.813 / 0.783 / 0.885 / 0.769 |
| multihop | 0.738 / 0.726 / 0.809 / 0.698 | 0.754 / 0.732 / 0.821 / 0.710 |
| long_context | 0.629 / 0.593 / 0.718 / 0.525 | 0.577 / 0.614 / 0.742 / 0.519 |
| unanswerable (faith / corr) | 0.926 / 0.871 | 0.931 / 0.849 |

`on` does not beat `off` by more than 0.06 on `multihop`, so under the tie rule graph context was dropped and the default is `off`. The prompt then carries no `<graph>` block and no graph rule (`generation/prompt.py`), and the judge gets no triples. Traversal still runs, for the API's graph path and Graph Recall.

**#48, Noul on `massive_context`** (`long_context` Slice, 10 queries, 0 errors; same four metrics):

| Arm | Scores |
|---|---|
| threshold 0.50 | 0.577 / 0.598 / 0.726 / 0.536 |
| threshold 0.35 | 0.624 / 0.592 / 0.727 / 0.533 |
| skip | 0.471 / 0.595 / 0.719 / 0.557 |

0.50 and 0.35 are a tie, so the per-Route threshold was kept at 0.35. Skip does not beat the best threshold by more than 0.06 on any metric, and would leave every `massive_context` answer Unverified and out of Tier 1, so it stays `false` (`test_phase5_switches.py` checks this). Only 2 of the 10 queries had the same model in all three arms, so this comparison is noisier than #47's.

### Container images

Cloud Run builds the image from source at deploy time (`scripts/deploy_cloud_run.sh`); CI neither builds nor publishes one. Run `scripts/check_image.sh` on a Mac before deploying a change to the `Dockerfile` or the dependencies: it builds the image with Apple's `container`, checks its dependency versions against `pyproject.toml`, and boots the server.
