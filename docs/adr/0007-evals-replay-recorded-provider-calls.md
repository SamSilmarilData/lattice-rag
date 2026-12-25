---
status: accepted
---

# Evals replay recorded provider calls

**Built.** This records the decisions agreed in #71, and [what changed on the way](#what-changed-on-the-way). The current baseline is 3.1.0 and covers all three Kernel Classes (#83). How to use it all is in `docs/production-readiness.md` §6.

| Part | Command | Ticket |
|---|---|---|
| Record and replay every call; preview, cap, filter and resume a run | `eval` | #75, #76, #77, #78 |
| Two Samples make a baseline; runs are compared query by query | `eval --samples`, `measure-baseline` | #79, #80 |
| Publish and fetch a baseline's recording | `publish-recording`, `fetch-recording` | #81 |
| Prompt Drift, on every PR too, and the decisions it lacks | `drift`, `fill-ledger` | #82, #84 |
| Accept a deliberate change for the affected queries only | `accept-baseline`, `prune-ledger` | #85 |
| Compare Experiment Arms per Slice; an arm of another model | `compare-arms`, `eval --model` | #86 |
| The Live Tier on demand, and publishing, on GitHub | `live-tier.yml` | #87 |
| A weekly check for silent model changes | `check-providers` | #88 |

The next paragraphs describe the problem as it was when this was decided.

Every Live Tier run regenerated and re-judged every answer, even when the change under test altered no prompt. Changing only the judge's question (290e42b) needed a full re-baseline, because reports kept neither the answer nor the Chunks behind it. Runs that hit a quota were lost: on 2026-10-27 three Experiment Arms were thrown away. And much of the movement between runs was not caused by the change. Measured on 2026-12-14, on Gold Set 3.0.0 at 7dd8304, repeating one stage with its inputs held fixed:

| Stage | Repeats | Result |
|---|---|---|
| Router (Jev Choice) | 80 queries × 3 | no Route changed |
| Guardrail (Noul) | 80 queries × 3 | 14 of 80 queries kept a different set of Chunks |
| Generation, default temperature | 20 queries × 2, `gpt-oss-120b` | 1 of 20 answers identical; per-query sd 0.047 on faithfulness |
| Generation, temperature 0 | 20 queries × 2, `gpt-oss-120b` | 7 of 20 answers identical |
| Judge (Jev) | 20 answers × 3 | per-query sd about 0.005 |

So a Live Tier run keeps each successful provider response in an **Eval Recording** and replays it when the identical request comes up again. A change that alters no prompt costs no generation calls, and one that alters ten pays for ten. A query whose generation request, context and judge request are all unchanged shows a difference of exactly zero. An interrupted run resumes. Production never reads or writes a recording, and neither do Eval Jobs, which keep the production Model Pool.

## Decisions

1. **One Pinned Eval Model.** Every answer in a Live Tier run comes from one model, named by the baseline; `LLM_POOL` is ignored. A baseline that names none uses the production default, the first member of the default Model Pool, now `gemini-3.5-flash-lite`. #71 first chose `groq:qwen/qwen3.8-27b` as the first member of that time; the maintainer's reordering of the pool on 2026-12-17 (ADR-0004) changed the model, not the rule. A rate-limited call waits for the pinned model, and a daily limit stops the run as incomplete.
2. **A request is identified by everything sent.** The key is a hash of the whole request: model, messages or state, questions with their criteria, and every parameter. Any edit to a prompt, question or model name therefore misses the recording by itself. Route, Noul and generation keys also carry the Sample number; judgment keys do not, because judge noise is small. A Noul request is keyed with all its candidate Chunks in order, because they are judged together and one Chunk's probability may depend on the others.
3. **Raw responses are stored, and only successful ones.** Thresholds, vetoes and scoring run again on replay, so editing them needs no new calls. Errors, fallbacks, unverified guardrail results and Degraded Answers are never recorded. An answer cut off by the length limit is recorded, because users would get it too. The first response recorded for a key is kept; a fresh draw is a new Sample or a new recording.
4. **Published recordings are GitHub Release assets.** Each published baseline gets one pre-release. The baseline stores the asset's SHA-256, and a mismatch is an error, not a silent re-run. Recordings hold no keys or request headers. The asset holds only the requests the baseline names, so publishing moves the baseline's reference to that trimmed file, and whatever continues the recording starts from the fetched copy (#81).
5. **The Decision Ledger and the baseline's prompt hashes are committed.** With them the PR gate can report **Prompt Drift** without keys or a download, on fork PRs too. It rebuilds a query's prompt when the ledger holds the Route and Noul decisions that query now needs; otherwise the query is *unresolved* and counts as affected. The ledger holds hashes and numbers, never Chunk text. Prompt hashes are kept per Kernel Class, and a class with no data reports "unknown", never "unchanged".
6. **Evals send production's generation parameters.** No temperature is forced, so evals measure what users get.

The Live Tier and Prompt Drift stay advisory (ADR-0002).

## Considered Options

- **Redraw weak answers in Eval Jobs too:** one unlucky answer would no longer fail a job. But a job has no token cap, so its cost would grow with every weak answer, and its Model Pool could answer a redraw with another model than the first. Decided 2026-12-24: a job draws once, and `lattice-rag eval` confirms a failure.
- **Keep evaluating the whole Model Pool:** timing decides which model answers, so two runs of identical code measure different mixes. Swapping `gpt-oss-120b` for qwen on the same prompts moved answer relevance by 0.053, more than the 0.03 tolerance.
- **Identify a request by query id and a hand-kept prompt version:** someone forgets to bump the version, and a stale answer is replayed as a result.
- **Key Noul per Chunk:** more reuse, but unsound, for the reason in decision 2.
- **Actions cache for recordings:** publishing is automatic, but entries are evicted after 7 days unused, while a baseline stands for weeks. Losing the recording brings back the cost this ADR removes. It is also scoped by branch and awkward from a laptop. The price of release assets is an explicit publish step with write access and extra entries on the Releases page.
- **Commit the full recording to git:** every refresh adds another copy of all answers to history, and the PR gate does not need them.
- **Download the ledger from the release instead of committing it:** a required PR job would depend on the network, and the ledger could drift from the code it describes. Committing it costs tens of kilobytes of generated data, occasional merge conflicts and diffs that are hard to read.
- **No ledger:** no key-free Prompt Drift.
- **Force temperature 0:** it measures a configuration users never get, and was not reproducible anyway (7 of 20).

## Consequences

Known limits:

- **A replayed run shows one Sample.** Replaying it proves nothing new, and we could tune against answers that are not typical. A baseline therefore takes two Samples and is confirmed by a third, independent one.
- **Replay hides Noul's instability.** In production the same query can get different evidence on different requests (14 of 80 above); a replayed run always shows one outcome. Only a new Sample redraws it.
- **Prompt Drift often cannot name the new prompt.** Most retrieval changes bring new candidate Chunks, so a new Noul request the ledger has not seen, and show as unresolved. Resolving them needs a TypeSafe key, but costs no generation calls if Noul ends up keeping the same Chunks. `fill-ledger` does it from a PR's artifact, on any CPU (#84).
- **Later Model Pool members are no longer judged routinely.** Users can still get their answers. When the pool changes, judge one as its own Experiment Arm. It can be compared with the pinned model's arm if the model is the only difference (ADR-0004).
- **A provider can change a model under the same name**, and replay would not notice. A weekly check asks both providers 10 queries' recorded requests again and compares names and scores (#88). It alerts and leaves the decision to a person.
- **A change that rewrites every prompt still costs a full pass.** It gains only less noise and a resumable run.
- **The generation figures in the table are from `gpt-oss-120b`, not the pinned model**, and those 20 queries had no Noul vetoes. #83 measured `gemini-3.5-flash-lite` over the whole Gold Set, on 2026-12-24: per-query noise of 0.106 on faithfulness, 0.039 on context precision and 0.058 on answer relevance and answer correctness. It also covers redrawn Route and Noul decisions, and two vetoes: without those two queries faithfulness is at 0.035.

ADR-0005 asks for three Live Tier runs per arm, to separate an effect from noise. Replayed runs would repeat the same answers, so the maintainer decided on 2026-12-18 that three Samples per arm meet that rule: each one redraws the Route, the Noul decisions and the answer. The rest of its decision rule does not change.

A new pinned model, Gold Set version or Route set needs a full re-measure, and so does provider drift confirmed by the weekly check. Any other deliberate change can be accepted for the affected queries only (#85). The noise and the tolerance then stay those of the last full measure. Other Kernel Classes lose their results for those queries, which are out of date, and keep the rest: that a class sent a request and scored as it did stays true. Such a class gets no verdict until it is added again as a whole.

## What changed on the way

Where the build differs from the plan in #71:

- **The pinned model** is `gemini-3.5-flash-lite` and not Groq's qwen, because the pool was reordered (decision 1).
- **A run can stop for more reasons than a daily limit:** too few requests left, three failed answers in a row, or the token cap (#74, #78).
- **`measure-baseline` checks Sample numbers**, which are part of each key, instead of refusing reports that score alike (#79).
- **A baseline describes only the shipped defaults.** Runs with other settings are refused, so an Experiment Arm cannot become the baseline by accident (PR #136).
- **`drift` seeds its database with entities**, unlike the Hermetic Tier. #71 expected it to seed without them, but then unmodified code showed 2 of 80 queries as unresolved (#82).
- **Decisions from `fill-ledger` are marked** in the Decision Ledger, and a measured one always wins. The file they come from can be a stranger's, so it is checked before anything is asked (#84).
- **Covering a Kernel Class needs one run on that CPU.** #71 (§10) first said that no particular CPU is needed to complete a class. `fill-ledger` does get missing decisions from any machine, but a class also needs its own scores, and only a run on that CPU gives them (`measure-baseline --add-kernel-class`).
- **A query can be taken off the Known-Good list** when its own draws show that it passed both baseline Samples by luck. The reason is recorded in `known_good_exclusions`, no threshold changes, and a new Sample must confirm the baseline. `eval_71` is the first (#83).
- **A baseline is published twice:** first as measured on ARM, then again with the x86 Kernel Classes. A throwaway branch would have made the recording public before the scan for secrets (#87).
- **The weekly check alarms at 3 standard errors, not 2.** At 2 it would raise 15 to 19 false alarms a year, at 3 about one. The price is that a shift must be half as large again to show (#88, decided 2026-12-25).
