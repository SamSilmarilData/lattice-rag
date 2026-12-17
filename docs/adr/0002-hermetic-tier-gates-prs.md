---
status: accepted
---

# The Hermetic Tier gates PRs; the Live Tier is advisory

The PR gate is the key-free Hermetic Tier: retrieval checked against Gold Passages plus validation of the Gold Set itself. The Live Tier (Jev-judged faithfulness, context precision, answer relevance, answer correctness) runs when the secret is available and reports trends, but does not block merges. We moved away from a live-judged gate because with 20 queries the judge's run-to-run noise is larger than the regression tolerance, and a gate that is skipped for fork PRs or missing secrets can read as green without having run.

## Considered Options

- Keep the live gate and widen the tolerance: still skippable, still costs API money on every PR.
- Make the live gate mandatory: blocks fork PRs and external contributors.

## Amendment (2026-12-18): a key-free drift report, and no nightly run

Two changes agreed in #71 and recorded in ADR-0007. Both are planned, not built.

- **PRs will show Prompt Drift** (#84): which Gold Set queries would send a different generation request than the baseline's. It needs no keys, so it works for fork PRs. It runs in the Hermetic Tier's job but is not part of its gate: drift never fails the job. Only a malformed Decision Ledger or baseline does, since those are broken files in the repository.
- **The nightly Live Tier run ends** (#87). Its schedule has been paused since #67 and will not be restored, which replaces the plan in #58. With recorded calls, a nightly run on unchanged code would only replay itself. The Live Tier runs on demand, and a small weekly check (#88) looks for silent model changes. Until #87 lands, the workflow and runbook still describe the schedule as paused.

The decision above stands: the Hermetic Tier's retrieval checks gate PRs, and neither the Live Tier nor Prompt Drift blocks a merge.
