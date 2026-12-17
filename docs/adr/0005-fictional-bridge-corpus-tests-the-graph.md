---
status: accepted
---

# Test the graph on a fictional bridge corpus, with the decision rule written first

Gold Set 3.0.0 cannot show whether the graph helps. Its corpus is prose about one system, not about distinct Entities and how they relate. When this was designed, GLiNER found 140 Entities over 169 Chunks, a 2-hop walk added almost nothing over 1 hop, and Graph Recall was 0.19. The extractor has since changed (ADR-0006) and finds 425, so part of that sparseness was the extractor. Graph Recall on one run (2026-12-17) is 0.28. That is still low, and the links themselves are no better: relations are still sentence-level co-occurrence edges (`CO_OCCURS_IN_<TYPE>_<TYPE>`), which carry little a generator can use. ADR-0003 and #47 both scoped their graph conclusions to that corpus (#56).

The graph reaches an answer only as triples in the prompt. The walk starts from the Entities of the final Chunks and returns Entities and relations, never new Chunks. So the hypothesis under test is **"typed triples in the prompt improve answers whose facts depend on relations between Entities in different Documents."** Graph-expanded retrieval (the walk pulling in Chunks) is a separate feature and is not tested here.

We decided:

1. **Typed relations first, as a separate change.** Relations come from a relation extraction model with one small, domain-general schema (about 8 types, such as `works_for`, `member_of`, `founded`, `maintains`, `depends_on`, `part_of`, `uses`, `located_in`), applied to every Document. Co-occurrence remains as a fallback. This was written for the GLiNER2 package, which ADR-0006 removed along with torch; #63 picks the model, and an ONNX version of `fastino/gliner2.5-small-v1` is the first to try. The change gets its own Experiment Arm on Gold Set 3.0.0, so its effect is not confounded with the corpus change.
2. **A fictional corpus in Gold Set 4.0.0.** About 15–20 invented Documents about people, organizations and components, added to the existing corpus in the one Gold Set file. They are fictional so that no Model Pool member can answer from prior knowledge. The 3.0.0 → 4.0.0 break is recorded in the Gold Set provenance notes, and every Hermetic floor and the Live Tier baseline are re-measured.
3. **A `bridge` Slice.** 15–20 Bridge Queries, about half needing one Bridge Relation and half needing two, so that a 2-hop walk has something to reach. Each query declares its Bridge Relations. Separately, 3–4 near-miss queries in the `unanswerable` Slice name two existing Entities whose assumed link does not exist, to catch triples that lead the generator to invent links.
4. **Bridge Coverage is gated in the Hermetic Tier.** The Hermetic Tier seeds the `bridge` Documents with the real extractor and fails if the share of declared Bridge Relations present in the graph drops below its floor, or if a two-bridge path does not fit the traversal budget. The floor is measured across Kernel Classes like the others. The judged effect of the graph stays in the Live Tier, which is advisory.

## Decision rule (written before the numbers exist)

Run two experiments on Gold Set 4.0.0, each with **three Live Tier runs per arm**:
- graph context in the prompt, `on` vs `off` (#47);
- 1-hop vs 2-hop on `hybrid` (the Route ablation, ADR-0003).

A feature **helps** only if both hold:
- On the `bridge` Slice, the mean answer correctness of the feature arm beats the other arm by more than `max_regression_delta` from `eval_baseline.json`.
- No other Slice, `unanswerable` included, regresses on any metric by more than that tolerance.

Faithfulness scores zeroed by a Noul contradiction veto are excluded from the comparison (the ADR-0003 amendment, adopted here up front). If graph context helps, `GRAPH_CONTEXT_IN_PROMPT` defaults to `on`. If 2-hop helps, `hybrid` defaults to 2 hops. Otherwise the defaults stay. The ADR-0003 Route collapse is not reopened either way, because hop count is now a setting of the one retrieval Route, not a Route.

## Considered Options

- **A public multihop dataset (HotpotQA, 2WikiMultihopQA) or real third-party docs:** real-world Entities let the models answer from memory, which hides whether the graph helped and inflates answer correctness.
- **A separate Gold Set file:** keeps 3.0.0 numbers comparable, but doubles the baselines and nightly runs, and the floors move anyway once extraction changes.
- **Fold the queries into `multihop`:** the 3.0.0 multihop queries do not depend on Entity relations and would dilute the signal.
- **One run per arm, as in ADR-0003:** that decision came down to two vetoed queries. Three runs separate the effect from judge noise.

## Amendment (2026-12-18): three runs per arm means three Samples

Once evals replay recorded calls (ADR-0007, planned in #71), repeating a run would return the same answers. "Three Live Tier runs per arm" is then met by three Samples per arm, each with its own Route, Noul decisions and answer. The rest of the decision rule stays as written.
