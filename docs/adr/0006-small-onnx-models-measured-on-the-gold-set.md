---
status: accepted
---

# Local models are small ONNX models, chosen by measurement on our Gold Set

Entity extraction ran `fastino/GLiNER2.5-Decide`, a 340M-parameter *decision* model, on torch. It brought 1.95 GB of weights plus torch and transformers (and, on Linux, the CUDA libraries) into every install and into a CPU-only Cloud Run image with a 2 GiB limit. The image could not be built on the dev Mac at all (#59).

So every local model now runs on ONNX Runtime, through `onnx_model.py` or FastEmbed, and no dependency brings in torch. Entity extraction uses `onnx-community/gliner_small-v2.1` (INT8, 183 MB, Apache-2.0 base model), pinned to a commit in `storage/extract.py`.

| Gold Set 3.0.0 corpus, 169 Chunks, Apple Silicon | GLiNER2.5-Decide | gliner_small INT8 |
|---|---|---|
| Expected entities found (of 52) | 21 | 32 |
| Chunks with no Entity | 56 | 7 |
| Extraction time | 51 s | 5.6 s |
| Clean dev install | 1,229 MB | 406 MB |

The score cutoff is 0.2, not GLiNER's usual 0.5. INT8 lowers the scores, not the ranking: at equal numbers of mentions INT8 finds about as many expected entities as FP32. The cutoff was chosen on the same 52 entities, so 32 is an optimistic estimate.

**Torch stays out.** A model with a working ONNX version runs on ONNX Runtime. Torch may come back only for a model that we want, that beats the alternatives on our own data, and that has no working ONNX version. That is decided for the model at hand, not in advance.

## Other models measured (2026-12-17)

Hermetic Tier, ARM, recall / MRR. Floors are 0.67 / 0.66 overall and 0.54 MRR on `long_context`. With 66 scored queries, differences of one or two queries are noise.

| Reranker (embedder `bge-small-en-v1.5`) | Overall | multihop | long_context | Run | Passes |
|---|---|---|---|---|---|
| `bge-reranker-v2-m3` INT8 (current, 568M) | 0.677 / 0.672 | 0.678 / 0.767 | 0.454 / 0.608 | 99 s | yes |
| `hindsight-ai/hs-rerank-1` (MIT, 114M) | 0.709 / 0.645 | 0.767 / 0.763 | 0.528 / 0.514 | 45 s | no |
| `cross-encoder/ettin-reranker-68m-v1` | 0.693 / 0.667 | 0.711 / 0.733 | 0.508 / 0.518 | 100 s | no |
| `cross-encoder/ettin-reranker-32m-v1` FP32 | 0.685 / 0.652 | 0.689 / 0.767 | 0.488 / 0.418 | 30 s | no |
| `cross-encoder/ettin-reranker-17m-v1` FP32 | 0.685 / 0.631 | 0.689 / 0.733 | 0.488 / 0.429 | 15 s | no |

- **The reranker stays** until #49 commits a baseline, because a switch moves every retrieval number. `hs-rerank-1` is the first to try then. An FP32 reranker could also remove the Kernel Class differences, which come from INT8 kernels.
- **The embedder stays.** `ibm-granite/granite-embedding-97m-multilingual-r2` lowered multihop recall from 0.689 to 0.600 (both with ettin-32m). `embeddinggemma-2` was not measured: it has 768 dimensions and needs prompt prefixes.

Traps for the next person:

- `onnx-community/GLiNER2.5-Decide-ONNX` exports classification only; it cannot extract entities.
- `onnx-community/gliner_medium-v2.1` INT8 found no entities at all.
- The ettin ONNX files hold only the encoder. The scoring head (`2_Dense`, `3_LayerNorm`, `4_Dense`) must be applied to the first token.
- Batching Chunks through GLiNER saves nothing on CPU: 51 s at batch size 8, 55 s at 1.

## Considered Options

- **Keep GLiNER2.5-Decide and only strip CUDA:** a 907 MB image without its weights, and ingest inside 2 GiB stays doubtful.
- **Commit precomputed entities for the seed:** fast builds, but runtime ingest still needs the large model.

## Consequences

- Relations are still sentence co-occurrence. The new model cannot extract typed relations, so #63 has to bring its own model. GLiNER2.5-Decide was a poor fit for that too: on 8 relations in 5 invented sentences it found 2, `fastino/gliner2.5-small-v1` (74M) found 6 with 7 predicted, and `gliner2.5-base-v1` (194M) found 8 with 19 predicted.
- The graph holds about three times as many Entity mentions, so Graph Recall and Entity counts measured before this change are not comparable. Judged Live Tier metrics should not move, because graph context is not sent to the generator by default.
- `scripts/check_image.sh` builds and boots the production image on a Mac with Apple's `container`. The image is 767 MB compressed. Live ingest of 20 Chunks in a 2 GiB container took 2.4 s, with the server process peaking at about 680 MB.
