# Storage, ingestion and API

The write path into LatticeDB, and the rules the HTTP layer follows.

## Storage and ingestion

- `storage/db.py`, `LatticeStore`, is the only module that talks to LatticeDB. It owns schema creation, vector, BM25 and graph queries, subgraph snapshots, and a canonical-entity cache. Its wire types are `msgspec.Struct`s with `rename="camel"`.
- `ingestion/ingester.py`, `DocumentIngester`, runs the write path, in this order:
  1. Reject an existing `doc_id` with `DocumentExistsError` (HTTP 409), using the indexed lookup, unless `replace` is set.
  2. Chunk, and batch-embed the **chunks only**. Entity vectors are no longer stored.
  3. Extract entities and relations with GLiNER (`storage/extract.py`).
  4. Commit through `ingest_document_bundle` in a worker thread.
  5. Invalidate the semantic cache.
- `ingest_document_bundle` validates the payload before it opens the write transaction. A wrong embedding dimension or an unresolved chunk reference raises an `IngestValidationError`, which the API returns as 422.
- `replace=True` deletes the old document and inserts the new one in the same transaction. `delete_document` removes the document, its chunks, their edges, and any entity left orphaned (`DELETE /api/v1/documents/{documentId}`).
- Entity identity is name plus type, normalized by `entity_key()`. `LatticeStore` publishes entity-cache changes only after the transaction commits: removed ids are evicted first, then new ids are published.
- Runtime-ingested documents are ephemeral on the deployed instance (ADR-0001: single instance, read-only Seeded Database).
- The DB file is set by `LATTICEDB_PATH` and defaults to `data/lattice_rag.db`, which is gitignored. `EvalRunner` can run against an ephemeral temp DB (`use_temp_db`) so evals stay isolated.
- CPU-bound work (embedding, reranking, GLiNER, LatticeDB calls) runs via `asyncio.to_thread`; there is no process pool.

## API

- Controllers live in `api/controllers/`, one per resource. Routes are under `/api/v1/*`, plus `/health`.
- **Admin-only:** ingest, document delete, eval jobs, benchmark, the graph snapshot and cache stats carry `guards=[require_admin_key]` (`api/guards.py`, `X-Admin-Key` vs `ADMIN_API_KEY`, fails closed). After 5 wrong keys in 5 minutes, a client gets 429 (`AdminKeyThrottle`, in memory, per worker).
- **Public:** health and the query endpoints.
- **Client identity:** used for rate limiting and the throttle, resolved by `api/client_identity.py` `client_address()`. It is the socket peer unless `TRUSTED_PROXY_HOPS` is N > 0, in which case it is the Nth `X-Forwarded-For` entry from the right. Never read `X-Forwarded-For` directly.
- **Eval runs** go through `eval/jobs.py` `EvalJobManager`: `POST /api/v1/eval/jobs` returns 202 with a handle, or 409 while a run is in progress, and `GET /api/v1/eval/jobs/{jobId}` polls it. There is no `/eval/run`.
- Request size bounds live on the DTOs as `msgspec.Meta` constraints.
- All request and response DTOs are `msgspec` Structs in `api/dtos.py` (`TokenUsage` is in `token_usage.py`, because generation uses it too and must not import the API layer) with camelCase wire names. The frontend types in `frontend/src/types.ts` mirror these DTOs.
