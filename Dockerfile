# ==============================================================================
# lattice-rag: Multi-stage Production Container Build for Google Cloud Run
# ==============================================================================

# Stage 1: Build React single-page frontend
FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Third-party dependencies only, so a source change does not reinstall them
FROM python:3.12-slim AS deps
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/models/huggingface \
    FASTEMBED_CACHE_PATH=/models/fastembed
WORKDIR /build
COPY pyproject.toml README.md ./
RUN mkdir -p src/lattice_rag && touch src/lattice_rag/__init__.py && pip install --no-cache-dir .

# Stage 3: Model weights (embedder, reranker, GLiNER). Copies only the modules that name the
# models, so other source changes keep the downloads cached.
FROM deps AS models
WORKDIR /fetch
COPY src/lattice_rag/__init__.py src/lattice_rag/config.py src/lattice_rag/onnx_model.py src/lattice_rag/security.py src/lattice_rag/vocabulary.py ./lattice_rag/
COPY src/lattice_rag/retrieval/embeddings.py ./lattice_rag/retrieval/
COPY src/lattice_rag/storage/db.py src/lattice_rag/storage/extract.py ./lattice_rag/storage/
# Built from AppConfig so the pinned reranker revision is the one cached, not the latest
RUN python -c "from lattice_rag.config import load_config; from lattice_rag.retrieval.embeddings import EmbeddingService; c = load_config(require_typesafe=False); s = EmbeddingService(c.embed_model, c.reranker_model, onnx_reranker_repo=c.reranker_onnx_repo, onnx_reranker_revision=c.reranker_onnx_revision); s.embed_query('warmup'); s.rerank('warmup', ['doc']); from lattice_rag.storage.extract import EntityExtractor; EntityExtractor().extract_entities('warmup')"

# Stage 4: The application package
FROM deps AS app
COPY src/ ./src/
# build/ still holds the empty stub package from the deps stage; setuptools would reuse it
RUN rm -rf build && pip install --no-cache-dir --no-deps --force-reinstall .

# Stage 5: Seeded Database
FROM models AS seeder
COPY --from=app /opt/venv /opt/venv
WORKDIR /seed
COPY eval_dataset.json ./
# `seed` is storage-only and needs no API keys
RUN lattice-rag seed --dataset eval_dataset.json

# Stage 6: Slim runtime as an unprivileged user
FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    HOST=0.0.0.0 \
    PORT=8000

WORKDIR /app
RUN chown app:app /app
USER app

COPY --chown=app:app --from=models /models ./.cache
COPY --from=app /opt/venv /opt/venv
COPY --chown=app:app --from=frontend-builder /app/frontend/dist ./frontend/dist
COPY --chown=app:app eval_dataset.json eval_baseline.json fallback_queries.json ./
COPY --chown=app:app --from=seeder /seed/data ./data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=4)"

CMD ["sh", "-c", "lattice-rag serve --host 0.0.0.0 --port ${PORT:-8000}"]
