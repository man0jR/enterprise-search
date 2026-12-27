# ADR-008: Level 5 — Production FastAPI Service, SSE Streaming & Operational Guardrails

- **Context:**
  Level 4B (`75.3%` Overall Score, `86.0%` Correctness, `100.0%` Citation Precision,
  `4.95s` P50 / `14.51s` P95 latency) is our locked RAG engine. Running it only through
  offline evaluation scripts leaves four production gaps:
  1. Per-request cold startup if Qdrant/OpenAI/BM25/LangGraph singletons are not managed
     across process lifetime.
  2. Poor perceived latency behind a blocking HTTP response during 9–15s agentic runs.
  3. Unbounded concurrency and missing request timeouts (risking cascading OpenAI 429s
     and hung worker sockets).
  4. No automated regression test suite or containerized deployment artifact.

- **Decision:**
  Serve Level 4B behind an async FastAPI application (`src/enterprise_search/api/`)
  rolled out in two phases:
  - **Level 5A (API + Automated Tests):**
    1. **Lifespan Singleton Management:** Initialize `AsyncOpenAI`, `AsyncQdrantClient`,
       `SparseTextEmbedding("Qdrant/bm25")`, `tiktoken`, `DecisionsQueryRouter`,
       `GPT6LunaReranker`, and the shared LangGraph workflow once inside FastAPI's
       `lifespan` context manager; close network clients cleanly on shutdown.
    2. **Endpoints:**
       - `GET /health` (in-process liveness, zero external I/O)
       - `GET /ready` (verifies startup completion + live Qdrant collection ping)
       - `POST /v1/query` (blocking JSON response with structured verified citations,
         route metadata, and stage latency breakdown)
       - `POST /v1/query/stream` (SSE streaming: `status` progress events -> `sources`
         map emitted before generation -> live `[S1]` answer `token` deltas -> final
         `done` event with verified citations and latency breakdown)
    3. **DRY Core Reuse:** Extend `agentic_graph.py` with `stop_after_expand=True` and
       `rag_l4b.py` with `stream_question_l4b(...)` so both JSON and SSE endpoints execute
       the exact same retrieval, reranking, reflection, and context-expansion logic.
    4. **Guardrails & Correlation:** `X-Request-ID` middleware propagated into Arize
       Phoenix spans, `45s` per-request timeout (HTTP `504` on `/v1/query`, `event: error`
       frame on `/v1/query/stream`), and an `asyncio.Semaphore(10)` backpressure gate
       returning HTTP `503` + `Retry-After` on saturation.
    5. **Automated `pytest` Suite:** $0-cost unit tests for context stitching/citations
       and mocked FastAPI contract tests covering `200`, `422`, `503`, `504`, and SSE.
  - **Level 5B (Containerization, Load Test & Blind Validation):**
    Multi-stage `Dockerfile`, unified `docker-compose.yml` (`api` + `qdrant` + `phoenix`),
    async concurrency load test, and final blind evaluation on the locked 350-question
    held-out test set against the live containerized API.

- **Trade-Offs:**
  - *Pros:* Sub-second perceived responsiveness via SSE status + live token streaming;
    zero duplicated graph/retrieval code; explicit backpressure protects upstream OpenAI
    quotas; clean dependency injection (`create_app(container=...)`) enables fast $0 tests.
  - *Cons:* In-process `asyncio.Semaphore` bounds concurrency per Uvicorn worker (multi-
    worker or multi-replica deployments require dividing the cap per worker or moving rate
    limiting to an API gateway/Redis); SSE mid-stream errors cannot alter HTTP 200 status
    headers once flushed and must be handled by clients via `event: error`.
