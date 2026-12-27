# Enterprise Search — Production Tiered Adaptive RAG

An evaluation-driven enterprise search system built over `EnterpriseRAG-Bench` (Slack, Confluence, Jira, Linear, GitHub, Gmail, Google Drive, HubSpot, and Fireflies). Evolved iteratively from naive dense vector search (**49.5%**) to a tiered adaptive RAG engine (**75.3% Overall**, **86.0% Correctness**, **100.0% Citation Precision**), served behind a modular async FastAPI service with live SSE streaming, Arize Phoenix observability, and a minimal React + TypeScript streaming playground UI.

| Metric (150-Q Dev Benchmark) | Baseline (L1) | Final Engine (L4B) | Delta |
|---|---:|---:|---:|
| **Overall Score** | 49.5% | **75.3%** | **+25.8 pts** |
| **Answer Correctness** | 60.7% | **86.0%** | **+25.3 pts** |
| **Answer Completeness** | 57.3% | **82.0%** | **+24.7 pts** |
| **Document Recall** | 71.8% | **94.5%** | **+22.7 pts** |
| **MRR** | 0.648 | **0.949** | **+0.301** |
| **Citation Precision** | 99.8% (1 fabricated) | **100.0% (0 fabricated)** | **0 hallucinated IDs** |
| **Latency (P50 / P95)** | 2.3s / 4.8s | **4.95s / 14.51s** | Tiered (Simple P50: 4.5s) |

---

## Playground UI


![Enterprise Search Playground UI](docs/images/ui-playground.png)

A lightweight **React + TypeScript (Vite)** playground in `frontend/` built to inspect both API modes live:

* **SSE Stream vs. Blocking JSON Toggle:** Compare perceived latency (`POST /v1/query/stream`) side-by-side against blocking responses (`POST /v1/query`).
* **Real-Time Pipeline Timeline:** Streams Decisions API routing probabilities, LangGraph sub-queries, escalation triggers, and coverage-reflection steps as each node completes.
* **Live Clickable `[S1]` Citations:** Because `event: sources` arrives before token generation, inline `[S1]` tags render as interactive pills linked directly to the sticky Sources sidebar.
* **Client Telemetry & Cancellation:** Tracks browser-measured **First Status**, **TTFT**, and total wall time, plus a **Stop / Abort** control wired via `AbortController` to verify server-side semaphore release on mid-stream disconnects.

---

## Architecture (Level 4B Engine + Level 5A API)

Every request flows through an async FastAPI layer with request-ID correlation, bounded concurrency (`asyncio.Semaphore`), and strict timeouts before hitting the two-tier adaptive RAG pipeline:

```mermaid
flowchart TD
    Client["Client (React UI / JSON / SSE)"] --> MW["Pure ASGI RequestIDMiddleware"]
    MW --> Gate["Concurrency Semaphore (max=10) & 45s Timeout"]
    Gate --> Router["OpenAI Decisions API Router<br/>gpt-6-luna predicate (P50: 187ms, $0 output)"]

    Router -->|"simple (p < 0.50)"| FastRet["Fast Path: Hybrid RRF@50<br/>(text-embedding-3-small + Qdrant/bm25)"]
    FastRet --> FastRR["GPT6LunaReranker (Top-10)"]
    FastRR --> EscGate{"fast_top1 >= 0.80?"}

    Router -->|"complex (p >= 0.50)"| Plan["LangGraph: plan_subqueries<br/>(2–3 sub-queries + original anchor)"]
    EscGate -->|"No: Escalate<br/>(seed Stage-1 candidates)"| Plan

    Plan -->|"Dynamic Send() Map-Reduce"| Workers["Parallel retrieve_subquery Workers<br/>(Hybrid RRF@25 each + RetryPolicy)"]
    Workers -->|"operator.add reducer"| DedupRR["dedup_and_rerank<br/>(Consensus tie-break + Rerank Top-10)"]
    DedupRR --> RefGate{"retry < 1 AND<br/>top1 >= 0.40?"}
    RefGate -->|"Yes"| Reflect["reflect_coverage<br/>(Coverage audit)"]
    Reflect -->|"Missing facet (1–2 follow-ups)"| Workers
    Reflect -->|"Sufficient"| Expand
    RefGate -->|"No / Low-score skip"| Expand

    EscGate -->|"Yes"| Expand["Small-to-Big Context Reconstruction<br/>1 Qdrant scroll() on doc_id, de-overlap, 20K cap"]
    Expand -->|"SSE: emit sources event first"| Gen["gpt-6-luna Generator (reasoning_effort=low)<br/>Short [S1], [S2] inline tags"]
    Gen --> Cite["Deterministic Citation Resolver<br/>[S1] -> verified [dsid_...] (0 typos)"]
    Cite --> Resp["JSON Response or SSE Token + Done Stream"]
```

### Core Engineering Choices

* **Frozen-Index Variable Isolation:** From Level 2 onward, `enterprise_l2_hybrid` (61,425 chunks across 20,000 documents) remained frozen with zero re-indexing so every score delta cleanly attributed to retrieval, routing, agentic planning, or context reconstruction.
* **Cost-Efficient Upfront Routing:** Uses OpenAI's Decisions API (`POST /v1/decisions`, `predicate` type) instead of JSON chat completions—routing at **187ms P50** with **$0 output-token billing** (~$0.006 per 150 queries) and keeping **65%+** of simple lookups off the agentic path.
* **Small-to-Big Without Re-Indexing:** Retrieval and reranking operate on sharp 512-token chunks, while generation receives full stitched documents reconstructed in **~39ms P50** via a single filtered Qdrant `scroll()` using the `doc_id` keyword payload index (greedily filled up to a 20K token budget with chunk-level fallback).
* **Deterministic `[S1]` Citation Verification:** Hiding raw 32-character `dsid_...` UUIDs behind `[S1]`, `[S2]` tags eliminates hex copy-typos and avoids collisions with code/status brackets (`arr[0]`, `[502]`). Python deterministically maps valid tags back to `doc_id`s and strips out-of-range references.
* **DRY Graph Reuse Across JSON & SSE:** A single `build_agentic_rag_graph()` factory powers both blocking JSON (`stop_after_expand=False`) and live SSE streaming (`stop_after_expand=True`), guaranteeing identical retrieval, reflection, and context assembly across endpoints.
* **Clean Tracing Without Token Double-Counting:** LangGraph nodes invoke native `AsyncOpenAI` directly (no LangChain model wrappers), allowing Arize Phoenix's `LangChainInstrumentor` (graph topology/node latencies) and `OpenAIInstrumentor` (LLM token usage) to run together with zero duplicate token accounting.

---

## Experiment Progression

### Evaluation Methodology

* **Benchmark Split:** 150 stratified Dev questions across 10 enterprise categories (`data/splits/dev_questions.jsonl`, 229 unique gold docs) used for iterative diagnosis; 350 questions locked in `data/splits/test_questions.jsonl` to prevent overfitting.
* **Indexed Corpus:** 20,000 unique documents (`data/dev_corpus_20k.jsonl`, containing 100% of Dev gold docs + 19,771 distractors) chunked at **512 tokens / 64-token overlap** (`cl100k_base`) into **61,425 Qdrant points**.
* **Judge & Telemetry:** Automated LLM-as-a-judge (`gpt-6-luna`) scoring binary Correctness, Completeness, Overall Score, Document Recall, MRR, ExtraDocs, and Citation Precision, logged to `docs/experiments.md` and traced in Arize Phoenix.

### Level-by-Level Results (150 Dev Questions)

| Level | Architecture Change | Overall | Correct | Compl. | Doc Recall | MRR | ExtraDocs | Citation Prec. | Latency (P50 / P95) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **L1** | Naive Dense (`text-embedding-3-small`, Top-10) | 49.5% | 60.7% | 57.3% | 71.8% | 0.648 | 7.05 | 99.8% (1 fab) | 2.3s / 4.8s |
| **L2** | + Hybrid Dense + `Qdrant/bm25` with RRF | 59.0% | 69.3% | 66.2% | 84.3% | 0.772 | 6.68 | 100.0% (0 fab) | 2.5s / 5.5s |
| **L3** | + Two-Stage Retrieval (Hybrid@50 -> `gpt-6-luna` Rerank@10) | 66.8% | 78.7% | 74.4% | 92.3% | 0.931 | 5.71 | 99.5% (3 fab) | 4.7s / 7.5s |
| **L4A** | + Decisions API Router + LangGraph Map-Reduce (`Send()` + 1x Reflection) | 70.0% | 81.3% | 76.9% | 94.6% | 0.951 | 5.64 | 99.9% (1 fab) | 6.1s / 13.1s |
| **L4B** | + Small-to-Big Full-Doc Expansion (20K) + `[S1]` Citations + Fast-Path Escalation + Low-Score Reflection Skip | **75.3%** | **86.0%** | **82.0%** | **94.5%** | **0.949** | **5.55** | **100.0% (0 fab)** | **4.95s / 14.51s** |

**Key Level 4B Category Outcomes:** `info_not_found` **100.0%**, `miscellaneous` **97.2%**, `constrained` **95.9%**, `conflicting_info` **88.7%**, `intra_document_reasoning` **88.2%**, `basic` **83.7%** (`92.3%` Correct), `semantic` **74.7%** (`+14.3%` over L4A at flat recall, proving full-doc expansion cured context starvation).

---

## Architecture Decision Records (ADRs)

All major design trade-offs are documented in `docs/adr/`:

| ADR | Topic | Core Decision |
|---|---|---|
| **ADR-001 – 005** | Foundations (Levels 0–3) | Stratified 150/350 split & 20K corpus; 512/64 chunking + `doc_id` keyword index; `enterprise_l2_hybrid` BM25 + RRF; frozen index rule; single-call `gpt-6-luna` reranker; Arize Phoenix tracing |
| **ADR-006** | [`006-level4-tiered-router-langgraph-agentic.md`](docs/adr/006-level4-tiered-router-langgraph-agentic.md) | OpenAI Decisions API (`predicate`) upfront router + LangGraph Plan-and-Execute Map-Reduce (`Send()`, `RetryPolicy`, 1 bounded reflection loop) |
| **ADR-007** | [`007-level4b-context-expansion-citations-escalation.md`](docs/adr/007-level4b-context-expansion-citations-escalation.md) | Zero-reindexing Small-to-Big full-doc reconstruction (20K cap), `[S1]` deterministic citation verification, low-score reflection skip (`< 0.40`), and Fast-Path escalation (`< 0.80`) with Stage-1 candidate seeding |
| **ADR-008** | [`008-level5-fastapi-sse-production-serving.md`](docs/adr/008-level5-fastapi-sse-production-serving.md) | Modular async FastAPI service, lifespan singleton management, pure ASGI `RequestIDMiddleware`, SSE streaming contract, concurrency backpressure, timeouts, and `$0` pytest suite |

---

## API Reference (Level 5A)

### Endpoints

| Method | Path | Purpose | Status Codes |
|---|---|---|---|
| `GET` | `/health` | In-process liveness probe (zero external I/O) | `200` |
| `GET` | `/ready` | Readiness probe verifying live Qdrant connectivity & `enterprise_l2_hybrid` collection | `200`, `503` |
| `POST` | `/v1/query` | Blocking JSON search returning answer, verified citations, route metadata, and stage latencies | `200`, `422`, `502`, `503`, `504` |
| `POST` | `/v1/query/stream` | Server-Sent Events (`text/event-stream`) streaming live progress, sources, tokens, and final citations | `200` (SSE), `422`, `503` |

### Production Guardrails

* **Request Correlation:** Pure ASGI `RequestIDMiddleware` accepts or generates `X-Request-ID`, echoes it on all responses (without buffering SSE streams), logs request duration, and tags the root Arize Phoenix span.
* **Backpressure:** In-process `asyncio.Semaphore` (default `MAX_CONCURRENCY=10`, wait `2.0s`) protects upstream OpenAI rate limits and fails fast with `HTTP 503` + `Retry-After: 2` before flushing SSE headers.
* **Timeouts:** Hard per-request deadline (`REQUEST_TIMEOUT_S=45.0`) returns `HTTP 504` on `/v1/query` or emits an `event: error` frame (`code: "gateway_timeout"`) on `/v1/query/stream`, always releasing semaphore slots in `finally:`.

### `POST /v1/query` Example

**Request:**
```json
{
  "question": "What is the default contractor access expiration period?"
}
```

**Response (`200 OK`):**
```json
{
  "request_id": "a1b2c3d4e5f60718",
  "question": "What is the default contractor access expiration period?",
  "answer": "Contractor access expires after 30 days [dsid_abc123].",
  "route": "simple",
  "router_probability": 0.08,
  "subqueries": [],
  "reflection_triggered": false,
  "citations": [
    {
      "source_id": "S1",
      "doc_id": "dsid_abc123",
      "title": "Access Policy",
      "source_type": "confluence",
      "score": 0.98,
      "mode": "full",
      "included_chunks": 2,
      "total_chunks": 2
    }
  ],
  "sources_considered": ["..."],
  "context_tokens": 320,
  "prompt_tokens": 400,
  "completion_tokens": 25,
  "latency_ms": {
    "router": 180.0,
    "embed": 120.0,
    "retrieve_total": 450.0,
    "rerank": 300.0,
    "expand": 35.0,
    "generate": 610.0,
    "total": 1380.0
  }
}
```

### `POST /v1/query/stream` SSE Event Contract

Streams real-time frames with `X-Accel-Buffering: no`:

1. `event: status` — Stage transitions (`routing`, `routed`, `retrieving`, `escalated`, LangGraph node updates like `plan_subqueries` / `reflect_coverage`, `expanding_context`, `generating`).
2. `event: sources` — Emitted **before** token generation with the full `[S1]` -> `doc_id` metadata map so UIs can render clickable citations live.
3. `event: token` — Unbuffered `gpt-6-luna` text deltas (`{"delta": "..."}`) containing `[S1]` tags.
4. `event: done` — Final payload with `request_id`, `answer`, `resolved_answer`, verified `citations`, token counts, and `latency_ms`.
5. `event: error` — Emitted on mid-stream timeout (`gateway_timeout`) or upstream failure (`upstream_error`).

---

## Project Structure

```text
enterprise-search/
├── docs/
│   ├── adr/                              # Architecture Decision Records (001–008)
│   ├── images/
│   │   └── ui-playground.png             # Playground UI screenshot
│   └── experiments.md                    # Level-by-level benchmark log
├── frontend/                             # Minimal React + TypeScript (Vite) UI
│   ├── vite.config.ts                    # Dev proxy for /v1, /health, /ready -> :8000
│   └── src/
│       ├── api.ts                        # Fetch + ReadableStream SSE frame parser
│       ├── hooks/
│       │   └── useEnterpriseSearch.ts    # Streaming/JSON state & AbortController hook
│       ├── types.ts                      # TypeScript contracts mirroring FastAPI schemas
│       ├── App.tsx                       # Playground UI & clickable [S1] citations
│       ├── App.css                       # Component layout & timeline styling
│       └── index.css                     # Design tokens & global reset
├── scripts/
│   ├── 07_eval_l4.py                     # Level 4A benchmark + router audit
│   └── 08_eval_l4b.py                    # Level 4B benchmark + expansion & escalation audit
└── src/
    └── enterprise_search/
        ├── api/
        │   ├── __init__.py               # Exports `app` and `create_app`
        │   ├── app.py                    # Thin FastAPI composition root + lifespan
        │   ├── config.py                 # Env-backed `APISettings`
        │   ├── container.py              # Process-wide `AppContainer` singletons
        │   ├── dependencies.py           # FastAPI `Depends` providers & semaphore gate
        │   ├── middleware.py             # Pure ASGI `RequestIDMiddleware` (SSE-safe)
        │   ├── schemas.py                # Pydantic v2 request/response models
        │   └── routers/
        │       ├── ops.py                # GET /health, GET /ready
        │       └── search.py             # POST /v1/query, POST /v1/query/stream
        ├── agentic_graph.py              # Shared LangGraph StateGraph (L4A + L4B + SSE)
        ├── context_builder.py            # Small-to-Big Qdrant scroll + [S1] citation resolver
        ├── eval_harness.py               # Async benchmark runner + gpt-6-luna judge
        ├── observability.py              # Arize Phoenix + OpenInference instrumentation
        ├── rag_l1.py                     # Level 1 dense baseline + shared types/helpers
        ├── rag_l2.py                     # Level 2 hybrid dense + BM25 RRF
        ├── rag_l3.py                     # Level 3 two-stage reranked pipeline
        ├── rag_l4.py                     # Level 4A tiered orchestrator
        ├── rag_l4b.py                    # Level 4B orchestrator + `stream_question_l4b`
        ├── reranker.py                   # Single-call `GPT6LunaReranker`
        ├── router.py                     # OpenAI Decisions API `DecisionsQueryRouter`
        └── tests/
            ├── test_api.py               # FastAPI contract, 503/504, and SSE framing tests
            └── test_context_builder.py   # Overlap stitching, token budget & citation unit tests
```

---

## Local Setup & Usage

### Prerequisites

* **Python 3.14+** and **[`uv`](https://docs.astral.sh/uv/)**
* **Node.js 20+** and `npm` (for the React playground UI)
* **OpenAI API key** with access to `text-embedding-3-small`, `gpt-6-luna`, and the Decisions API (`openai>=3.26.0`)
* **Local Qdrant** running at `http://localhost:6333` with the `enterprise_l2_hybrid` collection indexed
* **Local Arize Phoenix** *(optional)* running at `http://localhost:6006` for trace visualization

### 1. Install Backend Dependencies & Configure Environment

```bash
uv sync
```

Create a `.env` file in the repository root:

```env
OPENAI_API_KEY=sk-...
QDRANT_URL=http://localhost:6333
GENERATOR_MODEL=gpt-6-luna
PHOENIX_PROJECT=enterprise-rag-l5-api
ENABLE_TRACING=true
MAX_CONCURRENCY=10
SEMAPHORE_WAIT_S=2.0
REQUEST_TIMEOUT_S=45.0
```

### 2. Run the Backend Test Suite (`$0` API Cost)

All unit tests and FastAPI contract tests use dependency overrides and in-memory stubs—no OpenAI key or live Qdrant instance required:

```bash
uv run pytest -v
```

### 3. Start the FastAPI Backend

```bash
uv run uvicorn enterprise_search.api:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

### 4. Start the React Playground UI

In a second terminal (while FastAPI is running on port `8000`):

```bash
cd frontend
npm install
npm run dev
```

Open **`http://localhost:5173`**. Vite's dev proxy automatically forwards `/v1`, `/health`, and `/ready` to `http://127.0.0.1:8000` with unbuffered SSE streaming—verify the top-right badge turns green (`Ready · enterprise_l2_hybrid`), then try the preset **Simple**, **Complex**, and **Escalation** queries in both SSE Stream and Blocking JSON modes.

### 5. Verify Endpoints via CLI (Optional)

```bash
# Liveness & readiness probes
curl http://localhost:8000/health
curl http://localhost:8000/ready

# Blocking JSON query
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "For Incident Bot v2 break-glass reads, what audit events must be emitted and how long are they retained?"}'

# Live SSE streaming (-N disables curl buffering)
curl -N -X POST http://localhost:8000/v1/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "For Incident Bot v2 break-glass reads, what audit events must be emitted and how long are they retained?"}'
```

### 6. Run Evaluation Benchmarks

```bash
# Quick 15-question smoke evaluation
uv run python scripts/08_eval_l4b.py --limit 15

# Full 150-question Dev benchmark (compares against Level 4A baseline)
uv run python scripts/08_eval_l4b.py
```
