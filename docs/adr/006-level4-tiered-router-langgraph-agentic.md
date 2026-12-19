# ADR-006: Level 4 Tiered Adaptive RAG (OpenAI Decisions Router + LangGraph Agentic Path)

- **Context:**
  Level 3 (Hybrid@50 -> single-call `gpt-6-luna` reranker Top-10) reached 66.8% Overall
  Score and 92.3% Doc Recall, but single-shot retrieval still underperforms on multi-part
  and cross-document categories (`project_related` 10.8%, `completeness` 50.0%,
  `high_level` 13.3%, `semantic` 57.0%). Running an agentic workflow on every simple
  single-doc query (`basic`, `miscellaneous`, `intra_document_reasoning`) would needlessly
  inflate latency and cost.

- **Decision:**
  Implement a two-tier Adaptive RAG architecture with strict variable isolation:
  1. **Upfront Complexity Router (`src/enterprise_search/router.py`):**
     Uses OpenAI's Decisions API (`POST /v1/decisions`, `gpt-6-luna`, `predicate` type)
     to score `needs_agentic_rag` in `[0.0, 1.0]` (default threshold `0.50`).
  2. **Fast Path (`simple`):** Routes unchanged to our existing Level 3 pipeline
     (`answer_question_l3`, Hybrid@50 -> `GPT6LunaReranker` Top-10 -> `gpt-6-luna`).
  3. **Complex Path (`complex` — `src/enterprise_search/agentic_graph.py`):**
     Routes to a LangGraph `StateGraph` implementing Plan-and-Execute Map-Reduce:
     - `plan_subqueries`: Decomposes the query into 2–3 targeted sub-queries (+ keeps
       the original query as an anchor so decomposition never drops exact keywords).
     - `Send()` Map-Reduce -> `retrieve_subquery`: Parallel Qdrant Hybrid RRF per
       sub-query (`candidate_k=25` each) protected by LangGraph `RetryPolicy`, merging
       into `raw_candidates` via `operator.add`.
     - `dedup_and_rerank`: Deduplicates pooled chunks by `point_id` with a multi-query
       consensus tie-breaker, caps pool at 60 chunks, and reranks via `GPT6LunaReranker`
       to `top_n=10` (same context budget as L3 for controlled attribution).
     - `reflect_coverage`: Bounded self-check (`max_retries=1`). If any question facet
       lacks concrete evidence, emits 1–2 targeted follow-up queries back through `Send()`
       to `retrieve_subquery` -> `dedup_and_rerank`; otherwise proceeds to synthesis.
     - `generate_answer`: Reuses the identical L1–L3 `format_context` + `_generate_answer`.

- **Deferred to Level 4B / Level 5 (Strict Variable Isolation):**
  - Low-confidence escalation from Fast Path -> Agentic Path.
  - Sibling/parent-document context expansion & short integer `[1]` citations.

- **Trade-Offs:**
  - *Pros:* Keeps simple queries near L3 speed/cost; Decisions API adds minimal latency
    with $0 output-token billing; Plan-and-Execute bounds worst-case P99 latency;
    native LangGraph tracing in Arize Phoenix without token double-counting.
  - *Cons:* Router misclassifications carry asymmetric cost (false negatives lose agentic
    recall; false positives add ~2–4s latency). Complex queries incur 1–2 extra small LLM
    calls (planner + reflection) and potentially a second rerank call if reflection fires.
