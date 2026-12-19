"""
Level 4: LangGraph Agentic RAG Subgraph (Plan-and-Execute Map-Reduce + Bounded Reflection).

Graph Topology:
  START
    -> plan_subqueries (decomposes complex question into 2-3 sub-queries + original anchor)
    -> [Send("retrieve_subquery", ...)]  <-- Dynamic parallel Map-Reduce fan-out
    -> dedup_and_rerank (merges pooled chunks via reducer + GPT6LunaReranker Top-N)
    -> (conditional: retry_count < max_retries?)
         ├─ yes -> reflect_coverage (checks if any facet lacks evidence)
         │          ├─ missing facets -> [Send("retrieve_subquery", ...)] (bounded 1x cycle)
         │          └─ sufficient     -> generate_answer
         └─ no  -> generate_answer
    -> END

Why native `AsyncOpenAI` inside LangGraph nodes instead of `ChatOpenAI`?
  - Keeps 100% parity with L1–L3 OpenAI calls, strict schemas, and `GPT6LunaReranker`.
  - Avoids Arize Phoenix token double-counting when `LangChainInstrumentor` (graph nodes)
    and `OpenAIInstrumentor` (SDK calls) run together.
"""

import json
import operator
import time
from typing import Annotated, TypedDict

from fastembed import SparseTextEmbedding
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, Send
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError
from opentelemetry import trace
from qdrant_client import AsyncQdrantClient, models

from enterprise_search.observability import record_retrieved_documents
from enterprise_search.rag_l1 import (
    DEFAULT_GENERATOR_MODEL,
    RetrievedChunk,
    _embed_query,
    _generate_answer,
    extract_citations,
    extract_unique_doc_ids,
    format_context,
)
from enterprise_search.rag_l2 import COLLECTION_NAME
from enterprise_search.reranker import GPT6LunaReranker, Reranker

# ---------------------------------------------------------------------------
# 1. Typed Graph State Schemas (Main State + Map-Reduce Worker Input)
# ---------------------------------------------------------------------------
class SubqueryWorkerInput(TypedDict):
    """Private input payload passed to each dynamically fanned-out `retrieve_subquery` worker.

    Notice how LangGraph `Send()` lets worker nodes take a narrow schema that differs
    from the full graph state, while still writing back into shared reducer keys.
    """

    subquery: str


class AgenticRAGState(TypedDict):
    # Static inputs for this query
    question: str
    max_retries: int

    # Planning & reflection tracking
    pending_subqueries: list[str]
    all_subqueries: Annotated[list[str], operator.add]
    retry_count: int
    reflection_triggered: bool
    followup_subqueries: list[str]

    # MAP-REDUCE REDUCER KEY:
    # Multiple parallel `retrieve_subquery` workers AND the optional Pass-2 retry wave
    # all return `{"raw_candidates": [...]}`. `Annotated[list, operator.add]` tells
    # LangGraph to APPEND every worker's chunks together instead of overwriting them,
    # guaranteeing Pass-1 discoveries are never lost if Pass-2 runs.
    raw_candidates: Annotated[list[RetrievedChunk], operator.add]

    # Deduplicated / reranked outputs
    stage1_doc_ids: list[str]
    reranked_chunks: list[RetrievedChunk]

    # Final generation outputs
    answer: str
    retrieved_doc_ids: list[str]
    cited_doc_ids: list[str]

    # Timing & token accumulators (using `operator.add` so parallel/looped nodes sum cleanly)
    embed_ms: Annotated[float, operator.add]
    qdrant_ms: Annotated[float, operator.add]
    rerank_ms: Annotated[float, operator.add]
    plan_reflect_ms: Annotated[float, operator.add]
    generate_ms: float
    prompt_tokens: int
    completion_tokens: int


# ---------------------------------------------------------------------------
# 2. Strict JSON Schemas for Planner & Coverage Grader
# ---------------------------------------------------------------------------
PLANNER_SYSTEM_PROMPT = """You are a query planning specialist for Redwood Inference's internal enterprise search (Slack, Confluence, Jira, Linear, GitHub, Gmail, Google Drive, HubSpot, Fireflies).

Given a complex enterprise question, generate 2 to 3 focused, non-overlapping search sub-queries to maximize document recall across all parts of the question.

Guidelines:
1. Split multi-part questions so each distinct facet gets its own targeted sub-query (e.g., one for exact audit event names/schema, one for SIEM export troubleshooting).
2. Translate roundabout or non-technical phrasing into concrete internal engineering terms likely to appear in docs (e.g., "cheaper compressed build" -> "quantized model fallback", "vector generation" -> "embeddings API", "activity records" -> "audit logs").
3. Preserve exact product names, codenames, ticket IDs, dates, and version numbers verbatim.
4. Keep each sub-query concise (5-18 words) so both dense embeddings and BM25 match cleanly."""

PLANNER_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "query_plan",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "subqueries": {
                    "type": "array",
                    "items": {"type": "string"},
                }
            },
            "required": ["subqueries"],
            "additionalProperties": False,
        },
    },
}

REFLECTION_SYSTEM_PROMPT = """You are a strict retrieval coverage auditor for Redwood Inference's enterprise search.

You will receive:
- The original user question
- The sub-queries already executed
- The current top-ranked retrieved document chunks

Decide whether the retrieved chunks contain sufficient concrete facts to answer ALL parts of the original question (including specific numbers, event names, dates, caveats, or second-hop entities).

Rules:
- Set `sufficient=true` and `followup_subqueries=[]` if all facets of the question are reasonably covered, OR if the corpus clearly has no matching evidence on the topic (do NOT spin on impossible/non-existent topics).
- Set `sufficient=false` ONLY when a concrete part of the question is still missing from the retrieved chunks AND a differently phrased follow-up search (using newly discovered terms/codenames or alternative technical terminology) is likely to find it.
- If `sufficient=false`, provide 1 to 2 sharp, distinct follow-up sub-queries that do NOT duplicate earlier sub-queries."""

REFLECTION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "coverage_reflection",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "sufficient": {"type": "boolean"},
                "missing_gap": {"type": "string"},
                "followup_subqueries": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["sufficient", "missing_gap", "followup_subqueries"],
            "additionalProperties": False,
        },
    },
}


# ---------------------------------------------------------------------------
# 3. Graph Factory (Injects Async Clients via Closure -> State Stays Pure)
# ---------------------------------------------------------------------------
def build_agentic_rag_graph(
    openai_client: AsyncOpenAI,
    qdrant: AsyncQdrantClient,
    bm25_model: SparseTextEmbedding,
    reranker: Reranker,
    tracer: trace.Tracer,
    subquery_prefetch_k: int = 60,
    subquery_candidate_k: int = 25,
    max_rerank_pool: int = 60,
    top_n: int = 10,
    gen_model: str = DEFAULT_GENERATOR_MODEL,
    planner_model: str = "gpt-6-luna",
):
    """Compile and return the Level 4 LangGraph Agentic RAG workflow."""

    # Per-node fault tolerance: LangGraph retries ONLY transient network/API errors
    # on the specific failing worker node (not healthy parallel siblings), while
    # failing fast on ValueError/TypeError bugs.
    transient_retry = RetryPolicy(
        initial_interval=1.0,
        backoff_factor=2.0,
        max_interval=20.0,
        max_attempts=4,
        jitter=True,
        retry_on=(
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            ConnectionError,
            TimeoutError,
        ),
    )

    # --- Node 1: Decompose complex query into targeted sub-queries ---
    async def plan_subqueries(state: AgenticRAGState) -> dict:
        t0 = time.perf_counter()
        resp = await openai_client.chat.completions.create(
            model=planner_model,
            reasoning_effort="none",
            temperature=0.0,
            response_format=PLANNER_SCHEMA,
            messages=[
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {state['question']}"},
            ],
        )
        data = json.loads(resp.choices[0].message.content or '{"subqueries": []}')
        planned = [q.strip() for q in data.get("subqueries", []) if q.strip()][:3]

        # SAFETY ANCHOR:
        # Always include the original user question alongside the decomposed sub-queries
        # (deduplicated case-insensitively). That guarantees decomposition can only ADD
        # recall and never accidentally erase a literal keyword from the user's prompt.
        seen_lower: set[str] = set()
        merged_queries: list[str] = []
        for q in [state["question"], *planned]:
            key = q.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                merged_queries.append(q)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "pending_subqueries": merged_queries,
            "all_subqueries": merged_queries,
            "plan_reflect_ms": elapsed_ms,
        }

    # --- Conditional Edge 1: Dynamic Map-Reduce Fan-Out via Send() ---
    def fan_out_retrieve(state: AgenticRAGState) -> list[Send]:
        return [
            Send("retrieve_subquery", {"subquery": q})
            for q in state["pending_subqueries"]
        ]

    # --- Node 2: Parallel Hybrid Retrieval Worker (runs once per sub-query) ---
    async def retrieve_subquery(worker_state: SubqueryWorkerInput) -> dict:
        subquery = worker_state["subquery"]

        t0 = time.perf_counter()
        query_dense = await _embed_query(openai_client, subquery)
        query_sparse_emb = next(bm25_model.query_embed(subquery))
        query_sparse = models.SparseVector(
            indices=query_sparse_emb.indices.tolist(),
            values=query_sparse_emb.values.tolist(),
        )
        e_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        with tracer.start_as_current_span("qdrant_subquery_hybrid") as ret_span:
            ret_span.set_attribute("input.value", subquery)
            result = await qdrant.query_points(
                collection_name=COLLECTION_NAME,
                prefetch=[
                    models.Prefetch(query=query_dense, using="dense", limit=subquery_prefetch_k),
                    models.Prefetch(query=query_sparse, using="sparse", limit=subquery_prefetch_k),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=subquery_candidate_k,
                with_payload=True,
            )
            chunks: list[RetrievedChunk] = []
            for pt in result.points:
                payload = pt.payload or {}
                chunks.append(
                    RetrievedChunk(
                        point_id=str(pt.id),
                        doc_id=str(payload.get("doc_id", "")),
                        source_type=str(payload.get("source_type", "")),
                        title=str(payload.get("title", "")),
                        chunk_index=int(payload.get("chunk_index", 0)),
                        total_chunks=int(payload.get("total_chunks", 1)),
                        score=float(pt.score),
                        text=str(payload.get("text", "")),
                    )
                )
            record_retrieved_documents(
                ret_span,
                [
                    {
                        "doc_id": c.doc_id,
                        "source_type": c.source_type,
                        "title": c.title,
                        "chunk_index": c.chunk_index,
                        "total_chunks": c.total_chunks,
                        "score": c.score,
                        "text": c.text,
                    }
                    for c in chunks[:5]
                ],
            )
        q_ms = (time.perf_counter() - t1) * 1000.0

        return {
            "raw_candidates": chunks,
            "embed_ms": e_ms,
            "qdrant_ms": q_ms,
        }

    # --- Node 3: Reduce — Deduplicate Pooled Chunks & Rerank Once ---
    async def dedup_and_rerank(state: AgenticRAGState) -> dict:
        # Merge duplicate chunks returned across multiple sub-queries.
        # Chunks retrieved independently by multiple sub-queries get a small
        # consensus boost before slicing to `max_rerank_pool` for reranking.
        by_point: dict[str, RetrievedChunk] = {}
        hit_counts: dict[str, int] = {}
        for ch in state["raw_candidates"]:
            hit_counts[ch.point_id] = hit_counts.get(ch.point_id, 0) + 1
            prev = by_point.get(ch.point_id)
            if prev is None or ch.score > prev.score:
                by_point[ch.point_id] = ch

        pooled = sorted(
            by_point.values(),
            key=lambda c: c.score + 0.002 * (hit_counts[c.point_id] - 1),
            reverse=True,
        )[:max_rerank_pool]

        stage1_doc_ids = extract_unique_doc_ids(pooled)

        t_rr = time.perf_counter()
        reranked: list[RetrievedChunk] = []
        if pooled:
            with tracer.start_as_current_span("agentic_rerank_candidates") as rr_span:
                rr_span.set_attribute("openinference.span.kind", "RERANKER")
                rr_span.set_attribute("reranker.model_name", reranker.model_name)
                rr_span.set_attribute("reranker.query", state["question"])
                rr_span.set_attribute("reranker.candidate_pool_size", len(pooled))
                rr_span.set_attribute("reranker.top_k", top_n)

                hits = await reranker.rerank(
                    query=state["question"],
                    documents=[c.text for c in pooled],
                    top_n=min(top_n, len(pooled)),
                )
                for idx, hit in enumerate(hits):
                    orig = pooled[hit.index]
                    chunk = RetrievedChunk(
                        point_id=orig.point_id,
                        doc_id=orig.doc_id,
                        source_type=orig.source_type,
                        title=orig.title,
                        chunk_index=orig.chunk_index,
                        total_chunks=orig.total_chunks,
                        score=hit.score,
                        text=orig.text,
                    )
                    reranked.append(chunk)
                    prefix = f"reranker.output_documents.{idx}.document"
                    rr_span.set_attribute(f"{prefix}.id", chunk.doc_id)
                    rr_span.set_attribute(f"{prefix}.score", float(chunk.score))
                    rr_span.set_attribute(f"{prefix}.content", chunk.text)

        rr_ms = (time.perf_counter() - t_rr) * 1000.0
        return {
            "stage1_doc_ids": stage1_doc_ids,
            "reranked_chunks": reranked,
            "rerank_ms": rr_ms,
        }

    # --- Conditional Edge 2: Skip reflection once max_retries is exhausted ---
    def after_rerank(state: AgenticRAGState) -> str:
        if state["retry_count"] < state["max_retries"]:
            return "reflect_coverage"
        return "generate_answer"

    # --- Node 4: Bounded Reflection / Coverage Audit ---
    async def reflect_coverage(state: AgenticRAGState) -> dict:
        t0 = time.perf_counter()
        context_preview = format_context(state["reranked_chunks"])
        user_msg = (
            f"Original Question: {state['question']}\n\n"
            f"Sub-queries already run:\n"
            + "\n".join(f"- {q}" for q in state["all_subqueries"])
            + f"\n\nCurrent Top-{len(state['reranked_chunks'])} Retrieved Chunks:\n"
            + context_preview
        )

        resp = await openai_client.chat.completions.create(
            model=planner_model,
            reasoning_effort="none",
            temperature=0.0,
            response_format=REFLECTION_SCHEMA,
            messages=[
                {"role": "system", "content": REFLECTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        )
        verdict = json.loads(
            resp.choices[0].message.content
            or '{"sufficient": true, "missing_gap": "", "followup_subqueries": []}'
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        already_run = {q.lower() for q in state["all_subqueries"]}
        followups = [
            q.strip()
            for q in verdict.get("followup_subqueries", [])
            if q.strip() and q.strip().lower() not in already_run
        ][:2]

        if not verdict.get("sufficient", True) and followups:
            return {
                "pending_subqueries": followups,
                "all_subqueries": followups,
                "followup_subqueries": followups,
                "retry_count": state["retry_count"] + 1,
                "reflection_triggered": True,
                "plan_reflect_ms": elapsed_ms,
            }

        return {
            "pending_subqueries": [],
            "reflection_triggered": False,
            "plan_reflect_ms": elapsed_ms,
        }

    # --- Conditional Edge 3: Either loop back via Send() OR synthesize ---
    def after_reflection(state: AgenticRAGState) -> list[Send] | str:
        if state["pending_subqueries"]:
            return [
                Send("retrieve_subquery", {"subquery": q})
                for q in state["pending_subqueries"]
            ]
        return "generate_answer"

    # --- Node 5: Final Synthesis (Exact same prompt & generator as L1–L3) ---
    async def generate_answer(state: AgenticRAGState) -> dict:
        chunks = state["reranked_chunks"]
        context_str = (
            format_context(chunks)
            if chunks
            else "No relevant documents were retrieved."
        )
        t0 = time.perf_counter()
        answer, prompt_toks, completion_toks = await _generate_answer(
            openai_client=openai_client,
            model=gen_model,
            question=state["question"],
            context_str=context_str,
        )
        gen_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "answer": answer,
            "retrieved_doc_ids": extract_unique_doc_ids(chunks),
            "cited_doc_ids": extract_citations(answer),
            "generate_ms": gen_ms,
            "prompt_tokens": prompt_toks,
            "completion_tokens": completion_toks,
        }

    # -----------------------------------------------------------------------
    # Assemble & Compile StateGraph
    # -----------------------------------------------------------------------
    builder = StateGraph(AgenticRAGState)
    builder.add_node("plan_subqueries", plan_subqueries, retry_policy=transient_retry)
    builder.add_node("retrieve_subquery", retrieve_subquery, retry_policy=transient_retry)
    builder.add_node("dedup_and_rerank", dedup_and_rerank, retry_policy=transient_retry)
    builder.add_node("reflect_coverage", reflect_coverage, retry_policy=transient_retry)
    builder.add_node("generate_answer", generate_answer, retry_policy=transient_retry)

    builder.add_edge(START, "plan_subqueries")
    builder.add_conditional_edges("plan_subqueries", fan_out_retrieve, ["retrieve_subquery"])
    builder.add_edge("retrieve_subquery", "dedup_and_rerank")
    builder.add_conditional_edges(
        "dedup_and_rerank",
        after_rerank,
        {"reflect_coverage": "reflect_coverage", "generate_answer": "generate_answer"},
    )
    builder.add_conditional_edges(
        "reflect_coverage",
        after_reflection,
        ["retrieve_subquery", "generate_answer"],
    )
    builder.add_edge("generate_answer", END)

    return builder.compile()
