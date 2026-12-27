"""
Level 4 (4A + 4B): Shared LangGraph Agentic RAG Subgraph
(Plan-and-Execute Map-Reduce + Guarded Reflection + Optional Small-to-Big Expansion).

Backward Compatibility:
  - L4A calls `build_agentic_rag_graph(...)` with defaults:
      enable_context_expansion=False, reflection_min_score=0.0
    -> Compiles the exact original L4A graph and L1-L3 prompt/citation behavior.
  - L4B enables:
      enable_context_expansion=True, enc=enc, reflection_min_score=0.40
    -> Adds `expand_context`, skips reflection below 0.40, supports seeded candidates
       from Fast-Path escalation, and switches generation to `[S1]` tags.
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
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)
import tiktoken

from enterprise_search.context_builder import (
    DEFAULT_CONTEXT_TOKEN_BUDGET,
    SYSTEM_PROMPT_L4B,
    AssembledContext,
    expand_and_format_context,
    resolve_source_citations,
)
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
from enterprise_search.reranker import Reranker

from collections.abc import AsyncIterator

# ---------------------------------------------------------------------------
# 1. Typed Graph State Schemas (Backward-Compatible L4A Base + Optional L4B Keys)
# ---------------------------------------------------------------------------
class SubqueryWorkerInput(TypedDict):
    """Private input payload passed to each dynamically fanned-out retrieval worker."""

    subquery: str


class _AgenticRAGStateBase(TypedDict):
    # Static inputs
    question: str
    max_retries: int

    # Planning & reflection tracking
    pending_subqueries: list[str]
    all_subqueries: Annotated[list[str], operator.add]
    retry_count: int
    reflection_triggered: bool
    followup_subqueries: list[str]

    # Map-Reduce reducer: appends chunks from all parallel workers & Pass-2 retries
    raw_candidates: Annotated[list[RetrievedChunk], operator.add]

    # Deduplicated / reranked outputs
    stage1_doc_ids: list[str]
    reranked_chunks: list[RetrievedChunk]

    # Final generation outputs
    answer: str
    retrieved_doc_ids: list[str]
    cited_doc_ids: list[str]

    # Timing & token accumulators
    embed_ms: Annotated[float, operator.add]
    qdrant_ms: Annotated[float, operator.add]
    rerank_ms: Annotated[float, operator.add]
    plan_reflect_ms: Annotated[float, operator.add]
    generate_ms: float
    prompt_tokens: int
    completion_tokens: int


class AgenticRAGState(_AgenticRAGStateBase, total=False):
    """Extends base state with optional L4B keys so L4A's initial_state stays valid."""

    # Set True when escalated from Fast Path (original query already retrieved & seeded)
    skip_original_anchor: bool
    reflection_skipped_low_score: bool
    assembled_context: AssembledContext | None
    invalid_citation_tags: int
    expand_ms: float


# ---------------------------------------------------------------------------
# 2. Strict JSON Schemas & Shared L4B Generation Helper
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


@retry(
    retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIConnectionError)),
    wait=wait_exponential_jitter(initial=1.0, max=20.0),
    stop=stop_after_attempt(5),
    reraise=True,
)
async def generate_answer_l4b(
    openai_client: AsyncOpenAI,
    model: str,
    question: str,
    context_str: str,
) -> tuple[str, int, int]:
    """Shared generator for L4B (used by BOTH Fast Path and LangGraph Path)."""
    user_prompt = (
        f"Context:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        f"Answer (with inline [S1], [S2] source citations):"
    )
    kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_L4B},
            {"role": "user", "content": user_prompt},
        ],
        "reasoning_effort": "low"
    }


    resp = await openai_client.chat.completions.create(**kwargs)
    raw_answer = (resp.choices[0].message.content or "").strip()
    prompt_toks = resp.usage.prompt_tokens if resp.usage else 0
    completion_toks = resp.usage.completion_tokens if resp.usage else 0
    return raw_answer, prompt_toks, completion_toks


async def generate_answer_l4b_stream(
    openai_client: AsyncOpenAI,
    model: str,
    question: str,
    context_str: str,
) -> AsyncIterator[tuple[str | None, int, int]]:
    """Stream answer deltas from `gpt-6-luna` for SSE endpoints.

    Yields `(delta_text, prompt_tokens, completion_tokens)`:
      - Token chunks yield `(delta, 0, 0)`.
      - The final usage chunk (`stream_options={"include_usage": True}`) has an empty
        `choices` list and yields `(None, prompt_tokens, completion_tokens)`.
    """
    user_prompt = (
        f"Context:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        f"Answer (with inline [S1], [S2] source citations):"
    )
    stream = await openai_client.chat.completions.create(
        model=model,
        reasoning_effort="low",
        stream=True,
        stream_options={"include_usage": True},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_L4B},
            {"role": "user", "content": user_prompt},
        ],
    )
    async for chunk in stream:
        # Guard against the final usage-only chunk where `chunk.choices == []`.
        if chunk.choices:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta, 0, 0
        if chunk.usage:
            yield (
                None,
                int(chunk.usage.prompt_tokens or 0),
                int(chunk.usage.completion_tokens or 0),
            )


# ---------------------------------------------------------------------------
# 3. Single Shared Graph Factory (Configurable for L4A and L4B)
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
    # --- Optional L4B Upgrades (defaults preserve exact L4A behavior) ---
    enable_context_expansion: bool = False,
    enc: tiktoken.Encoding | None = None,
    max_context_tokens: int = DEFAULT_CONTEXT_TOKEN_BUDGET,
    reflection_min_score: float = 0.0,
    stop_after_expand: bool = False,
):
    """Compile and return the LangGraph Agentic RAG workflow."""
    if enable_context_expansion and enc is None:
        raise ValueError("`enc` (tiktoken.Encoding) is required when enable_context_expansion=True.")
    if stop_after_expand and not enable_context_expansion:
        raise ValueError("`stop_after_expand=True` requires `enable_context_expansion=True`.")
    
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

        # When escalated from Fast Path (`skip_original_anchor=True`), the original
        # query's Hybrid@50 candidates are already seeded in `raw_candidates`, so we
        # skip re-running the original text and fan out ONLY new decomposed queries.
        already_lower = {q.lower() for q in state["all_subqueries"]}
        seeds = (
            planned
            if state.get("skip_original_anchor", False)
            else [state["question"], *planned]
        )
        merged_queries: list[str] = []
        for q in seeds:
            key = q.lower()
            if key not in already_lower:
                already_lower.add(key)
                merged_queries.append(q)

        # Fallback guard so Send() fan-out is never empty
        if not merged_queries:
            merged_queries = [state["question"]]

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

    # --- Node 2: Parallel Hybrid Retrieval Worker ---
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
        return {"raw_candidates": chunks, "embed_ms": e_ms, "qdrant_ms": q_ms}

    # --- Node 3: Reduce — Deduplicate Pooled Chunks & Rerank ---
    async def dedup_and_rerank(state: AgenticRAGState) -> dict:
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

    # Post-retrieval destination depends on whether L4B expansion is enabled
    post_retrieval_node = "expand_context" if enable_context_expansion else "generate_answer"

    # --- Conditional Edge 2: Guarded Reflection Check ---
    def after_rerank(state: AgenticRAGState) -> str:
        if state["retry_count"] >= state["max_retries"]:
            return post_retrieval_node

        # L4B guard: skip reflection if top-1 score is below `reflection_min_score`
        # (disabled in L4A where `reflection_min_score == 0.0`).
        if reflection_min_score > 0.0:
            top1_score = state["reranked_chunks"][0].score if state["reranked_chunks"] else 0.0
            if top1_score < reflection_min_score:
                return "skip_reflection_low_score"

        return "reflect_coverage"

    async def skip_reflection_low_score(state: AgenticRAGState) -> dict:
        """Marker node so low-score skips are explicitly visible in Arize Phoenix traces."""
        return {"reflection_skipped_low_score": True}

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

    # --- Conditional Edge 3: Loop back via Send() OR proceed to expansion/generation ---
    def after_reflection(state: AgenticRAGState) -> list[Send] | str:
        if state["pending_subqueries"]:
            return [
                Send("retrieve_subquery", {"subquery": q})
                for q in state["pending_subqueries"]
            ]
        return post_retrieval_node

    # --- Optional Node 5 (L4B): Small-to-Big Context Reconstruction ---
    async def expand_context(state: AgenticRAGState) -> dict:
        assert enc is not None
        assembled = await expand_and_format_context(
            reranked_chunks=state["reranked_chunks"],
            qdrant=qdrant,
            enc=enc,
            tracer=tracer,
            max_context_tokens=max_context_tokens,
        )
        return {
            "assembled_context": assembled,
            "expand_ms": assembled.expand_ms,
        }

    # --- Final Node: Synthesis (L4B `[S1]` tags if expansion enabled, else L4A behavior) ---
    async def generate_answer(state: AgenticRAGState) -> dict:
        if enable_context_expansion:
            assembled = state["assembled_context"]
            assert assembled is not None
            t0 = time.perf_counter()
            raw_answer, prompt_toks, completion_toks = await generate_answer_l4b(
                openai_client=openai_client,
                model=gen_model,
                question=state["question"],
                context_str=assembled.formatted_context,
            )
            gen_ms = (time.perf_counter() - t0) * 1000.0
            resolved_answer, cited_doc_ids, invalid_tags = resolve_source_citations(
                raw_answer=raw_answer,
                source_tag_to_doc_id=assembled.source_tag_to_doc_id,
            )
            return {
                "answer": resolved_answer,
                "retrieved_doc_ids": assembled.retrieved_doc_ids,
                "cited_doc_ids": cited_doc_ids,
                "invalid_citation_tags": invalid_tags,
                "generate_ms": gen_ms,
                "prompt_tokens": prompt_toks,
                "completion_tokens": completion_toks,
            }

        # L4A default path (untouched behavior)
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
    builder.add_node("skip_reflection_low_score", skip_reflection_low_score)
    builder.add_node("reflect_coverage", reflect_coverage, retry_policy=transient_retry)
    if enable_context_expansion:
        builder.add_node("expand_context", expand_context, retry_policy=transient_retry)
    if not stop_after_expand:
        builder.add_node("generate_answer", generate_answer, retry_policy=transient_retry)

    builder.add_edge(START, "plan_subqueries")
    builder.add_conditional_edges("plan_subqueries", fan_out_retrieve, ["retrieve_subquery"])
    builder.add_edge("retrieve_subquery", "dedup_and_rerank")
    builder.add_conditional_edges(
        "dedup_and_rerank",
        after_rerank,
        {
            "reflect_coverage": "reflect_coverage",
            "skip_reflection_low_score": "skip_reflection_low_score",
            post_retrieval_node: post_retrieval_node,
        },
    )
    builder.add_edge("skip_reflection_low_score", post_retrieval_node)
    builder.add_conditional_edges(
        "reflect_coverage",
        after_reflection,
        ["retrieve_subquery", post_retrieval_node],
    )
    if stop_after_expand:
        builder.add_edge("expand_context", END)
    else:
        if enable_context_expansion:
            builder.add_edge("expand_context", "generate_answer")
        builder.add_edge("generate_answer", END)

    return builder.compile()
