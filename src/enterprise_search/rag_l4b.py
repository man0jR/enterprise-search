"""
Level 4B: Tiered Adaptive RAG Orchestrator (Reuses shared `agentic_graph.py`).

Responsibilities of this module ONLY:
  1. Call `DecisionsQueryRouter`
  2. On `simple`: run Fast-Path Hybrid@50 + Rerank@10
     - If `top1_score >= escalation_threshold`: expand full docs + generate with `[S1]` tags
     - Else: escalate into the shared `agentic_graph`, seeding Stage-1 candidates
  3. On `complex`: invoke the shared `agentic_graph` directly
"""
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
import json
import time

from fastembed import SparseTextEmbedding
from openai import AsyncOpenAI
from opentelemetry import trace
from qdrant_client import AsyncQdrantClient, models
import tiktoken

from enterprise_search.agentic_graph import AgenticRAGState, generate_answer_l4b, generate_answer_l4b_stream
from enterprise_search.context_builder import (
    DEFAULT_CONTEXT_TOKEN_BUDGET,
    AssembledContext,
    AssembledDocument,
    expand_and_format_context,
    resolve_source_citations,
)
from enterprise_search.observability import record_retrieved_documents
from enterprise_search.rag_l1 import (
    DEFAULT_GENERATOR_MODEL,
    RAGResponse,
    RetrievedChunk,
    _embed_query,
    extract_unique_doc_ids,
)
from enterprise_search.rag_l2 import COLLECTION_NAME
from enterprise_search.reranker import Reranker
from enterprise_search.router import DecisionsQueryRouter


@dataclass
class Level4BDiagnostics:
    route: str                          # "simple" | "complex" | "escalated"
    initial_router_route: str           # "simple" | "complex"
    router_prob: float
    router_ms: float
    fast_top1_score: float | None       # Populated when initial route was "simple"
    subqueries: list[str]
    reflection_triggered: bool
    reflection_skipped_low_score: bool
    followup_subqueries: list[str]
    stage1_doc_ids: list[str]
    rerank_ms: float
    plan_reflect_ms: float
    expand_ms: float
    context_tokens: int
    full_doc_count: int
    fallback_chunk_doc_count: int
    invalid_citation_tags: int
    assembled_documents: list[AssembledDocument] = field(default_factory=list)


async def _fast_retrieve_and_rerank(
    question: str,
    openai_client: AsyncOpenAI,
    qdrant: AsyncQdrantClient,
    bm25_model: SparseTextEmbedding,
    reranker: Reranker,
    tracer: trace.Tracer,
    prefetch_k: int,
    candidate_k: int,
    top_n: int,
) -> tuple[list[RetrievedChunk], list[RetrievedChunk], float, float, float]:
    """Run Fast-Path Hybrid@50 + Rerank@10 and return BOTH Stage-1 and Stage-2 chunks."""
    t0 = time.perf_counter()
    query_dense = await _embed_query(openai_client, question)
    query_sparse_emb = next(bm25_model.query_embed(question))
    query_sparse = models.SparseVector(
        indices=query_sparse_emb.indices.tolist(),
        values=query_sparse_emb.values.tolist(),
    )
    embed_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    with tracer.start_as_current_span("fast_qdrant_hybrid") as ret_span:
        ret_span.set_attribute("input.value", question)
        result = await qdrant.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(query=query_dense, using="dense", limit=prefetch_k),
                models.Prefetch(query=query_sparse, using="sparse", limit=prefetch_k),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=candidate_k,
            with_payload=True,
        )
        candidates: list[RetrievedChunk] = []
        for pt in result.points:
            payload = pt.payload or {}
            candidates.append(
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
                for c in candidates[:15]
            ],
        )
    qdrant_ms = (time.perf_counter() - t1) * 1000.0

    t_rr = time.perf_counter()
    reranked: list[RetrievedChunk] = []
    if candidates:
        with tracer.start_as_current_span("fast_rerank_candidates") as rr_span:
            rr_span.set_attribute("openinference.span.kind", "RERANKER")
            rr_span.set_attribute("reranker.model_name", reranker.model_name)
            rr_span.set_attribute("reranker.query", question)
            rr_span.set_attribute("reranker.top_k", top_n)

            hits = await reranker.rerank(
                query=question,
                documents=[c.text for c in candidates],
                top_n=min(top_n, len(candidates)),
            )
            for idx, hit in enumerate(hits):
                orig = candidates[hit.index]
                ch = RetrievedChunk(
                    point_id=orig.point_id,
                    doc_id=orig.doc_id,
                    source_type=orig.source_type,
                    title=orig.title,
                    chunk_index=orig.chunk_index,
                    total_chunks=orig.total_chunks,
                    score=hit.score,
                    text=orig.text,
                )
                reranked.append(ch)
                prefix = f"reranker.output_documents.{idx}.document"
                rr_span.set_attribute(f"{prefix}.id", ch.doc_id)
                rr_span.set_attribute(f"{prefix}.score", float(ch.score))
                rr_span.set_attribute(f"{prefix}.content", ch.text)
    rerank_ms = (time.perf_counter() - t_rr) * 1000.0

    return candidates, reranked, embed_ms, qdrant_ms, rerank_ms


async def answer_question_l4b(
    question: str,
    router: DecisionsQueryRouter,
    agentic_graph,
    openai_client: AsyncOpenAI,
    qdrant: AsyncQdrantClient,
    bm25_model: SparseTextEmbedding,
    reranker: Reranker,
    enc: tiktoken.Encoding,
    tracer: trace.Tracer,
    fast_prefetch_k: int = 100,
    fast_candidate_k: int = 50,
    fast_top_n: int = 10,
    escalation_threshold: float = 0.80,
    max_context_tokens: int = DEFAULT_CONTEXT_TOKEN_BUDGET,
    max_retries: int = 1,
    model: str = DEFAULT_GENERATOR_MODEL,
    metadata: dict | None = None,
) -> tuple[RAGResponse, Level4BDiagnostics]:
    """Execute one traced Level 4B request (Router -> Fast / Escalated / Complex)."""
    t_total_start = time.perf_counter()

    with tracer.start_as_current_span("tiered_rag_l4b") as root_span:
        root_span.set_attribute("openinference.span.kind", "CHAIN")
        root_span.set_attribute("input.value", question)
        if metadata:
            root_span.set_attribute("metadata", json.dumps(metadata, ensure_ascii=False))

        routing = await router.route(question=question, tracer=tracer)
        root_span.set_attribute("tiered_rag.initial_route", routing.route)
        root_span.set_attribute("tiered_rag.router_probability", routing.probability)

        fast_top1: float | None = None
        seed_candidates: list[RetrievedChunk] = []
        prior_embed_ms = 0.0
        prior_qdrant_ms = 0.0
        prior_rerank_ms = 0.0
        final_route = routing.route

        # --- PATH A: Initial route is `simple` -> Fast Retrieval + Confidence Gate ---
        if routing.route == "simple":
            candidates, reranked, e_ms, q_ms, rr_ms = await _fast_retrieve_and_rerank(
                question=question,
                openai_client=openai_client,
                qdrant=qdrant,
                bm25_model=bm25_model,
                reranker=reranker,
                tracer=tracer,
                prefetch_k=fast_prefetch_k,
                candidate_k=fast_candidate_k,
                top_n=fast_top_n,
            )
            fast_top1 = reranked[0].score if reranked else 0.0
            root_span.set_attribute("tiered_rag.fast_top1_score", fast_top1)

            if fast_top1 >= escalation_threshold:
                assembled = await expand_and_format_context(
                    reranked_chunks=reranked,
                    qdrant=qdrant,
                    enc=enc,
                    tracer=tracer,
                    max_context_tokens=max_context_tokens,
                )
                t_gen = time.perf_counter()
                raw_answer, prompt_toks, comp_toks = await generate_answer_l4b(
                    openai_client=openai_client,
                    model=model,
                    question=question,
                    context_str=assembled.formatted_context,
                )
                gen_ms = (time.perf_counter() - t_gen) * 1000.0
                resolved_answer, cited_ids, invalid_tags = resolve_source_citations(
                    raw_answer=raw_answer,
                    source_tag_to_doc_id=assembled.source_tag_to_doc_id,
                )
                total_ms = (time.perf_counter() - t_total_start) * 1000.0
                root_span.set_attribute("tiered_rag.final_route", "simple")
                root_span.set_attribute("output.value", resolved_answer)

                rag_res = RAGResponse(
                    question=question,
                    answer=resolved_answer,
                    chunks=reranked,
                    retrieved_doc_ids=assembled.retrieved_doc_ids,
                    cited_doc_ids=cited_ids,
                    embed_ms=e_ms,
                    retrieve_ms=q_ms + rr_ms + assembled.expand_ms,
                    generate_ms=gen_ms,
                    total_ms=total_ms,
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                )
                diag = Level4BDiagnostics(
                    route="simple",
                    initial_router_route="simple",
                    router_prob=routing.probability,
                    router_ms=routing.latency_ms,
                    fast_top1_score=fast_top1,
                    subqueries=[],
                    reflection_triggered=False,
                    reflection_skipped_low_score=False,
                    followup_subqueries=[],
                    stage1_doc_ids=extract_unique_doc_ids(candidates),
                    rerank_ms=rr_ms,
                    plan_reflect_ms=0.0,
                    expand_ms=assembled.expand_ms,
                    context_tokens=assembled.total_tokens,
                    full_doc_count=assembled.full_doc_count,
                    fallback_chunk_doc_count=assembled.fallback_chunk_doc_count,
                    invalid_citation_tags=invalid_tags,
                    assembled_documents=assembled.documents,
                )
                return rag_res, diag

            # Escalate to shared LangGraph, seeding already-retrieved Stage-1 candidates
            final_route = "escalated"
            seed_candidates = candidates
            prior_embed_ms = e_ms
            prior_qdrant_ms = q_ms
            prior_rerank_ms = rr_ms

        # --- PATH B: Complex or Escalated -> Invoke Shared `agentic_graph` ---
        initial_state: AgenticRAGState = {
            "question": question,
            "max_retries": max_retries,
            "skip_original_anchor": final_route == "escalated",
            "pending_subqueries": [],
            "all_subqueries": [question] if final_route == "escalated" else [],
            "retry_count": 0,
            "reflection_triggered": False,
            "reflection_skipped_low_score": False,
            "followup_subqueries": [],
            "raw_candidates": seed_candidates,
            "stage1_doc_ids": [],
            "reranked_chunks": [],
            "assembled_context": None,
            "answer": "",
            "retrieved_doc_ids": [],
            "cited_doc_ids": [],
            "invalid_citation_tags": 0,
            "embed_ms": prior_embed_ms,
            "qdrant_ms": prior_qdrant_ms,
            "rerank_ms": prior_rerank_ms,
            "plan_reflect_ms": 0.0,
            "expand_ms": 0.0,
            "generate_ms": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        final_state = await agentic_graph.ainvoke(
            initial_state,
            config={"recursion_limit": 10},
        )

        assembled = final_state["assembled_context"]
        assert assembled is not None
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        root_span.set_attribute("tiered_rag.final_route", final_route)
        root_span.set_attribute(
            "tiered_rag.reflection_triggered", final_state["reflection_triggered"]
        )
        root_span.set_attribute(
            "tiered_rag.reflection_skipped_low_score",
            final_state.get("reflection_skipped_low_score", False),
        )
        root_span.set_attribute("output.value", final_state["answer"])

        rag_res = RAGResponse(
            question=question,
            answer=final_state["answer"],
            chunks=final_state["reranked_chunks"],
            retrieved_doc_ids=final_state["retrieved_doc_ids"],
            cited_doc_ids=final_state["cited_doc_ids"],
            embed_ms=final_state["embed_ms"],
            retrieve_ms=(
                final_state["qdrant_ms"]
                + final_state["rerank_ms"]
                + final_state["plan_reflect_ms"]
                + final_state.get("expand_ms", 0.0)
            ),
            generate_ms=final_state["generate_ms"],
            total_ms=total_ms,
            prompt_tokens=final_state["prompt_tokens"],
            completion_tokens=final_state["completion_tokens"],
        )
        diag = Level4BDiagnostics(
            route=final_route,
            initial_router_route=routing.route,
            router_prob=routing.probability,
            router_ms=routing.latency_ms,
            fast_top1_score=fast_top1,
            subqueries=final_state["all_subqueries"],
            reflection_triggered=final_state["reflection_triggered"],
            reflection_skipped_low_score=final_state.get("reflection_skipped_low_score", False),
            followup_subqueries=final_state["followup_subqueries"],
            stage1_doc_ids=final_state["stage1_doc_ids"],
            rerank_ms=final_state["rerank_ms"],
            plan_reflect_ms=final_state["plan_reflect_ms"],
            expand_ms=final_state.get("expand_ms", 0.0),
            context_tokens=assembled.total_tokens,
            full_doc_count=assembled.full_doc_count,
            fallback_chunk_doc_count=assembled.fallback_chunk_doc_count,
            invalid_citation_tags=final_state.get("invalid_citation_tags", 0),
            assembled_documents=assembled.documents,
        )
        return rag_res, diag

def serialize_sources(documents: list[AssembledDocument]) -> list[dict]:
    """Convert assembled context documents into clean JSON-safe source metadata."""
    return [
        {
            "source_id": d.source_tag,
            "doc_id": d.doc_id,
            "title": d.title,
            "source_type": d.source_type,
            "score": round(d.top_score, 4),
            "mode": d.mode,
            "included_chunks": d.included_chunks,
            "total_chunks": d.total_chunks,
        }
        for d in documents
    ]


async def stream_question_l4b(
    question: str,
    router: DecisionsQueryRouter,
    retrieval_graph,
    openai_client: AsyncOpenAI,
    qdrant: AsyncQdrantClient,
    bm25_model: SparseTextEmbedding,
    reranker: Reranker,
    enc: tiktoken.Encoding,
    tracer: trace.Tracer,
    fast_prefetch_k: int = 100,
    fast_candidate_k: int = 50,
    fast_top_n: int = 10,
    escalation_threshold: float = 0.80,
    max_context_tokens: int = DEFAULT_CONTEXT_TOKEN_BUDGET,
    max_retries: int = 1,
    model: str = DEFAULT_GENERATOR_MODEL,
    metadata: dict | None = None,
) -> AsyncIterator[dict]:
    """Execute Level 4B end-to-end while yielding typed progress, source, and token events.

    Event sequence (Option A — live `[S1]` token streaming):
      1. `{"event": "status",  "data": {"stage": "routing", ...}}`
      2. `{"event": "status",  "data": {"stage": "routed" | "retrieving" | <node>, ...}}`
      3. `{"event": "sources", "data": {"sources": [...]}}`  <-- emitted right before tokens!
      4. `{"event": "token",   "data": {"delta": "..."}}`    <-- live OpenAI stream deltas
      5. `{"event": "done",    "data": {...}}`               <-- verified citations + latency
    """
    t_total_start = time.perf_counter()

    with tracer.start_as_current_span("tiered_rag_l4b_stream") as root_span:
        root_span.set_attribute("openinference.span.kind", "CHAIN")
        root_span.set_attribute("input.value", question)
        if metadata:
            root_span.set_attribute("metadata", json.dumps(metadata, ensure_ascii=False))

        # 1. Upfront Decisions API Routing
        yield {"event": "status", "data": {"stage": "routing", "message": "Classifying query complexity..."}}
        routing = await router.route(question=question, tracer=tracer)
        root_span.set_attribute("tiered_rag.initial_route", routing.route)
        root_span.set_attribute("tiered_rag.router_probability", routing.probability)
        yield {
            "event": "status",
            "data": {
                "stage": "routed",
                "route": routing.route,
                "probability": round(routing.probability, 4),
            },
        }

        final_route = routing.route
        fast_top1: float | None = None
        seed_candidates: list[RetrievedChunk] = []
        assembled: AssembledContext | None = None
        subqueries: list[str] = []
        reflection_triggered = False

        embed_ms = 0.0
        qdrant_ms = 0.0
        rerank_ms = 0.0
        plan_reflect_ms = 0.0
        expand_ms = 0.0

        # 2A. Fast Path (with Low-Confidence Escalation Gate)
        if routing.route == "simple":
            yield {"event": "status", "data": {"stage": "retrieving", "message": "Searching enterprise index..."}}
            candidates, reranked, e_ms, q_ms, rr_ms = await _fast_retrieve_and_rerank(
                question=question,
                openai_client=openai_client,
                qdrant=qdrant,
                bm25_model=bm25_model,
                reranker=reranker,
                tracer=tracer,
                prefetch_k=fast_prefetch_k,
                candidate_k=fast_candidate_k,
                top_n=fast_top_n,
            )
            embed_ms, qdrant_ms, rerank_ms = e_ms, q_ms, rr_ms
            fast_top1 = reranked[0].score if reranked else 0.0
            root_span.set_attribute("tiered_rag.fast_top1_score", fast_top1)

            if fast_top1 >= escalation_threshold:
                yield {"event": "status", "data": {"stage": "expanding_context", "message": "Reconstructing full source documents..."}}
                assembled = await expand_and_format_context(
                    reranked_chunks=reranked,
                    qdrant=qdrant,
                    enc=enc,
                    tracer=tracer,
                    max_context_tokens=max_context_tokens,
                )
                expand_ms = assembled.expand_ms
            else:
                final_route = "escalated"
                seed_candidates = candidates
                yield {
                    "event": "status",
                    "data": {
                        "stage": "escalated",
                        "message": "Low initial confidence — escalating to multi-step retrieval...",
                        "fast_top1_score": round(fast_top1, 4),
                    },
                }

        # 2B. Complex or Escalated Path (Stream LangGraph Node Updates via `stop_after_expand` graph)
        if assembled is None:
            initial_state: AgenticRAGState = {
                "question": question,
                "max_retries": max_retries,
                "skip_original_anchor": final_route == "escalated",
                "pending_subqueries": [],
                "all_subqueries": [question] if final_route == "escalated" else [],
                "retry_count": 0,
                "reflection_triggered": False,
                "reflection_skipped_low_score": False,
                "followup_subqueries": [],
                "raw_candidates": seed_candidates,
                "stage1_doc_ids": [],
                "reranked_chunks": [],
                "assembled_context": None,
                "answer": "",
                "retrieved_doc_ids": [],
                "cited_doc_ids": [],
                "invalid_citation_tags": 0,
                "embed_ms": embed_ms,
                "qdrant_ms": qdrant_ms,
                "rerank_ms": rerank_ms,
                "plan_reflect_ms": 0.0,
                "expand_ms": 0.0,
                "generate_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }

            final_state = initial_state
            # `stream_mode=["updates", "values"]` gives us real-time node progress events
            # (`updates`) AND the reducer-merged state (`values`) with zero manual reducer glue.
            async for mode, payload in retrieval_graph.astream(
                initial_state,
                stream_mode=["updates", "values"],
                config={"recursion_limit": 25},
            ):
                if mode == "values":
                    final_state = payload
                elif mode == "updates":
                    for node_name, node_out in payload.items():
                        status_data: dict = {"stage": node_name}
                        if node_name == "plan_subqueries":
                            status_data["subqueries"] = node_out.get("pending_subqueries", [])
                        elif node_name == "reflect_coverage":
                            status_data["reflection_triggered"] = bool(
                                node_out.get("reflection_triggered", False)
                            )
                            if node_out.get("followup_subqueries"):
                                status_data["followup_subqueries"] = node_out["followup_subqueries"]
                        yield {"event": "status", "data": status_data}

            assembled = final_state["assembled_context"]
            assert assembled is not None
            subqueries = final_state["all_subqueries"]
            reflection_triggered = final_state["reflection_triggered"]
            embed_ms = final_state["embed_ms"]
            qdrant_ms = final_state["qdrant_ms"]
            rerank_ms = final_state["rerank_ms"]
            plan_reflect_ms = final_state["plan_reflect_ms"]
            expand_ms = final_state.get("expand_ms", 0.0)

        # 3. Emit `sources` map BEFORE token streaming starts so UIs can render live `[S1]` badges
        sources_payload = serialize_sources(assembled.documents)
        yield {
            "event": "sources",
            "data": {
                "sources": sources_payload,
                "context_tokens": assembled.total_tokens,
            },
        }

        # 4. Stream Live Tokens from `gpt-6-luna`
        yield {"event": "status", "data": {"stage": "generating", "message": "Synthesizing answer..."}}
        t_gen = time.perf_counter()
        raw_parts: list[str] = []
        prompt_toks = 0
        completion_toks = 0

        async for delta, p_tok, c_tok in generate_answer_l4b_stream(
            openai_client=openai_client,
            model=model,
            question=question,
            context_str=assembled.formatted_context,
        ):
            if delta is not None:
                raw_parts.append(delta)
                yield {"event": "token", "data": {"delta": delta}}
            else:
                prompt_toks = p_tok
                completion_toks = c_tok

        gen_ms = (time.perf_counter() - t_gen) * 1000.0
        raw_answer = "".join(raw_parts).strip()

        # 5. Deterministic Citation Verification + Final `done` Payload
        resolved_answer, cited_doc_ids, invalid_tags = resolve_source_citations(
            raw_answer=raw_answer,
            source_tag_to_doc_id=assembled.source_tag_to_doc_id,
        )
        cited_set = set(cited_doc_ids)
        verified_citations = [s for s in sources_payload if s["doc_id"] in cited_set]
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        root_span.set_attribute("tiered_rag.final_route", final_route)
        root_span.set_attribute("output.value", resolved_answer)

        yield {
            "event": "done",
            "data": {
                "answer": raw_answer,
                "resolved_answer": resolved_answer,
                "route": final_route,
                "router_probability": round(routing.probability, 4),
                "subqueries": subqueries,
                "reflection_triggered": reflection_triggered,
                "citations": verified_citations,
                "invalid_citation_tags_stripped": invalid_tags,
                "context_tokens": assembled.total_tokens,
                "prompt_tokens": prompt_toks,
                "completion_tokens": completion_toks,
                "latency_ms": {
                    "router": round(routing.latency_ms, 1),
                    "embed": round(embed_ms, 1),
                    "qdrant": round(qdrant_ms, 1),
                    "rerank": round(rerank_ms, 1),
                    "plan_reflect": round(plan_reflect_ms, 1),
                    "expand": round(expand_ms, 1),
                    "generate": round(gen_ms, 1),
                    "total": round(total_ms, 1),
                },
            },
        }
