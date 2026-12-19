"""
Level 4: Tiered Adaptive RAG Orchestrator.

  Query -> DecisionsQueryRouter (`gpt-6-luna` Decisions API, predicate)
            ├─ simple  -> Existing Level 3 DAG (`answer_question_l3`)
            └─ complex -> LangGraph Plan-and-Execute Map-Reduce + 1x Reflection
"""

from dataclasses import dataclass
import json
import time

from fastembed import SparseTextEmbedding
from openai import AsyncOpenAI
from opentelemetry import trace
from qdrant_client import AsyncQdrantClient

from enterprise_search.agentic_graph import AgenticRAGState
from enterprise_search.rag_l1 import DEFAULT_GENERATOR_MODEL, RAGResponse
from enterprise_search.rag_l3 import answer_question_l3
from enterprise_search.reranker import Reranker
from enterprise_search.router import DecisionsQueryRouter


@dataclass
class Level4Diagnostics:
    route: str                      # "simple" | "complex"
    router_prob: float
    router_ms: float
    router_refused: bool
    subqueries: list[str]
    reflection_triggered: bool
    followup_subqueries: list[str]
    stage1_doc_ids: list[str]
    rerank_ms: float
    plan_reflect_ms: float


async def answer_question_l4(
    question: str,
    router: DecisionsQueryRouter,
    agentic_graph,
    openai_client: AsyncOpenAI,
    qdrant: AsyncQdrantClient,
    bm25_model: SparseTextEmbedding,
    reranker: Reranker,
    tracer: trace.Tracer,
    fast_prefetch_k: int = 100,
    fast_candidate_k: int = 50,
    fast_top_n: int = 10,
    max_retries: int = 1,
    model: str = DEFAULT_GENERATOR_MODEL,
    metadata: dict | None = None,
) -> tuple[RAGResponse, Level4Diagnostics]:
    """Execute one traced Level 4 Tiered RAG request."""
    t_total_start = time.perf_counter()

    with tracer.start_as_current_span("tiered_rag_l4") as root_span:
        root_span.set_attribute("openinference.span.kind", "CHAIN")
        root_span.set_attribute("input.value", question)
        if metadata:
            root_span.set_attribute("metadata", json.dumps(metadata, ensure_ascii=False))

        # 1. Fast upfront complexity classification via OpenAI Decisions API
        routing = await router.route(question=question, tracer=tracer)
        root_span.set_attribute("tiered_rag.route", routing.route)
        root_span.set_attribute("tiered_rag.router_probability", routing.probability)

        # 2A. SIMPLE PATH: Delegate verbatim to our proven Level 3 pipeline
        if routing.route == "simple":
            rag_res, l3_diag = await answer_question_l3(
                question=question,
                openai_client=openai_client,
                qdrant=qdrant,
                bm25_model=bm25_model,
                reranker=reranker,
                tracer=tracer,
                prefetch_k=fast_prefetch_k,
                candidate_k=fast_candidate_k,
                top_n=fast_top_n,
                model=model,
                metadata=metadata,
            )
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            rag_res.total_ms = total_ms
            root_span.set_attribute("output.value", rag_res.answer)

            diag = Level4Diagnostics(
                route="simple",
                router_prob=routing.probability,
                router_ms=routing.latency_ms,
                router_refused=routing.refused,
                subqueries=[],
                reflection_triggered=False,
                followup_subqueries=[],
                stage1_doc_ids=l3_diag.stage1_doc_ids,
                rerank_ms=l3_diag.rerank_ms,
                plan_reflect_ms=0.0,
            )
            return rag_res, diag

        # 2B. COMPLEX PATH: Invoke LangGraph Plan-and-Execute Map-Reduce + Reflection
        initial_state: AgenticRAGState = {
            "question": question,
            "max_retries": max_retries,
            "pending_subqueries": [],
            "all_subqueries": [],
            "retry_count": 0,
            "reflection_triggered": False,
            "followup_subqueries": [],
            "raw_candidates": [],
            "stage1_doc_ids": [],
            "reranked_chunks": [],
            "answer": "",
            "retrieved_doc_ids": [],
            "cited_doc_ids": [],
            "embed_ms": 0.0,
            "qdrant_ms": 0.0,
            "rerank_ms": 0.0,
            "plan_reflect_ms": 0.0,
            "generate_ms": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        # Hard recursion_limit acts as a secondary safety circuit breaker on cyclic graphs.
        final_state = await agentic_graph.ainvoke(
            initial_state,
            config={"recursion_limit": 10},
        )

        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        root_span.set_attribute("output.value", final_state["answer"])
        root_span.set_attribute(
            "tiered_rag.reflection_triggered", final_state["reflection_triggered"]
        )

        rag_res = RAGResponse(
            question=question,
            answer=final_state["answer"],
            chunks=final_state["reranked_chunks"],
            retrieved_doc_ids=final_state["retrieved_doc_ids"],
            cited_doc_ids=final_state["cited_doc_ids"],
            embed_ms=final_state["embed_ms"],
            # Group retrieval + rerank + planning/reflection under retrieve_ms for
            # consistent stage comparison against L1–L3 in eval_harness.
            retrieve_ms=(
                final_state["qdrant_ms"]
                + final_state["rerank_ms"]
                + final_state["plan_reflect_ms"]
            ),
            generate_ms=final_state["generate_ms"],
            total_ms=total_ms,
            prompt_tokens=final_state["prompt_tokens"],
            completion_tokens=final_state["completion_tokens"],
        )
        diag = Level4Diagnostics(
            route="complex",
            router_prob=routing.probability,
            router_ms=routing.latency_ms,
            router_refused=routing.refused,
            subqueries=final_state["all_subqueries"],
            reflection_triggered=final_state["reflection_triggered"],
            followup_subqueries=final_state["followup_subqueries"],
            stage1_doc_ids=final_state["stage1_doc_ids"],
            rerank_ms=final_state["rerank_ms"],
            plan_reflect_ms=final_state["plan_reflect_ms"],
        )
        return rag_res, diag
