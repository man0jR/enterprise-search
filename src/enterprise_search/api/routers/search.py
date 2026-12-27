"""Search endpoints: blocking JSON (`POST /v1/query`) and live SSE (`POST /v1/query/stream`)."""

import asyncio
from collections.abc import AsyncIterator, Callable
import json
import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from enterprise_search.api.container import AppContainer
from enterprise_search.api.dependencies import (
    acquire_concurrency_slot,
    concurrency_slot,
    get_container,
    get_query_runner,
    get_request_id,
    get_stream_runner,
)
from enterprise_search.api.schemas import (
    LatencyBreakdown,
    QueryRequest,
    QueryResponse,
    SourceCitation,
)
from enterprise_search.rag_l4b import serialize_sources

logger = logging.getLogger("enterprise_search.api.search")
router = APIRouter(prefix="/v1", tags=["search"])


def format_sse(event: str, data: dict) -> str:
    """Serialize one Server-Sent Events frame (`event:` + single-line JSON `data:`)."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post(
    "/query",
    response_model=QueryResponse,
    dependencies=[Depends(concurrency_slot)],
)
async def query_endpoint(
    payload: QueryRequest,
    container: AppContainer = Depends(get_container),
    req_id: str = Depends(get_request_id),
    query_fn: Callable = Depends(get_query_runner),
) -> QueryResponse:
    """Execute Level 4B Tiered RAG and return structured answer, citations, and telemetry."""
    try:
        rag_res, diag = await asyncio.wait_for(
            query_fn(
                question=payload.question,
                router=container.router,
                agentic_graph=container.agentic_graph,
                openai_client=container.openai_client,
                qdrant=container.qdrant,
                bm25_model=container.bm25_model,
                reranker=container.reranker,
                enc=container.enc,
                tracer=container.tracer,
                fast_top_n=container.settings.top_n,
                escalation_threshold=container.settings.escalation_threshold,
                max_context_tokens=container.settings.context_token_budget,
                max_retries=container.settings.max_retries,
                model=container.settings.generator_model,
                metadata={"request_id": req_id, "endpoint": "/v1/query"},
            ),
            timeout=container.settings.request_timeout_s,
        )
    except TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail=f"Query timed out after {container.settings.request_timeout_s:.0f}s.",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("request_id=%s query failed: %s", req_id, exc)
        raise HTTPException(
            status_code=502,
            detail="Upstream search or generation dependency failed.",
        ) from exc

    all_sources = [SourceCitation(**s) for s in serialize_sources(diag.assembled_documents)]
    cited_set = set(rag_res.cited_doc_ids)
    verified_citations = [s for s in all_sources if s.doc_id in cited_set]

    return QueryResponse(
        request_id=req_id,
        question=payload.question,
        answer=rag_res.answer,
        route=diag.route,
        router_probability=round(diag.router_prob, 4),
        subqueries=diag.subqueries,
        reflection_triggered=diag.reflection_triggered,
        citations=verified_citations,
        sources_considered=all_sources,
        context_tokens=diag.context_tokens,
        prompt_tokens=rag_res.prompt_tokens,
        completion_tokens=rag_res.completion_tokens,
        latency_ms=LatencyBreakdown(
            router=round(diag.router_ms, 1),
            embed=round(rag_res.embed_ms, 1),
            retrieve_total=round(rag_res.retrieve_ms, 1),
            rerank=round(diag.rerank_ms, 1),
            expand=round(diag.expand_ms, 1),
            generate=round(rag_res.generate_ms, 1),
            total=round(rag_res.total_ms, 1),
        ),
    )


@router.post("/query/stream")
async def query_stream_endpoint(
    payload: QueryRequest,
    container: AppContainer = Depends(get_container),
    req_id: str = Depends(get_request_id),
    stream_fn: Callable = Depends(get_stream_runner),
) -> StreamingResponse:
    """Stream real-time stage updates, source metadata, live `[S1]` tokens, and final citations."""
    # Acquire BEFORE flushing HTTP 200 SSE headers so overload returns HTTP 503 + Retry-After.
    # Released in `event_generator`'s `finally:` block (not a `yield` dependency).
    await acquire_concurrency_slot(container)

    async def event_generator() -> AsyncIterator[str]:
        try:
            async with asyncio.timeout(container.settings.request_timeout_s):
                async for item in stream_fn(
                    question=payload.question,
                    router=container.router,
                    retrieval_graph=container.retrieval_graph,
                    openai_client=container.openai_client,
                    qdrant=container.qdrant,
                    bm25_model=container.bm25_model,
                    reranker=container.reranker,
                    enc=container.enc,
                    tracer=container.tracer,
                    fast_top_n=container.settings.top_n,
                    escalation_threshold=container.settings.escalation_threshold,
                    max_context_tokens=container.settings.context_token_budget,
                    max_retries=container.settings.max_retries,
                    model=container.settings.generator_model,
                    metadata={"request_id": req_id, "endpoint": "/v1/query/stream"},
                ):
                    data = dict(item["data"])
                    if item["event"] == "done":
                        data["request_id"] = req_id
                    yield format_sse(item["event"], data)
        except TimeoutError:
            yield format_sse(
                "error",
                {
                    "request_id": req_id,
                    "code": "gateway_timeout",
                    "message": f"Stream timed out after {container.settings.request_timeout_s:.0f}s.",
                },
            )
        except asyncio.CancelledError:
            logger.info("request_id=%s SSE client disconnected early.", req_id)
            raise
        except Exception as exc:
            logger.exception("request_id=%s SSE stream failed: %s", req_id, exc)
            yield format_sse(
                "error",
                {
                    "request_id": req_id,
                    "code": "upstream_error",
                    "message": "Upstream search or generation dependency failed.",
                },
            )
        finally:
            container.semaphore.release()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
