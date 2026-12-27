"""FastAPI endpoint contract tests using modular routers and `app.dependency_overrides`."""

import asyncio
import json

import httpx
from opentelemetry import trace
import pytest
import tiktoken

from enterprise_search.api.app import create_app
from enterprise_search.api.config import APISettings
from enterprise_search.api.container import AppContainer
from enterprise_search.api.dependencies import get_query_runner, get_stream_runner
from enterprise_search.context_builder import AssembledDocument
from enterprise_search.rag_l1 import RAGResponse
from enterprise_search.rag_l4b import Level4BDiagnostics


class _StubQdrant:
    def __init__(self, exists: bool = True, fail: bool = False) -> None:
        self._exists = exists
        self._fail = fail

    async def collection_exists(self, name: str) -> bool:
        if self._fail:
            raise ConnectionError("Qdrant down")
        return self._exists


def _make_test_container(
    qdrant_exists: bool = True,
    qdrant_fail: bool = False,
    max_concurrency: int = 10,
    semaphore_wait_s: float = 0.05,
    request_timeout_s: float = 5.0,
) -> AppContainer:
    settings = APISettings(
        enable_tracing=False,
        max_concurrency=max_concurrency,
        semaphore_wait_s=semaphore_wait_s,
        request_timeout_s=request_timeout_s,
    )
    return AppContainer(
        settings=settings,
        openai_client=None,      # type: ignore[arg-type]
        qdrant=_StubQdrant(exists=qdrant_exists, fail=qdrant_fail),  # type: ignore[arg-type]
        bm25_model=None,         # type: ignore[arg-type]
        reranker=None,           # type: ignore[arg-type]
        router=None,             # type: ignore[arg-type]
        enc=tiktoken.get_encoding("cl100k_base"),
        tracer=trace.get_tracer("test"),
        agentic_graph=None,
        retrieval_graph=None,
        semaphore=asyncio.Semaphore(max_concurrency),
        ready=True,
    )


def _sample_rag_result() -> tuple[RAGResponse, Level4BDiagnostics]:
    doc = AssembledDocument(
        source_tag="S1",
        doc_id="dsid_abc123",
        source_type="confluence",
        title="Access Policy",
        top_score=0.98,
        mode="full",
        included_chunks=2,
        total_chunks=2,
        token_count=320,
        text="Contractor accounts expire after 30 days.",
    )
    rag = RAGResponse(
        question="Default contractor expiration?",
        answer="Contractor access expires after 30 days [dsid_abc123].",
        chunks=[],
        retrieved_doc_ids=["dsid_abc123"],
        cited_doc_ids=["dsid_abc123"],
        embed_ms=120.0,
        retrieve_ms=450.0,
        generate_ms=610.0,
        total_ms=1380.0,
        prompt_tokens=400,
        completion_tokens=25,
    )
    diag = Level4BDiagnostics(
        route="simple",
        initial_router_route="simple",
        router_prob=0.08,
        router_ms=180.0,
        fast_top1_score=0.98,
        subqueries=[],
        reflection_triggered=False,
        reflection_skipped_low_score=False,
        followup_subqueries=[],
        stage1_doc_ids=["dsid_abc123"],
        rerank_ms=300.0,
        plan_reflect_ms=0.0,
        expand_ms=35.0,
        context_tokens=320,
        full_doc_count=1,
        fallback_chunk_doc_count=0,
        invalid_citation_tags=0,
        assembled_documents=[doc],
    )
    return rag, diag


def _parse_sse(raw_body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name, ev_data = "", ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                ev_data = line.split(":", 1)[1].strip()
        events.append((ev_name, json.loads(ev_data)))
    return events


@pytest.mark.asyncio
async def test_health_and_ready_endpoints() -> None:
    app = create_app(container=_make_test_container(qdrant_exists=True))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.get("/health")).status_code == 200
        ready_resp = await client.get("/ready")
        assert ready_resp.status_code == 200
        assert ready_resp.json()["collection"] == "enterprise_l2_hybrid"

    bad_app = create_app(container=_make_test_container(qdrant_fail=True))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=bad_app), base_url="http://test"
    ) as client:
        assert (await client.get("/ready")).status_code == 503


@pytest.mark.asyncio
async def test_query_endpoint_success_and_validation() -> None:
    async def fake_query(**kwargs):
        return _sample_rag_result()

    app = create_app(container=_make_test_container())
    app.dependency_overrides[get_query_runner] = lambda: fake_query

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        bad = await client.post("/v1/query", json={"question": "   "})
        assert bad.status_code == 422

        resp = await client.post(
            "/v1/query",
            json={"question": "What is the default contractor expiration?"},
            headers={"X-Request-ID": "req-test-001"},
        )
        assert resp.status_code == 200
        assert resp.headers["X-Request-ID"] == "req-test-001"
        body = resp.json()
        assert body["request_id"] == "req-test-001"
        assert body["route"] == "simple"
        assert len(body["citations"]) == 1
        assert body["citations"][0]["doc_id"] == "dsid_abc123"


@pytest.mark.asyncio
async def test_query_timeout_returns_504_and_releases_semaphore() -> None:
    async def slow_query(**kwargs):
        await asyncio.sleep(1.0)
        return _sample_rag_result()

    container = _make_test_container(max_concurrency=1, request_timeout_s=0.05)
    app = create_app(container=container)
    app.dependency_overrides[get_query_runner] = lambda: slow_query

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post("/v1/query", json={"question": "Slow query test"})
        assert resp.status_code == 504
        assert container.semaphore._value == 1


@pytest.mark.asyncio
async def test_backpressure_returns_503_with_retry_after() -> None:
    container = _make_test_container(max_concurrency=1, semaphore_wait_s=0.02)
    await container.semaphore.acquire()

    app = create_app(container=container)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post("/v1/query", json={"question": "Overloaded query test"})
        assert resp.status_code == 503
        assert resp.headers.get("Retry-After") == "2"

    container.semaphore.release()


@pytest.mark.asyncio
async def test_sse_stream_event_order_headers_and_slot_release() -> None:
    async def fake_stream(**kwargs):
        yield {"event": "status", "data": {"stage": "routing"}}
        yield {"event": "status", "data": {"stage": "routed", "route": "simple", "probability": 0.05}}
        yield {
            "event": "sources",
            "data": {
                "sources": [{"source_id": "S1", "doc_id": "dsid_abc123", "title": "Access Policy"}],
                "context_tokens": 320,
            },
        }
        yield {"event": "token", "data": {"delta": "Contractor access expires "}}
        yield {"event": "token", "data": {"delta": "after 30 days [S1]."}}
        yield {
            "event": "done",
            "data": {
                "answer": "Contractor access expires after 30 days [S1].",
                "resolved_answer": "Contractor access expires after 30 days [dsid_abc123].",
                "route": "simple",
                "citations": [{"source_id": "S1", "doc_id": "dsid_abc123"}],
                "latency_ms": {"total": 910.0},
            },
        }

    container = _make_test_container(max_concurrency=2)
    app = create_app(container=container)
    app.dependency_overrides[get_stream_runner] = lambda: fake_stream

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/v1/query/stream",
            json={"question": "Default contractor expiration?"},
            headers={"X-Request-ID": "sse-test-99"},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers["X-Accel-Buffering"] == "no"
        assert resp.headers["X-Request-ID"] == "sse-test-99"

        events = _parse_sse(resp.text)
        names = [e[0] for e in events]
        assert names == ["status", "status", "sources", "token", "token", "done"]
        assert names.index("sources") < names.index("token")
        assert events[-1][1]["request_id"] == "sse-test-99"
        assert container.semaphore._value == 2
