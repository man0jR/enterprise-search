"""FastAPI dependency providers and concurrency backpressure guards."""

import asyncio
from collections.abc import AsyncIterator, Callable

from fastapi import Depends, HTTPException, Request

from enterprise_search.api.container import AppContainer
from enterprise_search.rag_l4b import answer_question_l4b, stream_question_l4b


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "unknown")


def get_query_runner() -> Callable:
    """Overridable via `app.dependency_overrides[get_query_runner]` in pytest."""
    return answer_question_l4b


def get_stream_runner() -> Callable:
    """Overridable via `app.dependency_overrides[get_stream_runner]` in pytest."""
    return stream_question_l4b


async def acquire_concurrency_slot(container: AppContainer) -> None:
    """Fail fast with HTTP 503 + Retry-After when all concurrency slots are busy."""
    try:
        await asyncio.wait_for(
            container.semaphore.acquire(),
            timeout=container.settings.semaphore_wait_s,
        )
    except TimeoutError as exc:
        raise HTTPException(
            status_code=503,
            detail="Service is at max concurrency. Please retry shortly.",
            headers={"Retry-After": "2"},
        ) from exc


async def concurrency_slot(
    container: AppContainer = Depends(get_container),
) -> AsyncIterator[None]:
    """Yield dependency for standard JSON endpoints.

    NOTE: Do NOT use on `StreamingResponse` routes — FastAPI exits `yield` dependencies
    before streaming finishes. Streaming routes acquire explicitly and release in `finally`.
    """
    await acquire_concurrency_slot(container)
    try:
        yield
    finally:
        container.semaphore.release()
