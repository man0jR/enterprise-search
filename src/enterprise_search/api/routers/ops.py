"""Operational liveness and readiness probe endpoints."""

import asyncio
import logging

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from enterprise_search.api.container import AppContainer
from enterprise_search.api.dependencies import get_container
from enterprise_search.api.schemas import HealthResponse, ReadyResponse
from enterprise_search.rag_l2 import COLLECTION_NAME

logger = logging.getLogger("enterprise_search.api.ops")
router = APIRouter(tags=["ops"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """In-process liveness probe (zero external I/O to avoid restart loops)."""
    return HealthResponse(status="ok")


@router.get("/ready", response_model=ReadyResponse)
async def ready(container: AppContainer = Depends(get_container)):
    """Readiness probe verifying shutdown state and live Qdrant collection reachability."""
    if not container.ready:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "reason": "Service is shutting down."},
        )
    try:
        exists = await asyncio.wait_for(container.check_qdrant_ready(), timeout=2.0)
    except Exception as exc:
        logger.warning("Readiness check failed reaching Qdrant: %s", exc)
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "reason": "Qdrant unreachable."},
        )
    if not exists:
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "reason": f"Qdrant collection '{COLLECTION_NAME}' not found.",
            },
        )
    return ReadyResponse(
        status="ready",
        collection=COLLECTION_NAME,
        max_concurrency=container.settings.max_concurrency,
        request_timeout_s=container.settings.request_timeout_s,
    )
