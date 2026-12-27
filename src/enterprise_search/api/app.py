"""FastAPI application factory and composition root."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI

from enterprise_search.api.config import APISettings
from enterprise_search.api.container import AppContainer, build_production_container
from enterprise_search.api.middleware import RequestIDMiddleware
from enterprise_search.api.routers import ops_router, search_router

logger = logging.getLogger("enterprise_search.api")


def create_app(
    container: AppContainer | None = None,
    settings: APISettings | None = None,
) -> FastAPI:
    """Build the FastAPI app, wiring lifespan, ASGI middleware, and routers."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if container is not None:
            app.state.container = container
            yield
            return

        cfg = settings or APISettings.from_env()
        logger.info("Initializing Enterprise Search Level 4B singletons...")
        prod_container = build_production_container(cfg)
        app.state.container = prod_container
        logger.info(
            "Startup complete (qdrant=%s, max_concurrency=%d, timeout=%.0fs).",
            cfg.qdrant_url,
            cfg.max_concurrency,
            cfg.request_timeout_s,
        )
        try:
            yield
        finally:
            logger.info("Shutting down async OpenAI & Qdrant clients...")
            await prod_container.aclose()

    app = FastAPI(
        title="Redwood Enterprise Search API",
        version="0.5.0",
        description="Tiered Adaptive RAG (Decisions Router + LangGraph + Small-to-Big Qdrant).",
        lifespan=lifespan,
    )

    # Attach test container immediately so `httpx.ASGITransport` works even without lifespan.
    if container is not None:
        app.state.container = container

    app.add_middleware(RequestIDMiddleware)
    app.include_router(ops_router)
    app.include_router(search_router)
    return app


# Default ASGI entrypoint for `uvicorn enterprise_search.api:app` or `enterprise_search.api.app:app`
app = create_app()
