"""Pure ASGI middleware for X-Request-ID correlation and structured access logging."""

import logging
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("enterprise_search.api")


class RequestIDMiddleware:
    """Propagates or generates `X-Request-ID` without buffering SSE streams.

    Pure ASGI middleware avoids Starlette `BaseHTTPMiddleware`'s response-body wrapping,
    preserving low-latency token flushing and clean client-disconnect cancellation.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming_headers = Headers(scope=scope)
        req_id = incoming_headers.get("x-request-id") or uuid.uuid4().hex[:16]
        scope.setdefault("state", {})["request_id"] = req_id

        status_code = 500
        t0 = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = req_id
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "request_id=%s method=%s path=%s status=%d duration_ms=%.1f",
                req_id,
                scope.get("method", "-"),
                scope.get("path", "-"),
                status_code,
                elapsed_ms,
            )
