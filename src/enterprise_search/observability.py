"""
Arize Phoenix / OpenTelemetry observability setup using OpenInference conventions.

Why OpenInference instead of custom ad-hoc span attributes?
OpenInference defines standard attribute keys (`openinference.span.kind`,
`retrieval.documents.<i>.document.*`, `input.value`, `output.value`) that
Arize Phoenix understands natively to render RAG chunks, scores, and token costs.
"""

import json
import os
from typing import Any

from dotenv import load_dotenv
from opentelemetry import trace
from opentelemetry.trace import Span
from phoenix.otel import register


def init_tracing(project_name: str = "enterprise-rag-l1-dense") -> trace.Tracer:
    """Register OTLP exporter to local Arize Phoenix and auto-instrument OpenAI SDK.

    `auto_instrument=True` discovers `openinference-instrumentation-openai`
    automatically, turning every OpenAI embedding and chat completion call into
    child spans with prompt/completion payloads and token counts.
    """
    load_dotenv()
    base_url = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006").rstrip("/")
    # Phoenix's OTLP/HTTP trace receiver listens at `/v1/traces`.
    endpoint = f"{base_url}/v1/traces"
    api_key = os.getenv("PHOENIX_API_KEY") or None

    register(
        project_name=project_name,
        endpoint=endpoint,
        protocol="http/protobuf",
        auto_instrument=True,
        api_key=api_key,
        verbose=False,
    )
    return trace.get_tracer("enterprise_search")


def record_retrieved_documents(span: Span, chunks: list[dict[str, Any]]) -> None:
    """Attach retrieved Qdrant chunks to a RETRIEVER span using OpenInference schema.

    OpenTelemetry span attributes cannot store nested lists of dicts directly,
    so OpenInference flattens each document into indexed dot-notation keys:
      retrieval.documents.0.document.id
      retrieval.documents.0.document.score
      retrieval.documents.0.document.content
      retrieval.documents.0.document.metadata
    """
    span.set_attribute("openinference.span.kind", "RETRIEVER")
    for idx, ch in enumerate(chunks):
        prefix = f"retrieval.documents.{idx}.document"
        span.set_attribute(f"{prefix}.id", str(ch["doc_id"]))
        span.set_attribute(f"{prefix}.score", float(ch["score"]))
        span.set_attribute(f"{prefix}.content", str(ch["text"]))
        span.set_attribute(
            f"{prefix}.metadata",
            json.dumps(
                {
                    "source_type": ch["source_type"],
                    "title": ch["title"],
                    "chunk_index": ch["chunk_index"],
                    "total_chunks": ch["total_chunks"],
                },
                ensure_ascii=False,
            ),
        )