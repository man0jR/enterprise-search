"""Process-wide singleton container initialized once in FastAPI lifespan."""

import asyncio
from dataclasses import dataclass

from fastembed import SparseTextEmbedding
from openai import AsyncOpenAI
from opentelemetry import trace
from qdrant_client import AsyncQdrantClient
import tiktoken

from enterprise_search.agentic_graph import build_agentic_rag_graph
from enterprise_search.api.config import APISettings
from enterprise_search.observability import init_tracing
from enterprise_search.rag_l2 import BM25_MODEL_NAME, COLLECTION_NAME
from enterprise_search.reranker import GPT6LunaReranker
from enterprise_search.router import DecisionsQueryRouter


@dataclass
class AppContainer:
    """Holds long-lived async clients, local models, and compiled LangGraph workflows."""

    settings: APISettings
    openai_client: AsyncOpenAI
    qdrant: AsyncQdrantClient
    bm25_model: SparseTextEmbedding
    reranker: GPT6LunaReranker
    router: DecisionsQueryRouter
    enc: tiktoken.Encoding
    tracer: trace.Tracer
    agentic_graph: object      # Full L4B graph (for blocking POST /v1/query)
    retrieval_graph: object    # Shared graph ending after expand_context (for SSE streaming)
    semaphore: asyncio.Semaphore
    ready: bool = True

    async def check_qdrant_ready(self) -> bool:
        return bool(await self.qdrant.collection_exists(COLLECTION_NAME))

    async def aclose(self) -> None:
        self.ready = False
        await self.openai_client.close()
        await self.qdrant.close()


def build_production_container(settings: APISettings) -> AppContainer:
    """Instantiate all real Level 4B runtime singletons once at app startup."""
    tracer = (
        init_tracing(project_name=settings.phoenix_project)
        if settings.enable_tracing
        else trace.get_tracer("enterprise_search.api")
    )
    enc = tiktoken.get_encoding("cl100k_base")
    bm25_model = SparseTextEmbedding(model_name=BM25_MODEL_NAME)
    openai_client = AsyncOpenAI()
    qdrant = AsyncQdrantClient(url=settings.qdrant_url, timeout=30.0)
    reranker = GPT6LunaReranker(openai_client=openai_client)
    router = DecisionsQueryRouter(
        openai_client=openai_client,
        threshold=settings.route_threshold,
    )

    shared_graph_kwargs = dict(
        openai_client=openai_client,
        qdrant=qdrant,
        bm25_model=bm25_model,
        reranker=reranker,
        tracer=tracer,
        top_n=settings.top_n,
        gen_model=settings.generator_model,
        enable_context_expansion=True,
        enc=enc,
        max_context_tokens=settings.context_token_budget,
        reflection_min_score=settings.reflection_min_score,
    )
    agentic_graph = build_agentic_rag_graph(**shared_graph_kwargs, stop_after_expand=False)
    retrieval_graph = build_agentic_rag_graph(**shared_graph_kwargs, stop_after_expand=True)

    return AppContainer(
        settings=settings,
        openai_client=openai_client,
        qdrant=qdrant,
        bm25_model=bm25_model,
        reranker=reranker,
        router=router,
        enc=enc,
        tracer=tracer,
        agentic_graph=agentic_graph,
        retrieval_graph=retrieval_graph,
        semaphore=asyncio.Semaphore(settings.max_concurrency),
        ready=True,
    )
