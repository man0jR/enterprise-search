"""
Level 1: Traditional Naive Dense RAG Pipeline.

Flow:
  Question -> OpenAI Embedding -> Qdrant Dense Top-K -> Single Prompt -> LLM Answer

Deliberately NO hybrid search, NO reranker, NO query rewriting, NO agent loops.
We want an honest, transparent baseline so every future upgrade proves its worth.
"""

from dataclasses import dataclass
import json
import os
import re
import time

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError
from opentelemetry import trace
from qdrant_client import AsyncQdrantClient
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from enterprise_search.observability import record_retrieved_documents

load_dotenv()

COLLECTION_NAME = "enterprise_l1_dense"
EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_GENERATOR_MODEL = os.getenv("GENERATOR_MODEL", "gpt-6-luna")

# Matches inline document IDs like [dsid_6ebd1c2dd1354cc992300245bea4332a]
CITATION_PATTERN = re.compile(r"\[(dsid_[a-zA-Z0-9_-]+)\]")

SYSTEM_PROMPT = """You are an enterprise search assistant for Redwood Inference.
Answer the user's question using ONLY the retrieved context chunks provided below.

Rules:
1. Base every factual claim strictly on the provided context. Do not guess or invent facts.
2. Cite the supporting document ID inline in square brackets right after each factual claim, e.g., [dsid_abc123].
3. If multiple documents give conflicting information, explicitly describe both positions and cite each document.
4. If the provided context does not contain enough information to answer the question, state clearly that the information was not found in the available documents.
"""


@dataclass
class RetrievedChunk:
    point_id: str
    doc_id: str
    source_type: str
    title: str
    chunk_index: int
    total_chunks: int
    score: float
    text: str


@dataclass
class RAGResponse:
    question: str
    answer: str
    chunks: list[RetrievedChunk]
    retrieved_doc_ids: list[str]  # Unique doc_ids preserving first-seen rank order
    cited_doc_ids: list[str]      # Unique doc_ids extracted from `[dsid_...]` tags
    embed_ms: float
    retrieve_ms: float
    generate_ms: float
    total_ms: float
    prompt_tokens: int
    completion_tokens: int


def extract_unique_doc_ids(chunks: list[RetrievedChunk]) -> list[str]:
    """Deduplicate chunk-level doc_ids while preserving highest-ranked order.

    Why preserve order?
    Retrieval ranking metrics (MRR, Recall@K) depend on the rank where a
    document FIRST appears. Using a Python `set()` would scramble rank order.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for ch in chunks:
        if ch.doc_id not in seen:
            seen.add(ch.doc_id)
            ordered.append(ch.doc_id)
    return ordered


def extract_citations(answer: str) -> list[str]:
    """Extract unique `dsid_*` citations in order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in CITATION_PATTERN.findall(answer):
        if match not in seen:
            seen.add(match)
            ordered.append(match)
    return ordered


def strip_citations(answer: str) -> str:
    """Remove `[dsid_...]` markers before LLM-as-a-Judge grading.

    Matches EnterpriseRAG-Bench methodology: prevents citation formatting from
    biasing factual correctness or completeness judgments.
    """
    cleaned = CITATION_PATTERN.sub("", answer)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Serialize retrieved chunks into numbered XML-like blocks with explicit doc_ids.

    Why XML tags instead of plain `---` separators?
    Enterprise documents (especially Slack logs, Markdown wikis, and emails)
    frequently contain `---` lines inside their own body text. Explicit tags
    prevent the LLM from confusing document content with chunk boundaries.
    """
    blocks: list[str] = []
    for rank, ch in enumerate(chunks, start=1):
        blocks.append(
            f'<document rank="{rank}" doc_id="{ch.doc_id}" '
            f'source="{ch.source_type}" title="{ch.title}" '
            f'chunk="{ch.chunk_index + 1}/{ch.total_chunks}">\n'
            f"{ch.text}\n"
            f"</document>"
        )
    return "\n\n".join(blocks)


@retry(
    retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIConnectionError)),
    wait=wait_exponential_jitter(initial=1.0, max=20.0),
    stop=stop_after_attempt(5),
    reraise=True,
)
async def _embed_query(openai_client: AsyncOpenAI, question: str) -> list[float]:
    resp = await openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=question,
    )
    return resp.data[0].embedding


@retry(
    retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIConnectionError)),
    wait=wait_exponential_jitter(initial=1.0, max=20.0),
    stop=stop_after_attempt(5),
    reraise=True,
)
async def _generate_answer(
    openai_client: AsyncOpenAI,
    model: str,
    question: str,
    context_str: str,
) -> tuple[str, int, int]:
    user_prompt = (
        f"Context:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        f"Answer (with inline [doc_id] citations):"
    )
    kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "reasoning_effort": "low"
    }

    resp = await openai_client.chat.completions.create(**kwargs)
    answer = (resp.choices[0].message.content or "").strip()
    prompt_toks = resp.usage.prompt_tokens if resp.usage else 0
    completion_toks = resp.usage.completion_tokens if resp.usage else 0
    return answer, prompt_toks, completion_toks


async def answer_question_l1(
    question: str,
    openai_client: AsyncOpenAI,
    qdrant: AsyncQdrantClient,
    tracer: trace.Tracer,
    top_k: int = 10,
    model: str = DEFAULT_GENERATOR_MODEL,
    metadata: dict | None = None,
) -> RAGResponse:
    """Execute one traced Level 1 Naive Dense RAG query end-to-end."""
    t_total_start = time.perf_counter()

    # Root CHAIN span: wraps the entire RAG request so Phoenix displays a clean
    # trace waterfall: naive_rag_l1 -> (OpenAI embed) -> qdrant_dense_retrieve -> (OpenAI chat)
    with tracer.start_as_current_span("naive_rag_l1") as root_span:
        root_span.set_attribute("openinference.span.kind", "CHAIN")
        root_span.set_attribute("input.value", question)
        if metadata:
            root_span.set_attribute("metadata", json.dumps(metadata, ensure_ascii=False))

        # 1. Embed query (auto-instrumented as EMBEDDING span by OpenAIInstrumentor)
        t0 = time.perf_counter()
        query_vec = await _embed_query(openai_client, question)
        embed_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Dense vector search in Qdrant (manually instrumented as RETRIEVER span)
        t1 = time.perf_counter()
        with tracer.start_as_current_span("qdrant_dense_retrieve") as ret_span:
            ret_span.set_attribute("input.value", question)
            # `query_points` is Qdrant's modern unified search API (replacing legacy `.search()`).
            # `using="dense"` targets the named dense vector we created in Level 1A.
            result = await qdrant.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vec,
                using="dense",
                limit=top_k,
                with_payload=True,
            )
            chunks: list[RetrievedChunk] = []
            for pt in result.points:
                payload = pt.payload or {}
                chunks.append(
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
                    for c in chunks
                ],
            )
        retrieve_ms = (time.perf_counter() - t1) * 1000.0

        # 3. Construct context & generate answer (auto-instrumented as LLM span)
        context_str = format_context(chunks)
        t2 = time.perf_counter()
        answer, prompt_toks, completion_toks = await _generate_answer(
            openai_client=openai_client,
            model=model,
            question=question,
            context_str=context_str,
        )
        generate_ms = (time.perf_counter() - t2) * 1000.0
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        retrieved_doc_ids = extract_unique_doc_ids(chunks)
        cited_doc_ids = extract_citations(answer)

        root_span.set_attribute("output.value", answer)

        return RAGResponse(
            question=question,
            answer=answer,
            chunks=chunks,
            retrieved_doc_ids=retrieved_doc_ids,
            cited_doc_ids=cited_doc_ids,
            embed_ms=embed_ms,
            retrieve_ms=retrieve_ms,
            generate_ms=generate_ms,
            total_ms=total_ms,
            prompt_tokens=prompt_toks,
            completion_tokens=completion_toks,
        )