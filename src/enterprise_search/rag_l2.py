"""
Level 2: Hybrid Search (Qdrant Dense + Sparse BM25 + Reciprocal Rank Fusion).

Controlled Experiment vs. Level 1:
  - SAME 61,425 chunks & OpenAI `text-embedding-3-small` dense vectors
  - SAME `top_k=10` final chunks passed to LLM
  - SAME system prompt & generator model
  - ONLY CHANGE: Qdrant Prefetch(Dense top-50) + Prefetch(BM25 top-50) -> RRF Fusion
"""

import json
import time

from fastembed import SparseTextEmbedding
from openai import AsyncOpenAI
from opentelemetry import trace
from qdrant_client import AsyncQdrantClient, models

from enterprise_search.observability import record_retrieved_documents
from enterprise_search.rag_l1 import (
    DEFAULT_GENERATOR_MODEL,
    RAGResponse,
    RetrievedChunk,
    _embed_query,
    _generate_answer,
    extract_citations,
    extract_unique_doc_ids,
    format_context,
)

COLLECTION_NAME = "enterprise_l2_hybrid"
BM25_MODEL_NAME = "Qdrant/bm25"


async def answer_question_l2(
    question: str,
    openai_client: AsyncOpenAI,
    qdrant: AsyncQdrantClient,
    bm25_model: SparseTextEmbedding,
    tracer: trace.Tracer,
    top_k: int = 10,
    prefetch_k: int = 50,
    model: str = DEFAULT_GENERATOR_MODEL,
    metadata: dict | None = None,
) -> RAGResponse:
    """Execute one traced Level 2 Hybrid RAG query end-to-end."""
    t_total_start = time.perf_counter()

    with tracer.start_as_current_span("hybrid_rag_l2") as root_span:
        root_span.set_attribute("openinference.span.kind", "CHAIN")
        root_span.set_attribute("input.value", question)
        if metadata:
            root_span.set_attribute("metadata", json.dumps(metadata, ensure_ascii=False))

        # 1. Compute BOTH query representations:
        #    - Dense vector via OpenAI API (semantic meaning)
        #    - Sparse BM25 vector locally on CPU (<2ms, exact lexical terms)
        t0 = time.perf_counter()
        query_dense = await _embed_query(openai_client, question)
        # IMPORTANT: Use `query_embed()` (not `embed()`) at query time!
        # `query_embed` emits 1.0 weights per unique query term so Qdrant's
        # server-side IDF modifier computes the true BM25 dot product.
        query_sparse_emb = next(bm25_model.query_embed(question))
        query_sparse = models.SparseVector(
            indices=query_sparse_emb.indices.tolist(),
            values=query_sparse_emb.values.tolist(),
        )
        embed_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Single-RPC Hybrid Search inside Qdrant:
        #    Prefetch top `prefetch_k` from Dense (HNSW) and top `prefetch_k` from
        #    Sparse (inverted index), then merge ranks with parameter-free RRF.
        t1 = time.perf_counter()
        with tracer.start_as_current_span("qdrant_hybrid_rrf_retrieve") as ret_span:
            ret_span.set_attribute("input.value", question)
            ret_span.set_attribute("retrieval.prefetch_k", prefetch_k)
            ret_span.set_attribute("retrieval.fusion", "RRF")

            result = await qdrant.query_points(
                collection_name=COLLECTION_NAME,
                prefetch=[
                    models.Prefetch(
                        query=query_dense,
                        using="dense",
                        limit=prefetch_k,
                    ),
                    models.Prefetch(
                        query=query_sparse,
                        using="sparse",
                        limit=prefetch_k,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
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
                        # Note: After RRF, `pt.score` is an RRF rank score (e.g. ~0.01-0.03),
                        # NOT a cosine similarity in [0, 1]! Never threshold RRF scores
                        # as if they were probabilities (we'll solve thresholding in Level 3).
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

        # 3. Identical context construction & LLM generation as Level 1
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
