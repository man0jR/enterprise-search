"""
Level 3: Two-Stage Retrieval (Qdrant Hybrid RRF Top-50 -> Cross-Encoder Rerank Top-10).

Controlled Experiment vs. Level 2:
  - SAME `enterprise_l2_hybrid` index (61,425 chunks, $0 re-indexing)
  - SAME `top_n=10` final chunks passed to LLM
  - SAME system prompt & generator model
  - ONLY CHANGE:
      Stage 1: Qdrant Hybrid RRF widens recall net from 10 -> 50 candidates
      Stage 2: Local ONNX Cross-Encoder scores all 50 (query, chunk) pairs jointly
               with full cross-attention and promotes the Top-10 into LLM context.
"""

from dataclasses import dataclass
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
from enterprise_search.rag_l2 import COLLECTION_NAME
from enterprise_search.reranker import Reranker


@dataclass
class RerankDiagnostics:
    """Extra Stage-1 vs Stage-2 telemetry captured alongside standard RAGResponse."""

    stage1_doc_ids: list[str]   # Unique docs in Hybrid Top-50 (our recall ceiling)
    stage2_scores: list[float]  # Sigmoid [0, 1] scores of kept chunks
    stage2_raw: list[float]     # Raw logits of kept chunks
    rerank_ms: float
    dropped_by_threshold: int


def _record_reranker_span(
    span: trace.Span,
    model_name: str,
    query: str,
    top_n: int,
    output_chunks: list[RetrievedChunk],
) -> None:
    """Attach OpenInference RERANKER attributes so Arize Phoenix renders rerank scores natively."""
    span.set_attribute("openinference.span.kind", "RERANKER")
    span.set_attribute("reranker.model_name", model_name)
    span.set_attribute("reranker.query", query)
    span.set_attribute("reranker.top_k", top_n)
    for idx, ch in enumerate(output_chunks):
        prefix = f"reranker.output_documents.{idx}.document"
        span.set_attribute(f"{prefix}.id", ch.doc_id)
        span.set_attribute(f"{prefix}.score", float(ch.score))
        span.set_attribute(f"{prefix}.content", ch.text)


async def answer_question_l3(
    question: str,
    openai_client: AsyncOpenAI,
    qdrant: AsyncQdrantClient,
    bm25_model: SparseTextEmbedding,
    reranker: Reranker,
    tracer: trace.Tracer,
    prefetch_k: int = 100,
    candidate_k: int = 50,
    top_n: int = 10,
    min_score: float = 0.0,
    model: str = DEFAULT_GENERATOR_MODEL,
    metadata: dict | None = None,
) -> tuple[RAGResponse, RerankDiagnostics]:
    """Execute one traced Level 3 (Hybrid -> Cross-Encoder Rerank -> LLM) query."""
    t_total_start = time.perf_counter()

    with tracer.start_as_current_span("reranked_rag_l3") as root_span:
        root_span.set_attribute("openinference.span.kind", "CHAIN")
        root_span.set_attribute("input.value", question)
        if metadata:
            root_span.set_attribute("metadata", json.dumps(metadata, ensure_ascii=False))

        # 1. Compute Dense + Sparse BM25 query representations
        t0 = time.perf_counter()
        query_dense = await _embed_query(openai_client, question)
        query_sparse_emb = next(bm25_model.query_embed(question))
        query_sparse = models.SparseVector(
            indices=query_sparse_emb.indices.tolist(),
            values=query_sparse_emb.values.tolist(),
        )
        embed_ms = (time.perf_counter() - t0) * 1000.0

        # 2. STAGE 1 (Broad Recall): Qdrant Hybrid RRF retrieving `candidate_k=50` chunks.
        #    Pulling `prefetch_k=100` from each branch ensures rich Dense+BM25 overlap
        #    when RRF selects the 50 candidates fed to the cross-encoder.
        t1 = time.perf_counter()
        with tracer.start_as_current_span("qdrant_hybrid_rrf_candidates") as ret_span:
            ret_span.set_attribute("input.value", question)
            ret_span.set_attribute("retrieval.prefetch_k", prefetch_k)
            ret_span.set_attribute("retrieval.candidate_k", candidate_k)

            result = await qdrant.query_points(
                collection_name=COLLECTION_NAME,
                prefetch=[
                    models.Prefetch(query=query_dense, using="dense", limit=prefetch_k),
                    models.Prefetch(query=query_sparse, using="sparse", limit=prefetch_k),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=candidate_k,
                with_payload=True,
            )

            candidates: list[RetrievedChunk] = []
            for pt in result.points:
                payload = pt.payload or {}
                candidates.append(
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

            # Attach top 15 Stage-1 candidates to the Phoenix span so you can visually
            # compare "before rerank" vs "after rerank" without bloating OTLP payloads.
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
                    for c in candidates[:15]
                ],
            )
        retrieve_ms = (time.perf_counter() - t1) * 1000.0
        stage1_doc_ids = extract_unique_doc_ids(candidates)

        # 3. STAGE 2 (High Precision): Local Cross-Encoder Reranking.
        #    Prepend `[title]` only if not already at start of chunk? No — keep `c.text`
        #    identical to L2 so we isolate ONLY the reranker variable in this experiment!
        t_rr = time.perf_counter()
        reranked_chunks: list[RetrievedChunk] = []
        kept_raw_logits: list[float] = []
        dropped = 0

        if candidates:
            with tracer.start_as_current_span("rerank_candidates") as rr_span:
                hits = await reranker.rerank(
                    query=question,
                    documents=[c.text for c in candidates],
                    top_n=min(top_n, len(candidates)),
                )
                for hit in hits:
                    orig = candidates[hit.index]
                    if hit.score < min_score:
                        dropped += 1
                        continue
                    kept_raw_logits.append(hit.raw_score)
                    reranked_chunks.append(
                        RetrievedChunk(
                            point_id=orig.point_id,
                            doc_id=orig.doc_id,
                            source_type=orig.source_type,
                            title=orig.title,
                            chunk_index=orig.chunk_index,
                            total_chunks=orig.total_chunks,
                            # Replace RRF rank score with sigmoid-mapped [0, 1] score
                            score=hit.score,
                            text=orig.text,
                        )
                    )
                _record_reranker_span(
                    rr_span, reranker.model_name, question, top_n, reranked_chunks
                )
        rerank_ms = (time.perf_counter() - t_rr) * 1000.0

        # 4. Construct context & generate answer (identical prompt & model as L1/L2)
        context_str = (
            format_context(reranked_chunks)
            if reranked_chunks
            else "No relevant documents met the relevance threshold."
        )
        t2 = time.perf_counter()
        answer, prompt_toks, completion_toks = await _generate_answer(
            openai_client=openai_client,
            model=model,
            question=question,
            context_str=context_str,
        )
        generate_ms = (time.perf_counter() - t2) * 1000.0
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        retrieved_doc_ids = extract_unique_doc_ids(reranked_chunks)
        cited_doc_ids = extract_citations(answer)
        root_span.set_attribute("output.value", answer)

        rag_response = RAGResponse(
            question=question,
            answer=answer,
            chunks=reranked_chunks,
            retrieved_doc_ids=retrieved_doc_ids,
            cited_doc_ids=cited_doc_ids,
            embed_ms=embed_ms,
            retrieve_ms=retrieve_ms + rerank_ms,
            generate_ms=generate_ms,
            total_ms=total_ms,
            prompt_tokens=prompt_toks,
            completion_tokens=completion_toks,
        )
        diag = RerankDiagnostics(
            stage1_doc_ids=stage1_doc_ids,
            stage2_scores=[c.score for c in reranked_chunks],
            stage2_raw=kept_raw_logits,
            rerank_ms=rerank_ms,
            dropped_by_threshold=dropped,
        )
        return rag_response, diag
