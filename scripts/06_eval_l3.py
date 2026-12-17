"""
Level 3 Evaluation Runner: Hybrid Top-50 -> Single-Call `gpt-6-luna` Reranker Top-10.

Prints:
  1. Per-category report with Δ vs. Level 2 Hybrid baseline
  2. Stage-1 (Hybrid@50) vs Stage-2 (Reranked@10) funnel recall retention
  3. Top-1 score distributions [0..1] (Gold Hits vs Misses vs Info-Not-Found)
  4. `gpt-6-luna` rerank token usage (incl. cache hits) and USD unit economics

Usage:
    # 1. Fast 15-question smoke test (~20-30s, ~$0.04):
    uv run python scripts/06_eval_l3.py --limit 15

    # 2. Full 150-question Dev comparison vs. Level 2 (~3 min, ~$0.41):
    uv run python scripts/06_eval_l3.py
"""

import argparse
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient

from enterprise_search.eval_harness import mean, percentile, run_benchmark
from enterprise_search.observability import init_tracing
from enterprise_search.rag_l1 import DEFAULT_GENERATOR_MODEL
from enterprise_search.rag_l2 import BM25_MODEL_NAME
from enterprise_search.rag_l3 import RerankDiagnostics, answer_question_l3
from enterprise_search.reranker import GPT6LunaReranker

L2_BASELINE_PATH = Path("data/evals/l2_hybrid_dev150.jsonl")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Level 3 Single-Call gpt-6-luna Rerank Eval")
    parser.add_argument("--limit", type=int, default=None, help="Subset size (e.g., 15)")
    parser.add_argument("--prefetch-k", type=int, default=100, help="Per-branch Qdrant prefetch")
    parser.add_argument("--candidate-k", type=int, default=50, help="Hybrid candidates to rerank")
    parser.add_argument("--top-n", type=int, default=10, help="Final reranked chunks sent to LLM")
    parser.add_argument("--min-score", type=float, default=0.0, help="Optional score floor [0..1]")
    parser.add_argument("--concurrency", type=int, default=5, help="Parallel question workers")
    parser.add_argument("--model", type=str, default=DEFAULT_GENERATOR_MODEL)
    args = parser.parse_args()

    load_dotenv()
    project_name = "enterprise-rag-l3-rerank-luna"
    tracer = init_tracing(project_name=project_name)

    bm25_model = SparseTextEmbedding(model_name=BM25_MODEL_NAME)
    openai_client = AsyncOpenAI()
    qdrant = AsyncQdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    reranker = GPT6LunaReranker(openai_client=openai_client)
    diag_by_qid: dict[str, RerankDiagnostics] = {}

    async def rag_fn(row: dict):
        rag_res, diag = await answer_question_l3(
            question=row["question"],
            openai_client=openai_client,
            qdrant=qdrant,
            bm25_model=bm25_model,
            reranker=reranker,
            tracer=tracer,
            prefetch_k=args.prefetch_k,
            candidate_k=args.candidate_k,
            top_n=args.top_n,
            min_score=args.min_score,
            model=args.model,
            metadata={
                "question_id": row["question_id"],
                "question_type": row["question_type"],
                "level": "L3_hybrid_gpt6_luna_rerank",
                "rerank_model": reranker.model_name,
            },
        )
        diag_by_qid[row["question_id"]] = diag
        return rag_res

    try:
        print(
            f"Running Level 3 Rerank Eval (Hybrid@{args.candidate_k} -> {reranker.model_name} "
            f"Top-{args.top_n}, min_score={args.min_score}, gen={args.model})..."
        )
        results = await run_benchmark(
            level_label=(
                f"LEVEL 3 RERANK REPORT (Hybrid@{args.candidate_k} -> {reranker.model_name} "
                f"Top-{args.top_n} | Δ vs L2)"
            ),
            run_id="l3_gpt6_luna_rerank",
            rag_fn=rag_fn,
            openai_client=openai_client,
            limit=args.limit,
            concurrency=args.concurrency,
            baseline_path=L2_BASELINE_PATH,
        )

        # -------------------------------------------------------------------
        # Stage-1 vs Stage-2 Funnel & Score Calibration Diagnostics
        # -------------------------------------------------------------------
        s1_recalls: list[float] = []
        s2_recalls: list[float] = []
        rerank_latencies: list[float] = []
        top1_gold_hit: list[float] = []
        top1_miss: list[float] = []
        top1_info_not_found: list[float] = []

        for r in results:
            d = diag_by_qid[r["question_id"]]
            rerank_latencies.append(d.rerank_ms)
            top1 = d.stage2_scores[0] if d.stage2_scores else 0.0

            if r["question_type"] == "info_not_found":
                top1_info_not_found.append(top1)

            expected = r["expected_doc_ids"]
            if expected:
                exp_set = set(expected)
                s1_rec = len(exp_set & set(d.stage1_doc_ids)) / len(exp_set)
                s2_rec = r["doc_recall"] or 0.0
                s1_recalls.append(s1_rec)
                s2_recalls.append(s2_rec)
                if s2_rec > 0:
                    top1_gold_hit.append(top1)
                else:
                    top1_miss.append(top1)

        print("\nRERANKER FUNNEL & SCORE CALIBRATION DIAGNOSTICS:")
        print(
            f"  Stage-1 Ceiling Recall (@{args.candidate_k} chunks) : {mean(s1_recalls) * 100:5.1f}%  "
            f"->  Stage-2 Reranked Recall (@{args.top_n}): {mean(s2_recalls) * 100:5.1f}%"
        )
        print(
            f"  Funnel Retention (S2 / S1)          : "
            f"{(mean(s2_recalls) / max(mean(s1_recalls), 1e-9)) * 100:5.1f}%"
        )
        print(
            f"  Rerank Latency                      : "
            f"P50={percentile(rerank_latencies, 50):.0f}ms | "
            f"P95={percentile(rerank_latencies, 95):.0f}ms"
        )
        print("  Top-1 Score Distribution [0..1] (for empirical threshold calibration):")
        print(
            f"    Gold-Hit Queries (n={len(top1_gold_hit):>3})       : "
            f"P10={percentile(top1_gold_hit, 10):.3f} | P50={percentile(top1_gold_hit, 50):.3f}"
        )
        print(
            f"    Missed Queries   (n={len(top1_miss):>3})       : "
            f"P50={percentile(top1_miss, 50):.3f} | P90={percentile(top1_miss, 90):.3f}"
        )
        print(
            f"    Info-Not-Found   (n={len(top1_info_not_found):>3})       : "
            f"P50={percentile(top1_info_not_found, 50):.3f} | "
            f"Max={max(top1_info_not_found, default=0.0):.3f}"
        )

        if results:
            total_usd = reranker.estimated_cost_usd()
            per_1k_usd = (total_usd / len(results)) * 1000.0
            cache_pct = (
                (reranker.cached_tokens / reranker.prompt_tokens) * 100.0
                if reranker.prompt_tokens
                else 0.0
            )
            print(f"\nGPT-6-LUNA RERANK UNIT ECONOMICS:")
            print(f"  API Calls        : {reranker.total_calls:,}")
            print(
                f"  Tokens           : prompt={reranker.prompt_tokens:,} "
                f"(cached={reranker.cached_tokens:,}, {cache_pct:.1f}%) | "
                f"completion={reranker.completion_tokens:,}"
            )
            print(f"  Est. Rerank Cost : ${total_usd:.4f} this run | ${per_1k_usd:.2f} / 1k Qs")

        print(f"  Arize Phoenix UI : http://localhost:6006 (project: '{project_name}')")
    finally:
        await openai_client.close()
        await qdrant.close()


if __name__ == "__main__":
    asyncio.run(main())
