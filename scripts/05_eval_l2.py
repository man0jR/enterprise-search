"""
Level 2B Evaluation Runner: Runs Hybrid Search (Dense + BM25 + RRF) on the exact
same 150 Dev questions and prints a side-by-side Delta against Level 1 Baseline.

Usage:
    # 1. Quick 15-question smoke test:
    uv run python scripts/05_eval_l2.py --limit 15

    # 2. Full 150-question Dev comparison vs. Level 1:
    uv run python scripts/05_eval_l2.py
"""

import argparse
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient

from enterprise_search.eval_harness import run_benchmark
from enterprise_search.observability import init_tracing
from enterprise_search.rag_l1 import DEFAULT_GENERATOR_MODEL
from enterprise_search.rag_l2 import BM25_MODEL_NAME, answer_question_l2

L1_BASELINE_PATH = Path("data/evals/l1_dense_dev150.jsonl")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Level 2 Hybrid Search Evaluation")
    parser.add_argument("--limit", type=int, default=None, help="Run subset (e.g., 15)")
    parser.add_argument("--top-k", type=int, default=10, help="Final chunks passed to LLM")
    parser.add_argument("--prefetch-k", type=int, default=50, help="Per-branch prefetch depth")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--model", type=str, default=DEFAULT_GENERATOR_MODEL)
    args = parser.parse_args()

    load_dotenv()
    project_name = "enterprise-rag-l2-hybrid"
    tracer = init_tracing(project_name=project_name)

    # Instantiate BM25 encoder ONCE outside the query loop so we don't reload
    # tokenizer/stopwords on every request.
    bm25_model = SparseTextEmbedding(model_name=BM25_MODEL_NAME)
    openai_client = AsyncOpenAI()
    qdrant = AsyncQdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))

    async def rag_fn(row: dict):
        return await answer_question_l2(
            question=row["question"],
            openai_client=openai_client,
            qdrant=qdrant,
            bm25_model=bm25_model,
            tracer=tracer,
            top_k=args.top_k,
            prefetch_k=args.prefetch_k,
            model=args.model,
            metadata={
                "question_id": row["question_id"],
                "question_type": row["question_type"],
                "level": "L2_hybrid_rrf",
            },
        )

    try:
        print(
            f"Running Level 2 Hybrid Eval (Dense + BM25 + RRF, prefetch={args.prefetch_k}, "
            f"top_k={args.top_k}, model={args.model})..."
        )
        await run_benchmark(
            level_label=f"LEVEL 2 HYBRID REPORT (Dense + BM25 + RRF | prefetch={args.prefetch_k}, top_k={args.top_k})",
            run_id="l2_hybrid",
            rag_fn=rag_fn,
            openai_client=openai_client,
            limit=args.limit,
            concurrency=args.concurrency,
            baseline_path=L1_BASELINE_PATH,
        )
        print(f"  Arize Phoenix UI: http://localhost:6006 (project: '{project_name}')")
    finally:
        await openai_client.close()
        await qdrant.close()


if __name__ == "__main__":
    asyncio.run(main())
