"""
Level 4B Evaluation Runner:
  Tiered Decisions Router + Low-Confidence Escalation + Guarded LangGraph Reflection
  + Small-to-Big Full-Doc Reconstruction (20K token budget) + `[S1]` Citations.

Usage:
    # 1. Fast 15-question smoke test (~30-45s):
    uv run python scripts/08_eval_l4b.py --limit 15

    # 2. Full 150-question Dev comparison vs. Level 4A:
    uv run python scripts/08_eval_l4b.py
"""

import argparse
import asyncio
from collections import defaultdict
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
import tiktoken

from enterprise_search.context_builder import DEFAULT_CONTEXT_TOKEN_BUDGET
from enterprise_search.eval_harness import mean, percentile, run_benchmark
from enterprise_search.observability import init_tracing
from enterprise_search.rag_l1 import DEFAULT_GENERATOR_MODEL
from enterprise_search.rag_l2 import BM25_MODEL_NAME
from enterprise_search.agentic_graph import build_agentic_rag_graph
from enterprise_search.rag_l4b import Level4BDiagnostics, answer_question_l4b
from enterprise_search.reranker import GPT6LunaReranker
from enterprise_search.router import DecisionsQueryRouter

L4A_BASELINE_PATH = Path("data/evals/l4_tiered_langgraph_dev150.jsonl")
DIAG_OUTPUT_DIR = Path("data/evals")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Level 4B Full-Context Tiered RAG Evaluation")
    parser.add_argument("--limit", type=int, default=None, help="Subset size (e.g., 15)")
    parser.add_argument("--route-threshold", type=float, default=0.50)
    parser.add_argument(
        "--escalation-threshold",
        type=float,
        default=0.80,
        help="Escalate Fast Path -> LangGraph if top-1 rerank score < threshold (default: 0.80)",
    )
    parser.add_argument(
        "--reflection-min-score",
        type=float,
        default=0.40,
        help="Skip LangGraph reflection when top-1 rerank score < threshold (default: 0.40)",
    )
    parser.add_argument(
        "--context-token-budget",
        type=int,
        default=DEFAULT_CONTEXT_TOKEN_BUDGET,
        help="Max tokens for Small-to-Big parent document reconstruction (default: 20000)",
    )
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--model", type=str, default=DEFAULT_GENERATOR_MODEL)
    args = parser.parse_args()

    load_dotenv()
    project_name = "enterprise-rag-l4b-fullctx"
    tracer = init_tracing(project_name=project_name)

    enc = tiktoken.get_encoding("cl100k_base")
    bm25_model = SparseTextEmbedding(model_name=BM25_MODEL_NAME)
    openai_client = AsyncOpenAI()
    qdrant = AsyncQdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    reranker = GPT6LunaReranker(openai_client=openai_client)
    router = DecisionsQueryRouter(
        openai_client=openai_client,
        threshold=args.route_threshold,
    )
    agentic_graph = build_agentic_rag_graph(
        openai_client=openai_client,
        qdrant=qdrant,
        bm25_model=bm25_model,
        reranker=reranker,
        tracer=tracer,
        top_n=args.top_n,
        gen_model=args.model,
        enable_context_expansion=True,
        enc=enc,
        max_context_tokens=args.context_token_budget,
        reflection_min_score=args.reflection_min_score,
    )

    diag_by_qid: dict[str, Level4BDiagnostics] = {}

    async def rag_fn(row: dict):
        rag_res, diag = await answer_question_l4b(
            question=row["question"],
            router=router,
            agentic_graph=agentic_graph,
            openai_client=openai_client,
            qdrant=qdrant,
            bm25_model=bm25_model,
            reranker=reranker,
            enc=enc,
            tracer=tracer,
            fast_top_n=args.top_n,
            escalation_threshold=args.escalation_threshold,
            max_context_tokens=args.context_token_budget,
            max_retries=args.max_retries,
            model=args.model,
            metadata={
                "question_id": row["question_id"],
                "question_type": row["question_type"],
                "level": "L4B_fullctx_citations_escalation",
            },
        )
        diag_by_qid[row["question_id"]] = diag
        return rag_res

    try:
        print(
            f"Running Level 4B Eval (budget={args.context_token_budget:,} tok, "
            f"escalate<{args.escalation_threshold}, skip_reflect<{args.reflection_min_score}, "
            f"gen={args.model})..."
        )
        results = await run_benchmark(
            level_label=(
                f"LEVEL 4B REPORT (Full-Doc Expansion {args.context_token_budget // 1000}K + [S1] Cites + "
                f"Escalation | Δ vs L4A)"
            ),
            run_id="l4b_fullctx_tiered",
            rag_fn=rag_fn,
            openai_client=openai_client,
            limit=args.limit,
            concurrency=args.concurrency,
            baseline_path=L4A_BASELINE_PATH,
        )

        # Save detailed L4B diagnostics for offline auditing
        suffix = f"limit{args.limit}" if args.limit else "dev150"
        diag_path = DIAG_OUTPUT_DIR / f"l4b_diag_{suffix}.jsonl"
        with diag_path.open("w", encoding="utf-8") as f:
            for r in results:
                d = diag_by_qid[r["question_id"]]
                f.write(
                    json.dumps(
                        {
                            "question_id": r["question_id"],
                            "question_type": r["question_type"],
                            "overall_score": r["overall_score"],
                            "doc_recall": r["doc_recall"],
                            "total_ms": r["total_ms"],
                            "route": d.route,
                            "initial_router_route": d.initial_router_route,
                            "router_prob": d.router_prob,
                            "fast_top1_score": d.fast_top1_score,
                            "subqueries": d.subqueries,
                            "reflection_triggered": d.reflection_triggered,
                            "reflection_skipped_low_score": d.reflection_skipped_low_score,
                            "context_tokens": d.context_tokens,
                            "full_doc_count": d.full_doc_count,
                            "fallback_chunk_doc_count": d.fallback_chunk_doc_count,
                            "invalid_citation_tags": d.invalid_citation_tags,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        # -------------------------------------------------------------------
        # Level 4B Audit: Routing, Escalation, Reflection Hygiene & Expansion
        # -------------------------------------------------------------------
        by_cat: dict[str, list[tuple[dict, Level4BDiagnostics]]] = defaultdict(list)
        lat_by_route: dict[str, list[float]] = defaultdict(list)
        expand_lat, ctx_toks, full_docs, fallback_docs = [], [], [], []
        total_invalid_tags = 0

        for r in results:
            d = diag_by_qid[r["question_id"]]
            by_cat[r["question_type"]].append((r, d))
            lat_by_route[d.route].append(r["total_ms"])
            expand_lat.append(d.expand_ms)
            ctx_toks.append(float(d.context_tokens))
            full_docs.append(float(d.full_doc_count))
            fallback_docs.append(float(d.fallback_chunk_doc_count))
            total_invalid_tags += d.invalid_citation_tags

        print("\nROUTER, ESCALATION & REFLECTION AUDIT BY CATEGORY:")
        print(
            f"  {'Category':<25} {'N':>3} | {'Complex':>7} {'Escal.':>7} "
            f"{'Reflect':>7} {'SkipLow':>7} {'MeanProb':>8}"
        )
        print("  " + "-" * 74)
        for cat in sorted(by_cat.keys()):
            pairs = by_cat[cat]
            n_comp = sum(1 for _, d in pairs if d.route == "complex")
            n_esc = sum(1 for _, d in pairs if d.route == "escalated")
            n_ref = sum(1 for _, d in pairs if d.reflection_triggered)
            n_skip = sum(1 for _, d in pairs if d.reflection_skipped_low_score)
            avg_p = mean([d.router_prob for _, d in pairs])
            print(
                f"  {cat:<25} {len(pairs):>3} | "
                f"{n_comp:>7} {n_esc:>7} {n_ref:>7} {n_skip:>7} {avg_p:8.3f}"
            )

        print("\nCONTEXT EXPANSION, CITATION INTEGRITY & LATENCY:")
        print(
            f"  Small-to-Big Expansion : Avg {mean(full_docs):.2f} full docs + "
            f"{mean(fallback_docs):.2f} chunk-fallback docs | "
            f"Tokens P50={percentile(ctx_toks, 50):.0f} / P95={percentile(ctx_toks, 95):.0f}"
        )
        print(
            f"  Qdrant Scroll Latency  : P50={percentile(expand_lat, 50):.0f}ms | "
            f"P95={percentile(expand_lat, 95):.0f}ms | "
            f"Stripped Invalid [S#] Tags: {total_invalid_tags}"
        )
        for route_name in ("simple", "escalated", "complex"):
            lats = lat_by_route.get(route_name, [])
            if lats:
                print(
                    f"  {route_name.capitalize():<10} Path (n={len(lats):>3}) : "
                    f"P50={percentile(lats, 50):.0f}ms | P95={percentile(lats, 95):.0f}ms"
                )
        print(
            f"  Router + Rerank Spend  : Router=${router.estimated_cost_usd():.5f} | "
            f"Rerank={reranker.total_calls} calls (${reranker.estimated_cost_usd():.4f})"
        )
        print(f"  Saved L4B Diagnostics  : {diag_path}")
        print(f"  Arize Phoenix UI       : http://localhost:6006 (project: '{project_name}')")
    finally:
        await openai_client.close()
        await qdrant.close()


if __name__ == "__main__":
    asyncio.run(main())
