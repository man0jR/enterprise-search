"""
Level 4 Evaluation Runner: Tiered Adaptive RAG
(OpenAI Decisions API Router -> Fast L3 Path OR LangGraph Agentic Path).

Prints:
  1. Per-category benchmark table with Δ vs. Level 3 baseline
  2. Router Audit per category (% routed Complex, mean predicate prob)
  3. Fast Path vs. Agentic Path latency, Stage-1 recall, and Reflection trigger rate
  4. Decisions API + Reranker cost breakdown

Usage:
    # 1. Fast 15-question smoke test (also prints LangGraph Mermaid diagram):
    uv run python scripts/07_eval_l4.py --limit 15

    # 2. Full 150-question Dev comparison vs. Level 3:
    uv run python scripts/07_eval_l4.py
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

from enterprise_search.agentic_graph import build_agentic_rag_graph
from enterprise_search.eval_harness import mean, percentile, run_benchmark
from enterprise_search.observability import init_tracing
from enterprise_search.rag_l1 import DEFAULT_GENERATOR_MODEL
from enterprise_search.rag_l2 import BM25_MODEL_NAME
from enterprise_search.rag_l4 import Level4Diagnostics, answer_question_l4
from enterprise_search.reranker import GPT6LunaReranker
from enterprise_search.router import DecisionsQueryRouter

L3_BASELINE_PATH = Path("data/evals/l3_gpt6_luna_rerank_dev150.jsonl")
DIAG_OUTPUT_DIR = Path("data/evals")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Level 4 Tiered Adaptive RAG Evaluation")
    parser.add_argument("--limit", type=int, default=None, help="Subset size (e.g., 15)")
    parser.add_argument(
        "--route-threshold",
        type=float,
        default=0.50,
        help="Decisions API predicate probability cutoff for 'complex' path (default: 0.50)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Max reflection retry hops inside LangGraph complex path (default: 1)",
    )
    parser.add_argument("--top-n", type=int, default=10, help="Final reranked chunks (both paths)")
    parser.add_argument("--concurrency", type=int, default=5, help="Parallel question workers")
    parser.add_argument("--model", type=str, default=DEFAULT_GENERATOR_MODEL)
    args = parser.parse_args()

    load_dotenv()
    project_name = "enterprise-rag-l4-tiered-langgraph"
    tracer = init_tracing(project_name=project_name)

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
    )

    diag_by_qid: dict[str, Level4Diagnostics] = {}

    async def rag_fn(row: dict):
        rag_res, diag = await answer_question_l4(
            question=row["question"],
            router=router,
            agentic_graph=agentic_graph,
            openai_client=openai_client,
            qdrant=qdrant,
            bm25_model=bm25_model,
            reranker=reranker,
            tracer=tracer,
            fast_top_n=args.top_n,
            max_retries=args.max_retries,
            model=args.model,
            metadata={
                "question_id": row["question_id"],
                "question_type": row["question_type"],
                "level": "L4_tiered_decisions_langgraph",
                "route_threshold": args.route_threshold,
            },
        )
        diag_by_qid[row["question_id"]] = diag
        return rag_res

    try:
        print(
            f"Running Level 4 Tiered RAG Eval (Decisions threshold={args.route_threshold}, "
            f"LangGraph max_retries={args.max_retries}, top_n={args.top_n}, gen={args.model})..."
        )
        results = await run_benchmark(
            level_label=(
                f"LEVEL 4 TIERED RAG REPORT (Decisions Router + LangGraph Agentic | "
                f"th={args.route_threshold} | Δ vs L3)"
            ),
            run_id="l4_tiered_langgraph",
            rag_fn=rag_fn,
            openai_client=openai_client,
            limit=args.limit,
            concurrency=args.concurrency,
            baseline_path=L3_BASELINE_PATH,
        )

        # Save routing & agentic diagnostics alongside eval results for deeper offline analysis
        suffix = f"limit{args.limit}" if args.limit else "dev150"
        diag_path = DIAG_OUTPUT_DIR / f"l4_routing_diag_{suffix}.jsonl"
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
                            "router_prob": d.router_prob,
                            "router_ms": d.router_ms,
                            "subqueries": d.subqueries,
                            "reflection_triggered": d.reflection_triggered,
                            "followup_subqueries": d.followup_subqueries,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        # -------------------------------------------------------------------
        # Level 4 Routing Audit & Fast vs. Agentic Diagnostics
        # -------------------------------------------------------------------
        by_cat: dict[str, list[tuple[dict, Level4Diagnostics]]] = defaultdict(list)
        simple_lat, complex_lat, router_lat = [], [], []
        complex_reflected = 0
        s1_recalls, s2_recalls = [], []

        for r in results:
            d = diag_by_qid[r["question_id"]]
            by_cat[r["question_type"]].append((r, d))
            router_lat.append(d.router_ms)
            if d.route == "complex":
                complex_lat.append(r["total_ms"])
                if d.reflection_triggered:
                    complex_reflected += 1
            else:
                simple_lat.append(r["total_ms"])

            if r["expected_doc_ids"]:
                exp = set(r["expected_doc_ids"])
                s1_recalls.append(len(exp & set(d.stage1_doc_ids)) / len(exp))
                s2_recalls.append(r["doc_recall"] or 0.0)

        print("\nROUTER AUDIT BY CATEGORY (Decisions API `needs_agentic_rag` predicate):")
        print(f"  {'Category':<25} {'N':>3} | {'% Complex':>9} {'Mean Prob':>9} {'Reflected':>9}")
        print("  " + "-" * 62)
        for cat in sorted(by_cat.keys()):
            pairs = by_cat[cat]
            n_comp = sum(1 for _, d in pairs if d.route == "complex")
            n_ref = sum(1 for _, d in pairs if d.reflection_triggered)
            avg_p = mean([d.router_prob for _, d in pairs])
            print(
                f"  {cat:<25} {len(pairs):>3} | "
                f"{(n_comp / len(pairs)) * 100:8.1f}% {avg_p:9.3f} {n_ref:>9}"
            )

        total_complex = len(complex_lat)
        total_simple = len(simple_lat)
        ref_rate = (complex_reflected / total_complex * 100.0) if total_complex else 0.0

        print("\nTIERED EXECUTION & UNIT ECONOMICS:")
        print(
            f"  Routing Split        : Simple={total_simple} ({total_simple / len(results) * 100:.1f}%) | "
            f"Complex={total_complex} ({total_complex / len(results) * 100:.1f}%) | "
            f"Reflected={complex_reflected}/{total_complex} ({ref_rate:.1f}%)"
        )
        print(
            f"  Stage-1 Pool Recall  : {mean(s1_recalls) * 100:5.1f}% -> "
            f"Stage-2 Reranked Recall: {mean(s2_recalls) * 100:5.1f}%"
        )
        print(
            f"  Decisions Router     : P50={percentile(router_lat, 50):.0f}ms | "
            f"P95={percentile(router_lat, 95):.0f}ms | Refusals={router.total_refusals} | "
            f"Cost=${router.estimated_cost_usd():.5f}"
        )
        if simple_lat:
            print(
                f"  Simple Path Latency  : P50={percentile(simple_lat, 50):.0f}ms | "
                f"P95={percentile(simple_lat, 95):.0f}ms"
            )
        if complex_lat:
            print(
                f"  Complex Path Latency : P50={percentile(complex_lat, 50):.0f}ms | "
                f"P95={percentile(complex_lat, 95):.0f}ms"
            )
        print(
            f"  Reranker Calls/Cost  : {reranker.total_calls} calls | "
            f"${reranker.estimated_cost_usd():.4f} this run"
        )
        print(f"  Saved Routing Diag   : {diag_path}")
        print(f"  Arize Phoenix UI     : http://localhost:6006 (project: '{project_name}')")
    finally:
        await openai_client.close()
        await qdrant.close()


if __name__ == "__main__":
    asyncio.run(main())
