"""
Level 1B Smoke Test: Run ONE question through Naive Dense RAG and inspect the trace
in Arize Phoenix (http://localhost:6006).

Examples:
    # Run the first question from your Dev split:
    uv run python scripts/02_query_l1.py --dev-index 0

    # Or ask a custom question:
    uv run python scripts/02_query_l1.py --question "What is Fidelity Insurance?"
"""

import argparse
import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient

from enterprise_search.observability import init_tracing
from enterprise_search.rag_l1 import answer_question_l1

DEV_QUESTIONS_PATH = Path("data/splits/dev_questions.jsonl")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single Level 1 Naive RAG query")
    parser.add_argument("--question", type=str, default=None, help="Custom question string")
    parser.add_argument(
        "--dev-index",
        type=int,
        default=0,
        help="Index from data/splits/dev_questions.jsonl if --question is not given",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Number of chunks to retrieve")
    args = parser.parse_args()

    load_dotenv()
    tracer = init_tracing(project_name="enterprise-rag-l1-smoke")

    gold_row = None
    if args.question:
        question = args.question
    else:
        rows = [
            json.loads(line)
            for line in DEV_QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        gold_row = rows[args.dev_index]
        question = gold_row["question"]

    openai_client = AsyncOpenAI()
    qdrant = AsyncQdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))

    try:
        res = await answer_question_l1(
            question=question,
            openai_client=openai_client,
            qdrant=qdrant,
            tracer=tracer,
            top_k=args.top_k,
            metadata={"mode": "smoke_test"},
        )
    finally:
        await openai_client.close()
        await qdrant.close()

    print("\n" + "=" * 80)
    print(f"QUESTION : {res.question}")
    if gold_row:
        print(f"TYPE     : {gold_row['question_type']}")
        print(f"EXPECTED : {gold_row.get('expected_doc_ids', [])}")
    print("=" * 80)

    print(f"\nRETRIEVED CHUNKS ({len(res.chunks)} chunks -> {len(res.retrieved_doc_ids)} unique docs):")
    for rank, ch in enumerate(res.chunks, start=1):
        is_gold = gold_row and ch.doc_id in (gold_row.get("expected_doc_ids") or [])
        marker = " [GOLD]" if is_gold else ""
        print(
            f"  #{rank:02d} | score={ch.score:.4f} | {ch.source_type:<12} | "
            f"{ch.doc_id} (chunk {ch.chunk_index + 1}/{ch.total_chunks}){marker}"
        )

    print("\nGENERATED ANSWER:")
    print(res.answer)

    if gold_row:
        print("\nGOLD ANSWER (for visual comparison):")
        print(gold_row["gold_answer"])

    print("\nTELEMETRY:")
    print(
        f"  Latency: total={res.total_ms:.0f}ms "
        f"(embed={res.embed_ms:.0f}ms, qdrant={res.retrieve_ms:.0f}ms, llm={res.generate_ms:.0f}ms)"
    )
    print(
        f"  Tokens : prompt={res.prompt_tokens:,}, completion={res.completion_tokens:,} | "
        f"Cited IDs: {res.cited_doc_ids}"
    )
    print("\nOpen Arize Phoenix at http://localhost:6006 -> project 'enterprise-rag-l1-smoke' to inspect the trace!")


if __name__ == "__main__":
    asyncio.run(main())
