"""
Level 1B Evaluation Harness: Runs Level 1 Naive Dense RAG on Dev Questions,
streams pure application traces to Arize Phoenix, evaluates retrieval & generation
metrics using EnterpriseRAG-Bench methodology, and saves detailed per-question logs.

Usage:
    # 1. Fast smoke eval (15 questions across categories):
    uv run python scripts/03_eval_l1.py --limit 15

    # 2. Full 150-question Dev Baseline:
    uv run python scripts/03_eval_l1.py
"""

import argparse
import asyncio
from collections import defaultdict
import json
import os
from pathlib import Path
import time

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError
from openinference.instrumentation import suppress_tracing
from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from enterprise_search.observability import init_tracing
from enterprise_search.rag_l1 import (
    DEFAULT_GENERATOR_MODEL,
    answer_question_l1,
    strip_citations,
)

load_dotenv()

DEV_QUESTIONS_PATH = Path("data/splits/dev_questions.jsonl")
EVAL_OUTPUT_DIR = Path("data/evals")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-6-luna")


# ---------------------------------------------------------------------------
# Structured Judge Schemas (Validated by Pydantic)
# ---------------------------------------------------------------------------
class CorrectnessVerdict(BaseModel):
    is_correct: bool = Field(
        description="True if candidate answer broadly aligns with gold answer with no factual or numerical conflicts."
    )
    reason: str = Field(description="One concise sentence explaining the verdict.")


class FactCheck(BaseModel):
    fact_index: int
    supported: bool = Field(
        description="True if the candidate answer explicitly states or clearly implies this atomic fact."
    )


class CompletenessVerdict(BaseModel):
    fact_results: list[FactCheck]


# ---------------------------------------------------------------------------
# 1. Deterministic Retrieval & Citation Metrics ($0, Zero Variance)
# ---------------------------------------------------------------------------
def compute_retrieval_metrics(
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
) -> tuple[float | None, float | None, int | None]:
    """Return (doc_recall, mrr, extra_non_gold_docs).

    Returns (None, None, None) for question types without expected_doc_ids
    (e.g., `info_not_found`, `high_level`), matching EnterpriseRAG-Bench rules.
    """
    if not expected_doc_ids:
        return None, None, None

    expected_set = set(expected_doc_ids)
    retrieved_set = set(retrieved_doc_ids)

    hits = len(expected_set & retrieved_set)
    doc_recall = hits / len(expected_set)

    # Reciprocal Rank of the FIRST expected document in our ranked unique doc list.
    mrr = 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected_set:
            mrr = 1.0 / rank
            break

    # Upper bound on retrieval noise (unique retrieved docs outside expected_doc_ids).
    extra_non_gold = len(retrieved_set - expected_set)
    return doc_recall, mrr, extra_non_gold


def compute_citation_precision(
    cited_doc_ids: list[str],
    retrieved_doc_ids: list[str],
) -> tuple[float | None, int]:
    """Verify every cited `[dsid_...]` actually existed in retrieved context.

    Returns (citation_precision, fabricated_citation_count).
    If the model emitted zero citations, precision is None (e.g., on abstentions).
    """
    if not cited_doc_ids:
        return None, 0
    retrieved_set = set(retrieved_doc_ids)
    valid = sum(1 for cid in cited_doc_ids if cid in retrieved_set)
    fabricated = len(cited_doc_ids) - valid
    return valid / len(cited_doc_ids), fabricated


# ---------------------------------------------------------------------------
# 2. Decoupled LLM-as-a-Judge Calls (Wrapped in suppress_tracing!)
# ---------------------------------------------------------------------------
@retry(
    retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIConnectionError)),
    wait=wait_exponential_jitter(initial=1.0, max=20.0),
    stop=stop_after_attempt(5),
    reraise=True,
)
async def judge_correctness(
    openai_client: AsyncOpenAI,
    question: str,
    gold_answer: str,
    candidate_clean: str,
    question_type: str,
) -> CorrectnessVerdict:
    """Decoupled Judge #1: Binary Correctness (NO visibility into answer_facts)."""
    prompt = f"""You are an impartial evaluator grading an enterprise QA system.

Question Type: {question_type}
Question: {question}

Gold Answer:
{gold_answer}

Candidate Answer (citations stripped):
{candidate_clean}

Grading Criteria:
- Return is_correct=true if the candidate answer is broadly aligned with the gold answer and does NOT contain factual conflicts or mismatched quantities.
- Be lenient toward stylistic phrasing differences or harmless supplementary detail.
- For 'info_not_found' questions, the candidate is ONLY correct if it clearly recognizes that the requested information is absent/unavailable rather than hallucinating an answer.
- Return valid JSON matching: {{"is_correct": true|false, "reason": "..."}}"""

    kwargs: dict = {
        "model": JUDGE_MODEL,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": "low"
    }

    # CRITICAL OBSERVABILITY PRACTICE:
    # Suppress OpenInference tracing around judge calls so eval prompts and tokens
    # do NOT pollute our application traces or latency dashboards in Arize Phoenix.
    async with suppress_tracing():
        resp = await openai_client.chat.completions.create(**kwargs)
    return CorrectnessVerdict.model_validate_json(resp.choices[0].message.content or "{}")


@retry(
    retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIConnectionError)),
    wait=wait_exponential_jitter(initial=1.0, max=20.0),
    stop=stop_after_attempt(5),
    reraise=True,
)
async def judge_completeness(
    openai_client: AsyncOpenAI,
    question: str,
    answer_facts: list[str],
    candidate_clean: str,
) -> float:
    """Decoupled Judge #2: Atomic Fact Completeness (NO visibility into correctness)."""
    if not answer_facts:
        return 1.0  # No atomic facts required (e.g., info_not_found abstention).

    numbered_facts = "\n".join(f"{i}: {fact}" for i, fact in enumerate(answer_facts))
    prompt = f"""Check each atomic fact independently against the candidate answer.

Question: {question}

Candidate Answer (citations stripped):
{candidate_clean}

Atomic Facts to Verify:
{numbered_facts}

Rules:
- Mark supported=true if the candidate answer explicitly states or clearly implies that specific fact.
- Evaluate each fact independently without letting one missing fact fail another.
- Return valid JSON matching:
  {{"fact_results": [{{"fact_index": 0, "supported": true}}, ...]}}"""

    kwargs: dict = {
        "model": JUDGE_MODEL,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": "low"
    }

    async with suppress_tracing():
        resp = await openai_client.chat.completions.create(**kwargs)
    verdict = CompletenessVerdict.model_validate_json(resp.choices[0].message.content or "{}")

    # Defensive map by fact_index in case the model reorders or omits an index.
    by_idx = {r.fact_index: r.supported for r in verdict.fact_results}
    supported_count = sum(1 for i in range(len(answer_facts)) if by_idx.get(i, False))
    return supported_count / len(answer_facts)


# ---------------------------------------------------------------------------
# 3. Single-Question Worker & Reporting Helpers
# ---------------------------------------------------------------------------
def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


async def evaluate_one(
    row: dict,
    openai_client: AsyncOpenAI,
    qdrant: AsyncQdrantClient,
    tracer,
    semaphore: asyncio.Semaphore,
    top_k: int,
    gen_model: str,
) -> dict:
    """Run RAG -> deterministic checks -> decoupled judges for one Dev question."""
    async with semaphore:
        rag = await answer_question_l1(
            question=row["question"],
            openai_client=openai_client,
            qdrant=qdrant,
            tracer=tracer,
            top_k=top_k,
            model=gen_model,
            metadata={
                "question_id": row["question_id"],
                "question_type": row["question_type"],
                "level": "L1_naive_dense",
            },
        )

        expected_docs = row.get("expected_doc_ids") or []
        answer_facts = row.get("answer_facts") or []

        doc_recall, mrr, extra_non_gold = compute_retrieval_metrics(
            rag.retrieved_doc_ids, expected_docs
        )
        cit_prec, fabricated_cits = compute_citation_precision(
            rag.cited_doc_ids, rag.retrieved_doc_ids
        )

        # Strip citations BEFORE passing candidate answer to both judges.
        clean_answer = strip_citations(rag.answer)
        corr_verdict, completeness = await asyncio.gather(
            judge_correctness(
                openai_client,
                row["question"],
                row["gold_answer"],
                clean_answer,
                row["question_type"],
            ),
            judge_completeness(
                openai_client,
                row["question"],
                answer_facts,
                clean_answer,
            ),
        )

        correct_num = 1.0 if corr_verdict.is_correct else 0.0
        # EnterpriseRAG-Bench primary ranking metric:
        # Overall Score = answer_correct * completeness (0 if incorrect).
        overall = correct_num * completeness

        return {
            "question_id": row["question_id"],
            "question_type": row["question_type"],
            "question": row["question"],
            "expected_doc_ids": expected_docs,
            "retrieved_doc_ids": rag.retrieved_doc_ids,
            "unique_docs_retrieved": len(rag.retrieved_doc_ids),
            "cited_doc_ids": rag.cited_doc_ids,
            "answer": rag.answer,
            "gold_answer": row["gold_answer"],
            "correct": corr_verdict.is_correct,
            "correct_reason": corr_verdict.reason,
            "completeness": completeness,
            "overall_score": overall,
            "doc_recall": doc_recall,
            "mrr": mrr,
            "extra_non_gold_docs": extra_non_gold,
            "citation_precision": cit_prec,
            "fabricated_citations": fabricated_cits,
            "embed_ms": rag.embed_ms,
            "retrieve_ms": rag.retrieve_ms,
            "generate_ms": rag.generate_ms,
            "total_ms": rag.total_ms,
            "prompt_tokens": rag.prompt_tokens,
            "completion_tokens": rag.completion_tokens,
        }


async def run_eval(limit: int | None, top_k: int, concurrency: int, gen_model: str) -> None:
    project_name = "enterprise-rag-l1-dense"
    tracer = init_tracing(project_name=project_name)

    all_rows = [
        json.loads(line)
        for line in DEV_QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # When using `--limit`, pick evenly across categories instead of taking only
    # the first category (`basic`) since dev_questions.jsonl is grouped by type!
    if limit is not None and limit < len(all_rows):
        step = len(all_rows) / limit
        rows = [all_rows[int(i * step)] for i in range(limit)]
    else:
        rows = all_rows

    print(
        f"Running Level 1 Naive Dense Eval on {len(rows)} Dev questions "
        f"(top_k={top_k}, gen={gen_model}, judge={JUDGE_MODEL}, concurrency={concurrency})..."
    )

    openai_client = AsyncOpenAI()
    qdrant = AsyncQdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    semaphore = asyncio.Semaphore(concurrency)
    t_wall_start = time.perf_counter()

    try:
        tasks = [
            evaluate_one(row, openai_client, qdrant, tracer, semaphore, top_k, gen_model)
            for row in rows
        ]
        results: list[dict] = []
        for idx, fut in enumerate(asyncio.as_completed(tasks), start=1):
            rec = await fut
            results.append(rec)
            if idx % 10 == 0 or idx == len(rows):
                running_overall = mean([r["overall_score"] for r in results]) * 100
                print(
                    f"  Progress: {idx:>3}/{len(rows)} | "
                    f"Running Overall Score: {running_overall:5.1f}%"
                )
    finally:
        await openai_client.close()
        await qdrant.close()

    wall_s = time.perf_counter() - t_wall_start

    # Save full per-question results for deep failure analysis
    EVAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"limit{limit}" if limit else "dev150"
    out_path = EVAL_OUTPUT_DIR / f"l1_dense_{suffix}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # -----------------------------------------------------------------------
    # Print Per-Category Diagnostic Table
    # -----------------------------------------------------------------------
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_cat[r["question_type"]].append(r)

    print("\n" + "=" * 96)
    print(f"LEVEL 1 BASELINE REPORT ({len(results)} Dev Qs | top_k={top_k} chunks | model={gen_model})")
    print("=" * 96)
    print(
        f"{'Category':<25} {'N':>3} | {'Overall':>7} {'Correct':>7} {'Compl.':>7} | "
        f"{'Recall':>7} {'MRR':>6} {'ExtraDocs':>9}"
    )
    print("-" * 96)

    for cat in sorted(by_cat.keys()):
        grp = by_cat[cat]
        ov = mean([r["overall_score"] for r in grp]) * 100
        co = mean([1.0 if r["correct"] else 0.0 for r in grp]) * 100
        cm = mean([r["completeness"] for r in grp]) * 100

        recalls = [r["doc_recall"] for r in grp if r["doc_recall"] is not None]
        mrrs = [r["mrr"] for r in grp if r["mrr"] is not None]
        extras = [float(r["extra_non_gold_docs"]) for r in grp if r["extra_non_gold_docs"] is not None]

        rec_s = f"{mean(recalls) * 100:6.1f}%" if recalls else "    n/a"
        mrr_s = f"{mean(mrrs):6.3f}" if mrrs else "   n/a"
        ext_s = f"{mean(extras):9.2f}" if extras else "      n/a"
        print(
            f"{cat:<25} {len(grp):>3} | {ov:6.1f}% {co:6.1f}% {cm:6.1f}% | "
            f"{rec_s} {mrr_s} {ext_s}"
        )

    # Aggregate Summary
    all_recalls = [r["doc_recall"] for r in results if r["doc_recall"] is not None]
    all_mrrs = [r["mrr"] for r in results if r["mrr"] is not None]
    all_extras = [float(r["extra_non_gold_docs"]) for r in results if r["extra_non_gold_docs"] is not None]
    all_cit_prec = [r["citation_precision"] for r in results if r["citation_precision"] is not None]
    total_fab_cits = sum(r["fabricated_citations"] for r in results)

    lat_total = [r["total_ms"] for r in results]
    lat_embed = [r["embed_ms"] for r in results]
    lat_qdrant = [r["retrieve_ms"] for r in results]
    lat_llm = [r["generate_ms"] for r in results]

    avg_prompt_toks = mean([float(r["prompt_tokens"]) for r in results])
    avg_comp_toks = mean([float(r["completion_tokens"]) for r in results])
    avg_unique_docs = mean([float(r["unique_docs_retrieved"]) for r in results])

    # Unit economics (gpt-5-mini: $0.25/M in, $2.00/M out; 3-small query embed negligible)
    cost_per_1k_usd = ((avg_prompt_toks * 1000) / 1e6) * 0.25 + ((avg_comp_toks * 1000) / 1e6) * 2.00

    print("-" * 96)
    print(
        f"{'OVERALL / MEAN':<25} {len(results):>3} | "
        f"{mean([r['overall_score'] for r in results]) * 100:6.1f}% "
        f"{mean([1.0 if r['correct'] else 0.0 for r in results]) * 100:6.1f}% "
        f"{mean([r['completeness'] for r in results]) * 100:6.1f}% | "
        f"{mean(all_recalls) * 100:6.1f}% {mean(all_mrrs):6.3f} {mean(all_extras):9.2f}"
    )
    print("=" * 96)

    print("\nCITATIONS & CHUNK-DEDUP HEALTH:")
    print(f"  Avg unique docs in Top-{top_k} chunks : {avg_unique_docs:.2f} / {top_k}")
    print(f"  Citation Precision (when cited)   : {mean(all_cit_prec) * 100:.1f}%")
    print(f"  Fabricated Citations (total)      : {total_fab_cits}")

    print("\nSYSTEM PERFORMANCE & UNIT ECONOMICS:")
    print(
        f"  End-to-End Latency : P50={percentile(lat_total, 50):.0f}ms | "
        f"P95={percentile(lat_total, 95):.0f}ms | P99={percentile(lat_total, 99):.0f}ms"
    )
    print(
        f"  Stage P50 Breakdown: embed={percentile(lat_embed, 50):.0f}ms | "
        f"qdrant={percentile(lat_qdrant, 50):.0f}ms | llm={percentile(lat_llm, 50):.0f}ms"
    )
    print(
        f"  Avg Gen Tokens     : prompt={avg_prompt_toks:.0f} | completion={avg_comp_toks:.0f} | "
        f"Est. Cost / 1k Queries: ${cost_per_1k_usd:.2f}"
    )
    print(f"  Eval Wall Time     : {wall_s:.1f}s | Saved -> {out_path}")
    print(f"  Arize Phoenix UI   : http://localhost:6006 (project: '{project_name}')")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Level 1B Baseline Evaluation Harness")
    parser.add_argument("--limit", type=int, default=None, help="Run a subset (e.g., --limit 15)")
    parser.add_argument("--top-k", type=int, default=10, help="Top-K chunks retrieved from Qdrant")
    parser.add_argument("--concurrency", type=int, default=5, help="Parallel question workers")
    parser.add_argument("--model", type=str, default=DEFAULT_GENERATOR_MODEL, help="Generator LLM")
    args = parser.parse_args()
    asyncio.run(run_eval(args.limit, args.top_k, args.concurrency, args.model))
