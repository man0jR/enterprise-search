"""
Shared Evaluation & Comparison Harness across all project levels (L1 -> L5).

Guarantees every architectural experiment is evaluated with identical deterministic
metrics, identical decoupled LLM judges, and prints a side-by-side Delta vs. the
previous baseline so improvements and regressions are immediately visible.
"""

import asyncio
from collections import defaultdict
from collections.abc import Awaitable, Callable
import json
import os
from pathlib import Path
import time

from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError
from openinference.instrumentation import suppress_tracing
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from enterprise_search.rag_l1 import RAGResponse, strip_citations

DEV_QUESTIONS_PATH = Path("data/splits/dev_questions.jsonl")
EVAL_OUTPUT_DIR = Path("data/evals")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-5-mini")


class CorrectnessVerdict(BaseModel):
    is_correct: bool = Field(
        description="True if candidate broadly aligns with gold answer with no factual/numerical conflicts."
    )
    reason: str = Field(description="One concise sentence explaining the verdict.")


class FactCheck(BaseModel):
    fact_index: int
    supported: bool


class CompletenessVerdict(BaseModel):
    fact_results: list[FactCheck]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def compute_retrieval_metrics(
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
) -> tuple[float | None, float | None, int | None]:
    if not expected_doc_ids:
        return None, None, None
    expected_set = set(expected_doc_ids)
    retrieved_set = set(retrieved_doc_ids)
    doc_recall = len(expected_set & retrieved_set) / len(expected_set)
    mrr = 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected_set:
            mrr = 1.0 / rank
            break
    extra_non_gold = len(retrieved_set - expected_set)
    return doc_recall, mrr, extra_non_gold


def compute_citation_precision(
    cited_doc_ids: list[str],
    retrieved_doc_ids: list[str],
) -> tuple[float | None, int]:
    if not cited_doc_ids:
        return None, 0
    retrieved_set = set(retrieved_doc_ids)
    valid = sum(1 for cid in cited_doc_ids if cid in retrieved_set)
    return valid / len(cited_doc_ids), len(cited_doc_ids) - valid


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
    judge_model: str,
) -> CorrectnessVerdict:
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
        "model": judge_model,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": "low"
    }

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
    judge_model: str,
) -> float:
    if not answer_facts:
        return 1.0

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
        "model": judge_model,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": "low"
    }

    async with suppress_tracing():
        resp = await openai_client.chat.completions.create(**kwargs)
    verdict = CompletenessVerdict.model_validate_json(resp.choices[0].message.content or "{}")
    by_idx = {r.fact_index: r.supported for r in verdict.fact_results}
    supported_count = sum(1 for i in range(len(answer_facts)) if by_idx.get(i, False))
    return supported_count / len(answer_facts)


async def run_benchmark(
    level_label: str,
    run_id: str,
    rag_fn: Callable[[dict], Awaitable[RAGResponse]],
    openai_client: AsyncOpenAI,
    limit: int | None = None,
    concurrency: int = 5,
    baseline_path: Path | None = None,
) -> list[dict]:
    """Run any RAG function against Dev questions, score it, save JSONL, and print deltas."""
    judge_model = os.getenv("JUDGE_MODEL", JUDGE_MODEL)
    all_rows = [
        json.loads(line)
        for line in DEV_QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None and limit < len(all_rows):
        step = len(all_rows) / limit
        rows = [all_rows[int(i * step)] for i in range(limit)]
    else:
        rows = all_rows

    semaphore = asyncio.Semaphore(concurrency)
    t_wall_start = time.perf_counter()

    async def _eval_one(row: dict) -> dict:
        async with semaphore:
            rag = await rag_fn(row)
            expected_docs = row.get("expected_doc_ids") or []
            answer_facts = row.get("answer_facts") or []

            doc_recall, mrr, extra_non_gold = compute_retrieval_metrics(
                rag.retrieved_doc_ids, expected_docs
            )
            cit_prec, fabricated_cits = compute_citation_precision(
                rag.cited_doc_ids, rag.retrieved_doc_ids
            )
            clean_answer = strip_citations(rag.answer)
            corr_verdict, completeness = await asyncio.gather(
                judge_correctness(
                    openai_client,
                    row["question"],
                    row["gold_answer"],
                    clean_answer,
                    row["question_type"],
                    judge_model,
                ),
                judge_completeness(
                    openai_client,
                    row["question"],
                    answer_facts,
                    clean_answer,
                    judge_model,
                ),
            )
            overall = (1.0 if corr_verdict.is_correct else 0.0) * completeness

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

    tasks = [_eval_one(row) for row in rows]
    results: list[dict] = []
    for idx, fut in enumerate(asyncio.as_completed(tasks), start=1):
        rec = await fut
        results.append(rec)
        if idx % 10 == 0 or idx == len(rows):
            running = mean([r["overall_score"] for r in results]) * 100
            print(f"  Progress: {idx:>3}/{len(rows)} | Running Overall Score: {running:5.1f}%")

    wall_s = time.perf_counter() - t_wall_start
    EVAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"limit{limit}" if limit else "dev150"
    out_path = EVAL_OUTPUT_DIR / f"{run_id}_{suffix}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Load baseline results (if provided and same question count) for Delta display
    base_by_cat: dict[str, list[dict]] = defaultdict(list)
    base_rows: list[dict] = []
    if baseline_path and baseline_path.exists():
        base_rows = [
            json.loads(line)
            for line in baseline_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for b in base_rows:
            base_by_cat[b["question_type"]].append(b)

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_cat[r["question_type"]].append(r)

    print("\n" + "=" * 108)
    print(f"{level_label} ({len(results)} Dev Qs | judge={judge_model})")
    print("=" * 108)
    print(
        f"{'Category':<25} {'N':>3} | {'Overall':>7} {'ΔBase':>7} {'Correct':>7} {'Compl.':>7} | "
        f"{'Recall':>7} {'ΔRec':>7} {'MRR':>6} {'ExtraDocs':>9}"
    )
    print("-" * 108)

    for cat in sorted(by_cat.keys()):
        grp = by_cat[cat]
        ov = mean([r["overall_score"] for r in grp]) * 100
        co = mean([1.0 if r["correct"] else 0.0 for r in grp]) * 100
        cm = mean([r["completeness"] for r in grp]) * 100

        recalls = [r["doc_recall"] for r in grp if r["doc_recall"] is not None]
        mrrs = [r["mrr"] for r in grp if r["mrr"] is not None]
        extras = [float(r["extra_non_gold_docs"]) for r in grp if r["extra_non_gold_docs"] is not None]

        d_ov_s, d_rec_s = "    n/a", "    n/a"
        if base_by_cat.get(cat) and not limit:
            b_grp = base_by_cat[cat]
            b_ov = mean([b["overall_score"] for b in b_grp]) * 100
            d_ov_s = f"{ov - b_ov:+6.1f}%"
            b_recs = [b["doc_recall"] for b in b_grp if b["doc_recall"] is not None]
            if recalls and b_recs:
                d_rec_s = f"{(mean(recalls) - mean(b_recs)) * 100:+6.1f}%"

        rec_s = f"{mean(recalls) * 100:6.1f}%" if recalls else "    n/a"
        mrr_s = f"{mean(mrrs):6.3f}" if mrrs else "   n/a"
        ext_s = f"{mean(extras):9.2f}" if extras else "      n/a"
        print(
            f"{cat:<25} {len(grp):>3} | {ov:6.1f}% {d_ov_s:>7} {co:6.1f}% {cm:6.1f}% | "
            f"{rec_s} {d_rec_s:>7} {mrr_s} {ext_s}"
        )

    all_recalls = [r["doc_recall"] for r in results if r["doc_recall"] is not None]
    all_mrrs = [r["mrr"] for r in results if r["mrr"] is not None]
    all_extras = [float(r["extra_non_gold_docs"]) for r in results if r["extra_non_gold_docs"] is not None]
    all_cit_prec = [r["citation_precision"] for r in results if r["citation_precision"] is not None]
    total_fab = sum(r["fabricated_citations"] for r in results)

    ov_all = mean([r["overall_score"] for r in results]) * 100
    rec_all = mean(all_recalls) * 100
    d_ov_all, d_rec_all = "    n/a", "    n/a"
    if base_rows and not limit:
        b_ov_all = mean([b["overall_score"] for b in base_rows]) * 100
        b_recs_all = [b["doc_recall"] for b in base_rows if b["doc_recall"] is not None]
        d_ov_all = f"{ov_all - b_ov_all:+6.1f}%"
        d_rec_all = f"{rec_all - mean(b_recs_all) * 100:+6.1f}%"

    print("-" * 108)
    print(
        f"{'OVERALL / MEAN':<25} {len(results):>3} | {ov_all:6.1f}% {d_ov_all:>7} "
        f"{mean([1.0 if r['correct'] else 0.0 for r in results]) * 100:6.1f}% "
        f"{mean([r['completeness'] for r in results]) * 100:6.1f}% | "
        f"{rec_all:6.1f}% {d_rec_all:>7} {mean(all_mrrs):6.3f} {mean(all_extras):9.2f}"
    )
    print("=" * 108)

    lat_total = [r["total_ms"] for r in results]
    lat_embed = [r["embed_ms"] for r in results]
    lat_ret = [r["retrieve_ms"] for r in results]
    lat_llm = [r["generate_ms"] for r in results]

    print("\nCITATIONS, LATENCY & ARTIFACTS:")
    print(
        f"  Avg unique docs in context : {mean([float(r['unique_docs_retrieved']) for r in results]):.2f} | "
        f"Citation Precision: {mean(all_cit_prec) * 100:.1f}% | Fabricated: {total_fab}"
    )
    print(
        f"  End-to-End Latency         : P50={percentile(lat_total, 50):.0f}ms | "
        f"P95={percentile(lat_total, 95):.0f}ms | P99={percentile(lat_total, 99):.0f}ms"
    )
    print(
        f"  Stage P50 Breakdown        : embed={percentile(lat_embed, 50):.0f}ms | "
        f"retrieve={percentile(lat_ret, 50):.0f}ms | llm={percentile(lat_llm, 50):.0f}ms"
    )
    print(f"  Eval Wall Time: {wall_s:.1f}s | Saved -> {out_path}")
    return results
