"""
Level 1 Post-Mortem Diagnostic: Categorizes every failed question in
data/evals/l1_dense_dev150.jsonl into actionable engineering buckets.

Run with:
    uv run python scripts/03b_diagnose_l1.py
"""

from collections import Counter
import json
from pathlib import Path

EVAL_PATH = Path("data/evals/l1_dense_dev150.jsonl")


def main() -> None:
    rows = [
        json.loads(line)
        for line in EVAL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    buckets: Counter = Counter()
    examples: dict[str, list[dict]] = {
        "total_retrieval_miss": [],
        "partial_retrieval_miss": [],
        "full_recall_wrong_answer": [],
        "full_recall_incomplete": [],
        "fabricated_citation": [],
    }

    for r in rows:
        if r["fabricated_citations"] > 0:
            examples["fabricated_citation"].append(r)

        # Skip perfect answers (Overall == 1.0)
        if r["overall_score"] >= 0.999:
            buckets["perfect_score"] += 1
            continue

        recall = r["doc_recall"]
        if recall is None:
            # Categories without expected_doc_ids (high_level / info_not_found)
            buckets["no_expected_docs_failure"] += 1
        elif recall == 0.0:
            buckets["total_retrieval_miss (Recall=0)"] += 1
            examples["total_retrieval_miss"].append(r)
        elif recall < 1.0:
            buckets["partial_retrieval_miss (0<Recall<1)"] += 1
            examples["partial_retrieval_miss"].append(r)
        elif not r["correct"]:
            buckets["full_recall_but_incorrect"] += 1
            examples["full_recall_wrong_answer"].append(r)
        else:
            buckets["full_recall_correct_but_incomplete"] += 1
            examples["full_recall_incomplete"].append(r)

    print("=" * 78)
    print(f"LEVEL 1 FAILURE DECOMPOSITION ({len(rows)} Dev Questions)")
    print("=" * 78)
    for name, count in buckets.most_common():
        print(f"  {name:<42} : {count:>3} ({count / len(rows) * 100:5.1f}%)")

    # Show 3 concrete Total Retrieval Misses to verify whether lexical/exact terms
    # are present in the question (our hypothesis for Level 2 Hybrid Search).
    print("\n--- SAMPLE TOTAL RETRIEVAL MISSES (Recall = 0.0) ---")
    for r in examples["total_retrieval_miss"][:4]:
        print(f"  [{r['question_type']}] {r['question']}")
        print(f"     Expected : {r['expected_doc_ids']}")
        print(f"     Retrieved: {r['retrieved_doc_ids'][:4]} ...")

    # Show 2 Full-Recall-But-Incorrect examples (Regime B/C).
    print("\n--- SAMPLE FULL-RECALL FAILURES (Recall = 1.0, Correct = False) ---")
    for r in examples["full_recall_wrong_answer"][:3]:
        print(f"  [{r['question_type']}] {r['question']}")
        print(f"     Judge reason: {r['correct_reason']}")

    # Show the 1 fabricated citation so we see HOW the LLM hallucinated a doc_id.
    if examples["fabricated_citation"]:
        print("\n--- FABRICATED CITATION TRACE ---")
        r = examples["fabricated_citation"][0]
        bad = set(r["cited_doc_ids"]) - set(r["retrieved_doc_ids"])
        print(f"  [{r['question_type']}] {r['question']}")
        print(f"  Fabricated ID(s): {bad}")


if __name__ == "__main__":
    main()
