"""
Level 3 Post-Mortem: Diff L3 vs L2 on the exact same 150 Dev questions.

Run with:
    uv run python scripts/06b_diagnose_l3.py
"""

from collections import Counter
import json
from pathlib import Path

L2_PATH = Path("data/evals/l2_hybrid_dev150.jsonl")
L3_PATH = Path("data/evals/l3_gpt6_luna_rerank_dev150.jsonl")


def load_by_qid(path: Path) -> dict[str, dict]:
    return {
        r["question_id"]: r
        for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
        if r
    }


def main() -> None:
    l2 = load_by_qid(L2_PATH)
    l3 = load_by_qid(L3_PATH)

    buckets: Counter = Counter()
    regressed_proj_or_const: list[tuple[dict, dict]] = []
    misses: list[dict] = []
    fab_cits: list[dict] = []

    for qid, r3 in l3.items():
        r2 = l2[qid]
        if r3["fabricated_citations"] > 0:
            fab_cits.append(r3)

        if r3["overall_score"] >= 0.999:
            buckets["perfect_score"] += 1
        elif r3["doc_recall"] is None:
            buckets["no_expected_docs_failure"] += 1
        elif r3["doc_recall"] == 0.0:
            buckets["total_retrieval_miss (Recall=0)"] += 1
            misses.append(r3)
        elif r3["doc_recall"] < 1.0:
            buckets["partial_retrieval_miss (0<Recall<1)"] += 1
        elif not r3["correct"]:
            buckets["full_recall_but_incorrect"] += 1
        else:
            buckets["full_recall_correct_but_incomplete"] += 1

        if (
            r3["question_type"] in ("project_related", "constrained")
            and r3["overall_score"] < r2["overall_score"] - 0.05
        ):
            regressed_proj_or_const.append((r2, r3))

    print("=" * 78)
    print(f"LEVEL 3 FAILURE DECOMPOSITION ({len(l3)} Dev Qs)")
    print("=" * 78)
    for k, v in buckets.most_common():
        print(f"  {k:<42} : {v:>3} ({v / len(l3) * 100:5.1f}%)")

    print(f"\n--- REGRESSIONS IN project_related & constrained (n={len(regressed_proj_or_const)}) ---")
    for r2, r3 in regressed_proj_or_const:
        print(
            f"  [{r3['question_type']}] {r3['overall_score']:.2f} (was {r2['overall_score']:.2f}) | "
            f"Recall={r3['doc_recall']:.2f} (was {r2['doc_recall']:.2f}) | "
            f"ExpDocs={len(r3['expected_doc_ids'])}"
        )
        print(f"    Q: {r3['question']}")
        print(f"    L3 Judge Reason: {r3['correct_reason']}")

    print(f"\n--- REMAINING TOTAL RETRIEVAL MISSES (n={len(misses)}) ---")
    for r in misses:
        print(f"  [{r['question_type']}] {r['question']}")

    print(f"\n--- FABRICATED CITATIONS (n={len(fab_cits)}) ---")
    for r in fab_cits:
        bad = sorted(set(r["cited_doc_ids"]) - set(r["retrieved_doc_ids"]))
        print(f"  [{r['question_type']}] bad={bad} | retrieved_sample={r['retrieved_doc_ids'][:2]}")


if __name__ == "__main__":
    main()
