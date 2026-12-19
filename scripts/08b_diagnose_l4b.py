"""
Level 4B Post-Mortem Diagnostic:
Compares L4B against L4A on the exact same 150 Dev questions and inspects:
  1. Failure bucket shift (L4A -> L4B)
  2. Every failed `project_related` question (recall, context tokens, judge reason)
  3. `completeness` regressions and all 3 `high_level` failures
  4. ROI audit of all Fast-Path -> LangGraph escalated queries
  5. Remaining retrieval misses (`Recall < 1.0`) and 20K context budget pressure

Run with:
    uv run python scripts/08b_diagnose_l4b.py
"""

from collections import Counter
import json
from pathlib import Path

L4A_PATH = Path("data/evals/l4_tiered_langgraph_dev150.jsonl")
L4B_PATH = Path("data/evals/l4b_fullctx_tiered_dev150.jsonl")
L4B_DIAG_PATH = Path("data/evals/l4b_diag_dev150.jsonl")


def load_by_qid(path: Path) -> dict[str, dict]:
    return {
        row["question_id"]: row
        for row in (
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def classify_bucket(r: dict) -> str:
    """Bucket a single eval record by root-cause regime (Retrieval vs. Generation)."""
    if r["overall_score"] >= 0.999:
        return "perfect_score"
    recall = r["doc_recall"]
    if recall is None:
        return "no_expected_docs_failure"
    if recall == 0.0:
        return "total_retrieval_miss (Recall=0)"
    if recall < 1.0:
        return "partial_retrieval_miss (0<Recall<1)"
    if not r["correct"]:
        return "full_recall_but_incorrect"
    return "full_recall_correct_but_incomplete"


def fmt_rec(val: float | None) -> str:
    return f"{val * 100:5.1f}%" if val is not None else "   n/a"


def main() -> None:
    l4a = load_by_qid(L4A_PATH)
    l4b = load_by_qid(L4B_PATH)
    diag = load_by_qid(L4B_DIAG_PATH)

    # -----------------------------------------------------------------------
    # 1. Side-by-Side Failure Bucket Shift (L4A -> L4B)
    # -----------------------------------------------------------------------
    b_a = Counter(classify_bucket(r) for r in l4a.values())
    b_b = Counter(classify_bucket(r) for r in l4b.values())

    bucket_order = [
        "perfect_score",
        "full_recall_correct_but_incomplete",
        "full_recall_but_incorrect",
        "partial_retrieval_miss (0<Recall<1)",
        "total_retrieval_miss (Recall=0)",
        "no_expected_docs_failure",
    ]

    print("=" * 84)
    print(f"1. FAILURE DECOMPOSITION SHIFT: L4A -> L4B ({len(l4b)} Dev Questions)")
    print("=" * 84)
    print(f"  {'Failure Bucket':<40} {'L4A':>6} {'L4B':>6} {'Delta':>7} {'L4B %':>8}")
    print("  " + "-" * 72)
    for key in bucket_order:
        va, vb = b_a[key], b_b[key]
        print(
            f"  {key:<40} {va:>6} {vb:>6} {vb - va:>+7} {vb / len(l4b) * 100:>7.1f}%"
        )

    # Context budget pressure check: did the 20K cap truncate or drop docs?
    near_cap = sum(1 for d in diag.values() if d["context_tokens"] >= 17_000)
    used_fallback = sum(1 for d in diag.values() if d["fallback_chunk_doc_count"] > 0)
    # Compare unique docs included in context vs. 10 reranked chunks; low unique docs
    # on multi-doc queries indicates chunk crowding or budget cutoff.
    print(
        f"\n  Context Budget Check: >=17K tokens={near_cap}/150 | "
        f"Chunk-fallback triggered={used_fallback}/150"
    )

    # -----------------------------------------------------------------------
    # 2. Deep Dive: Every Non-Perfect `project_related` Question
    # -----------------------------------------------------------------------
    proj_rows = [
        r for r in l4b.values()
        if r["question_type"] == "project_related" and r["overall_score"] < 0.999
    ]
    proj_rows.sort(key=lambda r: (r["overall_score"], r["completeness"]))

    print("\n" + "=" * 84)
    print(f"2. PROJECT_RELATED FAILURES (n={len(proj_rows)} / 12)")
    print("=" * 84)
    for r in proj_rows:
        qid = r["question_id"]
        ra = l4a[qid]
        d = diag[qid]
        exp_n = len(r["expected_doc_ids"])
        hit_n = len(set(r["expected_doc_ids"]) & set(r["retrieved_doc_ids"]))
        print(
            f"  [{qid}] Ov: {ra['overall_score']:.2f}->{r['overall_score']:.2f} | "
            f"Corr={int(r['correct'])} Compl={r['completeness']:.2f} | "
            f"Docs={hit_n}/{exp_n} (in_ctx={r['unique_docs_retrieved']}) | "
            f"Toks={d['context_tokens']:,} ({d['full_doc_count']}F/{d['fallback_chunk_doc_count']}C) | "
            f"Route={d['route']}(ref={int(d['reflection_triggered'])})"
        )
        print(f"    Q      : {r['question']}")
        print(f"    Reason : {r['correct_reason']}")

    # -----------------------------------------------------------------------
    # 3. `completeness` Failures & All `high_level` Questions
    # -----------------------------------------------------------------------
    print("\n" + "=" * 84)
    print("3. COMPLETENESS & HIGH_LEVEL AUDIT")
    print("=" * 84)
    for cat in ("completeness", "high_level"):
        cat_rows = [r for r in l4b.values() if r["question_type"] == cat]
        cat_rows.sort(key=lambda r: r["overall_score"])
        print(f"\n  --- {cat.upper()} (n={len(cat_rows)}) ---")
        for r in cat_rows:
            qid = r["question_id"]
            ra = l4a[qid]
            d = diag[qid]
            exp_n = len(r["expected_doc_ids"])
            hit_n = len(set(r["expected_doc_ids"]) & set(r["retrieved_doc_ids"])) if exp_n else 0
            rec_str = f"{hit_n}/{exp_n}" if exp_n else "n/a"
            print(
                f"  [{qid}] Ov: {ra['overall_score']:.2f}->{r['overall_score']:.2f} | "
                f"Corr={int(r['correct'])} Compl={r['completeness']:.2f} | "
                f"Gold={rec_str} | Route={d['route']}(p={d['router_prob']:.2f}, ref={int(d['reflection_triggered'])}) | "
                f"Toks={d['context_tokens']:,}"
            )
            print(f"    Q      : {r['question']}")
            print(f"    Reason : {r['correct_reason']}")

    # -----------------------------------------------------------------------
    # 4. ROI Audit of Fast-Path -> LangGraph Escalation
    # -----------------------------------------------------------------------
    esc_rows = [
        (l4b[qid], l4a[qid], d)
        for qid, d in diag.items()
        if d["route"] == "escalated"
    ]
    esc_rows.sort(key=lambda t: (t[0]["question_type"], t[2]["fast_top1_score"] or 0.0))

    print("\n" + "=" * 84)
    print(f"4. FAST-PATH ESCALATION ROI AUDIT (n={len(esc_rows)})")
    print("=" * 84)
    print(
        f"  {'Category':<18} {'FastTop1':>8} {'Refl':>4} {'SkipL':>5} | "
        f"{'L4A Ov':>6} {'L4B Ov':>6} {'L4A Rec':>7} {'L4B Rec':>7} | {'Lat(ms)':>7}"
    )
    print("  " + "-" * 80)
    for rb, ra, d in esc_rows:
        f_score = d["fast_top1_score"] if d["fast_top1_score"] is not None else -1.0
        print(
            f"  {rb['question_type']:<18} {f_score:>8.3f} {int(d['reflection_triggered']):>4} "
            f"{int(d['reflection_skipped_low_score']):>5} | "
            f"{ra['overall_score']:>6.2f} {rb['overall_score']:>6.2f} "
            f"{fmt_rec(ra['doc_recall']):>7} {fmt_rec(rb['doc_recall']):>7} | "
            f"{rb['total_ms']:>7.0f}"
        )

    # -----------------------------------------------------------------------
    # 5. Summary of Remaining `basic` & `semantic` Failures (Top Regressions/Misses)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 84)
    print("5. REMAINING TOTAL RETRIEVAL MISSES (Recall = 0.0) IN L4B")
    print("=" * 84)
    total_misses = [r for r in l4b.values() if r["doc_recall"] == 0.0]
    for r in total_misses:
        d = diag[r["question_id"]]
        print(
            f"  [{r['question_type']}] route={d['route']} (p={d['router_prob']:.2f}, "
            f"ref={int(d['reflection_triggered'])}) | {r['question']}"
        )

    # Also summarize the 15-20 biggest Full-Recall-Incorrect failures outside project_related
    full_rec_wrong = [
        r for r in l4b.values()
        if r["doc_recall"] == 1.0
        and not r["correct"]
        and r["question_type"] != "project_related"
    ]
    print("\n" + "=" * 84)
    print(f"6. FULL-RECALL BUT INCORRECT (EXCL. project_related) (n={len(full_rec_wrong)})")
    print("=" * 84)
    for r in full_rec_wrong[:8]:
        d = diag[r["question_id"]]
        print(
            f"  [{r['question_type']}] Compl={r['completeness']:.2f} | "
            f"Toks={d['context_tokens']:,} | {r['question']}"
        )
        print(f"    Reason: {r['correct_reason']}")


if __name__ == "__main__":
    main()
