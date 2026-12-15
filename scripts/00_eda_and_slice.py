"""
Level 0: Exploratory Data Analysis (EDA), Stratified Benchmark Splitting,
and Unbiased Dev Corpus Construction for EnterpriseRAG-Bench.

Run with:
    uv run python scripts/00_eda_and_slice.py
"""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from typing import Any

from datasets import load_dataset
import tiktoken

# ---------------------------------------------------------------------------
# Configuration Constants
# ---------------------------------------------------------------------------
DATASET_ID = "onyx-dot-app/EnterpriseRAG-Bench"
SEED = 42  # Fixed seed guarantees identical splits & corpus across re-runs.
DEV_RATIO = 0.30  # 30% Dev (150 Qs for iteration) / 70% Test (350 Qs locked).
TARGET_CORPUS_SIZE = 20_000  # Fast/cheap to re-index, large enough for real noise.

DATA_DIR = Path("data")
SPLITS_DIR = DATA_DIR / "splits"
DEV_QUESTIONS_PATH = SPLITS_DIR / "dev_questions.jsonl"
TEST_QUESTIONS_PATH = SPLITS_DIR / "test_questions.jsonl"
DEV_CORPUS_PATH = DATA_DIR / "dev_corpus_20k.jsonl"


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write a list of dicts as newline-delimited JSON (JSONL).

    Why JSONL instead of one giant JSON array?
    JSONL can be streamed line-by-line during ingestion without loading
    the entire 20k-document file into memory at once.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def percentile(sorted_vals: list[int], p: float) -> int:
    """Compute nearest-rank percentile on a pre-sorted list without needing numpy."""
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, int(round((p / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


# ---------------------------------------------------------------------------
# Step 1: Load Questions & Build Stratified Dev / Held-Out Test Splits
# ---------------------------------------------------------------------------
def build_question_splits() -> tuple[list[dict], list[dict], set[str]]:
    print(f"[1/4] Loading questions from {DATASET_ID}...")
    questions_ds = load_dataset(DATASET_ID, "questions", split="test")
    all_questions = [dict(row) for row in questions_ds]

    print(f"      Loaded {len(all_questions)} questions.")
    print(f"      Question fields: {list(all_questions[0].keys())}")

    # Group by `question_type` so our split is STRATIFIED.
    # Why stratify? Rare categories like `High Level` (10 Qs) or `Info Not Found`
    # (20 Qs) could be severely under-represented in a naive random split.
    by_type: dict[str, list[dict]] = defaultdict(list)
    for q in all_questions:
        by_type[q["question_type"]].append(q)

    rng = random.Random(SEED)
    dev_questions: list[dict] = []
    test_questions: list[dict] = []

    print("\n      Question Split Summary (30% Dev / 70% Locked Test):")
    print(f"      {'Question Type':<24} {'Total':>6} {'Dev':>6} {'Test':>6}")
    print(f"      {'-' * 46}")

    # Sorting keys before iterating ensures deterministic RNG consumption
    # regardless of dict insertion order across dataset revisions.
    for q_type in sorted(by_type.keys()):
        group = by_type[q_type]
        rng.shuffle(group)
        dev_n = max(1, round(len(group) * DEV_RATIO))
        dev_part = group[:dev_n]
        test_part = group[dev_n:]

        dev_questions.extend(dev_part)
        test_questions.extend(test_part)
        print(f"      {q_type:<24} {len(group):>6} {len(dev_part):>6} {len(test_part):>6}")

    write_jsonl(DEV_QUESTIONS_PATH, dev_questions)
    write_jsonl(TEST_QUESTIONS_PATH, test_questions)

    # Collect every ground-truth doc_id required to answer the Dev questions.
    # Note: Categories like `Info Not Found` and `High Level` have empty lists,
    # so `or []` guards against None values.
    dev_gold_doc_ids: set[str] = {
        doc_id
        for q in dev_questions
        for doc_id in (q.get("expected_doc_ids") or [])
    }

    print(f"\n      Saved {len(dev_questions)} Dev Qs  -> {DEV_QUESTIONS_PATH}")
    print(f"      Saved {len(test_questions)} Test Qs -> {TEST_QUESTIONS_PATH} (LOCKED)")
    print(f"      Unique gold doc_ids required for Dev set: {len(dev_gold_doc_ids)}")
    return dev_questions, test_questions, dev_gold_doc_ids


# ---------------------------------------------------------------------------
# Step 2: Stream 512k Docs & Build Honest 20k Dev Corpus via Reservoir Sampling
# ---------------------------------------------------------------------------
def build_dev_corpus(dev_gold_doc_ids: set[str]) -> tuple[list[dict], Counter]:
    print(f"\n[2/4] Streaming full corpus from {DATASET_ID} (this takes ~2-5 min)...")

    # `streaming=True` reads Parquet row groups over HTTP without downloading
    # the entire ~2.5 GB dataset to local disk or loading 512k rows into RAM.
    docs_stream = load_dataset(DATASET_ID, "documents", split="test", streaming=True)

    # Separate containers:
    # 1. `gold_docs`: 100% guaranteed inclusion for Dev evaluation Recall.
    # 2. `reservoir`: Uniform random sample of all OTHER docs (the "haystack").
    gold_docs: dict[str, dict] = {}
    bg_capacity = max(0, TARGET_CORPUS_SIZE - len(dev_gold_doc_ids))
    reservoir: list[dict] = []

    rng = random.Random(SEED)
    full_source_counts: Counter = Counter()
    total_seen = 0
    non_gold_seen = 0

    for row in docs_stream:
        total_seen += 1
        doc = {
            "doc_id": row["doc_id"],
            "source_type": row["source_type"],
            "title": row.get("title") or "",
            "content": row.get("content") or "",
        }
        full_source_counts[doc["source_type"]] += 1

        if doc["doc_id"] in dev_gold_doc_ids:
            gold_docs[doc["doc_id"]] = doc
        else:
            # --- Algorithm R (Reservoir Sampling) ---
            # Keeps an exact uniform random sample of size `bg_capacity`
            # over an unknown stream length in O(bg_capacity) memory.
            non_gold_seen += 1
            if len(reservoir) < bg_capacity:
                reservoir.append(doc)
            else:
                # Pick a random index in [0, non_gold_seen - 1].
                # Probability of replacing an existing item = bg_capacity / non_gold_seen.
                j = rng.randint(0, non_gold_seen - 1)
                if j < bg_capacity:
                    reservoir[j] = doc

        if total_seen % 50_000 == 0:
            print(
                f"      Streamed {total_seen:>7,} docs | "
                f"Gold found: {len(gold_docs)}/{len(dev_gold_doc_ids)}"
            )

    # Defensive integrity check: verify every gold doc_id actually exists in the corpus.
    missing_gold = dev_gold_doc_ids - set(gold_docs.keys())
    if missing_gold:
        print(f"      [WARNING] {len(missing_gold)} gold doc_ids not found: {list(missing_gold)[:5]}")
    else:
        print(f"      Verified: All {len(gold_docs)} Dev gold documents found!")

    dev_corpus = list(gold_docs.values()) + reservoir
    rng.shuffle(dev_corpus)  # Mix gold and background docs so ingestion order isn't biased.
    write_jsonl(DEV_CORPUS_PATH, dev_corpus)

    print(f"      Total streamed: {total_seen:,} docs")
    print(f"      Saved {len(dev_corpus):,} Dev corpus docs -> {DEV_CORPUS_PATH}")
    return dev_corpus, full_source_counts


# ---------------------------------------------------------------------------
# Step 3: Verify Distribution Fidelity & Measure Token Lengths (for Chunking)
# ---------------------------------------------------------------------------
def run_token_eda(dev_corpus: list[dict], full_source_counts: Counter) -> None:
    print("\n[3/4] Computing token distribution using OpenAI cl100k_base tokenizer...")

    # Both `text-embedding-3-small` and `text-embedding-3-large` use `cl100k_base`
    # and have an 8,191-token maximum input limit per API call.
    enc = tiktoken.get_encoding("cl100k_base")

    tokens_by_source: dict[str, list[int]] = defaultdict(list)
    dev_source_counts: Counter = Counter()
    total_tokens = 0
    over_8k_docs = 0

    for doc in dev_corpus:
        src = doc["source_type"]
        dev_source_counts[src] += 1
        full_text = f"{doc['title']}\n\n{doc['content']}"

        # CRITICAL REAL-WORLD GUARD: `disallowed_special=()`
        # Technical/AI company docs often contain literal strings like `<|endoftext|>`.
        # Without `disallowed_special=()`, tiktoken raises a ValueError and crashes ingestion!
        n_tokens = len(enc.encode(full_text, disallowed_special=()))
        tokens_by_source[src].append(n_tokens)
        total_tokens += n_tokens
        if n_tokens > 8_191:
            over_8k_docs += 1

    total_full = sum(full_source_counts.values())
    total_dev = len(dev_corpus)

    print("\n      Source Distribution & Token Length Profile (Dev 20k vs Full 512k):")
    header = (
        f"      {'Source':<15} {'Full %':>7} {'Dev %':>7} {'Dev N':>7} | "
        f"{'Min':>6} {'P50':>6} {'P90':>6} {'P99':>6} {'Max':>7}"
    )
    print(header)
    print("      " + "-" * (len(header) - 6))

    for src, full_n in full_source_counts.most_common():
        lens = sorted(tokens_by_source[src])
        full_pct = (full_n / total_full) * 100
        dev_pct = (dev_source_counts[src] / total_dev) * 100
        print(
            f"      {src:<15} {full_pct:>6.2f}% {dev_pct:>6.2f}% {dev_source_counts[src]:>7,} | "
            f"{lens[0]:>6,} {percentile(lens, 50):>6,} {percentile(lens, 90):>6,} "
            f"{percentile(lens, 99):>6,} {lens[-1]:>7,}"
        )

    # Back-of-the-envelope embedding cost projection for Level 1 planning
    cost_small = (total_tokens / 1_000_000) * 0.02   # $0.02 / 1M tokens
    cost_large = (total_tokens / 1_000_000) * 0.13   # $0.13 / 1M tokens
    print(f"\n      Total Dev Corpus Tokens : {total_tokens:,}")
    print(f"      Docs exceeding 8,191 tok: {over_8k_docs} (cannot be embedded unchunked)")
    print(f"      Est. 1x Index Cost      : ${cost_small:.3f} (3-small) | ${cost_large:.3f} (3-large)")


# ---------------------------------------------------------------------------
# Step 4: Inspect Raw Document Samples (Never Design Chunking Blind!)
# ---------------------------------------------------------------------------
def inspect_raw_samples(dev_corpus: list[dict]) -> None:
    print("\n[4/4] Sample raw documents from 3 contrasting source types:")
    target_sources = ["slack", "confluence", "fireflies"]
    shown: set[str] = set()

    for doc in dev_corpus:
        src_lower = doc["source_type"].lower()
        for target in target_sources:
            if target in src_lower and target not in shown:
                shown.add(target)
                preview = doc["content"][:350].replace("\n", "\\n")
                print(f"\n      --- [{doc['source_type']}] {doc['doc_id']} | Title: {doc['title']} ---")
                print(f"      {preview}...")
        if len(shown) == len(target_sources):
            break


if __name__ == "__main__":
    _, _, gold_ids = build_question_splits()
    corpus, full_counts = build_dev_corpus(gold_ids)
    run_token_eda(corpus, full_counts)
    inspect_raw_samples(corpus)
    print("\nLevel 0 complete! Ready to review EDA numbers and build Level 1 (Naive RAG).")