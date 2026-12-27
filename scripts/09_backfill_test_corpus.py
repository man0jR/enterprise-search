"""
Surgical Additive Backfill for `test_questions.jsonl` Gold Docs + Noise Distractors.

What this script does:
  1. Audits `enterprise_l2_hybrid` to find every `doc_id` already indexed (~20,000 docs)
     and computes the exact set of missing `expected_doc_ids` from `test_questions.jsonl`
     (470 docs).
  2. Performs a single pass over `onyx-dot-app/EnterpriseRAG-Bench` ("documents" / "test")
     collecting:
       - 100% of the missing Test gold documents, plus
       - `K` uniform random distractor documents via Algorithm R reservoir sampling
         (preserving the natural 9-source enterprise noise distribution in O(K) memory).
  3. Persists the selected backfill corpus to `data/test_backfill_corpus.jsonl` so the
     exact selection is reproducible and re-runs skip scanning Hugging Face.
  4. Chunks at 512 tokens / 64-token overlap (`cl100k_base`), embeds with
     `text-embedding-3-small` + `Qdrant/bm25`, and upserts into `enterprise_l2_hybrid`
     with deterministic UUIDv5 IDs and `wait=True` (zero silent drops).
  5. Verifies 100% coverage of `test_questions.jsonl` gold docs directly in Qdrant.

Usage:
    # Step 1: Dry run ($0 cost) — selects docs, prints schema parity check & exact cost
    uv run python scripts/09_backfill_test_corpus.py --noise-docs 5000 --dry-run

    # Step 2: Execute backfill (reuses saved data/test_backfill_corpus.jsonl automatically)
    uv run python scripts/09_backfill_test_corpus.py --noise-docs 5000
"""

import argparse
import asyncio
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import time
import uuid

from datasets import load_dataset
from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, InternalServerError, RateLimitError
from qdrant_client import QdrantClient, models
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter
import tiktoken

from enterprise_search.rag_l2 import BM25_MODEL_NAME, COLLECTION_NAME

# Match Level 1A / Level 2 indexing constants verbatim
DATASET_NAME = "onyx-dot-app/EnterpriseRAG-Bench"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_COST_PER_1M_TOKENS = 0.02
CHUNK_SIZE_TOKENS = 512
CHUNK_OVERLAP_TOKENS = 64

TEST_SPLIT_PATH = Path("data/splits/test_questions.jsonl")
DEFAULT_BACKFILL_JSONL = Path("data/test_backfill_corpus.jsonl")


@dataclass(frozen=True)
class ChunkRecord:
    point_id: str
    doc_id: str
    source_type: str
    title: str
    chunk_index: int
    total_chunks: int
    text: str
    token_count: int


# ---------------------------------------------------------------------------
# 1. Qdrant Inspection & Preflight Schema Verification
# ---------------------------------------------------------------------------
def fetch_indexed_doc_ids(qdrant: QdrantClient, collection: str) -> tuple[int, set[str]]:
    """Scroll all existing `doc_id`s from Qdrant so we never duplicate or overwrite them."""
    if not qdrant.collection_exists(collection):
        raise SystemExit(f"Collection '{collection}' does not exist in Qdrant.")

    info = qdrant.get_collection(collection)
    doc_ids: set[str] = set()
    offset = None
    while True:
        records, offset = qdrant.scroll(
            collection_name=collection,
            limit=2000,
            offset=offset,
            with_payload=["doc_id"],
            with_vectors=False,
        )
        if not records:
            break
        for rec in records:
            d = (rec.payload or {}).get("doc_id")
            if d:
                doc_ids.add(str(d))
        if offset is None:
            break
    return int(info.points_count or 0), doc_ids


def print_existing_schema_sample(qdrant: QdrantClient, collection: str) -> None:
    """Print one existing Qdrant point so you can visually verify 100% payload/vector parity."""
    sample, _ = qdrant.scroll(
        collection_name=collection,
        limit=1,
        with_payload=True,
        with_vectors=False,
    )
    info = qdrant.get_collection(collection)
    dense_names = list((info.config.params.vectors or {}).keys()) if isinstance(info.config.params.vectors, dict) else ["default"]
    sparse_names = list((info.config.params.sparse_vectors or {}).keys())
    print(f"[SCHEMA CHECK] dense_vectors={dense_names} | sparse_vectors={sparse_names}")
    if sample:
        pl = sample[0].payload or {}
        print(f"  existing payload keys : {sorted(pl.keys())}")
        preview = str(pl.get("text", ""))[:140].replace("\n", " ")
        print(f"  sample text prefix    : {preview!r}")


def load_expected_test_doc_ids(split_path: Path) -> set[str]:
    if not split_path.exists():
        raise SystemExit(f"Missing test split file: {split_path}")
    expected: set[str] = set()
    for line in split_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            expected.update(json.loads(line).get("expected_doc_ids") or [])
    return expected


# ---------------------------------------------------------------------------
# 2. Single-Pass Gold Extraction + Reservoir-Sampled Noise Selection
# ---------------------------------------------------------------------------
def select_backfill_documents(
    missing_gold_ids: set[str],
    already_indexed_ids: set[str],
    noise_count: int,
    seed: int,
    dataset_name: str,
    streaming: bool,
) -> list[dict]:
    """Select all `missing_gold_ids` plus `noise_count` uniform distractors in one pass.

    Algorithm R (reservoir sampling) guarantees every eligible non-indexed, non-gold
    document has exact probability `noise_count / eligible_seen` of being chosen while
    holding at most `noise_count` documents in RAM instead of all 511,962 rows.
    """
    print(
        f"[SCAN] Loading {dataset_name} (config='documents', split='test', streaming={streaming})..."
    )
    ds = load_dataset(dataset_name, "documents", split="test", streaming=streaming)

    rng = random.Random(seed)
    gold_docs: dict[str, dict] = {}
    noise_reservoir: list[dict] = []
    eligible_noise_seen = 0
    scanned = 0
    t0 = time.perf_counter()

    for row in ds:
        scanned += 1
        doc_id = str(row["doc_id"])

        # Skip documents already present in Qdrant
        if doc_id in already_indexed_ids:
            continue

        content = str(row.get("content") or row.get("text") or "").strip()
        if not content:
            continue

        record = {
            "doc_id": doc_id,
            "source_type": str(row.get("source_type") or "unknown"),
            "title": str(row.get("title") or ""),
            "content": content,
            "backfill_role": "test_gold" if doc_id in missing_gold_ids else "noise",
        }

        if doc_id in missing_gold_ids:
            gold_docs[doc_id] = record
        elif noise_count > 0:
            eligible_noise_seen += 1
            if len(noise_reservoir) < noise_count:
                noise_reservoir.append(record)
            else:
                # Replace a random reservoir slot with probability `noise_count / eligible_noise_seen`
                j = rng.randrange(eligible_noise_seen)
                if j < noise_count:
                    noise_reservoir[j] = record

        if scanned % 100_000 == 0:
            print(
                f"  scanned {scanned:,} rows ({time.perf_counter() - t0:.1f}s) | "
                f"gold_found={len(gold_docs)}/{len(missing_gold_ids)} | "
                f"noise_reservoir={len(noise_reservoir):,}"
            )

    still_missing = missing_gold_ids - set(gold_docs.keys())
    if still_missing:
        print(f"  WARNING: {len(still_missing)} expected test doc(s) not found in dataset: {sorted(still_missing)[:5]}")

    selected = list(gold_docs.values()) + noise_reservoir
    print(
        f"[SCAN DONE] Scanned {scanned:,} rows in {time.perf_counter() - t0:.1f}s -> "
        f"selected {len(gold_docs)} test gold + {len(noise_reservoir):,} noise = {len(selected):,} docs."
    )
    return selected


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ---------------------------------------------------------------------------
# 3. Level 1A Token Chunker (512 tokens, 64-token overlap, cl100k_base)
# ---------------------------------------------------------------------------
def chunk_document(doc: dict, enc: tiktoken.Encoding) -> list[ChunkRecord]:
    """Slice document content into 512-token windows with 64-token overlap.

    Matches `context_builder.py`'s overlap stitcher and assigns deterministic UUIDv5
    point IDs (`uuid5(NAMESPACE_URL, f"{doc_id}:{chunk_index}")`) so retries are idempotent.
    """
    text = str(doc.get("content") or doc.get("text") or "").strip()
    if not text:
        return []

    token_ids = enc.encode(text, disallowed_special=())
    if not token_ids:
        return []

    step = CHUNK_SIZE_TOKENS - CHUNK_OVERLAP_TOKENS
    windows: list[list[int]] = []
    start = 0
    while start < len(token_ids):
        end = min(start + CHUNK_SIZE_TOKENS, len(token_ids))
        windows.append(token_ids[start:end])
        if end >= len(token_ids):
            break
        start += step

    doc_id = doc["doc_id"]
    source_type = doc["source_type"]
    title = doc["title"]
    total = len(windows)

    chunks: list[ChunkRecord] = []
    for idx, tok_slice in enumerate(windows):
        chunk_text = enc.decode(tok_slice).strip()
        if not chunk_text:
            continue
        chunks.append(
            ChunkRecord(
                point_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{idx}")),
                doc_id=doc_id,
                source_type=source_type,
                title=title,
                chunk_index=idx,
                total_chunks=total,
                text=chunk_text,
                token_count=len(tok_slice),
            )
        )
    return chunks


# ---------------------------------------------------------------------------
# 4. Async Dense Embedding + Local BM25 + Safe Qdrant Upsert (`wait=True`)
# ---------------------------------------------------------------------------
@retry(
    retry=retry_if_exception_type(
        (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)
    ),
    wait=wait_exponential_jitter(multiplier=0.5, max=20.0),
    stop=stop_after_attempt(6),
    reraise=True,
)
async def _embed_dense_batch(
    openai_client: AsyncOpenAI,
    texts: list[str],
    sem: asyncio.Semaphore,
) -> list[list[float]]:
    """Embed one batch of chunks (<= 128 chunks = <= 65K tokens, safely under 300K limit)."""
    async with sem:
        resp = await openai_client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    # Sort by `.index` defensively to guarantee 1:1 alignment with input `texts`
    return [item.embedding for item in sorted(resp.data, key=lambda d: d.index)]


async def index_chunks_to_qdrant(
    chunks: list[ChunkRecord],
    qdrant: QdrantClient,
    collection: str,
    embed_batch_size: int = 128,
    embed_concurrency: int = 4,
    upsert_batch_size: int = 256,
) -> None:
    """Embed dense + sparse vectors in bounded windows and upsert synchronously (`wait=True`)."""
    openai_client = AsyncOpenAI()
    bm25_model = SparseTextEmbedding(model_name=BM25_MODEL_NAME)
    sem = asyncio.Semaphore(embed_concurrency)

    # Process in super-batches (e.g. 512 chunks = 4 parallel OpenAI calls) so progress commits
    # steadily to Qdrant and a Ctrl+C loses at most one window.
    window_size = embed_batch_size * embed_concurrency
    total = len(chunks)
    done = 0
    t0 = time.perf_counter()

    try:
        for w_start in range(0, total, window_size):
            window = chunks[w_start : w_start + window_size]

            # 1. Parallel OpenAI dense embeddings
            sub_batches = [
                window[i : i + embed_batch_size]
                for i in range(0, len(window), embed_batch_size)
            ]
            dense_nested = await asyncio.gather(
                *(_embed_dense_batch(openai_client, [c.text for c in sb], sem) for sb in sub_batches)
            )
            dense_vecs = [vec for group in dense_nested for vec in group]

            # 2. Local BM25 sparse embeddings
            # NOTE: Use `.embed()` (document-side TF/length norm), NOT `.query_embed()`.
            sparse_vecs = list(bm25_model.embed([c.text for c in window]))

            # 3. Assemble Qdrant PointStructs matching `enterprise_l2_hybrid` schema
            points = [
                models.PointStruct(
                    id=chunk.point_id,
                    vector={
                        "dense": dense_vec,
                        "sparse": models.SparseVector(
                            indices=sparse_vec.indices.tolist(),
                            values=sparse_vec.values.tolist(),
                        ),
                    },
                    payload={
                        "doc_id": chunk.doc_id,
                        "source_type": chunk.source_type,
                        "title": chunk.title,
                        "chunk_index": chunk.chunk_index,
                        "total_chunks": chunk.total_chunks,
                        "text": chunk.text,
                    },
                )
                for chunk, dense_vec, sparse_vec in zip(window, dense_vecs, sparse_vecs, strict=True)
            ]

            # 4. Upsert with `wait=True` so Qdrant confirms persistence before advancing
            for u_start in range(0, len(points), upsert_batch_size):
                qdrant.upsert(
                    collection_name=collection,
                    points=points[u_start : u_start + upsert_batch_size],
                    wait=True,
                )

            done += len(window)
            elapsed = time.perf_counter() - t0
            rate = done / elapsed if elapsed > 0 else 0.0
            eta_s = (total - done) / rate if rate > 0 else 0.0
            print(
                f"  [UPSERT] {done:,}/{total:,} chunks ({done / total * 100:5.1f}%) | "
                f"{rate:,.0f} chunks/s | ETA {eta_s:.0f}s"
            )
    finally:
        await openai_client.close()


# ---------------------------------------------------------------------------
# 5. Fast Filtered Post-Backfill Verification
# ---------------------------------------------------------------------------
def verify_test_coverage(qdrant: QdrantClient, collection: str, expected_docs: set[str]) -> None:
    """Confirm 100% of `test_questions.jsonl` gold docs exist in Qdrant via filtered scroll."""
    found: set[str] = set()
    offset = None
    while True:
        records, offset = qdrant.scroll(
            collection_name=collection,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchAny(any=list(expected_docs)),
                    )
                ]
            ),
            limit=1000,
            offset=offset,
            with_payload=["doc_id"],
            with_vectors=False,
        )
        if not records:
            break
        for rec in records:
            d = (rec.payload or {}).get("doc_id")
            if d:
                found.add(str(d))
        if offset is None:
            break

    missing = expected_docs - found
    info = qdrant.get_collection(collection)
    print("\n" + "=" * 72)
    print("POST-BACKFILL INTEGRITY REPORT")
    print("=" * 72)
    print(f"  Collection            : {collection}")
    print(f"  Total Points in Index : {info.points_count:,}")
    print(f"  Test Gold Coverage    : {len(found)}/{len(expected_docs)} (missing={len(missing)})")
    if missing:
        print(f"  STILL MISSING         : {sorted(missing)[:5]}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
async def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Backfill missing test_questions.jsonl gold docs + noise distractors into Qdrant."
    )
    parser.add_argument(
        "--noise-docs",
        type=int,
        default=5000,
        help="Number of additional random distractor documents to add alongside the 470 test gold docs.",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for reproducible noise sampling.")
    parser.add_argument(
        "--backfill-jsonl",
        type=Path,
        default=DEFAULT_BACKFILL_JSONL,
        help="Local cache file storing the selected backfill documents.",
    )
    parser.add_argument(
        "--rebuild-selection",
        action="store_true",
        help="Ignore any existing `--backfill-jsonl` cache and re-scan Hugging Face.",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Stream dataset over HTTP instead of using/downloading local Hugging Face Arrow cache.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Select & chunk documents and print exact token/cost estimate without embedding or upserting.",
    )
    parser.add_argument("--embed-batch-size", type=int, default=128)
    parser.add_argument("--embed-concurrency", type=int, default=4)
    args = parser.parse_args()

    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant = QdrantClient(url=qdrant_url, timeout=60.0)

    print(f"[1/4] Auditing Qdrant collection '{COLLECTION_NAME}' at {qdrant_url}...")
    existing_pts, indexed_doc_ids = fetch_indexed_doc_ids(qdrant, COLLECTION_NAME)
    print(f"  Currently indexed: {existing_pts:,} points across {len(indexed_doc_ids):,} unique docs.")
    print_existing_schema_sample(qdrant, COLLECTION_NAME)

    expected_test_docs = load_expected_test_doc_ids(TEST_SPLIT_PATH)
    missing_gold = expected_test_docs - indexed_doc_ids
    print(
        f"  Test split gold docs: {len(expected_test_docs)} total | "
        f"{len(expected_test_docs) - len(missing_gold)} already in Qdrant | "
        f"{len(missing_gold)} missing."
    )

    # Load cached selection if present (unless --rebuild-selection), else scan Hugging Face
    if args.backfill_jsonl.exists() and not args.rebuild_selection:
        print(f"\n[2/4] Reusing saved backfill corpus: {args.backfill_jsonl}")
        selected_docs = load_jsonl(args.backfill_jsonl)
    else:
        print(f"\n[2/4] Selecting {len(missing_gold)} missing gold docs + {args.noise_docs:,} noise docs...")
        selected_docs = select_backfill_documents(
            missing_gold_ids=missing_gold,
            already_indexed_ids=indexed_doc_ids,
            noise_count=args.noise_docs,
            seed=args.seed,
            dataset_name=DATASET_NAME,
            streaming=args.streaming,
        )
        save_jsonl(args.backfill_jsonl, selected_docs)
        print(f"  Saved reproducible backfill list to {args.backfill_jsonl}")

    # Filter out any docs already committed to Qdrant (enables seamless resume after interruption)
    pending_docs = [d for d in selected_docs if d["doc_id"] not in indexed_doc_ids]
    if not pending_docs:
        print("\nAll selected backfill documents are already indexed in Qdrant!")
        verify_test_coverage(qdrant, COLLECTION_NAME, expected_test_docs)
        return

    role_counts = Counter(d.get("backfill_role", "unknown") for d in pending_docs)
    source_counts = Counter(d.get("source_type", "unknown") for d in pending_docs)
    print(f"  Pending docs to index : {len(pending_docs):,} ({dict(role_counts)})")
    print(f"  Source distribution   : {dict(source_counts.most_common())}")

    # Chunk all pending docs with exact Level 1A settings
    print("\n[3/4] Chunking pending documents (512 tokens / 64 overlap, cl100k_base)...")
    enc = tiktoken.get_encoding("cl100k_base")
    all_chunks: list[ChunkRecord] = []
    for doc in pending_docs:
        all_chunks.extend(chunk_document(doc, enc))

    total_tokens = sum(c.token_count for c in all_chunks)
    est_cost = (total_tokens / 1_000_000.0) * EMBEDDING_COST_PER_1M_TOKENS
    print(
        f"  Produced {len(all_chunks):,} chunks ({total_tokens:,} tokens) -> "
        f"Est. OpenAI embedding cost: ${est_cost:.4f}"
    )

    if args.dry_run:
        print("\n[DRY RUN] Stopping before OpenAI embedding and Qdrant upsert.")
        print("Verify [SCHEMA CHECK] above matches your existing chunks, then re-run without --dry-run.")
        return

    print("\n[4/4] Embedding (text-embedding-3-small + Qdrant/bm25) & upserting with wait=True...")
    await index_chunks_to_qdrant(
        chunks=all_chunks,
        qdrant=qdrant,
        collection=COLLECTION_NAME,
        embed_batch_size=args.embed_batch_size,
        embed_concurrency=args.embed_concurrency,
    )

    verify_test_coverage(qdrant, COLLECTION_NAME, expected_test_docs)


if __name__ == "__main__":
    asyncio.run(main())
