"""
Level 1A: Naive Fixed-Token Chunking + Dense Embedding Ingestion into Qdrant.

Supports safe smoke testing before indexing the full 20k corpus:
    # 1. Smoke test (200 docs, ~$0.005, ~3 seconds):
    uv run python scripts/01_ingest_dense.py --limit 200

    # 2. Full 20k Dev Corpus (~55k chunks, ~$0.55, ~2-3 minutes):
    uv run python scripts/01_ingest_dense.py
"""

import argparse
import asyncio
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
import uuid

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError
from qdrant_client import AsyncQdrantClient, models
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)
import tiktoken

# ---------------------------------------------------------------------------
# Configuration (ADR-002: Level 1 Naive Dense Baseline)
# ---------------------------------------------------------------------------
CORPUS_PATH = Path("data/dev_corpus_20k.jsonl")
CHECKPOINT_PATH = Path("data/.l1_ingested_doc_ids.txt")

COLLECTION_NAME = "enterprise_l1_dense"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536

CHUNK_SIZE_TOKENS = 512
CHUNK_OVERLAP_TOKENS = 64

# Batching & concurrency guardrails:
# - OpenAI /v1/embeddings allows up to 2,048 texts & 300,000 tokens per request.
# - Keeping each request <= 128 chunks AND <= 50,000 tokens prevents payload
#   timeouts and keeps retry blast-radius small if a single request hits a 429.
MACRO_BATCH_DOCS = 200         # Docs processed & checkpointed atomically per cycle
MAX_CHUNKS_PER_EMBED_REQ = 128
MAX_TOKENS_PER_EMBED_REQ = 50_000
MAX_CONCURRENT_EMBED_REQS = 5  # Bounded concurrency avoids triggering TPM rate limits
QDRANT_UPSERT_BATCH_SIZE = 250

# Namespace for deterministic UUIDv5 point IDs (never change once indexed).
UUID_NAMESPACE = uuid.NAMESPACE_URL


@dataclass(frozen=True)
class Chunk:
    point_id: str
    doc_id: str
    source_type: str
    title: str
    chunk_index: int
    total_chunks: int
    token_count: int
    text: str


# ---------------------------------------------------------------------------
# 1. Deterministic IDs & Fixed-Token Chunking
# ---------------------------------------------------------------------------
def make_chunk_uuid(doc_id: str, chunk_index: int) -> str:
    """Generate a deterministic UUIDv5 from (doc_id, chunk_index).

    Why not uuid4() (random) or auto-incrementing integers?
    - With uuid4(), re-running ingestion inserts DUPLICATE chunks with new IDs.
    - With integers, skipping or adding a doc shifts every subsequent ID.
    - With uuid5(namespace, f"{doc_id}::{chunk_index}"), upserting the same chunk
      twice cleanly overwrites the exact same point -> 100% idempotent.
    """
    return str(uuid.uuid5(UUID_NAMESPACE, f"{doc_id}::{chunk_index}"))


def chunk_document(doc: dict, enc: tiktoken.Encoding) -> list[Chunk]:
    """Slice a document into fixed-size token windows with overlap.

    Deliberately naive for Level 1: concatenates title + content once, then
    slices purely by token count without respecting paragraphs or headers.
    """
    full_text = f"{doc['title']}\n\n{doc['content']}".strip()
    if not full_text:
        return []

    # Same guard from Level 0: prevents crashing on literal `<|endoftext|>` tokens.
    tokens = enc.encode(full_text, disallowed_special=())
    raw_chunks: list[tuple[str, int]] = []

    start = 0
    step = CHUNK_SIZE_TOKENS - CHUNK_OVERLAP_TOKENS
    while start < len(tokens):
        end = min(start + CHUNK_SIZE_TOKENS, len(tokens))
        window = tokens[start:end]
        raw_chunks.append((enc.decode(window), len(window)))

        # CRITICAL BOUNDARY GUARD:
        # Stop immediately once `end` reaches the end of the document; otherwise
        # the next iteration would create a redundant tiny trailing chunk whose
        # tokens were already 100% covered by the overlap of the previous chunk.
        if end == len(tokens):
            break
        start += step

    total = len(raw_chunks)
    return [
        Chunk(
            point_id=make_chunk_uuid(doc["doc_id"], idx),
            doc_id=doc["doc_id"],
            source_type=doc["source_type"],
            title=doc["title"],
            chunk_index=idx,
            total_chunks=total,
            token_count=tok_len,
            text=text,
        )
        for idx, (text, tok_len) in enumerate(raw_chunks)
    ]


# ---------------------------------------------------------------------------
# 2. Token-Budget Batching & Rate-Limit-Safe Embedding Calls
# ---------------------------------------------------------------------------
def build_embedding_batches(chunks: list[Chunk]) -> list[list[Chunk]]:
    """Group chunks into API requests respecting BOTH count and token caps."""
    batches: list[list[Chunk]] = []
    current: list[Chunk] = []
    current_tokens = 0

    for ch in chunks:
        exceeds_count = len(current) >= MAX_CHUNKS_PER_EMBED_REQ
        exceeds_tokens = (current_tokens + ch.token_count) > MAX_TOKENS_PER_EMBED_REQ
        if current and (exceeds_count or exceeds_tokens):
            batches.append(current)
            current = []
            current_tokens = 0
        current.append(ch)
        current_tokens += ch.token_count

    if current:
        batches.append(current)
    return batches


@retry(
    # Retry ONLY transient network/rate-limit errors; fail fast on 400 Bad Request
    # or 401 Auth errors so we don't waste retries on bugs.
    retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIConnectionError)),
    wait=wait_exponential_jitter(initial=1.0, max=30.0),
    stop=stop_after_attempt(6),
    reraise=True,
)
async def embed_batch_with_retry(
    openai_client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    batch: list[Chunk],
) -> tuple[list[Chunk], list[list[float]], int]:
    """Call OpenAI embeddings under a concurrency semaphore with jittered backoff."""
    texts = [c.text for c in batch]
    async with semaphore:
        resp = await openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
        )

    # OpenAI guarantees response items match input order via `.index`,
    # sorting defensively by `.index` ensures alignment never drifts.
    ordered = sorted(resp.data, key=lambda item: item.index)
    vectors = [item.embedding for item in ordered]
    return batch, vectors, resp.usage.total_tokens


# ---------------------------------------------------------------------------
# 3. Qdrant Collection Setup & Checkpoint Helpers
# ---------------------------------------------------------------------------
async def ensure_collection(qdrant: AsyncQdrantClient, recreate: bool) -> None:
    exists = await qdrant.collection_exists(COLLECTION_NAME)
    if exists and recreate:
        print(f"Recreating collection '{COLLECTION_NAME}' from scratch...")
        await qdrant.delete_collection(COLLECTION_NAME)
        exists = False

    if not exists:
        # We use a NAMED vector ("dense") instead of an unnamed default vector.
        # Why? It keeps the point schema self-documenting and consistent when
        # we introduce named sparse vectors in Level 2.
        await qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": models.VectorParams(
                    size=EMBEDDING_DIM,
                    distance=models.Distance.COSINE,
                )
            },
        )
        # Payload indexes make filtered queries (e.g., source_type == "confluence")
        # and doc_id lookups fast instead of scanning payloads linearly.
        await qdrant.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="source_type",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        await qdrant.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="doc_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        print(f"Created Qdrant collection '{COLLECTION_NAME}' (dim={EMBEDDING_DIM}, Cosine).")
    else:
        info = await qdrant.get_collection(COLLECTION_NAME)
        print(
            f"Using existing collection '{COLLECTION_NAME}' "
            f"(current points: {info.points_count:,})."
        )


def load_checkpoint(recreate: bool) -> set[str]:
    """Load doc_ids already safely persisted to Qdrant so crashes don't double-pay OpenAI."""
    if recreate and CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()
        return set()
    if not CHECKPOINT_PATH.exists():
        return set()
    return {
        line.strip()
        for line in CHECKPOINT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def append_checkpoint(doc_ids: list[str]) -> None:
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CHECKPOINT_PATH.open("a", encoding="utf-8") as f:
        for doc_id in doc_ids:
            f.write(f"{doc_id}\n")


# ---------------------------------------------------------------------------
# 4. Main Macro-Batch Ingestion Loop
# ---------------------------------------------------------------------------
async def run_ingestion(limit: int | None, recreate: bool) -> None:
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")

    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    openai_client = AsyncOpenAI()
    qdrant = AsyncQdrantClient(url=qdrant_url, timeout=60.0)
    enc = tiktoken.get_encoding("cl100k_base")
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_EMBED_REQS)

    try:
        await ensure_collection(qdrant, recreate=recreate)
        done_doc_ids = load_checkpoint(recreate=recreate)
        if done_doc_ids:
            print(f"Resuming from checkpoint: {len(done_doc_ids):,} docs already ingested.")

        # Stream pending documents lazily from JSONL so RAM stays flat.
        pending_docs: list[dict] = []
        total_scanned = 0
        with CORPUS_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if limit is not None and total_scanned >= limit:
                    break
                total_scanned += 1
                doc = json.loads(line)
                if doc["doc_id"] not in done_doc_ids:
                    pending_docs.append(doc)

        if not pending_docs:
            print("Nothing new to ingest — all requested docs are already checkpointed.")
            return

        print(
            f"Ingesting {len(pending_docs):,} docs "
            f"(chunk={CHUNK_SIZE_TOKENS}, overlap={CHUNK_OVERLAP_TOKENS}, model={EMBEDDING_MODEL})..."
        )

        start_time = time.perf_counter()
        total_chunks_ingested = 0
        total_tokens_billed = 0

        # Process in macro-batches of 200 docs:
        # Chunk -> Embed concurrently -> Upsert to Qdrant -> Checkpoint.
        # Because checkpointing happens AFTER Qdrant confirms persistence,
        # an unexpected crash at doc #12,000 resumes cleanly at doc #12,001.
        for offset in range(0, len(pending_docs), MACRO_BATCH_DOCS):
            doc_slice = pending_docs[offset : offset + MACRO_BATCH_DOCS]
            slice_chunks: list[Chunk] = []
            for doc in doc_slice:
                slice_chunks.extend(chunk_document(doc, enc))

            if not slice_chunks:
                append_checkpoint([d["doc_id"] for d in doc_slice])
                continue

            embed_batches = build_embedding_batches(slice_chunks)
            results = await asyncio.gather(
                *[
                    embed_batch_with_retry(openai_client, semaphore, b)
                    for b in embed_batches
                ]
            )

            points: list[models.PointStruct] = []
            for batch_chunks, vectors, used_tokens in results:
                total_tokens_billed += used_tokens
                for ch, vec in zip(batch_chunks, vectors):
                    points.append(
                        models.PointStruct(
                            id=ch.point_id,
                            vector={"dense": vec},
                            payload={
                                "doc_id": ch.doc_id,
                                "source_type": ch.source_type,
                                "title": ch.title,
                                "chunk_index": ch.chunk_index,
                                "total_chunks": ch.total_chunks,
                                "token_count": ch.token_count,
                                "text": ch.text,
                            },
                        )
                    )

            # Upsert points to Qdrant in moderate sub-batches to avoid HTTP size limits.
            for i in range(0, len(points), QDRANT_UPSERT_BATCH_SIZE):
                await qdrant.upsert(
                    collection_name=COLLECTION_NAME,
                    points=points[i : i + QDRANT_UPSERT_BATCH_SIZE],
                    wait=True,  # Wait for Qdrant write acknowledgment before checkpointing
                )

            append_checkpoint([d["doc_id"] for d in doc_slice])
            total_chunks_ingested += len(points)

            elapsed = time.perf_counter() - start_time
            docs_done = min(offset + len(doc_slice), len(pending_docs))
            est_cost = (total_tokens_billed / 1_000_000) * 0.02
            print(
                f"  Docs: {docs_done:>6,}/{len(pending_docs):,} | "
                f"Chunks: {total_chunks_ingested:>6,} | "
                f"Tokens: {total_tokens_billed:>10,} | "
                f"Est. Cost: ${est_cost:.4f} | "
                f"Elapsed: {elapsed:>5.1f}s"
            )

        info = await qdrant.get_collection(COLLECTION_NAME)
        print(f"\nDone! Collection '{COLLECTION_NAME}' now holds {info.points_count:,} points.")
    finally:
        await openai_client.close()
        await qdrant.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Level 1A: Dense ingestion into Qdrant")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only ingest the first N docs (e.g., --limit 200 for a fast smoke test).",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the Qdrant collection and reset the local checkpoint.",
    )
    args = parser.parse_args()
    asyncio.run(run_ingestion(limit=args.limit, recreate=args.recreate))