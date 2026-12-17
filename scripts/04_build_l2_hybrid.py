"""
Level 2A: Build `enterprise_l2_hybrid` from existing `enterprise_l1_dense` ($0 OpenAI).

Scrolls all 61,425 points (payload + dense vector) from Level 1, computes local
BM25 sparse vectors using FastEmbed's `Qdrant/bm25`, and upserts {dense + sparse}
points into `enterprise_l2_hybrid` with Qdrant's server-side IDF modifier enabled.

Run with:
    uv run python scripts/04_build_l2_hybrid.py
"""

import argparse
import asyncio
import os
import time

from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from qdrant_client import AsyncQdrantClient, models

SRC_COLLECTION = "enterprise_l1_dense"
DST_COLLECTION = "enterprise_l2_hybrid"
EMBEDDING_DIM = 1536
BM25_MODEL_NAME = "Qdrant/bm25"

SCROLL_BATCH_SIZE = 500   # Points read from L1 & BM25-encoded per iteration
UPSERT_BATCH_SIZE = 250   # Points written to L2 per RPC call


async def ensure_hybrid_collection(qdrant: AsyncQdrantClient, recreate: bool) -> None:
    exists = await qdrant.collection_exists(DST_COLLECTION)
    if exists and recreate:
        print(f"Recreating collection '{DST_COLLECTION}' from scratch...")
        await qdrant.delete_collection(DST_COLLECTION)
        exists = False

    if not exists:
        # Store BOTH dense (HNSW) and sparse (inverted index) in one collection.
        # CRITICAL: `modifier=models.Modifier.IDF` tells Qdrant to track global
        # document frequencies across the collection and apply IDF at query time.
        # Without Modifier.IDF, BM25 degenerates into raw TF without rarity weighting!
        await qdrant.create_collection(
            collection_name=DST_COLLECTION,
            vectors_config={
                "dense": models.VectorParams(
                    size=EMBEDDING_DIM,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        await qdrant.create_payload_index(
            collection_name=DST_COLLECTION,
            field_name="source_type",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        await qdrant.create_payload_index(
            collection_name=DST_COLLECTION,
            field_name="doc_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        print(f"Created '{DST_COLLECTION}' (dense=Cosine-1536 + sparse=BM25/IDF).")
    else:
        info = await qdrant.get_collection(DST_COLLECTION)
        print(f"Using existing '{DST_COLLECTION}' (current points: {info.points_count:,}).")


async def build_hybrid_index(recreate: bool) -> None:
    load_dotenv()
    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant = AsyncQdrantClient(url=qdrant_url, timeout=120.0)

    try:
        src_info = await qdrant.get_collection(SRC_COLLECTION)
        total_src = src_info.points_count or 0
        print(f"Source '{SRC_COLLECTION}' has {total_src:,} points. Loading {BM25_MODEL_NAME}...")

        # Load BM25 sparse encoder once on CPU (statistical stemmer + stopword filter).
        bm25 = SparseTextEmbedding(model_name=BM25_MODEL_NAME)
        await ensure_hybrid_collection(qdrant, recreate=recreate)

        offset = None
        processed = 0
        t0 = time.perf_counter()

        while True:
            # `scroll` iterates deterministically through every point in the source
            # collection in pages without loading all 61k vectors into RAM at once.
            records, next_offset = await qdrant.scroll(
                collection_name=SRC_COLLECTION,
                limit=SCROLL_BATCH_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            if not records:
                break

            texts = [str((rec.payload or {}).get("text", "")) for rec in records]

            # `bm25.embed()` computes document-side TF-saturated & length-normalized
            # sparse vectors (each term hashed to an integer index with a TF weight).
            sparse_embeddings = list(bm25.embed(texts))

            points: list[models.PointStruct] = []
            for rec, sp in zip(records, sparse_embeddings):
                # Named vectors come back as {"dense": [...]} from Qdrant scroll.
                dense_vec = rec.vector["dense"] if isinstance(rec.vector, dict) else rec.vector
                points.append(
                    models.PointStruct(
                        id=rec.id,  # Preserve exact deterministic UUIDv5 point IDs
                        vector={
                            "dense": dense_vec,
                            "sparse": models.SparseVector(
                                indices=sp.indices.tolist(),
                                values=sp.values.tolist(),
                            ),
                        },
                        payload=rec.payload,
                    )
                )

            for i in range(0, len(points), UPSERT_BATCH_SIZE):
                await qdrant.upsert(
                    collection_name=DST_COLLECTION,
                    points=points[i : i + UPSERT_BATCH_SIZE],
                    wait=False,  # Bulk load faster; we verify final count at the end
                )

            processed += len(records)
            if processed % 5_000 == 0 or next_offset is None:
                elapsed = time.perf_counter() - t0
                rate = processed / max(elapsed, 0.001)
                print(
                    f"  Migrated: {processed:>6,}/{total_src:,} points | "
                    f"Rate: {rate:>6.0f} pts/s | Elapsed: {elapsed:>5.1f}s"
                )

            if next_offset is None:
                break
            offset = next_offset

        # Give Qdrant a brief moment to flush async upserts and verify exact count.
        await asyncio.sleep(2.0)
        dst_info = await qdrant.get_collection(DST_COLLECTION)
        print(
            f"\nDone! '{DST_COLLECTION}' now holds {dst_info.points_count:,} hybrid points "
            f"(OpenAI cost: $0.00)."
        )
    finally:
        await qdrant.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Level 2A: Build Qdrant hybrid collection")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and rebuild enterprise_l2_hybrid from scratch.",
    )
    args = parser.parse_args()
    asyncio.run(build_hybrid_index(recreate=args.recreate))
