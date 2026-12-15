Decision:

Chunking: Fixed-size token window of 512 tokens with 64-token overlap using tiktoken (cl100k_base) over f"{title}\n\n{content}".

Embeddings: OpenAI text-embedding-3-small (1,536 dimensions).

Vector Store: Local Qdrant collection enterprise_l1_dense using a named vector "dense" with Distance.COSINE and keyword payload indexes on doc_id and source_type.

Idempotency: Deterministic UUIDv5 per (doc_id, chunk_index) so re-running ingestion updates in place rather than duplicating chunks.

Why keep it this simple for Level 1?

Alternative considered: Structure-aware Markdown/Slack chunking, prepending doc headers to every chunk, or text-embedding-3-large (6.5× cost, 2× RAM).

Trade-off: If we optimize chunking, embeddings, and hybrid search all at once, we will never know which change actually moved the needle. Level 1 gives us an honest baseline to beat.