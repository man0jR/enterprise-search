Change (Single Variable Isolated): 
Keep the exact same 61,425 chunks, the exact same text-embedding-3-small dense vectors, the exact same top_k=10 final context, and the exact same gpt-6-luna prompt. Add Qdrant BM25 sparse vectors (Qdrant/bm25 via fastembed, with server-side Modifier.IDF) and fuse Top-50 Dense + Top-50 Sparse candidates via Reciprocal Rank Fusion (RRF) inside Qdrant.

Hypothesis (Before Running):
Biggest expected gains: basic, semantic, and conflicting_info (where exact technical jargon and entity names drove our 34 total retrieval misses), lifting Doc Recall and MRR.
Expected to barely move: intra_document_reasoning and project_related completeness (where doc recall is already high, and the bottleneck is multi-chunk evidence coverage and precision—not just finding the doc).