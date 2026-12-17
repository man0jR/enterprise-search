Decision:
Retriever: Qdrant query_points(using="dense", limit=10)—pure dense cosine similarity, no sparse search, no reranker, no query rewriting.   
Generator & Judge Model: OpenAI gpt-6-luna ($0.1/M input, $0.5/M output; configurable via .env).   
Observability: Local Arize Phoenix via arize-phoenix-otel (register(..., auto_instrument=True)) plus manual OpenInference CHAIN and RETRIEVER spans.   