# ADR-005: Level 3 Reranking via Single-Call `gpt-6-luna`

- **Context:**
  Level 2 (Qdrant Hybrid Dense + BM25/IDF + RRF, Top-10) reached 59.0% Overall Score
  and 84.3% Doc Recall, leaving 6.68 extra non-gold docs per query and a 27.7-point gap
  between document recall and answer quality on `basic`.
  We evaluated three alternatives before deciding:
  1. Dedicated SaaS rerankers (Cohere Rerank 4 Pro / Voyage `rerank-3`): Require adding
     a separate vendor account, payment method, and quota tracking for a single-purpose API.
  2. Local ONNX cross-encoder (`jinaai/jina-reranker-v1-turbo-en` via FastEmbed): $0 API
     cost, but ~6.5–7s per query on CPU (~16–18 min per 150-Q Dev run).

- **Decision:**
  Add `GPT6LunaReranker` behind our existing `Reranker` protocol (keeping
  `FastEmbedReranker` intact in `reranker.py`) and wire it as the Level 3 reranker.
  Each query sends all 50 Hybrid candidates in ONE Chat Completions call to `gpt-6-luna`
  with `reasoning_effort="none"`, `temperature=0.0`, and strict JSON Schema structured
  outputs returning the ranked top-10 candidate indices and `[0.0, 1.0]` relevance scores.

- **Trade-Offs:**
  - *Pros:* Zero new SaaS vendors or billing accounts; fast iteration (~3 min for 150 Qs);
    low cost at $0.10/1M input ($0.01/1M cached) and $0.50/1M output (~$0.41 per 150-Q run,
    ~$2.70/1k queries); listwise view compares all 50 chunks jointly.
  - *Cons:* Self-reported LLM scores are coarser than dedicated cross-encoder logits;
    potential mid-list position bias and broader prompt-injection surface across 50 chunks.
  - *Revisit Trigger:* Swap in a dedicated cross-encoder via the `Reranker` protocol if
    production traffic demands sub-500ms rerank P95 or strict inter-document isolation.
