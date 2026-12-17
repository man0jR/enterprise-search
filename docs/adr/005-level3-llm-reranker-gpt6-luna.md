# ADR-005: Level 3 Reranking via LLM-as-a-Reranker (`gpt-6-luna`)


- **Context:**
  Level 2 (Qdrant Hybrid Dense + BM25/IDF + RRF, Top-10) reached 59.0% Overall Score
  and 84.3% Doc Recall, but left 6.68 extra non-gold docs per query and a 27.7-point
  gap between finding the right doc (94.2% Recall on `basic`) and placing the right
  answer chunks inside Top-10.
  We evaluated three zero-new-spend reranking paths:
  1. **Cohere Rerank 4 Pro (`rerank-v4.0-pro`):** Strong dedicated reranker (~$2.50 / 1k
     searches), but requires a separate vendor subscription/API key; the free trial tier
     is rate-limited to ~10 req/min (~15 min per 150-Q eval).
  2. **Voyage AI (`rerank-3`):** Strongest managed unit cost (~$0.05/1M tokens, 200M free
     tokens), but bypassing free-tier 3 RPM / 10K TPM limits requires attaching a payment
     method to MongoDB Atlas and managing another SaaS account.
  3. **Local ONNX (`jinaai/jina-reranker-v1-turbo-en` via FastEmbed):** $0 API cost,
     100% Funnel Retention on a 15-Q smoke test, but ~6.5–7s per query on laptop CPU
     (~16–18 min per 150-Q eval; 26s P50 behind mutex queueing at concurrency=5).

- **Decision:**
  Use OpenAI **`gpt-6-luna`** as our Stage-2 reranker behind our swappable `Reranker`
  protocol, reusing our existing `OPENAI_API_KEY` and `AsyncOpenAI` connection pool.
  - **Default mode (`openai-listwise`):** Single Chat Completions call per query scoring
    all 50 Hybrid candidates via strict JSON Schema structured output, with
    `reasoning_effort="none"` and `temperature=0.0`.
  - **Secondary mode (`openai-pointwise`):** OpenAI Cookbook-style pointwise binary
    relevance classifier using `logprobs` (`top_logprobs=5`) and normalized
    `P("Yes") / (P("Yes") + P("No"))` for A/B comparison of score calibration.
  - **Optional fallback (`local`):** `FastEmbedReranker` retained behind `--reranker local`.

- **Why Chosen (Key Drivers):**
  1. **Vendor & Billing Consolidation:** Eliminates adding a payment method, quota tracker,
     and data-processing agreement for a single-purpose SaaS reranker vendor.
  2. **Competitive Unit Economics:** At $0.10/1M input ($0.01/1M cached) and $0.50/1M
     output, listwise reranking of 50 chunks (~26.5K tokens) costs ~$0.0027/query
     (~$2.70/1k queries; ~$0.41 per 150-Q Dev run) — roughly comparable to Cohere
     Rerank 4 Pro ($2.50/1k searches) while avoiding dedicated-reranker procurement.
  3. **Iteration Velocity:** 1 HTTP call/query completes 150 Dev queries in a few minutes
     vs. ~16–18 min on local CPU.
  4. **Relative Reasoning:** Listwise prompting inspects all 50 chunks jointly, letting
     the model disambiguate stale/near-duplicate docs better than isolated scoring.
  5. **Low Switching Cost:** Because reranking sits behind the `Reranker` protocol, we can
     swap in Voyage, Cohere, or a self-hosted GPU cross-encoder (e.g., BGE-v2-M3) later
     if production QPS, latency, or score calibration demands it.

- **Consequences & Known Trade-Offs (Revisit Trigger):**
  - *Pros:* Zero new SaaS/billing overhead; fast Dev iterations; strong semantic judgment
    on messy enterprise prose; clean Arize Phoenix token/latency visibility.
  - *Cons:* Higher tail latency and ~2× higher post-free unit cost than Voyage `rerank-3`
    (~$1.30/1k Qs); discrete LLM scores are less smoothly calibrated than cross-encoder
    logits; potential listwise position bias and wider prompt-injection blast radius across
    50 concatenated untrusted chunks.
  - *Revisit Trigger:* Switch to a dedicated cross-encoder (Voyage / Cohere / self-hosted
    GPU) if production search exceeds ~100k queries/month, requires sub-500ms rerank P95,
    or needs strict prompt-injection isolation between candidate documents.
