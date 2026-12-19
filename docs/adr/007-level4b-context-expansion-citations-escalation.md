# ADR-007: Level 4B — Small-to-Big Context Reconstruction, Deterministic `[S1]` Citations, Router Hygiene & Fast-Path Escalation

- **Context:**
  Level 4A reached 70.0% Overall Score and 94.6% Doc Recall (0.951 MRR), proving that
  query decomposition lifts `constrained` (+22.5%), `completeness` (+11.1%), and
  `semantic` recall (+7.9%). Four concrete failure modes survived:
  1. **Context Starvation:** `Avg unique docs = 7.09` inside `top_n=10` chunks leaves
     only ~1.4 chunks per doc; 76.6% of remaining failures already have full doc recall
     (`project_related` 15.3% despite 84.1% recall and 1.000 MRR).
  2. **UUID Copy Typos:** Asking the LLM to transcribe 32-char `dsid_...` hashes still
     produces occasional malformed citations.
  3. **Router & Reflection Waste:** `high_level` queries routed 0% complex (`mean prob
     0.017`), while 6/6 `info_not_found` queries spun through unnecessary reflection.
  4. **Unrecovered Fast-Path Misses:** Simple-routed queries had no recovery path when
     initial reranking yielded low confidence.

- **Decision:**
  1. **Selective Full-Doc Reconstruction (`context_builder.py`, both paths):**
     Zero re-indexing. Using Qdrant's existing keyword index on `doc_id`, fetch all
     chunks of the unique reranked documents in ONE `scroll()` RPC, stitch contiguous
     chunks by de-overlapping the 64-token boundary, and greedily include full documents
     in rank order up to a `20,000`-token context budget (falling back to matched chunks
     for lower-ranked docs once the budget fills).
  2. **Deterministic `[S1]` Citations (`context_builder.py`, both paths):**
     Prompt the LLM with `source_id="S1"`, `"S2"`, ... instead of raw `dsid_...` hashes;
     deterministically map valid `[Sk]` tags back to `[dsid_...]` in Python and strip
     any out-of-range tags.
  3. **Router & Reflection Hygiene:**
     - Add broad corpus-wide overview signals to `ROUTER_PREDICATE_INSTRUCTIONS`.
     - Skip `reflect_coverage` inside LangGraph whenever `top1_score < 0.40`.
  4. **Low-Confidence Fast-Path Escalation (`rag_l4b.py`):**
     If a `simple`-routed query yields `top1_score < 0.80` after Fast-Path reranking,
     escalate into LangGraph while seeding the already-retrieved Stage-1 candidates so
     no Qdrant/embedding work is duplicated.

- **Hypothesis (Before Running):**
  - Major Overall Score & Completeness jump on `project_related`, `basic`, and `semantic`
    as full document context eliminates fragmented-chunk misreads.
  - Fabricated `dsid_` citations drop to 0.
  - Complex P95 latency drops as `info_not_found` reflection spin disappears.

- **Trade-Offs:**
  - *Pros:* $0 re-indexing; ~20–50ms Qdrant scroll; ~+$0.001–$0.0015/query input token
    cost on `gpt-6-luna`; structurally prevents hex-typo citations.
  - *Cons:* Longer prompts slightly increase generator TTFT/latency; escalation threshold
    (`0.80`) must be monitored via eval diagnostics because LLM rerank scores cluster high.
