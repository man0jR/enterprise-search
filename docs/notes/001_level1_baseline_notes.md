# Enterprise RAG Benchmark --- Level 1 Baseline

## Run configuration

-   **Stage:** Level 1 --- Naive Dense RAG
-   **Dataset:** 150 curated development questions
-   **Retrieval:** Top-10 chunks
-   **Generator / judge:** `gpt-6-luna`
-   **Evaluation concurrency:** 5

## Quality outcomes

-   **Overall correctness:** 49.5%
-   **Answer completeness:** 60.7%
-   **Overall score:** 57.3%
-   **Retrieval recall:** 71.8%
-   **MRR:** 0.648
-   **ExtraDocs:** 7.05 average

## Category observations

-   **Strongest:** `info_not_found` --- 100% correctness; abstention
    cases handled successfully in this set.
-   **Strong retrieval:** `constrained` --- 100% recall, but answer
    correctness was 65.7%.
-   **Basic:** 56.6% correctness with 80.8% recall.
-   **Intra-document reasoning:** 100% recall, but only 48.6%
    correctness.
-   **Semantic:** 36.0% correctness, 44.7% recall, and 0.375 MRR.
-   **Project-related:** weakest correctness at 15.3%, despite 70.4%
    recall and 1.000 MRR.
-   **High-level:** 25.0% correctness; only 3 questions, so treat this
    result cautiously.
-   Category sample sizes vary substantially; avoid over-interpreting
    small groups.

## Grounding and retrieval health

-   **Unique source documents in top 10:** 8.10 / 10 on average.
-   **Citation precision (when cited):** 99.8%.
-   **Fabricated citations:** 1.
-   High citation precision does not establish that every factual claim
    was cited.

## Runtime and cost baseline

-   **End-to-end latency:** P50 2.319s \| P95 4.836s \| P99 5.676s.
-   **Stage P50:** embedding 462ms \| Qdrant 95ms \| LLM 1,715ms.
-   **Average tokens/query:** 5,393 prompt \| 165 completion.
-   **Estimated cost:** \$1.68 per 1,000 queries.
-   **Evaluation wall time:** 150.8s.

## Baseline takeaways

-   Retrieval recall (71.8%) is higher than answer correctness (49.5%):
    finding evidence does not consistently translate into correct
    answers.
-   Project-related and semantic questions are the clearest quality gaps
    in this baseline.
-   Intra-document reasoning also shows a generation/use-of-context gap:
    recall is 100%, while correctness is 48.6%.
-   Retrieval returns an average of 7.05 extra documents/chunks; context
    noise is a potential improvement area.
-   LLM generation is the largest measured stage-level latency
    component.
-   Preserve this run as the **Level 1 reference baseline** for
    comparisons with later RAG improvements.

## Comparison checklist for future levels

-   Compare overall correctness, completeness, recall, and MRR against
    this baseline.
-   Compare category-level scores using the same question set.
-   Track ExtraDocs, citation precision, fabricated citations, and
    unique documents.
-   Compare P50/P95/P99 latency, prompt/completion tokens, and cost per
    1,000 queries.
-   Keep dataset, judge, generation settings, and metric definitions
    consistent; record any changes.
