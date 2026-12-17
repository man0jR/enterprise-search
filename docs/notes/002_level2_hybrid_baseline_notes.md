# Enterprise RAG Benchmark --- Level 2 Hybrid Search

## Run configuration

-   **Stage:** Level 2 --- Hybrid Retrieval
-   **Dataset:** Same 150 curated development questions as Level 1
-   **Retrieval:** Dense + sparse BM25, fused with Reciprocal Rank
    Fusion (RRF)
-   **Prefetch:** 50 candidates
-   **Final context:** Top 10 chunks
-   **Judge:** `gpt-6-luna`

## Overall outcomes

-   **Overall score:** 59.0% (**+9.4 percentage points** vs Level 1).
-   **Answer correctness:** 69.3%.
-   **Answer completeness:** 66.2%.
-   **Retrieval recall:** 84.3% (**+12.5 percentage points**).
-   **MRR:** 0.772 (up from 0.648).
-   **ExtraDocs:** 6.68 average (down from 7.05).

## Category observations

-   **Basic:** Overall 66.5% (+9.9 pp); recall 94.2% (+13.5 pp).
-   **Constrained:** Overall 86.4% (+20.7 pp); recall remains 100%.
-   **Conflicting information:** Overall 57.6% (+11.1 pp); recall 75.0%
    (+8.3 pp).
-   **Intra-document reasoning:** Overall 62.5% (+13.9 pp); recall
    remains 100%, MRR reaches 1.000.
-   **Semantic:** Overall 49.8% (+13.9 pp); recall 65.8% (+21.1 pp), MRR
    0.502.
-   **Project-related:** Overall 20.5% (+5.2 pp); recall 79.1% (+8.7
    pp), MRR 0.958. Overall answer quality remains low despite improved
    retrieval.
-   **Miscellaneous:** Overall 80.6% (+6.9 pp); recall 100.0% (+16.7
    pp).
-   **Completeness:** Overall 44.4% (-16.7 pp); correctness 50.0%. This
    category regressed.
-   **High-level:** Overall 6.7% (-18.3 pp); correctness 33.3%. This
    category regressed; sample size is only 3.
-   **Info not found:** Overall remains 100.0%.

## Grounding and retrieval health

-   **Unique source documents in context:** 7.94 on average.
-   **Citation precision:** 100.0%.
-   **Fabricated citations:** 0.
-   **ExtraDocs:** 6.68 average, improved from 7.05 in Level 1.
-   Citation precision is measured when citations are present; it does
    not by itself measure citation coverage.

## Runtime and cost

-   **End-to-end latency:** P50 2.537s \| P95 5.452s \| P99 8.013s.
-   **Stage P50:** Embedding 466ms \| Retrieval 131ms \| LLM 1,878ms.
-   **Evaluation wall time:** 168.5s.
-   Token usage and estimated cost were not included in this report.

## Level 2 takeaways

-   Hybrid dense + BM25 retrieval improved overall score by 9.4
    percentage points and recall by 12.5 percentage points versus Level
    1.
-   MRR improved from 0.648 to 0.772, indicating that the first relevant
    result is generally ranked higher.
-   ExtraDocs decreased from 7.05 to 6.68, suggesting a modest reduction
    in irrelevant retrieved chunks.
-   The largest recall improvement was in semantic questions (+21.1 pp).
-   Project-related retrieval ranking improved substantially (MRR
    0.958), but answer quality remains weak (20.5% overall).
-   Completeness and high-level categories regressed; investigate these
    separately rather than assuming hybrid retrieval improves every
    question type.
-   Latency increased: P50 from 2.319s to 2.537s; P95 from 4.836s to
    5.452s; P99 from 5.676s to 8.013s.
-   Keep the Level 1 dataset and evaluation settings fixed when
    comparing future levels.

## Level 1 → Level 2 comparison

  Metric                         Level 1   Level 2     Change
  ---------------------------- --------- --------- ----------
  Overall score                    49.5%     59.0%    +9.4 pp
  Answer correctness               60.7%     69.3%    +8.6 pp
  Answer completeness              57.3%     66.2%    +8.9 pp
  Recall                           71.8%     84.3%   +12.5 pp
  MRR                              0.648     0.772     +0.124
  ExtraDocs                         7.05      6.68      -0.37
  Unique documents in top 10        8.10      7.94      -0.16
  Citation precision               99.8%    100.0%    +0.2 pp
  Fabricated citations                 1         0         -1
  Latency P50                     2.319s    2.537s    +0.218s
  Latency P95                     4.836s    5.452s    +0.616s
  Latency P99                     5.676s    8.013s    +2.337s

## Comparison checklist for future levels

-   Compare overall score, correctness, completeness, recall, and MRR
    against both Level 1 and Level 2.
-   Review category-level regressions, especially completeness and
    high-level questions.
-   Track ExtraDocs, unique documents, citation precision, and
    fabricated citations.
-   Compare P50/P95/P99 latency; watch the P99 increase.
-   Record token usage and estimated cost in future reports for
    unit-economics comparison.
-   Keep the dataset, judge, generation settings, retrieval depth, and
    metric definitions consistent; document any changes.
