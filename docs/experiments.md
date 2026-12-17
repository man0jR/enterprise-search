# Experiment & Evaluation Log

Every architectural addition must be preceded by a hypothesis grounded in the
previous level's failure traces, and verified by re-running the Dev benchmark.

| Level | Change Introduced | Hypothesis (Why Add It?) | Overall Score | Correctness | Completeness | Doc Recall | Invalid Extra Docs | P95 Latency |
|---|---|---|---|---|---|---|---|---|
| L1 | Traditional Naive RAG (Dense `3-small`, 512/64 chunks, Top-10, `gpt-6-luna`) | Establish honest baseline | 49.5% | 60.7% | 57.3% | 71.8% | 7.05 | 4836ms |
