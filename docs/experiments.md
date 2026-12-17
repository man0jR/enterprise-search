# Experiment & Evaluation Log

Every architectural addition must be preceded by a hypothesis grounded in the
previous level's failure traces, and verified by re-running the Dev benchmark.

| Level | Change Introduced | Hypothesis (Why Add It?) | Overall Score | Correctness | Completeness | Doc Recall | Invalid Extra Docs | P95 Latency |
|---|---|---|---|---|---|---|---|---|
| L1 | Traditional Naive RAG (Dense `3-small`, 512/64 chunks, Top-10, `gpt-6-luna`) | Establish honest baseline | 49.5% | 60.7% | 57.3% | 71.8% | 7.05 | 4836ms |
| L2 | + Hybrid Search (Qdrant Dense + BM25/IDF + RRF, prefetch=50, Top-10) | Capture exact technical jargon, codenames, and rare entities missed by dense vectors | 59.0% (+9.4%) | 69.3% | 66.2% | 84.3% (+12.5%) | 6.68 | 5452ms |
| L3 | + Single-Call `gpt-6-luna` Reranker (Hybrid@50 -> Top-10) | Close the gap between doc discovery and landing the exact answer chunks in Top-10 | 66.8% (+7.9% vs L2) | 78.7% | 74.4% | 92.3% (+8.0% vs L2) | 5.71 | 7533ms |
