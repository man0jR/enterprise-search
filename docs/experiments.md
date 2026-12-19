# Experiment & Evaluation Log

Every architectural addition must be preceded by a hypothesis grounded in the
previous level's failure traces, and verified by re-running the Dev benchmark.

| Level | Change Introduced | Hypothesis (Why Add It?) | Overall Score | Correctness | Completeness | Doc Recall | Invalid Extra Docs | P95 Latency |
|---|---|---|---|---|---|---|---|---|
| L1 | Traditional Naive RAG (Dense `3-small`, 512/64 chunks, Top-10, `gpt-6-luna`) | Establish honest baseline | 49.5% | 60.7% | 57.3% | 71.8% | 7.05 | 4836ms |
| L2 | + Hybrid Search (Qdrant Dense + BM25/IDF + RRF, prefetch=50, Top-10) | Capture exact technical jargon, codenames, and rare entities missed by dense vectors | 59.0% (+9.4%) | 69.3% | 66.2% | 84.3% (+12.5%) | 6.68 | 5452ms |
| L3 | + Single-Call `gpt-6-luna` Reranker (Hybrid@50 -> Top-10) | Close the gap between doc discovery and landing the exact answer chunks in Top-10 | 66.8% (+7.9% vs L2) | 78.7% | 74.4% | 92.3% (+8.0% vs L2) | 5.71 | 7533ms |
| L4A | + Decisions API Router + LangGraph Agentic Path (Send() Map-Reduce + 1x Reflection, Top-10) | Decompose multi-part/indirect queries without slowing down simple lookups | 70.0% (+3.2% vs L3) | 81.3% | 76.9% | 94.6% (+2.3% vs L3) | 5.64 | 13095ms (Simple 6.3s / Complex 14.2s) |
| L4B | + Small-to-Big Full-Doc Expansion (20K cap) + `[S1]` Citations + Escalation + Reflection Guard | Eliminate context starvation & UUID copy-typos; kill `info_not_found` reflection spin | 75.3% (+5.3% vs L4A) | 86.0% | 82.0% | 94.5% (-0.1%) | 5.55 | 14506ms (Simple 5.8s / Complex 14.8s) |
