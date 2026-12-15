Context: The full EnterpriseRAG-Bench corpus has ~511,962 documents (~2.5 GB uncompressed). Full re-indexing during early experimentation wastes time, memory, and embedding spend.

Decision:

Partition the 500 questions (onyx-dot-app/EnterpriseRAG-Bench, questions split) with a fixed random seed (seed=42), stratified by question_type, into 150 Dev / 350 Held-out Test (ensuring even rare categories like High Level [10 total] get 3 Dev / 7 Test).

Build a 20,000-document Dev Corpus containing: (a) 100% of expected_doc_ids needed by the 150 Dev questions, plus (b) a stratified random sample of remaining corpus documents preserving the exact 9-source proportion (Slack ~55.8%, Gmail ~23.7%, Linear ~6.9%, Google Drive ~4.9%, HubSpot ~2.9%, Fireflies ~2.0%, GitHub ~1.6%, Jira ~1.2%, Confluence ~1.0%).

Stream the Hugging Face dataset (streaming=True) when constructing the slice so peak RAM stays well under 1 GB.

Consequences:

Pros: Re-indexing 20k docs takes minutes and costs <$1 on text-embedding-3-small; rapid experiment→evaluate loops; zero leakage into the 350 held-out test questions.

Cons / Trade-off: Recall on 20k docs will still be slightly optimistic compared to 512k docs. We mitigate this by validating our final Phase 5 pipeline on a larger scale-up test (100k+ or full corpus) before deployment.