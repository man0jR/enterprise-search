"""
Level 4B: Small-to-Big Context Reconstruction & Deterministic `[S1]` Citation Mapping.

Why Small-to-Big (Zero Re-Indexing)?
  - Retrieval & reranking stay sharp on 512-token chunks.
  - Before generation, ONE filtered Qdrant `scroll()` fetches sibling chunks for
    winning `doc_id`s (using the keyword payload index created in Level 1/2), stitches
    them back into seamless documents, and fills a strict token budget in rank order.

Why `[S1]`, `[S2]` tags instead of raw `dsid_...` or bare `[1]`?
  - Eliminates 32-character hex copy typos by the LLM.
  - Avoids colliding with code/array brackets (`arr[0]`, `[502]`) inside engineering docs.
"""

from dataclasses import dataclass
import re
import time

from opentelemetry import trace
from qdrant_client import AsyncQdrantClient, models
import tiktoken

from enterprise_search.rag_l1 import RetrievedChunk
from enterprise_search.rag_l2 import COLLECTION_NAME

# Default budget: 20,000 tokens fits ~6-12 complete enterprise documents (EDA avg ~1.2k/doc)
# while staying far below gpt-6-luna's context ceiling and keeping cost ~$0.0015/query.
DEFAULT_CONTEXT_TOKEN_BUDGET = 20_000

# Matches [S1], [S2], or comma-separated groups like [S1, S3] / [S1, S2, S4]
SOURCE_TAG_PATTERN = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")

SYSTEM_PROMPT_L4B = """You are an enterprise search assistant for Redwood Inference.
Answer the user's question using ONLY the retrieved context documents provided below.

Rules:
1. Base every factual claim strictly on the provided documents. Do not guess, extrapolate, or invent facts.
2. Pay close attention to exact event names, thresholds, units (e.g., per minute vs. per hour), dates, and scope constraints.
3. Cite the supporting document inline using its exact short source tag right after each factual claim, e.g., [S1] or [S2]. Never invent source numbers that are not present in the context.
4. If multiple documents contain conflicting information, explicitly describe both positions and cite each source tag.
5. If the provided documents do not contain enough information to answer the question, state clearly that the information was not found in the available documents."""


@dataclass(frozen=True)
class AssembledDocument:
    source_tag: str       # "S1", "S2", ...
    doc_id: str
    source_type: str
    title: str
    top_score: float      # Highest rerank score among this doc's winning chunks
    mode: str             # "full" | "chunks" | "truncated"
    included_chunks: int
    total_chunks: int
    token_count: int
    text: str


@dataclass
class AssembledContext:
    formatted_context: str
    documents: list[AssembledDocument]
    source_tag_to_doc_id: dict[str, str]
    retrieved_doc_ids: list[str]  # Unique doc_ids actually placed in context (rank order)
    total_tokens: int
    full_doc_count: int
    fallback_chunk_doc_count: int
    expand_ms: float


def _stitch_overlapping_chunks(chunks: list[tuple[int, str]]) -> str:
    """Stitch chunks of a single document ordered by `chunk_index`, removing 64-token overlaps.

    Why suffix-prefix string matching?
    In Level 1A, chunk `k+1` was decoded from `tokens[start+448 : end+448]`, so its
    leading 64 tokens decode to the EXACT same substring as the tail of chunk `k`.
    Checking suffix==prefix (up to 600 chars) stitches contiguous chunks seamlessly
    without duplicating sentences across chunk cuts.
    """
    if not chunks:
        return ""

    ordered = sorted(chunks, key=lambda pair: pair[0])
    merged = ordered[0][1]
    prev_idx = ordered[0][0]

    for idx, text in ordered[1:]:
        if idx == prev_idx + 1:
            # Contiguous chunk: find longest exact suffix-prefix overlap (20..600 chars)
            max_ov = min(len(merged), len(text), 600)
            overlap_len = 0
            for k in range(max_ov, 19, -1):
                if merged.endswith(text[:k]):
                    overlap_len = k
                    break
            merged = merged + text[overlap_len:] if overlap_len > 0 else f"{merged}\n{text}"
        else:
            # Non-contiguous fallback chunks: insert explicit ellipsis separator
            merged = f"{merged}\n\n[...]\n\n{text}"
        prev_idx = idx

    return merged


async def _fetch_all_chunks_for_docs(
    qdrant: AsyncQdrantClient,
    doc_ids: list[str],
) -> dict[str, list[tuple[int, str, int]]]:
    """Fetch every stored chunk for `doc_ids` in a single filtered Qdrant scroll pass.

    Returns `{doc_id: [(chunk_index, text, total_chunks), ...]}`.
    Because `doc_id` has a KEYWORD payload index, Qdrant resolves `MatchAny` via its
    inverted payload index (~20-50ms) instead of scanning all 61,425 points.
    """
    if not doc_ids:
        return {}

    by_doc: dict[str, list[tuple[int, str, int]]] = {d: [] for d in doc_ids}
    scroll_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="doc_id",
                match=models.MatchAny(any=doc_ids),
            )
        ]
    )

    offset = None
    while True:
        records, next_offset = await qdrant.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=scroll_filter,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,  # Never pull 1536-float vectors when we only need text!
        )
        for rec in records:
            payload = rec.payload or {}
            d_id = str(payload.get("doc_id", ""))
            if d_id in by_doc:
                by_doc[d_id].append(
                    (
                        int(payload.get("chunk_index", 0)),
                        str(payload.get("text", "")),
                        int(payload.get("total_chunks", 1)),
                    )
                )
        if next_offset is None:
            break
        offset = next_offset

    return by_doc


async def expand_and_format_context(
    reranked_chunks: list[RetrievedChunk],
    qdrant: AsyncQdrantClient,
    enc: tiktoken.Encoding,
    tracer: trace.Tracer,
    max_context_tokens: int = DEFAULT_CONTEXT_TOKEN_BUDGET,
) -> AssembledContext:
    """Selective Full-Doc Reconstruction up to `max_context_tokens`, formatted with `[S1]` tags."""
    t0 = time.perf_counter()

    if not reranked_chunks:
        return AssembledContext(
            formatted_context="No relevant documents were retrieved.",
            documents=[],
            source_tag_to_doc_id={},
            retrieved_doc_ids=[],
            total_tokens=0,
            full_doc_count=0,
            fallback_chunk_doc_count=0,
            expand_ms=0.0,
        )

    # 1. Group winning reranked chunks by unique `doc_id`, preserving first-seen rank order.
    ranked_doc_ids: list[str] = []
    winning_by_doc: dict[str, list[RetrievedChunk]] = {}
    for ch in reranked_chunks:
        if ch.doc_id not in winning_by_doc:
            ranked_doc_ids.append(ch.doc_id)
            winning_by_doc[ch.doc_id] = []
        winning_by_doc[ch.doc_id].append(ch)

    # 2. Fetch all sibling chunks for these unique documents in ONE Qdrant scroll pass.
    with tracer.start_as_current_span("qdrant_expand_parent_docs") as span:
        span.set_attribute("openinference.span.kind", "RETRIEVER")
        span.set_attribute("context.unique_docs_requested", len(ranked_doc_ids))
        span.set_attribute("context.token_budget", max_context_tokens)

        all_chunks_by_doc = await _fetch_all_chunks_for_docs(qdrant, ranked_doc_ids)

        # 3. Greedily allocate token budget in rank order:
        #    - Top-ranked docs get FULL reconstructed text when it fits.
        #    - Once budget tightens, lower-ranked docs fall back to their winning chunks
        #      so we never silently drop a retrieved document just because an earlier
        #      Fireflies transcript was long.
        assembled: list[AssembledDocument] = []
        tokens_used = 0
        full_count = 0
        chunk_fallback_count = 0

        for doc_id in ranked_doc_ids:
            wins = winning_by_doc[doc_id]
            lead = wins[0]
            remaining = max_context_tokens - tokens_used

            sibling_tuples = all_chunks_by_doc.get(doc_id) or []
            full_text = (
                _stitch_overlapping_chunks([(idx, txt) for idx, txt, _ in sibling_tuples])
                if sibling_tuples
                else ""
            )
            full_toks = len(enc.encode(full_text, disallowed_special=())) if full_text else 0

            win_text = _stitch_overlapping_chunks([(c.chunk_index, c.text) for c in wins])
            win_toks = len(enc.encode(win_text, disallowed_special=()))

            tag = f"S{len(assembled) + 1}"
            total_ch = max(
                lead.total_chunks,
                max((t for _, _, t in sibling_tuples), default=lead.total_chunks),
            )

            if full_text and full_toks <= remaining:
                chosen_text = full_text
                chosen_toks = full_toks
                mode = "full"
                inc_ch = len(sibling_tuples)
                full_count += 1
            elif win_toks <= remaining:
                chosen_text = win_text
                chosen_toks = win_toks
                mode = "chunks"
                inc_ch = len(wins)
                chunk_fallback_count += 1
            elif not assembled:
                # Defensive guard: always keep at least the #1 document (truncated to cap)
                raw_ids = enc.encode(full_text or win_text, disallowed_special=())
                chosen_text = enc.decode(raw_ids[:max_context_tokens])
                chosen_toks = min(len(raw_ids), max_context_tokens)
                mode = "truncated"
                inc_ch = len(wins)
                chunk_fallback_count += 1
            else:
                # Budget exhausted for further docs; stop cleanly.
                break

            tokens_used += chosen_toks
            assembled.append(
                AssembledDocument(
                    source_tag=tag,
                    doc_id=doc_id,
                    source_type=lead.source_type,
                    title=lead.title,
                    top_score=lead.score,
                    mode=mode,
                    included_chunks=inc_ch,
                    total_chunks=total_ch,
                    token_count=chosen_toks,
                    text=chosen_text,
                )
            )

        expand_ms = (time.perf_counter() - t0) * 1000.0
        span.set_attribute("context.docs_included", len(assembled))
        span.set_attribute("context.full_docs", full_count)
        span.set_attribute("context.fallback_chunk_docs", chunk_fallback_count)
        span.set_attribute("context.total_tokens", tokens_used)

    # 4. Format XML blocks with short `source_id="S1"` tags (hiding raw 32-char UUIDs).
    blocks: list[str] = []
    tag_to_doc: dict[str, str] = {}
    for rank, doc in enumerate(assembled, start=1):
        tag_to_doc[doc.source_tag] = doc.doc_id
        coverage = f"{doc.mode} ({doc.included_chunks}/{doc.total_chunks} chunks)"
        blocks.append(
            f'<document rank="{rank}" source_id="{doc.source_tag}" '
            f'source="{doc.source_type}" title="{doc.title}" coverage="{coverage}">\n'
            f"{doc.text}\n"
            f"</document>"
        )

    return AssembledContext(
        formatted_context="\n\n".join(blocks),
        documents=assembled,
        source_tag_to_doc_id=tag_to_doc,
        retrieved_doc_ids=[d.doc_id for d in assembled],
        total_tokens=tokens_used,
        full_doc_count=full_count,
        fallback_chunk_doc_count=chunk_fallback_count,
        expand_ms=expand_ms,
    )


def resolve_source_citations(
    raw_answer: str,
    source_tag_to_doc_id: dict[str, str],
) -> tuple[str, list[str], int]:
    """Deterministically translate `[S1]` / `[S1, S3]` into verified `[dsid_...]` tags.

    Returns:
      - `resolved_answer`: Answer with verified `[dsid_...]` citations (100% compatible
        with our L1-L4A `eval_harness.py` and `strip_citations`).
      - `cited_doc_ids`: Unique verified `doc_id`s cited in order of appearance.
      - `invalid_tag_count`: Number of out-of-range `[S99]` tags caught & stripped.
    """
    cited_order: list[str] = []
    seen_docs: set[str] = set()
    invalid_count = 0

    def _replace_match(match: re.Match[str]) -> str:
        nonlocal invalid_count
        raw_tags = [t.strip() for t in match.group(1).split(",")]
        resolved_parts: list[str] = []
        for tag in raw_tags:
            doc_id = source_tag_to_doc_id.get(tag)
            if doc_id is None:
                invalid_count += 1
                continue
            resolved_parts.append(f"[{doc_id}]")
            if doc_id not in seen_docs:
                seen_docs.add(doc_id)
                cited_order.append(doc_id)
        return "".join(resolved_parts)

    resolved_answer = SOURCE_TAG_PATTERN.sub(_replace_match, raw_answer)
    # Collapse double spaces left if an invalid tag was stripped mid-sentence.
    resolved_answer = re.sub(r"[ \t]{2,}", " ", resolved_answer).strip()
    return resolved_answer, cited_order, invalid_count
