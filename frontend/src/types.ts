/**
 * TypeScript Contracts Mirroring Level 5A FastAPI (`schemas.py`) & SSE (`rag_l4b.py`).
 *
 * Why define a discriminated union (`SSEFrame`) keyed on `event`?
 *   - Checking `if (frame.event === "token")` narrows `frame.data` automatically to
 *     `{ delta: string }` at compile time—catching schema drift between Python and React
 *     before it breaks silently at runtime.
 */

export interface SourceItem {
  source_id: string;        // Short tag ("S1", "S2", ...) used inline during streaming
  doc_id: string;           // Canonical Qdrant payload `doc_id` ("dsid_...")
  title: string;
  source_type: string;      // slack | confluence | jira | hubspot | ...
  score: number;            // Top GPT6LunaReranker score for this document
  mode: string;             // "full" | "chunks" | "truncated" (from Small-to-Big builder)
  included_chunks: number;
  total_chunks: number;
}

export interface ReadyStatus {
  status: string;
  collection?: string;
  max_concurrency?: number;
  request_timeout_s?: number;
  reason?: string;
}

/** Matches `QueryResponse` from `POST /v1/query` (blocking JSON path). */
export interface QueryResponse {
  request_id: string;
  question: string;
  answer: string;           // Contains resolved `[dsid_...]` tags
  route: "simple" | "complex" | "escalated";
  router_probability: number;
  subqueries: string[];
  reflection_triggered: boolean;
  citations: SourceItem[];          // Subset actually cited in `answer`
  sources_considered: SourceItem[]; // Full context window passed to generator
  context_tokens: number;
  prompt_tokens: number;
  completion_tokens: number;
  latency_ms: {
    router: number;
    embed: number;
    retrieve_total: number;
    rerank: number;
    expand: number;
    generate: number;
    total: number;
  };
}

/** One entry in the live UI stage timeline, annotated with client-measured elapsed ms. */
export interface StatusStep {
  id: number;
  stage: string;            // e.g. "routing", "routed", "plan_subqueries", "generating"
  elapsedMs: number;
  message?: string;
  route?: string;
  probability?: number;
  fast_top1_score?: number;
  subqueries?: string[];
  reflection_triggered?: boolean;
  followup_subqueries?: string[];
}

/** Matches the final `event: done` payload from `stream_question_l4b(...)`. */
export interface StreamDonePayload {
  request_id: string;
  answer: string;           // Raw streamed text with `[S1]` tags
  resolved_answer: string;  // Deterministically verified text with `[dsid_...]` tags
  route: "simple" | "complex" | "escalated";
  router_probability: number;
  subqueries: string[];
  reflection_triggered: boolean;
  citations: SourceItem[];
  invalid_citation_tags_stripped: number;
  context_tokens: number;
  prompt_tokens: number;
  completion_tokens: number;
  latency_ms: {
    router: number;
    embed: number;
    qdrant: number;
    rerank: number;
    plan_reflect: number;
    expand: number;
    generate: number;
    total: number;
  };
}

/**
 * Discriminated union of all 5 SSE event frames emitted by `POST /v1/query/stream`.
 * Order invariant guaranteed by backend:
 *   status* -> sources -> status(generating) -> token* -> done  (or `error` on timeout/failure)
 */
export type SSEFrame =
  | { event: "status"; data: Record<string, unknown> }
  | { event: "sources"; data: { sources: SourceItem[]; context_tokens: number } }
  | { event: "token"; data: { delta: string } }
  | { event: "done"; data: StreamDonePayload }
  | { event: "error"; data: { request_id?: string; code: string; message: string } };
