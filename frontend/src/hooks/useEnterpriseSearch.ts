/**
 * Custom React Hook: `useEnterpriseSearch`
 *
 * Encapsulates all async search state (both SSE streaming and blocking JSON),
 * `AbortController` cancellation, and telemetry calculation so `App.tsx` stays purely
 * presentational.
 *
 * Key Concurrency Detail (`activeRunIdRef`):
 *   If a user aborts Request #1 and immediately triggers Request #2, Request #1's rejected
 *   promise enters its `catch`/`finally` block asynchronously. Tagging each invocation
 *   with a monotonic `runId` prevents stale callbacks or `finally` blocks from resetting
 *   `isLoading` or overwriting errors belonging to Request #2.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { queryBlocking, queryStream } from "../api";
import type { SourceItem, SSEFrame, StatusStep } from "../types";

export type EndpointMode = "stream" | "json";

export interface SearchTelemetry {
  route?: string;
  routerProb?: number;
  contextTokens?: number;
  promptTokens?: number;
  completionTokens?: number;
  ttfsMs?: number;          // Time-to-First-Status (instant SSE feedback)
  ttftMs?: number;          // Time-to-First-Token (perceived latency)
  clientTotalMs?: number;   // End-to-end wall clock measured in browser
  latencyBreakdown?: Record<string, number>;
}

export interface UseEnterpriseSearchResult {
  isLoading: boolean;
  error: string | null;
  requestId: string | null;
  steps: StatusStep[];
  sources: SourceItem[];
  citedDocIds: Set<string>;
  answer: string;
  telemetry: SearchTelemetry;
  sourceByTag: Map<string, SourceItem>;
  sourceByDocId: Map<string, SourceItem>;
  runSearch: (question: string, mode: EndpointMode) => Promise<void>;
  cancelSearch: () => void;
  resetSearch: () => void;
}

export function useEnterpriseSearch(): UseEnterpriseSearchResult {
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [requestId, setRequestId] = useState<string | null>(null);
  const [steps, setSteps] = useState<StatusStep[]>([]);
  const [sources, setSources] = useState<SourceItem[]>([]);
  const [citedDocIds, setCitedDocIds] = useState<Set<string>>(new Set());
  const [answer, setAnswer] = useState("");
  const [telemetry, setTelemetry] = useState<SearchTelemetry>({});

  // Refs for cancellation & race-condition protection (mutating refs never triggers re-renders).
  const abortRef = useRef<AbortController | null>(null);
  const activeRunIdRef = useRef(0);
  const stepCounterRef = useRef(0);

  // Abort any in-flight HTTP stream automatically if the consuming component unmounts.
  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  // O(1) lookup indexes rebuilt only when `sources` updates (once per query, not per token).
  const sourceByTag = useMemo(() => {
    const map = new Map<string, SourceItem>();
    for (const s of sources) map.set(s.source_id, s);
    return map;
  }, [sources]);

  const sourceByDocId = useMemo(() => {
    const map = new Map<string, SourceItem>();
    for (const s of sources) map.set(s.doc_id, s);
    return map;
  }, [sources]);

  const resetSearch = useCallback(() => {
    setError(null);
    setRequestId(null);
    setSteps([]);
    setSources([]);
    setCitedDocIds(new Set());
    setAnswer("");
    setTelemetry({});
    stepCounterRef.current = 0;
  }, []);

  const cancelSearch = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const runSearch = useCallback(
    async (rawQuestion: string, mode: EndpointMode) => {
      const trimmed = rawQuestion.trim();
      if (trimmed.length < 3) return;

      // Cancel any prior in-flight query and stamp a new run ID for stale-event isolation.
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      const runId = ++activeRunIdRef.current;

      resetSearch();
      setIsLoading(true);
      const t0 = performance.now();

      const isCurrent = () => activeRunIdRef.current === runId;

      try {
        if (mode === "json") {
          const res = await queryBlocking(trimmed, controller.signal);
          if (!isCurrent()) return;

          setRequestId(res.request_id);
          setSources(res.sources_considered);
          setCitedDocIds(new Set(res.citations.map((c) => c.doc_id)));
          setAnswer(res.answer);
          setTelemetry({
            route: res.route,
            routerProb: res.router_probability,
            contextTokens: res.context_tokens,
            promptTokens: res.prompt_tokens,
            completionTokens: res.completion_tokens,
            clientTotalMs: performance.now() - t0,
            latencyBreakdown: res.latency_ms,
          });
          return;
        }

        // Streaming SSE mode: accumulate status steps, sources, token deltas, and final stats.
        let gotFirstStatus = false;
        let gotFirstToken = false;

        const handleFrame = (frame: SSEFrame) => {
          if (!isCurrent()) return;
          const elapsed = performance.now() - t0;

          if (frame.event === "status") {
            if (!gotFirstStatus) {
              gotFirstStatus = true;
              setTelemetry((prev) => ({ ...prev, ttfsMs: elapsed }));
            }
            const d = frame.data;
            setSteps((prev) => [
              ...prev,
              {
                id: ++stepCounterRef.current,
                stage: String(d.stage ?? "status"),
                elapsedMs: elapsed,
                message: typeof d.message === "string" ? d.message : undefined,
                route: typeof d.route === "string" ? d.route : undefined,
                probability: typeof d.probability === "number" ? d.probability : undefined,
                fast_top1_score:
                  typeof d.fast_top1_score === "number" ? d.fast_top1_score : undefined,
                subqueries: Array.isArray(d.subqueries) ? (d.subqueries as string[]) : undefined,
                reflection_triggered:
                  typeof d.reflection_triggered === "boolean"
                    ? d.reflection_triggered
                    : undefined,
                followup_subqueries: Array.isArray(d.followup_subqueries)
                  ? (d.followup_subqueries as string[])
                  : undefined,
              },
            ]);
          } else if (frame.event === "sources") {
            // Arrives strictly before tokens -> populates `sourceByTag` for live `[S1]` pills.
            setSources(frame.data.sources);
            setTelemetry((prev) => ({ ...prev, contextTokens: frame.data.context_tokens }));
          } else if (frame.event === "token") {
            if (!gotFirstToken) {
              gotFirstToken = true;
              setTelemetry((prev) => ({ ...prev, ttftMs: elapsed }));
            }
            setAnswer((prev) => prev + frame.data.delta);
          } else if (frame.event === "done") {
            const d = frame.data;
            setRequestId(d.request_id);
            setCitedDocIds(new Set(d.citations.map((c) => c.doc_id)));
            setTelemetry((prev) => ({
              ...prev,
              route: d.route,
              routerProb: d.router_probability,
              contextTokens: d.context_tokens,
              promptTokens: d.prompt_tokens,
              completionTokens: d.completion_tokens,
              clientTotalMs: performance.now() - t0,
              latencyBreakdown: d.latency_ms,
            }));
          } else if (frame.event === "error") {
            setError(`${frame.data.code}: ${frame.data.message}`);
          }
        };

        await queryStream(
          trimmed,
          handleFrame,
          (reqId) => {
            if (isCurrent()) setRequestId(reqId);
          },
          controller.signal,
        );
      } catch (err) {
        if (!isCurrent()) return;
        if ((err as Error).name === "AbortError") {
          setError("Request cancelled by user.");
        } else {
          setError((err as Error).message);
        }
      } finally {
        if (isCurrent()) {
          setIsLoading(false);
        }
      }
    },
    [resetSearch],
  );

  return {
    isLoading,
    error,
    requestId,
    steps,
    sources,
    citedDocIds,
    answer,
    telemetry,
    sourceByTag,
    sourceByDocId,
    runSearch,
    cancelSearch,
    resetSearch,
  };
}
