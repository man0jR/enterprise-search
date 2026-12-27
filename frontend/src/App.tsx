/**
 * Enterprise Search Playground UI (Presentational Shell).
 *
 * All SSE streaming, blocking JSON, AbortController lifecycle, and telemetry state
 * live inside `useEnterpriseSearch()`. This component manages only form controls,
 * the `/ready` health indicator, and interactive `[S1]` citation highlighting.
 */

import { type FormEvent, useEffect, useState } from "react";
import { fetchReady } from "./api";
import { type EndpointMode, useEnterpriseSearch } from "./hooks/useEnterpriseSearch";
import type { ReadyStatus } from "./types";
import "./App.css";

const SAMPLE_QUERIES = [
  {
    label: "Simple (Fast Path)",
    question:
      "When are production changes normally allowed to be deployed, and what is the default business hours change window?",
  },
  {
    label: "Complex (LangGraph)",
    question:
      "What audit event names and required fields should we emit for an Optimization Config rollback, and what should we check if the rollback succeeds in Console but never shows up in the customer's SIEM export?",
  },
  {
    label: "Escalation / Out-of-Corpus",
    question:
      "What was the high-percentile latency concern reported after a smoke test of about 50 concurrent streaming chat sessions for Satellite Grove?",
  },
];

// Capturing group keeps `[S1]`, `[S1, S2]`, and `[dsid_...]` tags interleaved with prose.
const CITATION_SPLIT_RE = /(\[(?:S\d+(?:\s*,\s*S\d+)*|dsid_[a-zA-Z0-9_]+)\])/g;

export default function App() {
  const [mode, setMode] = useState<EndpointMode>("stream");
  const [question, setQuestion] = useState(SAMPLE_QUERIES[1].question);
  const [activeSourceId, setActiveSourceId] = useState<string | null>(null);
  const [readyInfo, setReadyInfo] = useState<{ ok: boolean; data: ReadyStatus } | null>(null);

  const {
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
  } = useEnterpriseSearch();

  useEffect(() => {
    fetchReady()
      .then(setReadyInfo)
      .catch(() =>
        setReadyInfo({ ok: false, data: { status: "unreachable", reason: "API offline" } }),
      );
  }, []);

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (isLoading || question.trim().length < 3) return;
    setActiveSourceId(null);
    void runSearch(question, mode);
  }

  /** Render inline `[S1]` / `[dsid_...]` citations as clickable pills without innerHTML. */
  function renderAnswerWithCitations(text: string) {
    const parts = text.split(CITATION_SPLIT_RE);
    return parts.map((part, idx) => {
      if (!part.startsWith("[") || !part.endsWith("]")) {
        return <span key={idx}>{part}</span>;
      }

      const inner = part.slice(1, -1);

      if (inner.startsWith("dsid_")) {
        const src = sourceByDocId.get(inner);
        const label = src ? src.source_id : inner.slice(0, 10);
        return (
          <button
            key={idx}
            type="button"
            className={`cite-pill ${activeSourceId === src?.source_id ? "active" : ""}`}
            title={src ? `${src.title} (${src.source_type}, score ${src.score})` : inner}
            onClick={() => src && setActiveSourceId(src.source_id)}
          >
            {label}
          </button>
        );
      }

      const tags = inner.split(",").map((t) => t.trim());
      return (
        <span key={idx}>
          {tags.map((tag, tIdx) => {
            const src = sourceByTag.get(tag);
            return (
              <button
                key={`${idx}-${tIdx}`}
                type="button"
                className={`cite-pill ${activeSourceId === tag ? "active" : ""}`}
                title={src ? `${src.title} (${src.source_type}, score ${src.score})` : tag}
                onClick={() => setActiveSourceId(tag)}
              >
                {tag}
              </button>
            );
          })}
        </span>
      );
    });
  }

  return (
    <div className="container">
      <header className="header">
        <div>
          <h1>Enterprise Search Playground</h1>
        </div>
        <div className={`health-badge ${readyInfo?.ok ? "ok" : "down"}`}>
          <span className="dot" />
          {readyInfo
            ? readyInfo.ok
              ? `Ready · ${readyInfo.data.collection}`
              : `Not Ready · ${readyInfo.data.reason ?? "offline"}`
            : "Checking /ready..."}
        </div>
      </header>

      <form className="query-form" onSubmit={handleSubmit}>
        <div className="toolbar">
          <div className="mode-toggle" role="group" aria-label="Endpoint mode">
            <button
              type="button"
              className={mode === "stream" ? "selected" : ""}
              onClick={() => setMode("stream")}
              disabled={isLoading}
            >
              SSE Stream (/v1/query/stream)
            </button>
            <button
              type="button"
              className={mode === "json" ? "selected" : ""}
              onClick={() => setMode("json")}
              disabled={isLoading}
            >
              Blocking JSON (/v1/query)
            </button>
          </div>

          <div className="samples">
            {SAMPLE_QUERIES.map((s) => (
              <button
                key={s.label}
                type="button"
                className="sample-btn"
                disabled={isLoading}
                onClick={() => setQuestion(s.question)}
              >
                {s.label}
              </button>
            ))}
          </div>
        </div>

        <textarea
          rows={3}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask an enterprise question across Slack, Confluence, Jira, GitHub, HubSpot..."
        />

        <div className="actions">
          <button
            type="submit"
            className="primary-btn"
            disabled={isLoading || question.trim().length < 3}
          >
            {isLoading ? "Running..." : mode === "stream" ? "Stream Answer" : "Run Query"}
          </button>
          {isLoading && (
            <button type="button" className="stop-btn" onClick={cancelSearch}>
              Stop / Abort
            </button>
          )}
          {requestId && <span className="req-id">X-Request-ID: {requestId}</span>}
        </div>
      </form>

      {error && <div className="error-box">{error}</div>}

      {(telemetry.route || telemetry.ttfsMs || telemetry.ttftMs) && (
        <section className="telemetry-bar">
          {telemetry.route && (
            <div className="metric">
              <span className="label">Route</span>
              <span className={`route-tag ${telemetry.route}`}>
                {telemetry.route}
                {telemetry.routerProb !== undefined
                  ? ` (p=${telemetry.routerProb.toFixed(2)})`
                  : ""}
              </span>
            </div>
          )}
          {telemetry.ttfsMs !== undefined && (
            <div className="metric">
              <span className="label">First Status</span>
              <span>{(telemetry.ttfsMs / 1000).toFixed(2)}s</span>
            </div>
          )}
          {telemetry.ttftMs !== undefined && (
            <div className="metric">
              <span className="label">TTFT</span>
              <span>{(telemetry.ttftMs / 1000).toFixed(2)}s</span>
            </div>
          )}
          {telemetry.clientTotalMs !== undefined && (
            <div className="metric">
              <span className="label">Total (Client)</span>
              <span>{(telemetry.clientTotalMs / 1000).toFixed(2)}s</span>
            </div>
          )}
          {telemetry.contextTokens !== undefined && (
            <div className="metric">
              <span className="label">Context Tokens</span>
              <span>{telemetry.contextTokens.toLocaleString()}</span>
            </div>
          )}
          {telemetry.completionTokens !== undefined && (
            <div className="metric">
              <span className="label">Gen Tokens</span>
              <span>
                {telemetry.promptTokens?.toLocaleString()} in / {telemetry.completionTokens} out
              </span>
            </div>
          )}
        </section>
      )}

      <div className="main-grid">
        <div className="left-col">
          <section className="card">
            <h2>
              Answer {isLoading && mode === "stream" && <span className="pulse">● live</span>}
            </h2>
            <div className="answer-body">
              {answer ? (
                renderAnswerWithCitations(answer)
              ) : (
                <span className="placeholder">
                  {isLoading
                    ? mode === "stream"
                      ? "Waiting for retrieval & first token..."
                      : "Waiting for full blocking JSON response..."
                    : "Submit a question to see the response."}
                </span>
              )}
            </div>

            {telemetry.latencyBreakdown && (
              <div className="stage-latencies">
                {Object.entries(telemetry.latencyBreakdown).map(([k, v]) => (
                  <span key={k} className="lat-chip">
                    {k}: {Math.round(v)}ms
                  </span>
                ))}
              </div>
            )}
          </section>

          {steps.length > 0 && (
            <section className="card">
              <h2>Live SSE Stage Timeline</h2>
              <ol className="timeline">
                {steps.map((s) => (
                  <li key={s.id}>
                    <div className="step-head">
                      <strong>{s.stage}</strong>
                      <span className="step-time">+{(s.elapsedMs / 1000).toFixed(2)}s</span>
                    </div>
                    {s.message && <p className="step-detail">{s.message}</p>}
                    {s.route && (
                      <p className="step-detail">
                        Decision: <code>{s.route}</code> (p={s.probability?.toFixed(3)})
                      </p>
                    )}
                    {s.fast_top1_score !== undefined && (
                      <p className="step-detail">Fast top-1 score: {s.fast_top1_score}</p>
                    )}
                    {s.subqueries && s.subqueries.length > 0 && (
                      <ul className="subquery-list">
                        {s.subqueries.map((sq, i) => (
                          <li key={i}>{sq}</li>
                        ))}
                      </ul>
                    )}
                    {s.followup_subqueries && s.followup_subqueries.length > 0 && (
                      <ul className="subquery-list">
                        {s.followup_subqueries.map((sq, i) => (
                          <li key={i}>Follow-up: {sq}</li>
                        ))}
                      </ul>
                    )}
                  </li>
                ))}
              </ol>
            </section>
          )}
        </div>

        <aside className="card sources-col">
          <h2>
            Sources ({sources.length}
            {citedDocIds.size > 0 ? ` · ${citedDocIds.size} cited` : ""})
          </h2>
          {sources.length === 0 ? (
            <p className="placeholder">
              In SSE mode, sources appear right before token generation starts.
            </p>
          ) : (
            <ul className="source-list">
              {sources.map((src) => {
                const isCited = citedDocIds.has(src.doc_id);
                const isActive = activeSourceId === src.source_id;
                return (
                  <li
                    key={src.doc_id}
                    className={`source-item ${isCited ? "cited" : ""} ${isActive ? "active" : ""}`}
                    onClick={() => setActiveSourceId(src.source_id)}
                  >
                    <div className="source-top">
                      <span className="cite-pill static">{src.source_id}</span>
                      <span className="source-type">{src.source_type}</span>
                      <span className="source-score">{src.score.toFixed(2)}</span>
                      {isCited && <span className="cited-badge">cited</span>}
                    </div>
                    <div className="source-title">{src.title || "(untitled)"}</div>
                    <div className="source-meta">
                      {src.mode} ({src.included_chunks}/{src.total_chunks} chunks) ·{" "}
                      <code>{src.doc_id.slice(0, 14)}…</code>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </aside>
      </div>
    </div>
  );
}
