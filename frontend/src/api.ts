/**
 * HTTP & Streaming SSE Client for Level 5A FastAPI Endpoints.
 *
 * Why extract `consumeSseStream()` and export `parseSseFrame()`?
 *   - Keeps HTTP transport (`fetch`, headers, status codes) separate from byte-stream
 *     framing (`TextDecoder`, `\n\n` buffering, JSON decoding).
 *   - Lets Vitest feed crafted `ReadableStream<Uint8Array>` byte chunks (mid-JSON splits,
 *     split multi-byte UTF-8 characters, CRLF proxies) directly into the exact production
 *     parser without mocking browser internals.
 */

import type { QueryResponse, ReadyStatus, SSEFrame } from "./types";

export async function fetchReady(): Promise<{ ok: boolean; data: ReadyStatus }> {
  const res = await fetch("/ready");
  const data = (await res.json()) as ReadyStatus;
  return { ok: res.ok, data };
}

/**
 * Surface FastAPI's structured error envelopes cleanly:
 *   - 422 Unprocessable Entity (Pydantic validation details)
 *   - 503 Service Unavailable (Semaphore backpressure + `Retry-After` header)
 *   - 504 Gateway Timeout (45s request deadline exceeded)
 */
async function extractErrorMessage(res: Response): Promise<string> {
  const retryAfter = res.headers.get("Retry-After");
  try {
    const body = await res.json();
    const detail =
      typeof body.detail === "string"
        ? body.detail
        : JSON.stringify(body.detail ?? body);
    return `HTTP ${res.status}: ${detail}${retryAfter ? ` (Retry-After: ${retryAfter}s)` : ""}`;
  } catch {
    return `HTTP ${res.status}: ${res.statusText}`;
  }
}

/** Blocking JSON request (`POST /v1/query`). */
export async function queryBlocking(
  question: string,
  signal?: AbortSignal,
): Promise<QueryResponse> {
  const res = await fetch("/v1/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
    signal,
  });
  if (!res.ok) {
    throw new Error(await extractErrorMessage(res));
  }
  return (await res.json()) as QueryResponse;
}

/**
 * Parse a single complete SSE block (`event: <name>\ndata: <json>`) into a typed `SSEFrame`.
 * Per the WHATWG SSE spec, multiple `data:` lines inside one block are joined with `\n`,
 * and comment lines starting with `:` (heartbeats/keep-alives) are ignored.
 */
export function parseSseFrame(rawBlock: string): SSEFrame | null {
  let eventName = "";
  const dataLines: string[] = [];

  for (const line of rawBlock.split("\n")) {
    if (line.startsWith(":")) continue; // SSE comment / keep-alive heartbeat
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      // Strip at most one leading space after `data:` per SSE specification
      const raw = line.slice(5);
      dataLines.push(raw.startsWith(" ") ? raw.slice(1) : raw);
    }
  }

  if (!eventName || dataLines.length === 0) return null;
  const parsed = JSON.parse(dataLines.join("\n"));
  return { event: eventName, data: parsed } as SSEFrame;
}

/**
 * Read raw UTF-8 byte chunks from a `ReadableStream`, reassemble `\n\n`-delimited SSE
 * frames across arbitrary TCP packet boundaries, and emit typed `SSEFrame`s.
 *
 * Handles three classic streaming failure modes:
 *   1. Multi-byte UTF-8 splits (`TextDecoder.decode(value, { stream: true })`).
 *   2. CRLF (`\r\n`) rewrites by intermediate proxies.
 *   3. Trailing frame at EOF even if the server omits the final `\n\n`.
 */
export async function consumeSseStream(
  stream: ReadableStream<Uint8Array>,
  onFrame: (frame: SSEFrame) => void,
): Promise<void> {
  const reader = stream.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      const blocks = buffer.split("\n\n");
      // Retain the trailing element: "" on a clean boundary, or an incomplete in-flight frame.
      buffer = blocks.pop() ?? "";

      for (const block of blocks) {
        const trimmed = block.trim();
        if (!trimmed) continue;
        const frame = parseSseFrame(trimmed);
        if (frame) onFrame(frame);
      }
    }

    // Flush any remaining decoder bytes and process a trailing frame without a closing `\n\n`.
    buffer += decoder.decode().replace(/\r\n/g, "\n");
    const tail = buffer.trim();
    if (tail) {
      const frame = parseSseFrame(tail);
      if (frame) onFrame(frame);
    }
  } finally {
    reader.releaseLock();
  }
}

/** Stream typed SSE frames from `POST /v1/query/stream`. */
export async function queryStream(
  question: string,
  onFrame: (frame: SSEFrame) => void,
  onHeaders?: (requestId: string | null) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch("/v1/query/stream", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify({ question }),
    signal,
  });

  // Backpressure (503) and validation errors (422) happen BEFORE SSE headers flush.
  if (!res.ok) {
    throw new Error(await extractErrorMessage(res));
  }

  onHeaders?.(res.headers.get("X-Request-ID"));

  if (!res.body) {
    throw new Error("ReadableStream not supported by this environment.");
  }

  await consumeSseStream(res.body, onFrame);
}
