/**
 * Vite Dev Proxy Configuration.
 *
 * Why proxy `/v1`, `/health`, and `/ready` instead of calling `http://127.0.0.1:8000` directly?
 *   1. Zero CORS pollution: The browser sees same-origin requests on `localhost:5173`, so we
 *      don't have to loosen FastAPI's production `CORSMiddleware` or pay an `OPTIONS` preflight
 *      round-trip before every POST.
 *   2. Unbuffered SSE pass-through: Vite's underlying `http-proxy` streams response chunks as
 *      FastAPI flushes them (`X-Accel-Buffering: no`), preserving live token deltas.
 */

import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/v1": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/health": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/ready": { target: "http://127.0.0.1:8000", changeOrigin: true },
    },
  },
});
