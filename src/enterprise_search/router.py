"""
Level 4: Upfront Query Complexity Router powered by OpenAI Decisions API (`gpt-6-luna`).

Why Decisions API (`predicate`) instead of Chat Completions JSON?
  - Returns a typed probability directly without generating prose or JSON tokens
    (~10x faster than Responses API; $0.10/1M input tokens, $0 output tokens).
  - Using a `predicate` (`needs_agentic_rag`) yields a tunable probability in [0, 1]
    so we can inspect routing precision/recall across all 10 categories and adjust
    `threshold` empirically rather than trusting an opaque label.
"""

from dataclasses import dataclass
import json
import time

from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError
from opentelemetry import trace
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

DECISIONS_MODEL = "gpt-6-luna"
DECISIONS_INPUT_PER_1M = 0.10  # Output tokens are $0 on the Decisions API.

ROUTER_PREDICATE_INSTRUCTIONS = """Decide whether this enterprise search query requires multi-step agentic retrieval (decomposing into multiple sub-queries and combining evidence across multiple documents) rather than a single direct document lookup.

Answer TRUE when the query exhibits one or more of these signals:
- Asks multiple distinct questions or facets together (e.g., asking for policy/config details AND troubleshooting steps, or asking for both public and private rules across teams).
- Asks for exhaustive aggregation, synthesis, or comparison across multiple documents, projects, incidents, or conflicting sources ("across all...", "what ended up approved...", "how do we handle... and what artifacts...").
- Asks for a broad, high-level overview, summary, or overarching strategy, architecture, or themes across the company or multiple teams — even if phrased as a single short sentence.
- Describes a technical issue, customer, or architecture indirectly without naming the exact document, team, or technical term, so query reformulation is needed to find the right documents.

Answer FALSE when the query is a focused single-lookup question targeting one specific policy, parameter, event, or fact from a single document."""


@dataclass(frozen=True)
class RoutingDecision:
    route: str          # "simple" | "complex"
    probability: float  # Predicate probability in [0.0, 1.0]
    refused: bool       # True if the Decisions API returned a refusal answer
    latency_ms: float
    input_tokens: int


class DecisionsQueryRouter:
    """Fast binary query router backed by OpenAI `client.decisions.create(...)`."""

    def __init__(
        self,
        openai_client: AsyncOpenAI,
        threshold: float = 0.50,
        model: str = DECISIONS_MODEL,
    ) -> None:
        self._client = openai_client
        self.threshold = threshold
        self.model = model

        # Cumulative telemetry for run-level reporting
        self.total_calls = 0
        self.total_input_tokens = 0
        self.total_refusals = 0

    def estimated_cost_usd(self) -> float:
        return (self.total_input_tokens / 1_000_000.0) * DECISIONS_INPUT_PER_1M

    @retry(
        retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIConnectionError)),
        wait=wait_exponential_jitter(initial=0.5, max=15.0),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    async def _call_decisions(self, question: str):
        return await self._client.decisions.create(
            model=self.model,
            input=question,
            questions=[
                {
                    "type": "predicate",
                    "name": "needs_agentic_rag",
                    "instructions": ROUTER_PREDICATE_INSTRUCTIONS,
                }
            ],
        )

    async def route(
        self,
        question: str,
        tracer: trace.Tracer,
    ) -> RoutingDecision:
        """Classify a query as 'simple' (Fast L3 path) or 'complex' (LangGraph path)."""
        t0 = time.perf_counter()

        # Wrap explicitly in an OpenTelemetry span so Arize Phoenix always shows
        # routing latency, probability, and branch choice even if an older
        # openinference-openai version doesn't natively parse `Decision` responses.
        with tracer.start_as_current_span("query_complexity_router") as span:
            span.set_attribute("openinference.span.kind", "CHAIN")
            span.set_attribute("input.value", question)
            span.set_attribute("router.model", self.model)
            span.set_attribute("router.threshold", self.threshold)

            resp = await self._call_decisions(question)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            self.total_calls += 1
            usage = getattr(resp, "usage", None)
            in_tokens = int(getattr(usage, "input_tokens", 0) or 0)
            self.total_input_tokens += in_tokens

            # Match answer defensively by `name` (the API echoes question names back).
            ans = next(
                (a for a in resp.answers if getattr(a, "name", None) == "needs_agentic_rag"),
                resp.answers[0],
            )
            ans_type = getattr(ans, "type", "")

            if ans_type == "refusal":
                # A refusal means the model declined to answer, typically for safety or policy reasons
                # Production safety: never crash on a refusal; fall back to the safe fast path.
                self.total_refusals += 1
                decision = RoutingDecision(
                    route="simple",
                    probability=0.0,
                    refused=True,
                    latency_ms=latency_ms,
                    input_tokens=in_tokens,
                )
            else:
                prob = float(getattr(ans, "probability", 0.0))
                route = "complex" if prob >= self.threshold else "simple"
                decision = RoutingDecision(
                    route=route,
                    probability=prob,
                    refused=False,
                    latency_ms=latency_ms,
                    input_tokens=in_tokens,
                )

            span.set_attribute("router.route", decision.route)
            span.set_attribute("router.probability", decision.probability)
            span.set_attribute("router.refused", decision.refused)
            span.set_attribute("router.input_tokens", decision.input_tokens)
            span.set_attribute(
                "output.value",
                json.dumps(
                    {
                        "route": decision.route,
                        "probability": round(decision.probability, 4),
                        "refused": decision.refused,
                    }
                ),
            )
            return decision
