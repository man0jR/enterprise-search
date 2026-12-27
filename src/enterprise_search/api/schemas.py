"""Pydantic v2 request/response contracts for the Level 5 Enterprise Search API."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Natural-language enterprise search query.",
        examples=["What is the default contractor access expiration period?"],
    )

    @field_validator("question")
    @classmethod
    def strip_and_check_nonempty(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("Question must contain at least 3 non-whitespace characters.")
        return cleaned


class SourceCitation(BaseModel):
    source_id: str
    doc_id: str
    title: str
    source_type: str
    score: float
    mode: str
    included_chunks: int
    total_chunks: int


class LatencyBreakdown(BaseModel):
    router: float
    embed: float
    retrieve_total: float
    rerank: float
    expand: float
    generate: float
    total: float


class QueryResponse(BaseModel):
    request_id: str
    question: str
    answer: str
    route: Literal["simple", "complex", "escalated"]
    router_probability: float
    subqueries: list[str]
    reflection_triggered: bool
    citations: list[SourceCitation]
    sources_considered: list[SourceCitation]
    context_tokens: int
    prompt_tokens: int
    completion_tokens: int
    latency_ms: LatencyBreakdown


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    status: Literal["ready"] = "ready"
    collection: str
    max_concurrency: int
    request_timeout_s: float
