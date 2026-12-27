"""Environment-backed configuration for the Level 5 Enterprise Search API."""

from dataclasses import dataclass
import os

from dotenv import load_dotenv

from enterprise_search.context_builder import DEFAULT_CONTEXT_TOKEN_BUDGET
from enterprise_search.rag_l1 import DEFAULT_GENERATOR_MODEL


@dataclass(frozen=True)
class APISettings:
    qdrant_url: str = "http://localhost:6333"
    generator_model: str = DEFAULT_GENERATOR_MODEL
    phoenix_project: str = "enterprise-rag-l5-api"
    enable_tracing: bool = True
    max_concurrency: int = 10
    semaphore_wait_s: float = 2.0
    request_timeout_s: float = 45.0
    route_threshold: float = 0.50
    escalation_threshold: float = 0.80
    reflection_min_score: float = 0.40
    context_token_budget: int = DEFAULT_CONTEXT_TOKEN_BUDGET
    max_retries: int = 1
    top_n: int = 10

    @classmethod
    def from_env(cls) -> "APISettings":
        load_dotenv()
        return cls(
            qdrant_url=os.getenv("QDRANT_URL", cls.qdrant_url),
            generator_model=os.getenv("GENERATOR_MODEL", cls.generator_model),
            phoenix_project=os.getenv("PHOENIX_PROJECT", cls.phoenix_project),
            enable_tracing=os.getenv("ENABLE_TRACING", "true").lower() == "true",
            max_concurrency=int(os.getenv("MAX_CONCURRENCY", str(cls.max_concurrency))),
            semaphore_wait_s=float(os.getenv("SEMAPHORE_WAIT_S", str(cls.semaphore_wait_s))),
            request_timeout_s=float(os.getenv("REQUEST_TIMEOUT_S", str(cls.request_timeout_s))),
        )
