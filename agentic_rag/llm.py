"""LLM factory - ChatGroq with fallback and rate limiting."""

from functools import lru_cache
from typing import Literal

from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_groq import ChatGroq

from agentic_rag.config import settings


# Rate limiter: throttle before Groq returns 429
_limiter = InMemoryRateLimiter(
    requests_per_second=settings.groq_rps,
    max_bucket_size=5,
)


@lru_cache
def get_llm(tier: Literal["fast", "strong"] = "fast") -> ChatGroq:
    """
    Get a ChatGroq instance with rate limiting and retries.

    Args:
        tier: "fast" for router/graders/rewrites, "strong" for final answers

    Returns:
        ChatGroq instance
    """
    if tier == "fast":
        return ChatGroq(
            model=settings.fast_model,
            api_key=settings.groq_api_key,
            temperature=0,
            max_retries=3,
            rate_limiter=_limiter,
        )
    else:
        # strong.with_fallbacks([fast]) - if 120B is rate-limited, fall back to 20B
        return ChatGroq(
            model=settings.strong_model,
            api_key=settings.groq_api_key,
            temperature=0,
            max_retries=3,
            rate_limiter=_limiter,
        )


def get_answer_llm(tag: str = "qa_answer") -> ChatGroq:
    """Strong model for answers, falls back to fast if rate-limited."""
    return get_llm("strong").with_fallbacks([get_llm("fast")]).with_config(tags=[tag])


def structured(schema, tier: str = "fast"):
    """Return a model with structured output method from settings."""
    return get_llm(tier).with_structured_output(schema, method=settings.structured_method)