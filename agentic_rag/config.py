"""Configuration settings for agentic_rag."""

import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Groq / LLM
    groq_api_key: str
    fast_model: str = "openai/gpt-oss-20b"
    strong_model: str = "openai/gpt-oss-120b"
    structured_method: str = "json_schema"  # gpt-oss models need schema enforcement, not tool calling
    groq_rps: float = 0.5

    # Embeddings / Reranker (keep existing all-MiniLM-L6-v2, no re-embedding)
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Database
    database_url: str

    # Limits
    max_qa_retries: int = 2
    max_gen_attempts: int = 2
    max_compare_targets: int = 3

    # Langfuse (optional)
    langfuse_public_key: Optional[str] = None
    langfuse_secret_key: Optional[str] = None
    langfuse_host: Optional[str] = None


settings = Settings()