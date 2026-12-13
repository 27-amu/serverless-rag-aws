"""Central configuration, read from environment variables.

Every setting has a local-friendly default so the app runs on a laptop
without an AWS account (LLM_PROVIDER=ollama or fake, STORAGE_BACKEND=local).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # Where documents and the vector index live: "s3" or "local"
    storage_backend: str = field(default_factory=lambda: _env("STORAGE_BACKEND", "local"))
    bucket_name: str = field(default_factory=lambda: _env("BUCKET_NAME", ""))
    local_data_dir: str = field(default_factory=lambda: _env("LOCAL_DATA_DIR", "./data"))
    docs_prefix: str = field(default_factory=lambda: _env("DOCS_PREFIX", "docs/"))
    index_prefix: str = field(default_factory=lambda: _env("INDEX_PREFIX", "index/"))

    # Query analytics sink: "dynamodb" or "local"
    analytics_backend: str = field(default_factory=lambda: _env("ANALYTICS_BACKEND", "local"))
    analytics_table: str = field(default_factory=lambda: _env("ANALYTICS_TABLE", ""))
    analytics_ttl_days: int = field(default_factory=lambda: int(_env("ANALYTICS_TTL_DAYS", "30")))

    # Model provider: "bedrock", "ollama", "groq" (free hosted demo) or "fake" (deterministic, for tests).
    # Defaults to groq when a GROQ_API_KEY is present.
    llm_provider: str = field(
        default_factory=lambda: _env("LLM_PROVIDER", "groq" if os.environ.get("GROQ_API_KEY") else "ollama")
    )
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY", ""))
    groq_model: str = field(default_factory=lambda: _env("GROQ_MODEL", "llama-3.3-70b-versatile"))
    aws_region: str = field(default_factory=lambda: _env("AWS_REGION", "us-east-1"))
    bedrock_embed_model: str = field(
        default_factory=lambda: _env("BEDROCK_EMBED_MODEL", "amazon.titan-embed-text-v2:0")
    )
    bedrock_chat_model: str = field(
        default_factory=lambda: _env("BEDROCK_CHAT_MODEL", "amazon.nova-micro-v1:0")
    )
    embed_dimensions: int = field(default_factory=lambda: int(_env("EMBED_DIMENSIONS", "512")))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    ollama_chat_model: str = field(default_factory=lambda: _env("OLLAMA_CHAT_MODEL", "llama3.2"))
    ollama_embed_model: str = field(
        default_factory=lambda: _env("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    )

    # Retrieval
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "800")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "120")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "4")))
    # Chunks scoring below this cosine similarity are treated as "not relevant".
    min_score: float = field(default_factory=lambda: float(_env("MIN_SCORE", "0.25")))


def get_settings() -> Settings:
    return Settings()
