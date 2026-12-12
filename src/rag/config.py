"""Application settings, read once from environment variables (and .env in development).

Every tunable value lives here so that a change in behaviour is a config change, not a code
change. Settings are added phase by phase: only what the code already uses is defined.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Runtime ---
    environment: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"

    # --- Database ---
    # Required: there is no safe default for a connection string with a password in it.
    database_url: str = Field(..., description="SQLAlchemy URL, postgresql+psycopg://...")
    # Fail a query rather than hold a pooled connection forever (spec section 9: pool exhaustion).
    db_statement_timeout_ms: int = 5000
    db_pool_size: int = 5

    # --- Embeddings (Phase 1.4) ---
    # Changing the model means re-embedding every document; the vector column is sized for it.
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384
    embed_batch_size: int = 32

    # --- Chunking (Phase 1.3). Defaults chosen by the Phase 3.5 grid (docs/retrieval.md).
    # Max is in embedding-model tokens (bge reads 510 + 2 special).
    chunking_strategy: Literal["fixed", "recursive", "structure", "semantic"] = "structure"
    chunk_max_tokens: int = Field(400, ge=32, le=510)
    chunk_overlap_tokens: int = Field(50, ge=0)

    # --- Uploads (Phase 1.5) ---
    upload_dir: Path = Path("data/uploads")
    max_upload_mb: int = 50
    # A DOCX is a zip: refuse ones that expand to more than this (zip bombs, threat T7).
    max_docx_uncompressed_mb: int = 200

    # --- Retrieval (Phase 3). Defaults are the Phase 3 experiment winners (docs/retrieval.md).
    retrieval_mode: Literal["semantic", "keyword", "hybrid"] = "hybrid"
    retrieval_candidate_k: int = Field(30, ge=1, le=200)  # per retriever, before fusion
    retrieval_top_k: int = Field(10, ge=1, le=50)  # returned after fusion / rerank
    retrieval_rrf_k: int = Field(60, ge=1)
    keyword_operator: Literal["or", "and"] = "or"
    hnsw_ef_search: int = Field(100, ge=1, le=1000)
    hnsw_iterative_scan: Literal["off", "relaxed_order", "strict_order"] = "relaxed_order"
    # Empty string = no reranking. Cost grows with candidates x chunk length (CPU: seconds).
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = Field(20, ge=1, le=200)
    rerank_max_length: int = Field(512, ge=64, le=512)
    # Top rerank score below this = "nothing relevant": the answer step refuses (Phase 4).
    rerank_min_score: float = Field(0.1, ge=0.0, le=1.0)
    context_max_tokens: int = Field(2500, ge=256)

    # --- LLM (Phase 2 uses it to draft golden-set candidates; Phase 4 to answer) ---
    llm_provider: Literal["ollama"] = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen2.5:7b"
    llm_timeout_s: float = 300.0  # CPU inference of a 7B model is slow

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        if self.chunk_overlap_tokens >= self.chunk_max_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_MAX_TOKENS")
        return self


@lru_cache
def get_settings() -> Settings:
    """One Settings object per process. Tests call get_settings.cache_clear() to reload."""
    return Settings()
