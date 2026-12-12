"""Application settings, read once from environment variables (and .env in development).

Every tunable value lives here so that a change in behaviour is a config change, not a code
change. Settings are added phase by phase: only what the code already uses is defined.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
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
    rerank_min_score: float = Field(0.01, ge=0.0, le=1.0)
    context_max_tokens: int = Field(1500, ge=256)  # prompt reading dominates TTFT

    # --- LLM (Phase 2 drafts golden-set candidates with it; Phase 4 answers with it) ---
    llm_provider: Literal["ollama", "anthropic"] = "ollama"
    llm_retries: int = Field(2, ge=0, le=5)  # 429 / 5xx / network only, exponential backoff
    # Ollama (local, free). Two models: one answers, a small one rewrites follow-up questions.
    ollama_base_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen2.5:3b"  # 7b reads prompts ~3x slower on CPU (docs/generation.md)
    rewrite_model: str = "qwen2.5:1.5b"
    ollama_num_ctx: int = 4096  # prompt + answer must fit: context budget + ~1k
    # Read timeout between streamed chunks; the first arrives after the whole prompt is read,
    # which takes tens of seconds for a 7B model on CPU (spec: 30 s, for a hosted model).
    llm_timeout_s: float = 300.0
    # Anthropic (hosted). Credentials: ANTHROPIC_API_KEY or `ant auth login`.
    anthropic_model: str = "claude-opus-5-5"
    anthropic_rewrite_model: str = "claude-haiku-5-5"
    anthropic_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    anthropic_timeout_s: float = 30.0

    # --- Authentication (Phase 5) ---
    # HS256 signing key, >= 32 characters. Make one with:
    #   python -c "import secrets; print(secrets.token_urlsafe(48))"
    # Required in prod. In dev/test, if unset, a random key is made per process (tokens then
    # stop working on restart) and a warning is logged.
    jwt_secret: SecretStr | None = None
    jwt_ttl_minutes: int = Field(30, ge=1, le=24 * 60)  # short-lived: no refresh tokens in v1
    jwt_issuer: str = "rag-platform"
    # Rate limits per minute (in-process; a multi-instance deployment needs a shared store).
    rate_limit_login: int = Field(5, ge=1)  # per e-mail + client address
    rate_limit_chat: int = Field(10, ge=1)  # per user
    rate_limit_upload: int = Field(10, ge=1)  # per user

    # --- Answering (Phase 4) ---
    answer_prompt: str = "answer_v2"  # file in src/rag/generation/prompts/
    answer_max_tokens: int = Field(512, ge=64, le=4096)
    # Conversation memory: the last N turns (question + answer) go to query rewriting; older
    # turns are folded into a running summary instead of being sent whole.
    history_turns: int = Field(6, ge=0, le=20)

    @model_validator(mode="after")
    def _check_jwt_secret(self) -> "Settings":
        if self.jwt_secret is not None and len(self.jwt_secret.get_secret_value()) < 32:
            raise ValueError("JWT_SECRET must be at least 32 characters")
        if self.environment == "prod" and self.jwt_secret is None:
            raise ValueError("JWT_SECRET is required when ENVIRONMENT=prod")
        return self

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        if self.chunk_overlap_tokens >= self.chunk_max_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_MAX_TOKENS")
        return self


@lru_cache
def get_settings() -> Settings:
    """One Settings object per process. Tests call get_settings.cache_clear() to reload."""
    return Settings()
