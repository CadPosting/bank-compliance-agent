"""Settings for the bank compliance agent (TDD section 4).

All configuration comes from environment variables (or a local ``.env``).
Missing secrets fail at start-up with a clear message naming the variable.
Model ids and prompts live here and in ``app/graph/prompts.py``; nodes never
inline them.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, computed_field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Secrets that must be present at start-up. GROQ_API_KEY is optional: it is
# only required when FAST_PROVIDER=groq (see ``_require_groq_key``).
_REQUIRED_SECRETS = (
    "GOOGLE_API_KEY",
    "DATABASE_URL",
    "LANGSMITH_API_KEY",
)


class Settings(BaseSettings):
    """Application settings, read from the environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Secrets (required; ``_require_secrets`` fails construction when one is missing)
    google_api_key: str = Field(default="", repr=False)
    groq_api_key: str = Field(default="", repr=False)  # optional; only for FAST_PROVIDER=groq
    database_url: str = Field(default="", repr=False)
    langsmith_api_key: str = Field(default="", repr=False)

    # Fast-provider switch: guard/router/grader (TDD 2.1). "gemini" runs them on
    # MODEL_FAST via Gemini; "groq" needs GROQ_API_KEY (checked at start-up).
    fast_provider: Literal["gemini", "groq"] = "gemini"

    # LangSmith
    langsmith_tracing: bool = True
    langsmith_project: str = "bank-compliance-agent-dev"
    langsmith_endpoint: str = "https://eu.api.smith.langchain.com"

    # Model ids (free tier; limits and ids checked 2026-12-22, see docs/LOG.md)
    model_fast: str = "gemini-3.1-flash-lite"
    model_smart: str = "gemini-3.5-flash-lite"
    model_judge: str = "gemini-3.1-flash-lite"
    embed_model: str = "gemini-embedding-001"
    # Embedding width (TDD section 4): a constant 768 keeps the pgvector HNSW
    # index under its 2,000-dim limit. The validator rejects any override, and
    # the store enforces the same width on every write.
    embed_dimensions: int = 768

    # Rate limiters, just under the free-tier limits (12 = 20% under 15 RPM).
    # rpm_embed: 80 = 20% under the 100 RPM embedding limit.
    rpm_gemini: int = 12
    rpm_groq: int = 30
    rpm_embed: int = 80

    # Daily request caps (TDD 2.1, free tier checked 2026-12-22). Chat models
    # get 500 (the RPD of one Flash Lite model); embeddings get 1000.
    daily_cap: int = 500
    daily_cap_embed: int = 1000

    # Retrieval (TDD section 6, ``retrieve`` node: score filter)
    retrieval_k: int = 4
    retrieval_score_threshold: float = 0.5

    # The PGVector collection both ingest and the CLI graph search (M2 Part B
    # review: the CLI must search the collection ingestion writes to, not the
    # PGVector default).
    vector_collection: str = "chunks"

    # API
    allowed_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])
    rate_limit: str = "20/minute"

    @computed_field(repr=False)  # type: ignore[prop-decorator]
    @property
    def database_url_psycopg(self) -> str:
        """The configured URL as-is (psycopg form), for the checkpointer."""
        return self.database_url

    @computed_field(repr=False)  # type: ignore[prop-decorator]
    @property
    def database_url_sqlalchemy(self) -> str:
        """The SQLAlchemy form of ``DATABASE_URL``, for ``PGVector`` (TDD section 4)."""
        if self.database_url.startswith("postgresql://"):
            return "postgresql+psycopg://" + self.database_url.removeprefix("postgresql://")
        return self.database_url

    @field_validator("embed_dimensions")
    @classmethod
    def _embed_dimensions_is_constant(cls, value: int) -> int:
        """768 is fixed by TDD 2.1; reject any other EMBED_DIMENSIONS value."""
        if value != 768:
            raise ValueError(f"EMBED_DIMENSIONS must be 768, got {value}")
        return value

    @model_validator(mode="after")
    def _require_secrets(self) -> Settings:
        """Fail construction when a required secret is missing, not just ``get_settings``."""
        missing = [name for name in _REQUIRED_SECRETS if not getattr(self, name.lower())]
        if missing:
            raise MissingSecretError(
                "Missing required environment variable(s): "
                + ", ".join(missing)
                + ". Copy .env.example to .env and fill them in."
            )
        return self

    @model_validator(mode="after")
    def _require_groq_key(self) -> Settings:
        """GROQ_API_KEY is only needed when FAST_PROVIDER selects Groq."""
        if self.fast_provider == "groq" and not self.groq_api_key:
            raise MissingSecretError(
                "FAST_PROVIDER=groq requires GROQ_API_KEY, which is empty. Set "
                "GROQ_API_KEY in .env, or set FAST_PROVIDER=gemini to run on "
                "Gemini alone."
            )
        return self

    @model_validator(mode="after")
    def _require_groq_model_id(self) -> Settings:
        """FAST_PROVIDER=groq must not be paired with a Gemini MODEL_FAST id."""
        if self.fast_provider == "groq" and self.model_fast.startswith("gemini"):
            raise ValueError(
                "FAST_PROVIDER=groq requires MODEL_FAST to be a Groq model id, "
                f"but MODEL_FAST={self.model_fast!r} looks like a Gemini id. Set "
                "MODEL_FAST to a Groq id such as llama-3.3-70b-versatile, or set "
                "FAST_PROVIDER=gemini."
            )
        return self


def get_settings() -> Settings:
    """Load settings; construction fails when a secret is missing, naming it."""
    return Settings()


class MissingSecretError(RuntimeError):
    """Raised when a required secret is not set."""
