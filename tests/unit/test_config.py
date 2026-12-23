"""M0 unit tests for app.config (spec: tests/unit/test_config.py)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import MissingSecretError, Settings, get_settings

# Read without .env so the tests never depend on the owner's local file.
ENV_KWARGS = {"_env_file": None}


def test_loads_with_all_vars_set(full_env: None) -> None:
    settings = Settings(**ENV_KWARGS)
    assert settings.google_api_key == "test-google-key"
    assert settings.groq_api_key == "test-groq-key"
    assert settings.langsmith_api_key == "test-langsmith-key"
    assert settings.database_url == "postgresql://app:app@localhost:5432/agent"
    assert settings.langsmith_tracing is True
    assert settings.langsmith_project == "test-project"
    assert settings.fast_provider == "gemini"
    assert settings.model_fast == "test-model-fast"
    assert settings.model_smart == "test-model-smart"
    assert settings.model_judge == "test-model-judge"
    assert settings.embed_model == "test-embed-model"
    assert settings.embed_dimensions == 768
    assert settings.rpm_gemini == 5
    assert settings.rpm_groq == 15
    assert settings.retrieval_k == 7
    assert settings.retrieval_score_threshold == 0.25
    # JSON list, the same format .env.example documents.
    assert settings.allowed_origins == ["https://ci.example.com"]
    assert settings.rate_limit == "5/minute"


def test_derives_two_database_urls(full_env: None) -> None:
    settings = Settings(**ENV_KWARGS)
    assert settings.database_url_psycopg == "postgresql://app:app@localhost:5432/agent"
    assert settings.database_url_sqlalchemy == "postgresql+psycopg://app:app@localhost:5432/agent"


def test_get_settings_ok_with_all_vars(full_env: None) -> None:
    assert get_settings().google_api_key == "test-google-key"


def test_missing_google_api_key_fails_with_clear_message(
    clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:app@localhost:5432/agent")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    with pytest.raises(MissingSecretError, match="GOOGLE_API_KEY"):
        get_settings()


def test_missing_groq_api_key_is_fine_with_fast_provider_gemini(
    clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Groq is optional: the app runs on Gemini alone by default.
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:app@localhost:5432/agent")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    settings = get_settings()
    assert settings.fast_provider == "gemini"
    assert settings.groq_api_key == ""


def test_fast_provider_defaults_to_gemini(clean_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:app@localhost:5432/agent")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    assert get_settings().fast_provider == "gemini"


def test_missing_groq_api_key_fails_with_fast_provider_groq(
    clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:app@localhost:5432/agent")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    monkeypatch.setenv("FAST_PROVIDER", "groq")
    with pytest.raises(MissingSecretError, match="GROQ_API_KEY"):
        get_settings()


def test_fast_provider_groq_loads_with_key(
    clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:app@localhost:5432/agent")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    monkeypatch.setenv("FAST_PROVIDER", "groq")
    monkeypatch.setenv("MODEL_FAST", "llama-3.3-70b-versatile")
    settings = get_settings()
    assert settings.fast_provider == "groq"
    assert settings.model_fast == "llama-3.3-70b-versatile"


def test_fast_provider_groq_with_gemini_model_fast_fails(
    clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Switching FAST_PROVIDER to groq while MODEL_FAST is still a Gemini id
    # must fail at start-up with a message naming a Groq model id.
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:app@localhost:5432/agent")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    monkeypatch.setenv("FAST_PROVIDER", "groq")
    monkeypatch.setenv("MODEL_FAST", "gemini-flash-lite-latest")
    with pytest.raises(ValidationError, match="MODEL_FAST"):
        get_settings()


def test_missing_langsmith_api_key_fails_with_clear_message(
    clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:app@localhost:5432/agent")
    with pytest.raises(MissingSecretError, match="LANGSMITH_API_KEY"):
        get_settings()


def test_missing_database_url_fails_with_clear_message(
    clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    with pytest.raises(MissingSecretError, match="DATABASE_URL"):
        get_settings()


def test_direct_construction_validates_secrets(clean_env: None) -> None:
    # Settings() must not bypass the fail-fast check that get_settings() does.
    with pytest.raises(MissingSecretError):
        Settings(**ENV_KWARGS)


def test_database_url_hidden_from_representations(
    clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:secretpw@db.example.com:5432/agent")
    settings = get_settings()
    rendered = repr(settings)
    assert "secretpw" not in rendered
    assert "postgresql://" not in rendered
    assert "postgresql+psycopg://" not in rendered
    assert "db.example.com" not in rendered


def test_get_settings_ignores_dotenv_file(full_env: None) -> None:
    # Settings() here must not pick up a real .env; conftest cleared the env,
    # and full_env set placeholders, so the values are the test's own.
    settings = Settings(**ENV_KWARGS)
    assert settings.database_url == "postgresql://app:app@localhost:5432/agent"


def test_free_tier_defaults(clean_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    # Free-tier ids and limits checked 2026-12-22 (docs/LOG.md). Splitting the
    # chat calls across two Flash Lite models keeps both daily quotas usable.
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:app@localhost:5432/agent")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    settings = get_settings()
    assert settings.model_smart == "gemini-3.5-flash-lite"
    assert settings.model_fast == "gemini-3.1-flash-lite"
    assert settings.model_judge == "gemini-3.1-flash-lite"
    assert settings.rpm_gemini == 12
    assert settings.langsmith_endpoint == "https://eu.api.smith.langchain.com"


def test_retrieval_defaults(clean_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:app@localhost:5432/agent")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    settings = get_settings()
    assert settings.retrieval_k == 4
    assert settings.retrieval_score_threshold == 0.5


def test_embed_dimensions_default(clean_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    # TDD section 4: 768 dims keeps the HNSW index under its 2,000-dim limit.
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:app@localhost:5432/agent")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    assert get_settings().embed_dimensions == 768


def test_embed_dimensions_rejects_override(
    clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # M1 round 2: 768 is a constant; any other EMBED_DIMENSIONS must be rejected.
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:app@localhost:5432/agent")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    monkeypatch.setenv("EMBED_DIMENSIONS", "1536")
    with pytest.raises(ValidationError):
        get_settings()
