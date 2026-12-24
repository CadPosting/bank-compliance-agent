"""Shared test fixtures. Unit tests never touch the network."""

from __future__ import annotations

from pathlib import Path

import pytest

# Env vars Settings reads; cleared so the host environment cannot leak in.
_ENV_VARS = (
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "DATABASE_URL",
    "LANGSMITH_API_KEY",
    "LANGSMITH_TRACING",
    "LANGSMITH_PROJECT",
    "LANGSMITH_ENDPOINT",
    "FAST_PROVIDER",
    "MODEL_FAST",
    "MODEL_SMART",
    "MODEL_JUDGE",
    "EMBED_MODEL",
    "EMBED_DIMENSIONS",
    "RPM_GEMINI",
    "RPM_GROQ",
    "RPM_EMBED",
    "DAILY_CAP",
    "DAILY_CAP_EMBED",
    "RETRIEVAL_K",
    "RETRIEVAL_SCORE_THRESHOLD",
    "VECTOR_COLLECTION",
    "ALLOWED_ORIGINS",
    "RATE_LIMIT",
)


@pytest.fixture
def full_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Set every var the M0 spec reads, to nondefault placeholder values."""
    monkeypatch.chdir(tmp_path)  # no .env can leak in
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:app@localhost:5432/agent")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_PROJECT", "test-project")
    monkeypatch.setenv("FAST_PROVIDER", "gemini")
    monkeypatch.setenv("MODEL_FAST", "test-model-fast")
    monkeypatch.setenv("MODEL_SMART", "test-model-smart")
    monkeypatch.setenv("MODEL_JUDGE", "test-model-judge")
    monkeypatch.setenv("EMBED_MODEL", "test-embed-model")
    monkeypatch.setenv("EMBED_DIMENSIONS", "768")
    monkeypatch.setenv("RPM_GEMINI", "5")
    monkeypatch.setenv("RPM_GROQ", "15")
    monkeypatch.setenv("RPM_EMBED", "40")
    monkeypatch.setenv("DAILY_CAP", "10")
    monkeypatch.setenv("DAILY_CAP_EMBED", "20")
    monkeypatch.setenv("RETRIEVAL_K", "7")
    monkeypatch.setenv("RETRIEVAL_SCORE_THRESHOLD", "0.25")
    # JSON list, the same format .env.example documents.
    monkeypatch.setenv("ALLOWED_ORIGINS", '["https://ci.example.com"]')
    monkeypatch.setenv("RATE_LIMIT", "5/minute")


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Clear every var, so a test can remove one specific secret."""
    monkeypatch.chdir(tmp_path)  # no .env can leak in
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def pytest_addoption(parser: pytest.Parser) -> None:
    """``--run-db`` lets the ``db``-marked tests run (Docker Postgres)."""
    parser.addoption(
        "--run-db",
        action="store_true",
        default=False,
        help="run tests marked db (needs the local Docker Postgres)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """``db`` tests are skipped by default; run them with --run-db or -m db."""
    if config.getoption("--run-db"):
        return
    markexpr = config.getoption("-m") or ""
    if markexpr.strip() == "db":
        return
    skip_db = pytest.mark.skip(reason="db test; run with --run-db")
    for item in items:
        if "db" in item.keywords:
            item.add_marker(skip_db)


@pytest.fixture(autouse=True)
def _no_tracing_and_restore_env() -> object:
    """Keep every test offline and isolated.

    ``hello_trace`` calls ``load_dotenv``, which writes the owner's real ``.env``
    straight into ``os.environ``. Without this fixture those keys stayed set for
    every later test, and LangChain sent real traces to LangSmith.
    """
    import os

    saved = dict(os.environ)
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
        os.environ[name] = "false"
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture(autouse=True)
def _no_real_daily_counter(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit tests never touch Postgres: a default-built ``Llm`` gets an in-memory
    counter. ``db``-marked tests construct ``PgDailyCounter`` themselves."""
    if request.node.get_closest_marker("db") or request.node.get_closest_marker("real_counter"):
        return
    import app.llm

    monkeypatch.setattr(app.llm, "_default_pool", lambda settings: None)
    monkeypatch.setattr(app.llm, "PgDailyCounter", lambda *a, **k: app.llm.MemoryDailyCounter())
