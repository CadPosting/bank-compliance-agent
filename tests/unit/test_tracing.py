"""configure_tracing exports LangSmith settings without overriding the shell."""

from __future__ import annotations

import os

import pytest

from app.config import get_settings
from app.tracing import configure_tracing


def test_exports_settings_when_absent(full_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LANGSMITH_TRACING", "LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    settings = get_settings()
    monkeypatch.delenv("LANGSMITH_TRACING")
    assert configure_tracing(settings) is True
    assert os.environ["LANGSMITH_PROJECT"] == settings.langsmith_project
    assert os.environ["LANGSMITH_ENDPOINT"] == settings.langsmith_endpoint


def test_shell_value_wins(full_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = get_settings()  # settings say tracing on
    monkeypatch.setenv("LANGSMITH_TRACING", "false")  # the shell says off
    assert configure_tracing(settings) is False
