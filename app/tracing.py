"""Turn LangSmith tracing on from validated settings.

LangSmith reads ``os.environ``, not ``Settings``. ``Settings`` reads ``.env``
without exporting it, so an entry point that only builds ``Settings`` sends no
traces. Every entry point (CLI now, API later) calls ``configure_tracing`` once
at start-up. Existing environment values win, so a shell or test can override.
"""

from __future__ import annotations

import os

from app.config import Settings


def configure_tracing(settings: Settings) -> bool:
    """Export the LangSmith settings to the environment; return whether tracing is on."""
    if not settings.langsmith_tracing or not settings.langsmith_api_key:
        os.environ.setdefault("LANGSMITH_TRACING", "false")
        return False
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_API_KEY", settings.langsmith_api_key)
    os.environ.setdefault("LANGSMITH_PROJECT", settings.langsmith_project)
    os.environ.setdefault("LANGSMITH_ENDPOINT", settings.langsmith_endpoint)
    return os.environ["LANGSMITH_TRACING"].lower() == "true"
