"""M0 smoke script: one Gemini call and one fast-provider call, traced in LangSmith.

The fast provider comes from ``FAST_PROVIDER``: "gemini" (default) calls
Gemini with ``MODEL_FAST``, "groq" calls Groq with ``MODEL_FAST``. The Groq
import stays lazy, only when it is used.

Needs real keys in ``.env`` (owner action). LangSmith reads environment
variables, not settings defaults, so the script requires ``LANGSMITH_TRACING``
to be explicitly ``true`` and ``LANGSMITH_API_KEY`` to be present in
``os.environ`` (after ``load_dotenv``); otherwise it exits 2 without claiming
traces were sent. The project and endpoint are propagated from Settings into
``os.environ`` when absent, so traces land in the configured project and
region. Exits nonzero if either provider call fails, while still attempting
both, and each provider is built and called inside its own error handler so a
constructor failure cannot stop the other provider. Every call also runs under
a hard wall-clock deadline (:data:`PROVIDER_TIMEOUT_SECONDS`); the SDK's HTTP
timeout alone is not one. Not run in CI (real model calls only; unit tests
fake the models via ``_build_models``).
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.config import Settings

# Hard wall-clock deadline per provider call, seconds (TDD 2.1). The SDK's
# own HTTP timeout is not a wall-clock guarantee: a slow response can exceed
# it, so every call also runs under this deadline via a future timeout.
PROVIDER_TIMEOUT_SECONDS: float = 60.0


def _fail(message: str, code: int = 1) -> int:
    """Print to stderr and return the given exit status."""
    print(message, file=sys.stderr)
    return code


def _build_models(settings: Settings) -> list[tuple[str, Callable[[], Any]]]:
    """One ``(name, factory)`` pair per provider. Imports are deferred so
    tests can replace this function with fakes; no network here. Building the
    model happens inside the factory, so the caller can handle a constructor
    failure per provider. The fast provider follows ``FAST_PROVIDER``; the
    Groq import only happens when Groq is actually selected."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    providers: list[tuple[str, Callable[[], Any]]] = [
        (
            "gemini",
            lambda: ChatGoogleGenerativeAI(
                model=settings.model_smart,
                google_api_key=settings.google_api_key,
                temperature=0,
                timeout=PROVIDER_TIMEOUT_SECONDS,
                # TDD 2.1: SDK retries off. Google's SDK reads max_retries=0 as
                # "use the default (5)"; 1 means one attempt, no retries
                # (langchain_google_genai/_common.py, "Disabling retries").
                max_retries=1,
            ),
        ),
    ]
    if settings.fast_provider == "groq":
        from langchain_groq import ChatGroq

        providers.append(
            (
                "groq",
                lambda: ChatGroq(
                    model=settings.model_fast,
                    api_key=settings.groq_api_key,
                    temperature=0,
                    request_timeout=PROVIDER_TIMEOUT_SECONDS,
                    max_retries=0,
                ),
            ),
        )
    else:
        providers.append(
            (
                "fast",
                lambda: ChatGoogleGenerativeAI(
                    model=settings.model_fast,
                    google_api_key=settings.google_api_key,
                    temperature=0,
                    timeout=PROVIDER_TIMEOUT_SECONDS,
                    max_retries=1,  # 0 would mean the SDK default (5); see above
                ),
            ),
        )
    return providers


def _run_with_deadline(fn: Callable[[], Any], timeout: float) -> Any:
    """Run ``fn`` in a daemon thread and give up after ``timeout`` seconds.

    A daemon thread does not keep the process alive, so a call stuck past the
    deadline cannot stop the script from exiting (a ThreadPoolExecutor worker
    would be joined at exit).
    """
    box: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

    def target() -> None:
        try:
            box.put((True, fn()))
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
            box.put((False, exc))

    threading.Thread(target=target, daemon=True).start()
    try:
        ok, value = box.get(timeout=timeout)
    except queue.Empty:
        raise TimeoutError from None
    if not ok:
        raise value
    return value


def _call_provider(factory: Callable[[], Any], prompt: str) -> Any:
    """Build the model and invoke it; the unit the deadline thread runs."""
    return factory().invoke(prompt)


def main() -> int:
    try:
        from dotenv import find_dotenv, load_dotenv

        # usecwd: look for .env from the working directory only, not from this
        # file's location, so a .env elsewhere cannot re-add cleared variables.
        dotenv_path = find_dotenv(usecwd=True)
        if dotenv_path:
            load_dotenv(dotenv_path)  # puts .env into os.environ for LangSmith
        from app.config import MissingSecretError, get_settings
        from app.logging import get_logger, setup_logging

        setup_logging()
    except ImportError as exc:  # pragma: no cover - environment problem, not logic
        return _fail(f"Cannot run hello_trace: {type(exc).__name__}")

    # LangSmith reads os.environ, not Settings defaults. Require the tracing
    # switch and its key to be explicitly present, or calls may run untraced.
    if os.environ.get("LANGSMITH_TRACING") != "true":
        return _fail(
            "Cannot run hello_trace: set LANGSMITH_TRACING=true explicitly in "
            "the environment or .env; LangSmith reads environment variables, "
            "and without it calls would go untraced.",
            code=2,
        )
    if not os.environ.get("LANGSMITH_API_KEY"):
        return _fail(
            "Cannot run hello_trace: LANGSMITH_API_KEY is not set in the "
            "environment; traces cannot be sent without it.",
            code=2,
        )

    try:
        settings = get_settings()
    except MissingSecretError as exc:
        return _fail(f"Cannot run hello_trace: {exc}")

    log = get_logger("hello_trace")
    # LangSmith reads its project from os.environ, not from Settings. Propagate
    # the validated project when the variable is absent so traces land in the
    # project the script reports.
    if "LANGSMITH_PROJECT" not in os.environ:
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    # Same for the endpoint: without LANGSMITH_ENDPOINT the SDK uses its
    # default region, so traces could leave the configured one. Propagate
    # before any model call initializes tracing.
    if "LANGSMITH_ENDPOINT" not in os.environ:
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    request_id = uuid.uuid4().hex
    prompt = "Reply with exactly: hello"
    providers = _build_models(settings)

    failures = 0
    try:
        for name, factory in providers:
            # Build and call each provider inside its own handler: a constructor
            # failure stops only that provider, and only the safe error type is
            # logged or printed (exception text can carry keys or user content).
            # The SDK's HTTP timeout is not a wall-clock guarantee, so every
            # call also runs under the hard deadline below.
            started = time.perf_counter()
            try:
                response = _run_with_deadline(
                    lambda f=factory: _call_provider(f, prompt), PROVIDER_TIMEOUT_SECONDS
                )
                duration_ms = round((time.perf_counter() - started) * 1000, 1)
                log.info(
                    "hello trace call finished",
                    extra={
                        "node": f"hello_{name}",
                        "event": "hello_trace",
                        "duration_ms": duration_ms,
                        "request_id": request_id,
                    },
                )
                text = response.text.strip() if hasattr(response, "text") else response.content
                print(f"{name}: {text}")
            except TimeoutError:
                # The deadline fired. Log the allow-listed code and count the
                # failure; the worker thread may still be running.
                log.error(
                    "hello trace call failed",
                    extra={
                        "node": f"hello_{name}",
                        "event": "hello_trace_error",
                        "error": "TimeoutError",
                        "request_id": request_id,
                    },
                )
                print(
                    f"{name}: FAILED (TimeoutError after {PROVIDER_TIMEOUT_SECONDS:g}s, "
                    f"request {request_id})",
                    file=sys.stderr,
                )
                failures += 1
            except Exception as exc:  # noqa: BLE001 - report and continue to the other provider
                error_type = type(exc).__name__
                log.error(
                    "hello trace call failed",
                    extra={
                        "node": f"hello_{name}",
                        "event": "hello_trace_error",
                        "error": error_type,
                        "request_id": request_id,
                    },
                )
                print(f"{name}: FAILED ({error_type}, request {request_id})", file=sys.stderr)
                failures += 1
    finally:
        # Timed-out calls run in daemon threads, so nothing here waits on them
        # and the process can exit at once.
        pass

    # Report the project and endpoint LangSmith will actually read from os.environ.
    print("Traces go to LangSmith project:", os.environ["LANGSMITH_PROJECT"])
    print("Traces go to LangSmith endpoint:", os.environ["LANGSMITH_ENDPOINT"])
    if failures:
        return _fail(f"{failures} of {len(providers)} provider call(s) failed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
