"""M0 unit tests for scripts/hello_trace.py. Models are fakes; no network."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "hello_trace.py"


def _load_hello_trace() -> Any:
    """Import scripts/hello_trace.py as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("hello_trace_under_test", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeModel:
    """Stand-in for a chat model: records prompts, returns or raises."""

    def __init__(self, result: Any = None, error: Exception | None = None) -> None:
        self._result = result
        self._error = error
        self.calls: list[str] = []

    def invoke(self, prompt: str) -> Any:
        self.calls.append(prompt)
        if self._error is not None:
            raise self._error
        return self._result


@pytest.fixture
def hello_trace(monkeypatch: pytest.MonkeyPatch, full_env: None) -> Any:
    """Fresh module import; tracing on via full_env, no .env in cwd."""
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    return _load_hello_trace()


def _use_models(hello_trace: Any, models: list[tuple[str, Any]]) -> None:
    hello_trace._build_models = lambda settings: [  # type: ignore[method-assign]
        (name, (lambda model=model: model)) for name, model in models
    ]


def _use_factories(hello_trace: Any, factories: list[tuple[str, Any]]) -> None:
    hello_trace._build_models = lambda settings: factories  # type: ignore[method-assign]


def _settings() -> Any:
    """Real Settings from the cleared test env (full_env placeholders)."""
    from app.config import Settings

    return Settings(_env_file=None)


def test_build_models_uses_gemini_with_model_fast_when_fast_provider_is_gemini(
    hello_trace: Any,
) -> None:
    settings = _settings()
    assert settings.fast_provider == "gemini"
    built = dict(hello_trace._build_models(settings))
    assert list(built) == ["gemini", "fast"]
    fast = built["fast"]()
    assert type(fast).__name__ == "ChatGoogleGenerativeAI"
    assert fast.model == settings.model_fast
    smart = built["gemini"]()
    assert smart.model == settings.model_smart


def test_build_models_uses_groq_when_fast_provider_is_groq(
    hello_trace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAST_PROVIDER", "groq")
    settings = _settings()
    built = dict(hello_trace._build_models(settings))
    assert list(built) == ["gemini", "groq"]
    fast = built["groq"]()
    assert type(fast).__name__ == "ChatGroq"
    assert fast.model == settings.model_fast


def test_build_models_sets_timeout_and_disables_retries(
    hello_trace: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # TDD 2.1: a 60 s hard timeout and SDK retries off on every provider.
    # Gemini uses max_retries=1: its SDK reads 0 as "use the default (5)".
    settings = _settings()
    for _name, factory in hello_trace._build_models(settings):
        model = factory()
        if type(model).__name__ == "ChatGroq":
            assert model.request_timeout == 60.0
            assert model.max_retries == 0
        else:
            assert model.timeout == 60.0
            assert model.max_retries == 1

    monkeypatch.setenv("FAST_PROVIDER", "groq")
    groq_settings = _settings()
    built = dict(hello_trace._build_models(groq_settings))
    groq = built["groq"]()
    assert groq.request_timeout == 60.0
    assert groq.max_retries == 0


def test_duration_ms_is_measured_not_zero(
    hello_trace: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    import json
    import time

    class SlowModel:
        def invoke(self, prompt: str) -> Any:
            time.sleep(0.005)
            return SimpleNamespace(content="hello")

    _use_models(hello_trace, [("gemini", SlowModel())])
    rc = hello_trace.main()
    assert rc == 0
    durations = [
        json.loads(line)["duration_ms"]
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("{") and json.loads(line).get("event") == "hello_trace"
    ]
    assert len(durations) == 1
    assert durations[0] >= 5  # the fake slept 5 ms; a hardcoded 0 would fail


def test_success_returns_zero_and_prints_both(
    hello_trace: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    gemini = FakeModel(result=SimpleNamespace(content="hello"))
    groq = FakeModel(result=SimpleNamespace(content="hello"))
    _use_models(hello_trace, [("gemini", gemini), ("groq", groq)])

    rc = hello_trace.main()
    captured = capsys.readouterr()

    assert rc == 0
    assert "gemini: hello" in captured.out
    assert "groq: hello" in captured.out
    assert gemini.calls and groq.calls


def test_one_failure_returns_nonzero_but_tries_both(
    hello_trace: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "sk-test-secret-value-0123456789"
    gemini = FakeModel(error=RuntimeError(f"boom with api_key={secret}"))
    groq = FakeModel(result=SimpleNamespace(content="hello"))
    _use_models(hello_trace, [("gemini", gemini), ("groq", groq)])

    rc = hello_trace.main()
    captured = capsys.readouterr()

    assert rc == 1
    assert "groq: hello" in captured.out
    assert groq.calls  # the second provider was still attempted
    assert "gemini: FAILED (RuntimeError" in captured.err
    assert secret not in captured.err  # exception text stays out of output
    assert "boom" not in captured.err


def test_both_failures_return_nonzero(hello_trace: Any, capsys: pytest.CaptureFixture[str]) -> None:
    _use_models(
        hello_trace,
        [
            ("gemini", FakeModel(error=RuntimeError("first boom"))),
            ("groq", FakeModel(error=TimeoutError("second boom"))),
        ],
    )

    rc = hello_trace.main()
    captured = capsys.readouterr()

    assert rc == 1
    assert "gemini: FAILED (RuntimeError" in captured.err
    assert "groq: FAILED (TimeoutError" in captured.err
    assert "first boom" not in captured.err


def test_call_exceeding_the_deadline_counts_as_failure(
    hello_trace: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The SDK's HTTP timeout is not a wall-clock deadline: a call slower than
    # the deadline must be reported as a failure with error code TimeoutError.
    import json
    import time

    class SlowModel:
        def invoke(self, prompt: str) -> Any:
            time.sleep(0.5)
            return SimpleNamespace(content="hello")

    monkeypatch.setattr(hello_trace, "PROVIDER_TIMEOUT_SECONDS", 0.05)
    _use_models(hello_trace, [("gemini", SlowModel())])

    rc = hello_trace.main()
    captured = capsys.readouterr()

    assert rc == 1
    assert "gemini: FAILED (TimeoutError" in captured.err
    errors = [
        json.loads(line)["error"]
        for line in captured.out.splitlines()
        if line.startswith("{") and json.loads(line).get("event") == "hello_trace_error"
    ]
    assert errors == ["TimeoutError"]


def test_tracing_disabled_fails_before_any_call(
    hello_trace: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    gemini = FakeModel(result=SimpleNamespace(content="hello"))
    _use_models(hello_trace, [("gemini", gemini)])

    rc = hello_trace.main()
    captured = capsys.readouterr()

    assert rc == 2
    assert "tracing" in captured.err.lower()
    assert gemini.calls == []  # no provider call at all
    assert "Traces go to" not in captured.out


def test_tracing_variable_absent_fails_before_any_call(
    hello_trace: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Settings default to tracing on, but LangSmith reads os.environ: absent
    # means calls could go untraced, so the script must refuse.
    monkeypatch.delenv("LANGSMITH_TRACING")
    gemini = FakeModel(result=SimpleNamespace(content="hello"))
    _use_models(hello_trace, [("gemini", gemini)])

    rc = hello_trace.main()
    captured = capsys.readouterr()

    assert rc == 2
    assert "LANGSMITH_TRACING" in captured.err
    assert gemini.calls == []
    assert "Traces go to" not in captured.out


def test_langsmith_api_key_absent_fails_before_any_call(
    hello_trace: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("LANGSMITH_API_KEY")
    gemini = FakeModel(result=SimpleNamespace(content="hello"))
    _use_models(hello_trace, [("gemini", gemini)])

    rc = hello_trace.main()
    captured = capsys.readouterr()

    assert rc == 2
    assert "LANGSMITH_API_KEY" in captured.err
    assert gemini.calls == []


def test_langsmith_project_absent_is_propagated_to_environ(
    hello_trace: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Settings defaults to bank-compliance-agent-dev, but LangSmith reads
    # os.environ: without propagation the script would report a project the
    # traces never reach. The script must set the variable and report it.
    monkeypatch.delenv("LANGSMITH_PROJECT")
    gemini = FakeModel(result=SimpleNamespace(content="hello"))
    _use_models(hello_trace, [("gemini", gemini)])

    rc = hello_trace.main()
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)  # main sets it directly
    captured = capsys.readouterr()

    assert rc == 0
    assert "Traces go to LangSmith project: bank-compliance-agent-dev" in captured.out


def test_langsmith_endpoint_absent_is_propagated_to_environ(
    hello_trace: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Settings defaults to the EU endpoint, but LangSmith reads os.environ:
    # with the variable absent, traces could go to the SDK's default region.
    # The script must propagate the configured endpoint and report it.
    monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)
    gemini = FakeModel(result=SimpleNamespace(content="hello"))
    _use_models(hello_trace, [("gemini", gemini)])

    rc = hello_trace.main()
    monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)  # main sets it directly
    captured = capsys.readouterr()

    assert rc == 0
    assert "Traces go to LangSmith endpoint: https://eu.api.smith.langchain.com" in captured.out


def test_constructor_failure_does_not_stop_the_other_provider(
    hello_trace: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "sk-test-secret-value-0123456789"

    def boom_factory() -> Any:
        raise ValueError(f"bad config api_key={secret}")

    groq = FakeModel(result=SimpleNamespace(content="hello"))
    _use_factories(
        hello_trace,
        [
            ("gemini", boom_factory),
            ("groq", lambda: groq),
        ],
    )

    rc = hello_trace.main()
    captured = capsys.readouterr()

    assert rc == 1
    assert groq.calls  # the second provider was still built and called
    assert "groq: hello" in captured.out
    assert "gemini: FAILED (ValueError" in captured.err
    assert secret not in captured.err  # constructor text stays out of output
    assert "bad config" not in captured.err
    assert "Traceback" not in captured.err


def test_deadline_thread_is_daemon_and_returns_on_time(hello_trace: Any) -> None:
    # Codex round 2: a timed-out call must not keep the process alive at exit.
    import threading
    import time

    release = threading.Event()
    seen: list[threading.Thread] = []

    def stuck() -> None:
        seen.append(threading.current_thread())
        release.wait(5)

    started = time.perf_counter()
    with pytest.raises(TimeoutError):
        hello_trace._run_with_deadline(stuck, 0.05)
    assert time.perf_counter() - started < 1
    assert seen and seen[0].daemon
    release.set()


def test_deadline_reraises_provider_error(hello_trace: Any) -> None:
    def boom() -> None:
        raise ValueError("x")

    with pytest.raises(ValueError):
        hello_trace._run_with_deadline(boom, 1)
