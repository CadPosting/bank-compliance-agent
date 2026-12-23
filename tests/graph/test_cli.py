"""CLI tests (M2 Part B, TDD 1.4): the graph input holds masked text only.

``run_turn`` and ``main`` are exercised with a fake graph that records its
input; no model, no database.
"""

from __future__ import annotations

import asyncio
import io
import sys
from contextlib import asynccontextmanager
from typing import Any

import pytest
from fakes import FakeLlm, FakeStore, make_deps
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.types import Interrupt

from app.cli import detect_language, main, run_turn
from app.graph.build import build_graph
from app.graph.deps import Deps
from app.graph.nodes.guard import ClassifyOutput


@asynccontextmanager
async def fake_postgres_saver(conn_string: str) -> Any:
    """No database in CLI tests: the saver stands in for the real one."""
    del conn_string
    yield object()


class RootInputCapture(BaseCallbackHandler):
    """Records the root run's input dict, the way a trace would see it."""

    def __init__(self) -> None:
        self.root_inputs: dict[str, Any] | None = None
        self.depth = 0

    def on_chain_start(self, serialized: Any, inputs: Any, **kwargs: Any) -> None:
        if self.depth == 0:
            self.root_inputs = inputs if isinstance(inputs, dict) else None
        self.depth += 1

    def on_chain_end(self, outputs: Any, **kwargs: Any) -> None:
        self.depth -= 1


class FakeGraph:
    """Records the input of every turn and returns a fixed answer."""

    def __init__(self) -> None:
        self.inputs: list[dict[str, Any]] = []

    async def ainvoke(self, input: dict[str, Any], config: Any = None) -> dict[str, Any]:
        self.inputs.append(input)
        return {"answer": "Cevap [sample-tr p.3].", "citations": ["chunk-1"]}


def test_run_turn_passes_only_masked_text() -> None:
    graph = FakeGraph()
    asyncio.run(
        run_turn(
            graph,
            "No: 12345678901 IBAN TR00 1111 2222 3333 4444 5555 66",
            "tr",
        )
    )
    message = graph.inputs[0]["messages"][0]
    assert message.content == "No: [TCKN] IBAN [IBAN]"
    assert "12345678901" not in str(graph.inputs)


def test_trace_root_run_input_holds_only_masked_text(full_env: None) -> None:
    # TDD 1.4: the trace (here, an in-process callback capturing the root
    # run's input) holds masked text only — no network, no LangSmith.
    capture = RootInputCapture()
    llm = FakeLlm([ClassifyOutput(guard_label="out_of_scope", route=None, language="tr", query="")])
    graph = build_graph(make_deps(llm, FakeStore()))
    asyncio.run(
        run_turn(
            graph,
            "No: 12345678901",
            "tr",
            extra_config={"callbacks": [capture]},
        )
    )
    assert capture.root_inputs is not None
    message = capture.root_inputs["messages"][0]
    assert message.content == "No: [TCKN]"  # masked at the boundary
    assert "12345678901" not in str(capture.root_inputs)


def test_detect_language() -> None:
    assert detect_language("Kredi notasyonu hakkında") == "tr"
    assert detect_language("What is the credit notation?") == "en"


class RecordingMcpTools:
    """Stands in for the real MCP session: no child process in CLI tests.

    Records whether the session was started or closed (M3 Part A round-2:
    the CLI creates the session without starting it and owns its close).
    """

    def __init__(self, *, env: dict[str, str] | None = None) -> None:
        del env
        self.started = False
        self.closed = False

    async def get(self) -> list[Any]:
        self.started = True
        return []

    async def close(self) -> None:
        self.closed = True


def _record_mcp(created: list[RecordingMcpTools]) -> Any:
    """A factory that stands in for ``app.cli.McpTools`` and records each."""

    def make(*, env: dict[str, str] | None = None) -> RecordingMcpTools:
        mcp = RecordingMcpTools(env=env)
        created.append(mcp)
        return mcp

    return make


class BrokenGraph:
    """A graph whose turn raises, to test the CLI's shutdown path."""

    async def ainvoke(self, input: dict[str, Any], config: Any = None) -> dict[str, Any]:
        raise RuntimeError("turn exploded")


def test_main_prints_answer_and_citations(
    full_env: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    graph = FakeGraph()
    created: list[RecordingMcpTools] = []
    monkeypatch.setattr(
        "app.cli.build_deps",
        lambda settings, mcp=None: make_deps(FakeLlm([]), mcp=mcp),
    )
    monkeypatch.setattr("app.cli.McpTools", _record_mcp(created))
    monkeypatch.setattr("app.cli.build_graph", lambda deps, checkpointer=None: graph)
    monkeypatch.setattr("app.cli.async_postgres_saver", fake_postgres_saver)
    monkeypatch.setattr("sys.stdin", io.StringIO("Kredi notasyonu hakkında bilgi?\n"))

    assert main([]) == 0
    out = capsys.readouterr().out
    assert "Cevap [sample-tr p.3]." in out
    assert "Sources: chunk-1" in out
    message = graph.inputs[0]["messages"][0]
    assert "12345678901" not in message.content  # masked at the boundary
    assert graph.inputs[0]["language"] == "tr"  # detected from the text
    # M3 Part A round-2: the CLI creates the session but does not start it;
    # the fake graph never routes to a tool, so no child process starts.
    assert created and not created[0].started
    assert created[0].closed  # the owner closes it on exit


def test_main_closes_the_mcp_session_even_when_the_turn_fails(
    full_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[RecordingMcpTools] = []
    monkeypatch.setattr(
        "app.cli.build_deps",
        lambda settings, mcp=None: make_deps(FakeLlm([]), mcp=mcp),
    )
    monkeypatch.setattr("app.cli.McpTools", _record_mcp(created))
    monkeypatch.setattr("app.cli.build_graph", lambda deps, checkpointer=None: BrokenGraph())
    monkeypatch.setattr("app.cli.async_postgres_saver", fake_postgres_saver)
    monkeypatch.setattr("sys.stdin", io.StringIO("USD/TRY kaç?\n"))

    with pytest.raises(RuntimeError):
        main([])
    assert created and created[0].closed  # the finally clause closes it


def test_main_empty_input_fails(full_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[RecordingMcpTools] = []
    monkeypatch.setattr(
        "app.cli.build_deps",
        lambda settings, mcp=None: make_deps(FakeLlm([]), mcp=mcp),
    )
    monkeypatch.setattr("app.cli.McpTools", _record_mcp(created))
    monkeypatch.setattr("app.cli.build_graph", lambda deps: FakeGraph())
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    assert main([]) == 1


def test_deps_is_a_dataclass_with_injected_parts(full_env: None) -> None:
    deps = make_deps(FakeLlm([]))
    assert isinstance(deps, Deps)
    assert deps.settings.retrieval_k == 7  # from the full_env fixture


# --- the approval interrupt (M3 Part B, X-M3-5) ------------------------------


class ScriptedGraph:
    """Returns scripted results in order; records turn inputs and resumes."""

    def __init__(self, results: list[dict[str, Any]]) -> None:
        self.results = list(results)
        self.inputs: list[dict[str, Any]] = []
        self.resumes: list[Any] = []

    async def ainvoke(self, input: Any, config: Any = None) -> dict[str, Any]:
        from langgraph.types import Command

        if isinstance(input, Command):
            self.resumes.append(input.resume)
        else:
            self.inputs.append(input)
        return self.results.pop(0)


def _patch_cli(monkeypatch: pytest.MonkeyPatch, graph: Any) -> None:
    created: list[RecordingMcpTools] = []
    monkeypatch.setattr(
        "app.cli.build_deps", lambda settings, mcp=None: make_deps(FakeLlm([]), mcp=mcp)
    )
    monkeypatch.setattr("app.cli.McpTools", _record_mcp(created))
    monkeypatch.setattr("app.cli.build_graph", lambda deps, checkpointer=None: graph)
    monkeypatch.setattr("app.cli.async_postgres_saver", fake_postgres_saver)


def _queue_input(monkeypatch: pytest.MonkeyPatch, answers: list[str]) -> None:
    remaining = list(answers)

    def fake_input(prompt: str = "") -> str:
        print(prompt, end="", file=sys.stdout)
        return remaining.pop(0)

    monkeypatch.setattr("builtins.input", fake_input)


def test_main_approves_the_interrupted_draft(
    full_env: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    draft = "Sayın müşteri, talebiniz işleme alınmıştır."
    graph = ScriptedGraph(
        [{"__interrupt__": (Interrupt(value={"draft": draft}, id="i1"),)}, {"answer": draft}]
    )
    _patch_cli(monkeypatch, graph)
    monkeypatch.setattr("sys.stdin", io.StringIO("Bana bir taslak yazar mısın?\n"))
    _queue_input(monkeypatch, ["approve"])

    assert main([]) == 0
    out = capsys.readouterr().out
    assert draft in out  # the draft is printed at the interrupt
    assert graph.resumes == [{"action": "approve"}]


def test_main_edit_masks_the_new_text(
    full_env: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    graph = ScriptedGraph(
        [
            {"__interrupt__": (Interrupt(value={"draft": "Taslak"}, id="i1"),)},
            {"answer": "Düzenlenmiş metin"},
        ]
    )
    _patch_cli(monkeypatch, graph)
    monkeypatch.setattr("sys.stdin", io.StringIO("Taslak yazar mısın?\n"))
    _queue_input(monkeypatch, ["edit", "Telefonum: 0532 111 22 33"])

    assert main([]) == 0
    capsys.readouterr()
    assert graph.resumes == [{"action": "edit", "text": "Telefonum: [PHONE]"}]
    assert "0532 111 22 33" not in str(graph.resumes)  # masked at the boundary


def test_main_rejects_the_interrupted_draft(
    full_env: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    graph = ScriptedGraph(
        [
            {"__interrupt__": (Interrupt(value={"draft": "Taslak"}, id="i1"),)},
            {"answer": "Taslak gönderilmedi."},
        ]
    )
    _patch_cli(monkeypatch, graph)
    monkeypatch.setattr("sys.stdin", io.StringIO("Taslak yazar mısın?\n"))
    _queue_input(monkeypatch, ["reject"])

    assert main([]) == 0
    out = capsys.readouterr().out
    assert "Taslak gönderilmedi." in out
    assert graph.resumes == [{"action": "reject"}]
