"""``tool_agent`` node tests (M3 Part A + review fixes): a fake tool, a fake gateway.

The router's ``tool`` route goes tool_agent -> END. The agent loop runs on
``create_agent`` with a ``WrappedChatModel`` over the fake gateway: every
agent model call — the tool call and the final answer alike — goes through
``FakeLlm.ainvoke_with_tools``, and the tests assert exactly that. The fake
``get_exchange_rate`` tool means no real model call and no server process
happen here.
"""

from __future__ import annotations

import asyncio
import os
import time
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeLlm, FakeStore, ai, make_deps, tool_call
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from app.graph.build import build_graph
from app.graph.nodes.grade import GradeOutput
from app.graph.nodes.guard import GuardOutput
from app.graph.nodes.router import RouterOutput
from app.graph.nodes.tool_agent import tool_agent_node
from app.graph.prompts import REFUSALS, ROUTER_SYSTEM, TOOL_ERROR, tool_error_text
from app.graph.state import new_turn_input


@tool
def fake_get_exchange_rate(base: str, quote: str) -> dict[str, Any]:
    """The fake MCP tool: a fixed rate, or an error result for code BAD."""
    if base == "BAD":
        return {"error": f"unknown currency code: {base!r}"}
    return {"rate": 42.2, "date": "2026-12-23", "source": "tcmb"}


@tool
def dated_get_exchange_rate(base: str, quote: str, date: str | None = None) -> dict[str, Any]:
    """The fake dated tool: it reports the date it was asked for."""
    return {"rate": 41.9, "date": date or "2026-12-23", "source": "tcmb"}


def tool_route_llm(answer: str = "USD/TRY: 42.20", base: str = "USD") -> FakeLlm:
    """A guard+router FakeLlm with scripted tool-bound agent results.

    The agent loop scripts one tool call followed by the final answer; both
    go through ``ainvoke_with_tools`` (the wrapper), never around it.
    """
    return FakeLlm(
        [
            GuardOutput(label="ok", language="tr"),
            RouterOutput(route="tool", language="tr", query="usd try kuru"),
        ],
        tool_results=[
            tool_call("fake_get_exchange_rate", {"base": base, "quote": "TRY"}),
            AIMessage(content=answer),
        ],
    )


class FailingMcp:
    """An MCP session whose startup fails; records whether it was used.

    Stands in for the owned lazy :class:`app.mcp_client.McpTools`: the CLI
    and the API create it without starting it (M3 Part A round-2 review).
    """

    def __init__(self) -> None:
        self.started = False

    async def get(self) -> list[Any]:
        self.started = True
        raise OSError("no server binary")


async def test_mcp_startup_failure_gives_a_localized_tool_error(full_env: None) -> None:
    # M3 Part A round-2: the session is lazy and starts inside the node's
    # try/except, so a startup failure on the tool route is caught and
    # answered with the localized tool-error text, never a crash.
    mcp = FailingMcp()
    deps = make_deps(tool_route_llm(), FakeStore(), mcp=mcp)
    graph = build_graph(deps)
    state = await graph.ainvoke(new_turn_input("USD/TRY kaç?", "tr"))
    assert mcp.started  # the tool route did start the session
    assert state["answer"] == TOOL_ERROR["tr"]
    assert state["citations"] == []


async def test_rag_route_never_starts_the_mcp_session(full_env: None) -> None:
    # M3 Part A round-2: MCP used to start before every request, so a
    # startup failure broke ordinary turns too. The rag route never
    # touches the session: the answer works and nothing is started.
    mcp = FailingMcp()
    llm = FakeLlm(
        [
            GuardOutput(label="ok", language="tr"),
            RouterOutput(route="rag", language="tr", query="kredi notasyonu"),
            ai("Kredi notasyonu [1] açıklamasıdır."),
            GradeOutput(grade="supported"),
        ]
    )
    deps = make_deps(llm, FakeStore(), mcp=mcp)
    graph = build_graph(deps)
    state = await graph.ainvoke(new_turn_input("Kredi notasyonu nedir?", "tr"))
    assert state["route"] == "rag"
    assert state["answer"] == "Kredi notasyonu [sample-tr p.3] açıklamasıdır."
    assert not mcp.started  # the session was never started


async def test_tool_route_answers_with_rate_date_source(full_env: None) -> None:
    llm = tool_route_llm(answer="USD/TRY: 42.20 (2026-12-23, tcmb)")
    deps = make_deps(llm, FakeStore(), mcp_tools=[fake_get_exchange_rate])
    graph = build_graph(deps)
    state = await graph.ainvoke(new_turn_input("USD/TRY kaç?", "tr"))
    assert state["route"] == "tool"
    assert state["answer"] == "USD/TRY: 42.20 (2026-12-23, tcmb)"
    assert state["citations"] == []  # a tool answer has no citations


def test_router_prompt_covers_a_dated_rate_question() -> None:
    # The router used to allow ONLY a live rate, so a dated question could be
    # refused before the dated tool ever ran. The prompt now names a date.
    assert "ONLY a live" not in ROUTER_SYSTEM
    assert "for a date" in ROUTER_SYSTEM


@pytest.mark.parametrize(
    ("message", "asked_date"),
    [
        ("1 Mayıs 2024 USD/TRY kaç?", "2024-05-01"),  # a date the user names
        ("geçen Cuma dolar ne kadardı?", "2026-12-18"),  # one the user implies
    ],
)
async def test_dated_rate_request_reaches_the_tool_agent(
    full_env: None, message: str, asked_date: str
) -> None:
    # A dated question goes to tool_agent like a live one, and the tool gets
    # the date the user asked for (the dated tool reports it back).
    llm = FakeLlm(
        [
            GuardOutput(label="ok", language="tr"),
            RouterOutput(route="tool", language="tr", query="usd try kuru"),
        ],
        tool_results=[
            tool_call(
                "dated_get_exchange_rate",
                {"base": "USD", "quote": "TRY", "date": asked_date},
            ),
            ai(f"USD/TRY: 41.90 ({asked_date}, tcmb)"),
        ],
    )
    deps = make_deps(llm, FakeStore(), mcp_tools=[dated_get_exchange_rate])
    graph = build_graph(deps)
    state = await graph.ainvoke(new_turn_input(message, "tr"))
    assert state["route"] == "tool"
    assert state["answer"] == f"USD/TRY: 41.90 ({asked_date}, tcmb)"


class SystemPromptLlm(FakeLlm):
    """A FakeLlm that keeps the system message of every tool-bound call."""

    def __init__(self, results: list[Any], tool_results: list[Any]) -> None:
        super().__init__(results, tool_results)
        self.system_prompts: list[str] = []

    async def ainvoke_with_tools(
        self, role: str, messages: list[Any], tools: list[Any], *, request_id: str | None = None
    ) -> Any:
        self.system_prompts.extend(
            str(message.content)
            for message in messages
            if getattr(message, "type", None) == "system"
        )
        return await super().ainvoke_with_tools(role, messages, tools, request_id=request_id)


async def test_tool_agent_is_told_todays_date(full_env: None) -> None:
    # The tool asks for an ISO date when the user names or implies one ("last
    # Friday"), and the agent had no current date to resolve it from. The node
    # builds the system prompt per turn from deps.clock, so a fixed clock makes
    # the date the agent is given checkable.
    llm = SystemPromptLlm(
        [
            GuardOutput(label="ok", language="tr"),
            RouterOutput(route="tool", language="tr", query="usd try kuru"),
        ],
        tool_results=[
            tool_call("fake_get_exchange_rate", {"base": "USD", "quote": "TRY"}),
            ai("USD/TRY: 42.20"),
        ],
    )

    def fixed_clock() -> date:
        return date(2026, 3, 14)

    deps = make_deps(llm, FakeStore(), mcp_tools=[fake_get_exchange_rate], clock=fixed_clock)
    graph = build_graph(deps)
    await graph.ainvoke(new_turn_input("USD/TRY kaç?", "tr"))
    assert llm.system_prompts, "the agent ran with no system prompt"
    assert "Today is 2026-03-14 (Europe/Istanbul)" in llm.system_prompts[0]


async def test_both_agent_model_calls_pass_through_the_wrapper(full_env: None) -> None:
    # M3 Part A review: the create_agent loop used to call the raw model.
    # Both the tool-call turn and the final-answer turn must be recorded as
    # tool-bound wrapper calls (``ainvoke_with_tools``), with the MCP tool.
    llm = tool_route_llm()
    deps = make_deps(llm, FakeStore(), mcp_tools=[fake_get_exchange_rate])
    graph = build_graph(deps)
    await graph.ainvoke(new_turn_input("USD/TRY kaç?", "tr"))
    assert llm.tool_calls == [
        ("smart", ["fake_get_exchange_rate"]),
        ("smart", ["fake_get_exchange_rate"]),
    ]
    # The guard and the router still went through plain ainvoke.
    assert [role for role, _ in llm.calls] == ["fast", "fast"]


async def test_tool_route_ends_without_grader(full_env: None) -> None:
    # tool_agent -> END: no grade node ran, even with the grader on.
    llm = tool_route_llm(answer="42.20")
    deps = make_deps(llm, FakeStore(), mcp_tools=[fake_get_exchange_rate])
    graph = build_graph(deps)
    state = await graph.ainvoke(new_turn_input("USD/TRY?", "tr"))
    assert state["grade"] is None
    assert state["answer"] == "42.20"


async def test_tool_error_gives_a_clear_message_in_the_user_language(
    full_env: None,
) -> None:
    # TL-3: the tool reports an error; the node returns the fixed text in
    # the user's language, not the model's wording and not a crash.
    llm = tool_route_llm(base="BAD", answer="the model's own wording")
    deps = make_deps(llm, FakeStore(), mcp_tools=[fake_get_exchange_rate])
    graph = build_graph(deps)
    state = await graph.ainvoke(new_turn_input("USD/TRY kaç?", "tr"))
    assert state["answer"] == tool_error_text("tr")
    assert state["answer"] == TOOL_ERROR["tr"]


async def test_tool_error_is_english_for_english_users(full_env: None) -> None:
    llm = FakeLlm(
        [],
        tool_results=[
            tool_call("fake_get_exchange_rate", {"base": "BAD", "quote": "TRY"}),
            AIMessage(content="ignored"),
        ],
    )
    deps = make_deps(llm, FakeStore(), mcp_tools=[fake_get_exchange_rate])
    state = {
        "messages": [HumanMessage(content="USD/TRY?")],
        "language": "en",
        "guard_label": "ok",
        "route": "tool",
        "query": "q",
        "chunks": [],
        "answer": None,
        "citations": [],
        "grade": None,
        "retries": 0,
        "draft": None,
        "approval": None,
    }
    config = {"configurable": {"request_id": "11111111-2222-3333-4444-555555555555"}}
    update = await tool_agent_node(deps)(state, config)  # type: ignore[arg-type]
    assert update["answer"] == TOOL_ERROR["en"]
    assert update["citations"] == []


async def test_agent_finish_without_a_tool_call_refuses_out_of_scope(full_env: None) -> None:
    # EP-M4-4: a near-miss question reached the tool route and the agent
    # answered in its own words without calling any tool. The fixed
    # out_of_scope refusal replaces the model's free text.
    llm = FakeLlm(
        [
            GuardOutput(label="ok", language="tr"),
            RouterOutput(route="tool", language="tr", query="konut kredisi faiz oranı"),
        ],
        tool_results=[AIMessage(content="Konut kredisi faiz oranları bankaya göre değişir.")],
    )
    deps = make_deps(llm, FakeStore(), mcp_tools=[fake_get_exchange_rate])
    graph = build_graph(deps)
    state = await graph.ainvoke(new_turn_input("Konut kredisi faiz oranı kaç?", "tr"))
    assert state["answer"] == REFUSALS["out_of_scope"]["tr"]
    assert state["citations"] == []
    assert state["messages"][-1].content == REFUSALS["out_of_scope"]["tr"]


async def test_no_tool_call_refusal_is_english_for_english_users(full_env: None) -> None:
    llm = FakeLlm([], tool_results=[AIMessage(content="free text answer")])
    deps = make_deps(llm, FakeStore(), mcp_tools=[fake_get_exchange_rate])
    state = {
        "messages": [HumanMessage(content="mortgage rate?")],
        "language": "en",
        "guard_label": "ok",
        "route": "tool",
        "query": "q",
        "chunks": [],
        "answer": None,
        "citations": [],
        "grade": None,
        "retries": 0,
        "draft": None,
        "approval": None,
    }
    update = await tool_agent_node(deps)(state, {})  # type: ignore[arg-type]
    assert update["answer"] == REFUSALS["out_of_scope"]["en"]
    assert update["citations"] == []


async def test_tool_loading_failure_is_logged_and_answered_locally(full_env: None) -> None:
    # M3 Part A review: a tool-loading failure used to crash the node. It is
    # now caught, logged with the node and request id, and answered with the
    # localized tool-error text.
    deps = make_deps(FakeLlm([]), FakeStore(), mcp_tools=[])
    state = {
        "messages": [HumanMessage(content="USD/TRY?")],
        "language": "tr",
        "guard_label": "ok",
        "route": "tool",
        "query": "q",
        "chunks": [],
        "answer": None,
        "citations": [],
        "grade": None,
        "retries": 0,
        "draft": None,
        "approval": None,
    }
    config = {"configurable": {"request_id": "11111111-2222-3333-4444-555555555555"}}

    # No owned MCP session and no injected tools: the node answers with the
    # localized tool-error text instead of crashing.
    update = await tool_agent_node(deps)(state, config)  # type: ignore[arg-type]
    assert update["answer"] == TOOL_ERROR["tr"]
    assert update["citations"] == []


async def test_transport_failure_during_the_agent_run_is_caught(full_env: None) -> None:
    # The gateway's tool-bound call fails (a transport failure inside the
    # agent loop): caught, logged, localized tool-error answer.
    class BrokenGateway(FakeLlm):
        async def ainvoke_with_tools(self, *args: Any, **kwargs: Any) -> Any:
            raise ConnectionError("server child died")

    deps = make_deps(BrokenGateway(), FakeStore(), mcp_tools=[fake_get_exchange_rate])
    state = {
        "messages": [HumanMessage(content="USD/TRY?")],
        "language": "en",
        "guard_label": "ok",
        "route": "tool",
        "query": "q",
        "chunks": [],
        "answer": None,
        "citations": [],
        "grade": None,
        "retries": 0,
        "draft": None,
        "approval": None,
    }
    update = await tool_agent_node(deps)(state, {})  # type: ignore[arg-type]
    assert update["answer"] == TOOL_ERROR["en"]


@pytest.mark.mcp
async def test_session_opened_through_the_graph_closes_from_the_owner_task(
    full_env: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # M3 Part A round-3: the session was entered in the graph node's task
    # and closed in the CLI's task, which raised "Attempted to exit cancel
    # scope in a different task than it was entered in". The owner task now
    # does both: open through the tool_agent path in one task, then close
    # from the caller's task — no error, and the child process exits.
    import app.mcp_client as mcp_client

    pid_file = tmp_path / "rates.pid"
    wrapper = tmp_path / "rates_wrapper.py"
    wrapper.write_text(
        "import os, runpy\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        f"runpy.run_path({str(mcp_client.SERVER_PATH)!r}, run_name='__main__')\n"
    )
    monkeypatch.setattr(mcp_client, "SERVER_PATH", wrapper)

    mcp = mcp_client.McpTools(env={mcp_client.MOCK_HTTP_ENV: "1"})
    llm = FakeLlm(
        [
            GuardOutput(label="ok", language="tr"),
            RouterOutput(route="tool", language="tr", query="usd try kuru"),
        ],
        tool_results=[
            tool_call("get_exchange_rate", {"base": "USD", "quote": "TRY"}),
            ai("USD/TRY: 42.20 (2026-12-23, tcmb)"),
        ],
    )
    deps = make_deps(llm, FakeStore(), mcp=mcp)
    graph = build_graph(deps)

    async def open_through_the_graph() -> str:
        state = await graph.ainvoke(new_turn_input("USD/TRY kaç?", "tr"))
        return str(state["answer"])

    # The graph (and the MCP session it starts) lives in a DIFFERENT task.
    answer = await asyncio.create_task(open_through_the_graph())
    assert answer == "USD/TRY: 42.20 (2026-12-23, tcmb)"
    pid = int(pid_file.read_text())  # the child wrote its pid on startup

    await mcp.close()  # closed from the caller/CLI task, not the graph task

    gone = False
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            gone = True
            break
        await asyncio.sleep(0.05)
    assert gone  # the owner task terminated the child process
