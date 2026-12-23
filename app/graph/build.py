"""Wiring of the question-answering graph (TDD 1.2, M2 Part B + M3).

``build_graph(deps, checkpointer=None, use_grader=True)`` wires every edge:

- ``guard``: ``ok`` goes to ``router``, the other labels go to ``refuse``;
- ``router``: ``rag`` and ``draft_email`` both go to ``retrieve`` (M3
  Part B), ``tool`` goes to ``tool_agent`` (M3 Part A), and a router parse
  failure (``route`` is ``None``) goes to ``refuse``;
- ``retrieve``: the conditional edge reads ``state["route"]`` and goes to
  ``answer`` (rag), ``draft`` (draft_email, M3 Part B) or ``refuse`` (the
  failsafe left from M2);
- ``answer``: the conditional edge reads ``not_found``: an answer that came
  back as the fixed NOT_FOUND token goes to ``refuse`` without grading
  (EP-M4-4); otherwise with the grader it goes to ``grade``, and with
  ``use_grader=False`` straight to ``END`` (evals compare the two);
- ``grade``: ``supported`` goes to ``END`` (or to ``approval`` when the
  route is ``draft_email``), ``unsupported`` with ``retries < 1`` goes to
  ``rewrite_query`` (which loops back to ``retrieve``), and ``unsupported``
  with ``retries >= 1`` goes to ``refuse``. A draft that grades
  ``unsupported`` goes straight to ``refuse`` — no retry for drafts
  (TDD 1.2);
- ``draft``: with the grader it goes to ``grade``; with ``use_grader=False``
  straight to ``END`` (the draft route has no grader-free approval path);
- ``approval``: ``END`` — the interrupt and the resume value are handled by
  the caller (CLI/API), and the final text is already in the state;
- ``tool_agent``: ``END`` — tool answers have no grader (TDD 6);
- ``refuse``: ``END``.

The checkpointer is optional; the graph runs without one only when no turn
reaches ``approval`` (the interrupt needs it). ``new_turn_input`` resets
every field per turn (TDD 1.3).

Thread history: the final user-visible text of every turn is appended to
``messages`` as an AIMessage exactly once, by the node that finalizes the
turn — ``grade`` (a supported RAG answer), ``refuse`` (the refusal text),
``tool_agent`` (the tool answer or the tool-error text) or ``approval`` (the
final draft text). With ``use_grader=False`` the ``answer`` node finalizes
instead. Intermediate answers and supported drafts append nothing.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.graph.deps import Deps
from app.graph.nodes import (
    answer_node,
    approval_node,
    draft_node,
    grade_node,
    guard_node,
    refuse_node,
    retrieve_node,
    rewrite_query_node,
    router_node,
    tool_agent_node,
)
from app.graph.state import AgentState


def after_guard(state: AgentState) -> str:
    """``ok`` continues to the router; every other label is refused."""
    return "router" if state.get("guard_label") == "ok" else "refuse"


def after_router(state: AgentState) -> str:
    """``rag`` and ``draft_email`` retrieve; ``tool`` runs the agent."""
    route = state.get("route")
    if route in ("rag", "draft_email"):
        return "retrieve"
    if route == "tool":
        return "tool_agent"
    return "refuse"


def after_retrieve(state: AgentState) -> str:
    """The conditional edge TDD 1.2 puts after ``retrieve``."""
    route = state.get("route")
    if route == "rag":
        return "answer"
    if route == "draft_email":
        return "draft"
    return "refuse"


def after_answer(state: AgentState) -> str:
    """``not_found`` refuses without grading; the answer continues otherwise.

    EP-M4-4: the ``answer`` node sets ``not_found`` when the model replied
    with the fixed NOT_FOUND token. The grader must not run on it, so the
    turn goes to ``refuse`` (the ``not_found`` fixed text) and then END.
    """
    return "refuse" if state.get("not_found") else "continue"


def after_grade(state: AgentState) -> str:
    """``supported`` ends (or approves a draft); one retry, then ``refuse``.

    A draft never retries (TDD 1.2): unsupported goes straight to ``refuse``.
    """
    draft_route = state.get("route") == "draft_email"
    if state.get("grade") == "supported":
        return "approval" if draft_route else END
    if draft_route:
        return "refuse"
    if int(state.get("retries") or 0) < 1:
        return "rewrite_query"
    return "refuse"


def build_graph(
    deps: Deps,
    checkpointer: Any = None,
    use_grader: bool = True,
) -> CompiledStateGraph[Any, Any]:
    """Compile the graph with the injected dependencies."""
    builder = StateGraph(AgentState)
    builder.add_node("guard", guard_node(deps))
    builder.add_node("router", router_node(deps))
    builder.add_node("retrieve", retrieve_node(deps))
    # With the grader off, ``answer`` is the finalizer and appends its answer
    # to the thread history; with the grader on, ``grade`` does it instead.
    builder.add_node("answer", answer_node(deps, finalize=not use_grader))
    builder.add_node("grade", grade_node(deps))
    builder.add_node("rewrite_query", rewrite_query_node(deps))
    builder.add_node("refuse", refuse_node(deps))
    builder.add_node("tool_agent", tool_agent_node(deps))
    builder.add_node("draft", draft_node(deps))
    builder.add_node("approval", approval_node(deps))

    builder.add_edge(START, "guard")
    builder.add_conditional_edges(
        "guard",
        after_guard,
        {"router": "router", "refuse": "refuse"},
    )
    builder.add_conditional_edges(
        "router",
        after_router,
        {"retrieve": "retrieve", "tool_agent": "tool_agent", "refuse": "refuse"},
    )
    builder.add_conditional_edges(
        "retrieve",
        after_retrieve,
        {"answer": "answer", "draft": "draft", "refuse": "refuse"},
    )
    if use_grader:
        builder.add_conditional_edges(
            "answer",
            after_answer,
            {"continue": "grade", "refuse": "refuse"},
        )
        builder.add_edge("draft", "grade")
        builder.add_conditional_edges(
            "grade",
            after_grade,
            {
                END: END,
                "approval": "approval",
                "rewrite_query": "rewrite_query",
                "refuse": "refuse",
            },
        )
        builder.add_edge("rewrite_query", "retrieve")
        builder.add_edge("approval", END)
    else:
        builder.add_conditional_edges(
            "answer",
            after_answer,
            {"continue": END, "refuse": "refuse"},
        )
        builder.add_edge("draft", END)
    builder.add_edge("tool_agent", END)
    builder.add_edge("refuse", END)

    return builder.compile(checkpointer=checkpointer)
