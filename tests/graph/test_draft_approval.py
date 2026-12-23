"""X-M3-3: the draft approval interrupt (TDD 1.2, M3 Part B spec).

A draft_email turn pauses at ``approval`` with ``interrupt({"draft": ...})``
and resumes with ``{"action": "approve"|"edit"|"reject", "text"?: str}``.
Approve sends the draft, edit sends the edited text (masked), reject returns
the short "not sent" message. Fakes only: no model, no database.
"""

from __future__ import annotations

import uuid
from typing import Any

from fakes import FakeLlm, FakeStore, ai, make_deps
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.graph.build import build_graph
from app.graph.nodes.grade import GradeOutput
from app.graph.nodes.guard import GuardOutput
from app.graph.nodes.router import RouterOutput
from app.graph.prompts import REFUSALS
from app.graph.state import new_turn_input

_DRAFT_TEXT = "Sayın müşteri, talebiniz işleme alınmıştır."


def _draft_llm() -> FakeLlm:
    """Guard ok, router draft_email, the draft text, grade supported."""
    return FakeLlm(
        [
            GuardOutput(label="ok", language="tr"),
            RouterOutput(route="draft_email", language="tr", query="taslak"),
            ai(_DRAFT_TEXT),
            GradeOutput(grade="supported"),
        ]
    )


def _config() -> dict[str, Any]:
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


async def _interrupt(llm: FakeLlm) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Run a draft turn until it interrupts; return (graph, state, config)."""
    graph = build_graph(make_deps(llm, FakeStore()), checkpointer=InMemorySaver())
    config = _config()
    state = await graph.ainvoke(
        new_turn_input("Bana bir e-posta taslağı yazar mısın?", "tr"), config=config
    )
    return graph, state, config


async def test_approve_sends_the_draft(full_env: None) -> None:
    graph, state, config = await _interrupt(_draft_llm())
    interrupts = state["__interrupt__"]
    assert len(interrupts) == 1
    assert interrupts[0].value == {"draft": _DRAFT_TEXT}
    assert state["draft"] == _DRAFT_TEXT

    final = await graph.ainvoke(Command(resume={"action": "approve"}), config=config)
    assert final["approval"] == "approved"
    assert final["answer"] == _DRAFT_TEXT
    assert final["draft"] == _DRAFT_TEXT


async def test_edit_sends_the_masked_text(full_env: None) -> None:
    graph, state, config = await _interrupt(_draft_llm())
    # TDD 1.4: the caller masks before Command(resume=...); the node masks
    # again, so even an unmasked resume value never reaches the state raw.
    raw = "Sayın müşteri, telefonum: 0532 111 22 33"
    final = await graph.ainvoke(Command(resume={"action": "edit", "text": raw}), config=config)
    assert final["approval"] == "edited"
    assert "0532 111 22 33" not in final["answer"]
    assert "[PHONE]" in final["answer"]
    assert final["answer"].startswith("Sayın müşteri")


async def test_reject_returns_the_not_sent_message(full_env: None) -> None:
    graph, state, config = await _interrupt(_draft_llm())
    final = await graph.ainvoke(Command(resume={"action": "reject"}), config=config)
    assert final["approval"] == "rejected"
    assert final["answer"] == REFUSALS["draft_rejected"]["tr"]


async def test_unknown_action_fails_closed_to_reject(full_env: None) -> None:
    graph, state, config = await _interrupt(_draft_llm())
    final = await graph.ainvoke(Command(resume={"action": "send_it"}), config=config)
    assert final["approval"] == "rejected"
    assert final["answer"] == REFUSALS["draft_rejected"]["tr"]
