"""M2 Part A unit tests for ``app/graph/state.py`` and ``prompts.py``."""

from __future__ import annotations

from app.graph.prompts import REFUSALS, refusal_text
from app.graph.state import AgentState, new_turn_input


def test_new_turn_input_applies_the_per_turn_reset() -> None:
    state = new_turn_input("merhaba", "tr")
    assert state["language"] == "tr"
    assert len(state["messages"]) == 1
    assert state["messages"][0].content == "merhaba"
    # Everything except messages and language is reset (TDD 1.3).
    assert state["guard_label"] is None
    assert state["route"] is None
    assert state["query"] == ""
    assert state["chunks"] == []
    assert state["answer"] is None
    assert state["answer_numbered"] is None
    assert state["citations"] == []
    assert state["citation_occurrences"] == []
    assert state["grade"] is None
    assert state["retries"] == 0
    assert state["draft"] is None
    assert state["approval"] is None
    assert state["not_found"] is False


def test_new_turn_input_carries_only_the_new_message() -> None:
    first = new_turn_input("birinci", "en")
    second = new_turn_input("ikinci", "en")
    # The reset input does not repeat the previous turn's fields.
    assert second["messages"][0].content == "ikinci"
    assert first["messages"][0].content == "birinci"
    assert set(first) == set(second) == set(AgentState.__annotations__)


def test_every_refusal_exists_in_both_languages() -> None:
    for reason, texts in REFUSALS.items():
        for language in ("tr", "en"):
            assert refusal_text(reason, language)  # non-empty
            assert texts[language].strip()
