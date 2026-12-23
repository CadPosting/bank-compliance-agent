"""Small helpers shared by the graph nodes (M2 Part B)."""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig

from app.graph.state import AgentState


def request_id_from(config: RunnableConfig) -> str | None:
    """The request id the caller put in ``config["configurable"]``, if any.

    The CLI and the API pass one UUID per turn so every node's log lines and
    every model call correlate with the same run (TDD 11, T8).
    """
    value = (config.get("configurable") or {}).get("request_id")
    return value if isinstance(value, str) else None


def last_user_text(state: AgentState) -> str:
    """The text of the last message, masked input only (TDD 1.4).

    ``content`` is a plain string for the messages the CLI and the API build;
    the list form (content blocks) is flattened defensively.
    """
    content = state["messages"][-1].content
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict))


def message_text(result: object) -> str:
    """The text of a chat result; content blocks are flattened."""
    content = getattr(result, "content", result)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content)
