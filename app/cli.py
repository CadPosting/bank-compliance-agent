"""The terminal CLI (M2 Part B, M3 Part B): ``python -m app.cli``.

Reads one line, applies ``mask_pii`` (TDD 1.4: the raw text never reaches
the graph, the checkpointer or the logs), builds the turn input with
``new_turn_input``, invokes the graph and prints the answer with its
citations. A draft pauses the graph at the approval interrupt: the CLI
prints the draft and asks ``approve / edit / reject``; an edit reads the
new text, masks it (TDD 1.4) and resumes. ``--thread <uuid>`` continues a
conversation through the Postgres checkpointer; without it the CLI
generates a fresh thread id. The language is detected from Turkish-specific
characters and can be overridden with ``--language``.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from typing import Any, Literal

from langgraph.types import Command

from app.config import Settings, get_settings
from app.graph.build import build_graph
from app.graph.checkpoint import async_postgres_saver
from app.graph.deps import Deps
from app.graph.state import new_turn_input
from app.llm import Llm, embeddings
from app.logging import setup_logging
from app.mcp_client import McpTools
from app.pii import mask_pii
from app.tracing import configure_tracing

#: Characters that only occur in Turkish words; any of them means ``tr``.
_TURKISH_CHARS = frozenset("çğıöşüÇĞİÖŞÜ")


def detect_language(text: str) -> Literal["tr", "en"]:
    """Turkish-specific characters mean ``tr``, anything else ``en``.

    A heuristic for the CLI default only; the router sets the language from
    the message itself for every turn (TDD 6), and ``--language`` overrides.
    """
    return "tr" if any(char in _TURKISH_CHARS for char in text) else "en"


def build_deps(settings: Settings, mcp: McpTools | None = None) -> Deps:
    """The real dependencies: the wrapper, PGVector and the settings.

    PGVector searches ``settings.vector_collection`` — the same collection
    ingestion writes to — instead of its default (M2 Part B review).
    ``mcp`` carries the owned, lazily started MCP session (M3 Part A
    round-2 review): the caller creates it without starting anything, and
    ``tool_agent`` starts it only for a tool request; the owner closes it.
    """
    from langchain_postgres import PGVector

    store: Any = PGVector(
        embeddings=embeddings(settings),
        connection=settings.database_url_sqlalchemy,
        collection_name=settings.vector_collection,
        embedding_length=settings.embed_dimensions,
        async_mode=True,
    )
    return Deps(llm=Llm(settings), store=store, settings=settings, mcp=mcp)


async def run_turn(
    graph: Any,
    message: str,
    language: Literal["tr", "en"],
    *,
    thread_id: str = "cli",
    request_id: str | None = None,
    extra_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One turn: mask, reset, invoke. Returns the final graph state.

    ``thread_id`` keeps a conversation together through the checkpointer
    (M3 Part B). ``extra_config`` is merged into the run config (the trace
    test uses it to attach a callback that captures the root run's input,
    TDD 1.4).
    """
    masked = mask_pii(message)
    rid = request_id if request_id is not None else str(uuid.uuid4())
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id, "request_id": rid}}
    if extra_config:
        config.update(extra_config)
    result: dict[str, Any] = await graph.ainvoke(new_turn_input(masked, language), config=config)
    return result


def _interrupt_draft(result: dict[str, Any]) -> str:
    """The draft text inside the ``__interrupt__`` value, defensively."""
    items = result["__interrupt__"]
    item = items[0] if isinstance(items, (list, tuple)) and items else None
    value = getattr(item, "value", item if item is not None else None)
    if isinstance(value, dict):
        return str(value.get("draft") or "")
    return "" if value is None else str(value)


def _ask_action() -> str:
    """Read ``approve`` / ``edit`` / ``reject`` until one is valid."""
    while True:
        answer = input("approve / edit / reject: ").strip().lower()
        if answer in ("approve", "edit", "reject"):
            return answer
        print("Please answer approve, edit or reject.")


def resume_command(action: str, text: str | None = None) -> Command[Any]:
    """The resume command for an approval interrupt (M3 Part B).

    The edit text is masked here, at the resume boundary (TDD 1.4), so the
    raw text never reaches the graph or the checkpointer — the CLI, the
    tests and any other caller share this one helper. The approval node
    masks again as a second layer.
    """
    resume: dict[str, Any] = {"action": action}
    if text is not None:
        resume["text"] = mask_pii(text)
    return Command(resume=resume)


async def _resolve_interrupts(
    graph: Any, result: dict[str, Any], *, thread_id: str
) -> dict[str, Any]:
    """Handle the approval interrupt: print the draft, ask, resume (M3 Part B).

    An edit reads the new text and resumes through :func:`resume_command`,
    which masks it at the resume boundary (TDD 1.4).
    """
    while "__interrupt__" in result:
        print(_interrupt_draft(result))
        action = _ask_action()
        text = input("new text: ") if action == "edit" else None
        config: dict[str, Any] = {
            "configurable": {"thread_id": thread_id, "request_id": str(uuid.uuid4())}
        }
        result = await graph.ainvoke(resume_command(action, text), config=config)
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: one line in, one answer out."""
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="Ask the bank compliance assistant one question.",
    )
    parser.add_argument(
        "--language",
        choices=["tr", "en"],
        default=None,
        help="answer and refusal language (default: detected from the text)",
    )
    parser.add_argument(
        "--thread",
        default=None,
        help="conversation thread id (uuid4) to continue; a fresh one is generated",
    )
    args = parser.parse_args(argv)
    setup_logging()
    settings = get_settings()
    configure_tracing(settings)
    line = sys.stdin.readline()
    if not line.strip():
        print("no input", file=sys.stderr)
        return 1
    language: Literal["tr", "en"] = args.language or detect_language(line)
    if args.thread:
        thread_id = args.thread
    else:
        thread_id = str(uuid.uuid4())
        # The user needs the id to continue this conversation with --thread.
        print(f"thread: {thread_id}", file=sys.stderr)
    return asyncio.run(_serve_turn(line, language, settings, thread_id))


async def _serve_turn(
    line: str, language: Literal["tr", "en"], settings: Settings, thread_id: str
) -> int:
    """One CLI turn: the MCP session is owned here, started lazily.

    Only a tool request starts the child process (M3 Part A round-2
    review), so a startup failure cannot break ordinary RAG or refusal
    turns; the session is closed on exit whether the turn succeeds or
    fails. The Postgres checkpointer (M3 Part B) keeps the thread; the
    approval interrupt is resolved interactively before the turn ends.
    """
    mcp = McpTools()
    try:
        async with async_postgres_saver(settings.database_url_psycopg) as saver:
            graph = build_graph(build_deps(settings, mcp=mcp), checkpointer=saver)
            result = await run_turn(graph, line, language, thread_id=thread_id)
            result = await _resolve_interrupts(graph, result, thread_id=thread_id)
    finally:
        await mcp.close()
    print(result.get("answer") or "")
    citations = result.get("citations") or []
    if citations:
        print("\nSources: " + ", ".join(str(citation) for citation in citations))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
