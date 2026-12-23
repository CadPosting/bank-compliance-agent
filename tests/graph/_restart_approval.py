"""One approval turn split across two processes, for the restart test (PS-2).

Usage: ``python tests/graph/_restart_approval.py <conn-string> <thread-id> <mode> [draft]``

- ``draft``: process 1 runs a draft_email turn to the approval interrupt and
  exits without resuming. Prints ``INTERRUPT: <interrupt text>`` when the
  turn paused.
- ``resume``: process 2 opens the same thread, checks the pending interrupt
  survived the restart (``StateSnapshot.next``/``.interrupts``/``.tasks``),
  resumes with ``approve`` and prints the final approved text.

The real ``AsyncPostgresSaver`` on the caller's schema; fakes for the model
(the approval node itself calls no model).
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

# fakes.py lives next to this script; the project root holds ``app``.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fakes import FakeLlm, FakeStore, ai, make_deps  # noqa: E402

from app.cli import resume_command  # noqa: E402
from app.graph.build import build_graph  # noqa: E402
from app.graph.checkpoint import async_postgres_saver  # noqa: E402
from app.graph.nodes.grade import GradeOutput  # noqa: E402
from app.graph.nodes.guard import GuardOutput  # noqa: E402
from app.graph.nodes.router import RouterOutput  # noqa: E402
from app.graph.state import new_turn_input  # noqa: E402

_DRAFT = "Sayın müşteri, talebiniz işleme alınmıştır."


def _restored_drafts(snapshot: Any) -> list[str]:
    """The draft text of every interrupt a restored snapshot holds.

    ``snapshot.interrupts`` aggregates the task interrupts, so both are read
    and duplicates dropped. An empty list means the interrupt did not survive
    the restart.
    """
    interrupts = list(snapshot.interrupts)
    for task in snapshot.tasks:
        interrupts.extend(task.interrupts or ())
    drafts: list[str] = []
    for item in interrupts:
        value = getattr(item, "value", None) or {}
        draft = str(value.get("draft", ""))
        if draft and draft not in drafts:
            drafts.append(draft)
    return drafts


async def _draft(conn_string: str, thread: str) -> None:
    config = {"configurable": {"thread_id": thread}}
    llm = FakeLlm(
        [
            GuardOutput(label="ok", language="tr"),
            RouterOutput(route="draft_email", language="tr", query="taslak"),
            ai(_DRAFT),
            GradeOutput(grade="supported"),
        ]
    )
    async with async_postgres_saver(conn_string) as saver:
        graph = build_graph(make_deps(llm, FakeStore()), checkpointer=saver)
        result = await graph.ainvoke(
            new_turn_input("Bana bir e-posta taslağı yazar mısın?", "tr"), config=config
        )
        if "__interrupt__" in result:
            interrupts = result["__interrupt__"]
            text = "".join(getattr(item, "value", {}).get("draft", "") for item in interrupts)
            print(f"INTERRUPT: {text}")
        else:
            print("NO-INTERRUPT")


async def _resume(conn_string: str, thread: str) -> None:
    config = {"configurable": {"thread_id": thread}}
    # The approval node calls no model: an empty script is enough.
    llm = FakeLlm([])
    async with async_postgres_saver(conn_string) as saver:
        graph = build_graph(make_deps(llm, FakeStore()), checkpointer=saver)
        snapshot = await graph.aget_state(config)
        print(f"NEXT: {snapshot.next}")
        # One line per draft the RESTORED interrupt carries (PS-2 asserts on
        # these, not on the final answer: the answer holds the same text
        # whether or not the interrupt survived).
        for draft in _restored_drafts(snapshot):
            print(f"RESTORED-DRAFT: {draft}")
        final = await graph.ainvoke(resume_command("approve"), config=config)
        print(f"APPROVAL: {final.get('approval')}")
        print(f"ANSWER: {final['answer']}")


if __name__ == "__main__":
    conn, thread, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == "draft":
        asyncio.run(_draft(conn, thread))
    elif mode == "resume":
        asyncio.run(_resume(conn, thread))
    else:
        raise SystemExit(f"unknown mode: {mode}")
