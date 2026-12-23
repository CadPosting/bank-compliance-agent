"""One graph turn in a fresh process, for the restart test (X-M3-4).

Usage: ``python tests/graph/_restart_turn.py <conn-string> <thread-id> <message> <answer>``

Builds the graph with the shared fakes and the real ``AsyncPostgresSaver``
(the CLI path, minus the real model and vector store), runs one masked turn
on the given thread with ``<answer>`` as the scripted model answer, then
prints the answer and every message the thread's checkpoint history holds —
so a test can check earlier turns survived a process restart.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# fakes.py lives next to this script; the project root holds ``app``.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fakes import FakeLlm, FakeStore, ai, make_deps  # noqa: E402

from app.graph.build import build_graph  # noqa: E402
from app.graph.checkpoint import async_postgres_saver  # noqa: E402
from app.graph.nodes.grade import GradeOutput  # noqa: E402
from app.graph.nodes.guard import GuardOutput  # noqa: E402
from app.graph.nodes.router import RouterOutput  # noqa: E402
from app.graph.state import new_turn_input  # noqa: E402
from app.pii import mask_pii  # noqa: E402


async def _run(conn_string: str, thread: str, message: str, answer: str) -> None:
    config = {"configurable": {"thread_id": thread}}
    llm = FakeLlm(
        [
            GuardOutput(label="ok", language="tr"),
            RouterOutput(route="rag", language="tr", query="notasyon"),
            ai(answer),
            GradeOutput(grade="supported"),
        ]
    )
    async with async_postgres_saver(conn_string) as saver:
        graph = build_graph(make_deps(llm, FakeStore()), checkpointer=saver)
        result = await graph.ainvoke(new_turn_input(mask_pii(message), "tr"), config=config)
        print(f"ANSWER: {result['answer']}")
        history = [state async for state in graph.aget_state_history(config)]
    for state in history:
        for msg in state.values.get("messages", []):
            print(f"HISTORY: {msg.content}")


if __name__ == "__main__":
    asyncio.run(_run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]))
