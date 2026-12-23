"""TDD 1.3 per-turn reset: two turns in a row, where the first used its
retry and the second must still get one (M2 Part B, X-M2-1).

The graph runs on an in-memory checkpointer with one thread, so state
really does carry over between the two invocations; only ``new_turn_input``
can reset it.
"""

from __future__ import annotations

from fakes import FakeLlm, FakeStore, ai, make_deps
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.build import build_graph
from app.graph.nodes.grade import GradeOutput
from app.graph.nodes.guard import GuardOutput
from app.graph.nodes.router import RouterOutput
from app.graph.prompts import REFUSALS
from app.graph.state import new_turn_input


async def test_second_turn_still_gets_its_retry(full_env: None) -> None:
    # Turn 1: answer graded unsupported twice (retry used), then refused.
    # Turn 2: same shape, but the retry succeeds — it only works if the
    # reset put ``retries`` back to 0.
    llm = FakeLlm(
        [
            # Turn 1
            GuardOutput(label="ok", language="tr"),
            RouterOutput(route="rag", language="tr", query="ilk sorgu"),
            ai("Birinci cevap [1]."),
            GradeOutput(grade="unsupported"),
            ai("ikinci sorgu"),
            ai("Yeniden birinci [1]."),
            GradeOutput(grade="unsupported"),
            # Turn 2
            GuardOutput(label="ok", language="tr"),
            RouterOutput(route="rag", language="tr", query="ikinci soru"),
            ai("İkinci tur cevabı [1]."),
            GradeOutput(grade="unsupported"),
            ai("ikinci tur yeniden sorgu"),
            ai("İkinci tur yeniden cevap [1]."),
            GradeOutput(grade="supported"),
        ]
    )
    graph = build_graph(make_deps(llm, FakeStore()), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "cli"}}

    first = await graph.ainvoke(new_turn_input("Birinci soru?", "tr"), config=config)
    assert first["answer"] == REFUSALS["unsupported"]["tr"]
    assert first["retries"] == 1

    second = await graph.ainvoke(new_turn_input("İkinci soru?", "tr"), config=config)
    assert second["answer"] == "İkinci tur yeniden cevap [sample-tr p.3]."
    assert second["retries"] == 1  # the reset gave turn 2 a fresh retry
    assert llm.queries[-1] == "ikinci tur yeniden sorgu"
