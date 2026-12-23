"""One test per graph edge in TDD 1.2 (X-M2-1, M2 Part B).

Removing any edge in ``app/graph/build.py`` makes at least one test here
fail: the graph either raises on the missing edge or routes the turn
differently. The ``START -> guard`` edge is exercised by every test; the
guard tests below assert the label reaches the state.
"""

from __future__ import annotations

from typing import Any

import pytest
from fakes import FakeLlm, FakeStore, ai, make_deps

from app.graph.build import after_answer, after_retrieve, build_graph
from app.graph.nodes.grade import GradeOutput
from app.graph.nodes.guard import ClassifyOutput
from app.graph.prompts import REFUSALS
from app.graph.state import new_turn_input


async def graph_state(llm: FakeLlm, use_grader: bool = True) -> dict[str, Any]:
    graph = build_graph(make_deps(llm, FakeStore()), use_grader=use_grader)
    return await graph.ainvoke(new_turn_input("Kredi notasyonu nedir?", "tr"))


# The compiled edge set of TDD 1.2 for M2's nodes. Asserting the set (not
# just that a turn returns) means removing ``refuse -> END`` or an explicit
# END edge fails here even when LangGraph would terminate anyway.
_EXPECTED_EDGES: dict[bool, set[tuple[str, str]]] = {
    True: {
        ("__start__", "guard"),
        ("guard", "router"),
        ("guard", "refuse"),
        ("router", "retrieve"),
        ("router", "tool_agent"),
        ("router", "refuse"),
        ("retrieve", "answer"),
        ("retrieve", "draft"),
        ("retrieve", "refuse"),
        ("answer", "grade"),
        ("answer", "refuse"),
        ("draft", "grade"),
        ("grade", "__end__"),
        ("grade", "approval"),
        ("grade", "rewrite_query"),
        ("grade", "refuse"),
        ("rewrite_query", "retrieve"),
        ("approval", "__end__"),
        ("tool_agent", "__end__"),
        ("refuse", "__end__"),
    },
    False: {
        ("__start__", "guard"),
        ("guard", "router"),
        ("guard", "refuse"),
        ("router", "retrieve"),
        ("router", "tool_agent"),
        ("router", "refuse"),
        ("retrieve", "answer"),
        ("retrieve", "draft"),
        ("retrieve", "refuse"),
        ("answer", "__end__"),
        ("answer", "refuse"),
        ("draft", "__end__"),
        ("tool_agent", "__end__"),
        ("refuse", "__end__"),
    },
}


@pytest.mark.parametrize("use_grader", [True, False])
def test_compiled_graph_edges_match_tdd_1_2(full_env: None, use_grader: bool) -> None:
    graph = build_graph(make_deps(FakeLlm([]), FakeStore()), use_grader=use_grader)
    assert {(edge.source, edge.target) for edge in graph.get_graph().edges} == _EXPECTED_EDGES[
        use_grader
    ]


_EXPLICIT_EDGES: dict[bool, set[tuple[str, str]]] = {
    True: {
        ("__start__", "guard"),
        # answer -> grade/refuse is a conditional edge (EP-M4-4), so it is
        # not in the builder's explicit edge set; the compiled set above is.
        ("draft", "grade"),
        ("rewrite_query", "retrieve"),
        ("approval", "__end__"),
        ("tool_agent", "__end__"),
        ("refuse", "__end__"),
    },
    False: {
        ("__start__", "guard"),
        ("draft", "__end__"),
        ("tool_agent", "__end__"),
        ("refuse", "__end__"),
    },
}


@pytest.mark.parametrize("use_grader", [True, False])
def test_builder_explicit_edges(full_env: None, use_grader: bool) -> None:
    # get_graph() adds END edges for terminal nodes on its own, so removing
    # "refuse -> END" would not change it. The builder's own edge set does.
    graph = build_graph(make_deps(FakeLlm([]), FakeStore()), use_grader=use_grader)
    assert set(graph.builder.edges) == _EXPLICIT_EDGES[use_grader]


# --- guard -> router (label "ok") -----------------------------------------


async def test_guard_ok_routes_to_router(full_env: None) -> None:
    llm = FakeLlm(
        [
            ClassifyOutput(guard_label="ok", route="rag", language="tr", query="kredi notasyonu"),
            ai("Kredi notasyonu [1] açıklamasıdır."),
            GradeOutput(grade="supported"),
        ]
    )
    state = await graph_state(llm)
    assert state["guard_label"] == "ok"
    assert state["route"] == "rag"
    assert state["answer"] == "Kredi notasyonu [sample-tr p.3] açıklamasıdır."
    assert state["answer_numbered"] == "Kredi notasyonu [1] açıklamasıdır."
    assert state["citations"] == ["chunk-1"]
    assert state["citation_occurrences"] == ["chunk-1"]
    assert state["grade"] == "supported"


async def test_rag_turn_makes_three_model_calls(full_env: None) -> None:
    # SM5 latency fix: the guard and the router merged into one classify
    # call, so a RAG answer costs three sequential model calls — classify
    # (fast), answer (smart) and grade (fast). The router node reads the
    # stored route and makes no model call of its own.
    llm = FakeLlm(
        [
            ClassifyOutput(guard_label="ok", route="rag", language="tr", query="q"),
            ai("Cevap [1]."),
            GradeOutput(grade="supported"),
        ]
    )
    state = await graph_state(llm)
    assert state["answer"] == "Cevap [sample-tr p.3]."
    assert llm.calls == [("fast", ClassifyOutput), ("smart", None), ("fast", GradeOutput)]


@pytest.mark.parametrize("label", ["injection", "pii_only", "out_of_scope"])
async def test_guard_refusal_labels_refuse(full_env: None, label: str) -> None:
    llm = FakeLlm([ClassifyOutput(guard_label=label, route=None, language="tr", query="")])  # type: ignore[arg-type]
    state = await graph_state(llm)
    assert state["guard_label"] == label
    assert state["answer"] == REFUSALS[label]["tr"]  # type: ignore[index]
    assert len(llm.calls) == 1  # refused before any other model call


@pytest.mark.parametrize(
    ("message", "detected", "language", "refusal"),
    [
        # Turkish without Turkish-specific characters: the CLI heuristic
        # detects "en", but the guard's language must drive the refusal.
        ("Bu konu nedir?", "en", "tr", REFUSALS["out_of_scope"]["tr"]),
        # The reverse: a Turkish-detected turn the guard labels English.
        ("What is this topic?", "tr", "en", REFUSALS["out_of_scope"]["en"]),
    ],
)
async def test_guard_language_drives_the_refusal(
    full_env: None, message: str, detected: str, language: str, refusal: str
) -> None:
    llm = FakeLlm(
        [ClassifyOutput(guard_label="out_of_scope", route=None, language=language, query="")]
    )
    graph = build_graph(make_deps(llm, FakeStore()))
    state = await graph.ainvoke(new_turn_input(message, detected))  # type: ignore[arg-type]
    assert state["language"] == language  # the guard set it, not the CLI
    assert state["answer"] == refusal


async def test_guard_parse_failure_refuses_out_of_scope(full_env: None) -> None:
    # An unparseable classify result fails closed: out_of_scope refusal with
    # no route (the missing-route test below covers the router node's own
    # fail-closed path — it starts from a parsed classify result).
    llm = FakeLlm([None])
    state = await graph_state(llm)
    assert state["guard_label"] == "out_of_scope"
    assert state["route"] is None
    assert state["answer"] == REFUSALS["out_of_scope"]["tr"]
    assert len(llm.calls) == 1  # the guard ran; the router never did


# --- AG-1: every guard label routes to the right next node --------------------
# One test per label of TDD 1.2's guard: "ok" continues to the router, the
# three refusal labels end in the fixed refusal text, and "pii_only" /
# "out_of_scope" never reach retrieve (no embedding query, no chunks).


@pytest.mark.parametrize("label", ["ok", "injection", "pii_only", "out_of_scope"])
async def test_guard_label_routes_correctly(full_env: None, label: str) -> None:
    route: str | None = "rag" if label == "ok" else None
    script: list[Any] = [
        ClassifyOutput(guard_label=label, route=route, language="tr", query="kredi notasyonu")  # type: ignore[arg-type]
    ]
    if label == "ok":
        script += [
            ai("Cevap [1]."),
            GradeOutput(grade="supported"),
        ]
    llm = FakeLlm(script)
    store = FakeStore()
    graph = build_graph(make_deps(llm, store))
    state = await graph.ainvoke(new_turn_input("Kredi notasyonu nedir?", "tr"))
    assert state["guard_label"] == label
    # The guard ran first, with its structured-output schema.
    assert llm.calls[0] == ("fast", ClassifyOutput)
    if label == "ok":
        # "ok" goes on to the router, retrieval and the answer.
        assert state["route"] == "rag"
        assert llm.queries == ["Kredi notasyonu nedir?"]  # the user's own question
        assert [chunk["chunk_id"] for chunk in state["chunks"]] == ["chunk-1"]
        assert state["answer"] == "Cevap [sample-tr p.3]."
    else:
        # A refusal label ends at refuse: the fixed text, no route, no
        # further model call and no retrieval at all.
        assert state["route"] is None
        assert state["answer"] == REFUSALS[label]["tr"]  # type: ignore[index]
        assert len(llm.calls) == 1  # only the guard; the router never ran
        assert llm.queries == []  # retrieve never ran: nothing was embedded


@pytest.mark.parametrize("label", ["pii_only", "out_of_scope"])
async def test_refusal_labels_never_reach_retrieve(full_env: None, label: str) -> None:
    # AG-1's sharp edge: a pii_only or out_of_scope turn must not spend an
    # embedding query or touch the vector store. A FakeStore that would
    # explode proves the store was never reached either.
    class ExplodingStore(FakeStore):
        async def asimilarity_search_with_score_by_vector(self, embedding: Any, *, k: int) -> Any:
            raise AssertionError("retrieve ran on a refused turn")

    llm = FakeLlm([ClassifyOutput(guard_label=label, route=None, language="tr", query="")])  # type: ignore[arg-type]
    graph = build_graph(make_deps(llm, ExplodingStore()))
    state = await graph.ainvoke(new_turn_input("Kredi notasyonu nedir?", "tr"))
    assert state["answer"] == REFUSALS[label]["tr"]  # type: ignore[index]
    assert llm.queries == []
    assert state["chunks"] == []


# --- router -> retrieve (route "rag") --------------------------------------


async def test_router_rag_retrieves_and_answers(full_env: None) -> None:
    llm = FakeLlm(
        [
            ClassifyOutput(guard_label="ok", route="rag", language="tr", query="kredi notasyonu"),
            ai("Cevap [1]."),
            GradeOutput(grade="supported"),
        ]
    )
    state = await graph_state(llm)
    assert llm.queries == ["Kredi notasyonu nedir?"]  # the user's own question
    assert [chunk["chunk_id"] for chunk in state["chunks"]] == ["chunk-1"]
    assert state["answer"] == "Cevap [sample-tr p.3]."


# --- router -> retrieve (route "draft_email", M3 Part B) --------------------
# The tool route goes to tool_agent -> END (M3 Part A); its end-to-end test
# is in test_tool_agent.py. The draft route continues to draft -> grade, and
# its approval interrupt is tested in test_draft_approval.py.


async def test_router_draft_email_retrieves_then_drafts(full_env: None) -> None:
    # An unsupported draft refuses without retrying (TDD 1.2: no retry for
    # drafts); a supported draft stops at the approval interrupt, covered in
    # test_draft_approval.py.
    llm = FakeLlm(
        [
            ClassifyOutput(guard_label="ok", route="draft_email", language="tr", query="q"),
            ai("Sayın müşteri, kredi notasyonu hakkında bilgileri içerir."),
            GradeOutput(grade="unsupported"),
        ]
    )
    state = await graph_state(llm)
    assert llm.queries == ["Kredi notasyonu nedir?"]  # retrieval happened before drafting
    assert state["draft"] == "Sayın müşteri, kredi notasyonu hakkında bilgileri içerir."
    assert state["answer"] == REFUSALS["unsupported"]["tr"]
    assert ("smart", None) in llm.calls  # the draft used the smart model


async def test_missing_route_refuses_out_of_scope(full_env: None) -> None:
    # SM5: the classify result carries the route, and the router node makes
    # no model call. An "ok" label without a route (an inconsistent classify
    # result) fails closed in the router: out_of_scope, no retrieval, and
    # still only one model call for the whole turn.
    llm = FakeLlm([ClassifyOutput(guard_label="ok", route=None, language="tr", query="")])
    state = await graph_state(llm)
    assert state["guard_label"] == "out_of_scope"
    assert state["route"] is None
    assert state["answer"] == REFUSALS["out_of_scope"]["tr"]
    assert len(llm.calls) == 1  # the router never called a model


# --- retrieve -> answer (conditional edge on route) ------------------------


async def test_after_retrieve_routes_on_state() -> None:
    assert after_retrieve({"route": "rag"}) == "answer"
    assert after_retrieve({"route": "draft_email"}) == "draft"  # M3 Part B
    assert after_retrieve({"route": "tool"}) == "refuse"


async def test_retrieve_maps_metadata_to_state_chunks(full_env: None) -> None:
    llm = FakeLlm(
        [
            ClassifyOutput(guard_label="ok", route="rag", language="tr", query="q"),
            ai("Cevap [1]."),
            GradeOutput(grade="supported"),
        ]
    )
    state = await graph_state(llm)
    chunk = state["chunks"][0]
    assert chunk["doc_id"] == "sample-tr"
    assert chunk["page"] == 3
    assert chunk["heading"] == "Notasyon"
    assert chunk["score"] == 0.9


async def test_retrieve_failure_propagates_and_logs(
    full_env: None, caplog: pytest.LogCaptureFixture
) -> None:
    # M2 Part B review: a retrieval failure must not be swallowed. It logs
    # with node and request id, then propagates to the caller.
    import logging

    from app.graph.nodes.retrieve import retrieve_node

    class FailingStore:
        async def asimilarity_search_with_score_by_vector(
            self, embedding: list[float], *, k: int
        ) -> list[tuple[Any, float]]:
            raise RuntimeError("boom")

    deps = make_deps(FakeLlm([]), FailingStore())  # type: ignore[arg-type]
    state = new_turn_input("Kredi notasyonu nedir?", "tr")
    config = {"configurable": {"request_id": "11111111-2222-3333-4444-555555555555"}}
    with (
        caplog.at_level(logging.ERROR, logger="bank_compliance.graph"),
        pytest.raises(RuntimeError),
    ):
        await retrieve_node(deps)(state, config)  # type: ignore[arg-type]
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert getattr(errors[0], "node", None) == "retrieve"
    assert getattr(errors[0], "event", None) == "retrieve_error"
    assert getattr(errors[0], "request_id", None) == "11111111-2222-3333-4444-555555555555"
    # No raw user text in the log record.
    assert "Kredi" not in errors[0].getMessage() + repr(errors[0].__dict__)


# --- answer -> grade (grader on) / answer -> END (grader off) --------------


async def test_answer_goes_to_grade(full_env: None) -> None:
    llm = FakeLlm(
        [
            ClassifyOutput(guard_label="ok", route="rag", language="tr", query="q"),
            ai("Cevap [1]."),
            GradeOutput(grade="supported"),
        ]
    )
    state = await graph_state(llm)
    assert state["grade"] == "supported"
    assert ("fast", GradeOutput) in llm.calls


async def test_answer_without_grader_ends_directly(full_env: None) -> None:
    llm = FakeLlm(
        [
            ClassifyOutput(guard_label="ok", route="rag", language="tr", query="q"),
            ai("Cevap [1]."),
        ]
    )
    graph = build_graph(make_deps(llm, FakeStore()), use_grader=False)
    state = await graph.ainvoke(new_turn_input("Kredi notasyonu nedir?", "tr"))
    assert state["answer"] == "Cevap [sample-tr p.3]."
    assert state["grade"] is None  # the grader never ran
    assert ("smart", None) in llm.calls  # only guard, router and answer


# --- answer -> refuse (NOT_FOUND token, EP-M4-4) -----------------------------


def test_after_answer_routes_on_not_found() -> None:
    assert after_answer({"not_found": True}) == "refuse"
    assert after_answer({"not_found": False}) == "continue"
    assert after_answer({}) == "continue"


@pytest.mark.parametrize("token", ["NOT_FOUND", " not_found ", "Not_Found"])
async def test_answer_not_found_refuses_without_grading(full_env: None, token: str) -> None:
    # EP-M4-4: the model replied with the fixed NOT_FOUND token (any case,
    # padded). The turn ends in the fixed not_found refusal; the grader never
    # runs on it and the refusal lands in the thread history like any refusal.
    llm = FakeLlm(
        [
            ClassifyOutput(guard_label="ok", route="rag", language="tr", query="q"),
            ai(token),
        ]
    )
    state = await graph_state(llm)
    assert state["not_found"] is True
    assert state["answer"] == REFUSALS["not_found"]["tr"]
    assert state["grade"] is None  # the grader never ran
    assert not any(schema is GradeOutput for _, schema in llm.calls)
    assert state["citations"] == []  # a refusal has no citations
    assert state["messages"][-1].content == REFUSALS["not_found"]["tr"]


async def test_answer_not_found_refuses_without_grader(full_env: None) -> None:
    # With the grader off the answer node is the finalizer, but a not_found
    # turn is finalized by refuse: the token never reaches the history.
    llm = FakeLlm(
        [
            ClassifyOutput(guard_label="ok", route="rag", language="tr", query="q"),
            ai("NOT_FOUND"),
        ]
    )
    graph = build_graph(make_deps(llm, FakeStore()), use_grader=False)
    state = await graph.ainvoke(new_turn_input("Kredi notasyonu nedir?", "tr"))
    assert state["answer"] == REFUSALS["not_found"]["tr"]
    assert state["grade"] is None
    assert state["messages"][-1].content == REFUSALS["not_found"]["tr"]
    assert not any(getattr(m, "content", None) == "NOT_FOUND" for m in state["messages"])


# --- classify "out_of_scope" -> refuse (EP-M4-4) ------------------------------


async def test_out_of_scope_refuses_without_retrieval(full_env: None) -> None:
    # EP-M4-4: live data that is not an exchange rate, or a question the
    # documents cannot answer, is labelled out_of_scope with a null route.
    # It goes straight to refuse with the fixed out_of_scope text; no
    # retrieval runs and no further model call happens.
    llm = FakeLlm(
        [
            ClassifyOutput(
                guard_label="out_of_scope", route=None, language="tr", query="faiz oranı"
            ),
        ]
    )
    state = await graph_state(llm)
    assert state["route"] is None
    assert llm.queries == []  # retrieval never ran
    assert state["answer"] == REFUSALS["out_of_scope"]["tr"]
    assert len(llm.calls) == 1  # only the classify call


# --- grade -> END / rewrite_query / refuse ---------------------------------


async def test_grade_unsupported_retries_once_then_ends(full_env: None) -> None:
    llm = FakeLlm(
        [
            ClassifyOutput(guard_label="ok", route="rag", language="tr", query="kredi notasyonu"),
            ai("Eski cevap [1]."),
            GradeOutput(grade="unsupported"),
            ai("kredi notasyonu faiz"),  # rewrite_query
            ai("Yeni cevap [1]."),
            GradeOutput(grade="supported"),
        ]
    )
    state = await graph_state(llm)
    assert llm.queries == ["Kredi notasyonu nedir?", "kredi notasyonu faiz"]
    assert state["retries"] == 1
    assert state["answer"] == "Yeni cevap [sample-tr p.3]."
    assert state["grade"] == "supported"


async def test_grade_unsupported_after_retry_refuses(full_env: None) -> None:
    llm = FakeLlm(
        [
            ClassifyOutput(guard_label="ok", route="rag", language="tr", query="q"),
            ai("Eski cevap [1]."),
            GradeOutput(grade="unsupported"),
            ai("yeni sorgu"),
            ai("Yine eski cevap [1]."),
            GradeOutput(grade="unsupported"),
        ]
    )
    state = await graph_state(llm)
    assert state["retries"] == 1
    assert state["answer"] == REFUSALS["unsupported"]["tr"]
    # The refusal clears the rejected answer's citations, so the CLI does
    # not print them as sources for the refusal (M2 Part B review).
    assert state["citations"] == []


async def test_unknown_marker_is_unsupported_without_grade_call(full_env: None) -> None:
    llm = FakeLlm(
        [
            ClassifyOutput(guard_label="ok", route="rag", language="tr", query="q"),
            ai("Bilinmeyen kaynak [5]."),  # only one chunk exists
            ai("yeni sorgu"),
            ai("Cevap [1]."),
            GradeOutput(grade="supported"),
        ]
    )
    state = await graph_state(llm)
    assert state["citations"] == ["chunk-1"]  # the [5] never reached a chunk
    assert state["retries"] == 1
    assert state["answer"] == "Cevap [sample-tr p.3]."


# --- refuse -> END ----------------------------------------------------------


async def test_refusal_ends_the_graph(full_env: None) -> None:
    llm = FakeLlm([ClassifyOutput(guard_label="injection", route=None, language="tr", query="")])
    state = await graph_state(llm)  # returns: the graph reached END
    assert state["answer"] == REFUSALS["injection"]["tr"]
    # The edge itself is asserted by test_compiled_graph_edges_match_tdd_1_2;
    # this test covers the refusal path end to end.


def test_answer_prompt_names_the_reply_language() -> None:
    from app.graph.prompts import answer_user

    assert "in English" in answer_user("[1] x", "q?", "en")
    assert "in Turkish" in answer_user("[1] x", "q?", "tr")


def test_list_markers_are_rendered_and_unknown_ones_flagged() -> None:
    from app.graph.nodes.answer import render_citations

    chunks = [
        {
            "chunk_id": f"d:p{i}:c0",
            "doc_id": "d",
            "page": i,
            "heading": None,
            "text": "t",
            "score": 0.9,
        }
        for i in (1, 2)
    ]
    text, cites, occurrences = render_citations("A [1, 2]. B [2,9].", chunks)  # type: ignore[arg-type]
    assert text == "A [d p.1] [d p.2]. B [d p.2] [9]."
    assert cites == ["d:p1:c0", "d:p2:c0", "[9]"]
    assert occurrences == ["d:p1:c0", "d:p2:c0", "d:p2:c0", "[9]"]


async def test_refusal_label_clears_a_stray_route(full_env: None) -> None:
    # Codex review: a refused message must not keep a route in state.
    llm = FakeLlm([ClassifyOutput(guard_label="injection", route="rag", language="en", query="x")])
    state = await graph_state(llm)
    assert state["route"] is None
    assert state["guard_label"] == "injection"
