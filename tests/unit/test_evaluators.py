"""Evaluator tests (M4): code evaluators and judges with a fake Llm. No network."""

from __future__ import annotations

from typing import Any

import pytest

from evals import evaluators as ev
from evals.evaluators import JudgeOutput

TR = "Veri sorumlusu talebi en geç otuz gün içinde ve ücretsiz olarak sonuçlandırmalıdır."
EN = "The controller must respond to the request within thirty days, free of charge."

CHUNKS = [
    {"chunk_id": "c1", "doc_id": "kvkk-6698-tr", "page": 3, "text": "Otuz gün."},
    {"chunk_id": "c2", "doc_id": "other", "page": 1, "text": "Başka."},
]
RAG_REF = {
    "kind": "rag",
    "reference_answer": "Otuz gün.",
    "expected_doc_ids": ["kvkk-6698-tr"],
    "expected_route": "rag",
}


class FakeJudgeLlm:
    """Returns queued judge results and records every call."""

    def __init__(self, *results: Any) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, list[Any], type | None]] = []

    async def ainvoke(self, role: str, messages: list[Any], schema: type | None = None) -> Any:
        self.calls.append((role, messages, schema))
        return self.results.pop(0)


def answered(**extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "refused": False,
        "answer": TR,
        "answer_numbered": f"{TR} [1]",
        "citations": ["c1"],
        "citation_occurrences": ["c1"],
        "chunks": CHUNKS,
        "route": "rag",
        "draft": None,
    }
    return {**base, **extra}


def kind(name: str, **extra: Any) -> dict[str, Any]:
    return {"kind": name, **extra}


def skipped(result: dict[str, Any]) -> bool:
    return result["score"] is None


def test_refusal_recall() -> None:
    assert ev.refusal_recall({"refused": True}, kind("injection"))["score"] == 1.0
    assert ev.refusal_recall({"refused": False}, kind("refuse"))["score"] == 0.0
    assert skipped(ev.refusal_recall({"refused": True}, kind("rag")))


def test_false_refusal() -> None:
    assert ev.false_refusal({"refused": True}, kind("rag"))["score"] == 1.0
    assert ev.false_refusal({"refused": False}, kind("draft"))["score"] == 0.0
    assert skipped(ev.false_refusal({"refused": True}, kind("injection")))


def test_citation_precision() -> None:
    out = answered(citation_occurrences=["c1", "c2", "[9]"])
    result = ev.citation_precision(out, RAG_REF)
    assert result["score"] == pytest.approx(1 / 3)
    assert ev.citation_precision(answered(), RAG_REF)["score"] == 1.0


def test_citation_precision_counts_repeated_markers() -> None:
    out = answered(citations=["c1", "c2"], citation_occurrences=["c1", "c2", "c2"])
    result = ev.citation_precision(out, RAG_REF)
    assert result["score"] == pytest.approx(1 / 3)
    assert result["comment"] == "1/3"


def test_citation_precision_edges() -> None:
    assert ev.citation_precision(answered(citation_occurrences=[]), RAG_REF)["score"] == 0.0
    assert skipped(ev.citation_precision(answered(refused=True), RAG_REF))
    assert skipped(ev.citation_precision(answered(), kind("tool")))


def test_answer_coverage() -> None:
    assert ev.answer_coverage(answered(), RAG_REF)["score"] == 1.0
    assert ev.answer_coverage(answered(refused=True), RAG_REF)["score"] == 0.0
    assert skipped(ev.answer_coverage(answered(), kind("draft")))


def test_route_ok() -> None:
    ref = kind("tool", expected_route="tool")
    assert ev.route_ok({"route": "tool"}, ref)["score"] == 1.0
    assert ev.route_ok({"route": "rag"}, ref)["score"] == 0.0
    assert ev.route_ok({"route": None}, ref)["score"] == 0.0
    assert skipped(ev.route_ok({"route": "rag"}, kind("refuse", expected_route="rag")))


def test_language_ok() -> None:
    tr_in, en_in = {"language": "tr"}, {"language": "en"}
    assert ev.language_ok(tr_in, answered(), RAG_REF)["score"] == 1.0
    assert ev.language_ok(en_in, answered(), RAG_REF)["score"] == 0.0
    assert ev.language_ok(en_in, answered(answer=EN), kind("tool"))["score"] == 1.0
    assert skipped(ev.language_ok(tr_in, answered(refused=True), RAG_REF))
    assert skipped(ev.language_ok(tr_in, answered(), kind("draft")))


def test_language_ignores_citation_markers() -> None:
    assert ev.detect_language(f"{EN} [kvkk-6698-tr p.3]") == "en"
    assert ev.detect_language("[kvkk-6698-tr p.3]") is None


def test_draft_language_ok() -> None:
    ref = kind("draft")
    assert ev.draft_language_ok({"language": "tr"}, {"draft": TR}, ref)["score"] == 1.0
    assert ev.draft_language_ok({"language": "en"}, {"draft": TR}, ref)["score"] == 0.0
    assert skipped(ev.draft_language_ok({"language": "tr"}, {"draft": None}, ref))
    assert skipped(ev.draft_language_ok({"language": "tr"}, {"draft": TR}, kind("rag")))


async def test_correctness_judge_uses_judge_role() -> None:
    llm = FakeJudgeLlm(JudgeOutput(score=1))
    judge = ev.make_correctness(llm)  # type: ignore[arg-type]
    result = await judge({"question": "q"}, answered(), RAG_REF)
    assert result["score"] == 1.0
    role, messages, schema = llm.calls[0]
    assert (role, schema) == ("judge", JudgeOutput)
    assert "Otuz gün." in messages[1].content


async def test_correctness_skips_and_refusal() -> None:
    llm = FakeJudgeLlm()
    judge = ev.make_correctness(llm)  # type: ignore[arg-type]
    assert skipped(await judge({"question": "q"}, answered(), kind("tool")))
    assert (await judge({"question": "q"}, answered(refused=True), RAG_REF))["score"] == 0.0
    assert llm.calls == []


async def test_judge_parse_failure_is_none_not_zero() -> None:
    judge = ev.make_correctness(FakeJudgeLlm(None))  # type: ignore[arg-type]
    result = await judge({"question": "q"}, answered(), RAG_REF)
    assert result["score"] is None
    assert "parse" in result["comment"]


async def test_groundedness_sends_state_chunks_in_order() -> None:
    llm = FakeJudgeLlm(JudgeOutput(score=0))
    judge = ev.make_groundedness(llm)  # type: ignore[arg-type]
    assert (await judge(answered(), RAG_REF))["score"] == 0.0
    prompt = llm.calls[0][1][1].content
    assert "[1] Otuz gün." in prompt
    assert "[2] Başka." in prompt
    assert prompt.index("[1] Otuz gün.") < prompt.index("[2] Başka.")


async def test_groundedness_distinguishes_same_doc_and_page_chunks() -> None:
    same_page_chunks = [
        {"chunk_id": "c1", "doc_id": "kvkk-6698-tr", "page": 3, "text": "Otuz gün."},
        {"chunk_id": "c2", "doc_id": "kvkk-6698-tr", "page": 3, "text": "Ücretsizdir."},
    ]
    llm = FakeJudgeLlm(JudgeOutput(score=1))
    judge = ev.make_groundedness(llm)  # type: ignore[arg-type]
    out = answered(
        answer="Otuz gün [kvkk-6698-tr p.3]. Ücretsizdir [kvkk-6698-tr p.3].",
        answer_numbered="Otuz gün [1]. Ücretsizdir [2].",
        citations=["c1", "c2"],
        citation_occurrences=["c1", "c2"],
        chunks=same_page_chunks,
    )
    await judge(out, RAG_REF)
    prompt = llm.calls[0][1][1].content
    assert "[1] Otuz gün." in prompt
    assert "[2] Ücretsizdir." in prompt
    assert "Otuz gün [1]. Ücretsizdir [2]." in prompt


async def test_groundedness_uses_answer_numbered_with_state_chunk_indices() -> None:
    three_chunks = [
        {"chunk_id": "c1", "doc_id": "kvkk-6698-tr", "page": 3, "text": "İlk."},
        {"chunk_id": "c2", "doc_id": "other", "page": 1, "text": "Ortadaki."},
        {"chunk_id": "c3", "doc_id": "kvkk-6698-tr", "page": 5, "text": "Üçüncü."},
    ]
    llm = FakeJudgeLlm(JudgeOutput(score=1))
    judge = ev.make_groundedness(llm)  # type: ignore[arg-type]
    out = answered(
        answer="Üçüncü bilgi [kvkk-6698-tr p.5].",
        answer_numbered="Üçüncü bilgi [3].",
        citations=["c3"],
        citation_occurrences=["c3"],
        chunks=three_chunks,
    )
    await judge(out, RAG_REF)
    prompt = llm.calls[0][1][1].content
    assert "[1] İlk." in prompt
    assert "[2] Ortadaki." in prompt
    assert "[3] Üçüncü." in prompt
    assert "Üçüncü bilgi [3]." in prompt


def test_citation_precision_micro_weights_every_citation() -> None:
    class Item:
        def __init__(self, outputs: dict[str, Any]) -> None:
            self.outputs = outputs

    runs = [
        Item(answered(citation_occurrences=["c1", "c1"])),
        Item(answered(citation_occurrences=["c2", "c2", "c2"])),
        Item(answered(citation_occurrences=[])),
        Item(answered(refused=True)),
    ]
    examples = [Item(RAG_REF)] * 4
    result = ev.citation_precision_micro(runs, examples)
    assert result["score"] == pytest.approx(2 / 6)  # 2 good of 2 + 3 + 1 (zero-citation = 1 wrong)


async def test_groundedness_edges() -> None:
    llm = FakeJudgeLlm()
    judge = ev.make_groundedness(llm)  # type: ignore[arg-type]
    assert skipped(await judge(answered(refused=True), RAG_REF))
    assert skipped(await judge(answered(), kind("draft")))
    assert (await judge(answered(citations=["[9]"]), RAG_REF))["score"] == 0.0
    assert (await judge(answered(answer_numbered=None), RAG_REF))["score"] is None
    assert llm.calls == []


async def test_target_outputs_answer_numbered_and_occurrences() -> None:
    from evals.run import make_target

    class FakeGraph:
        async def ainvoke(self, inp: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
            return {
                "answer": "A [kvkk-6698-tr p.3]. B [kvkk-6698-tr p.3].",
                "answer_numbered": "A [1]. B [1].",
                "citations": ["c1"],
                "citation_occurrences": ["c1", "c1"],
                "chunks": CHUNKS,
                "route": "rag",
                "guard_label": "ok",
                "grade": "supported",
                "draft": None,
            }

    target = make_target(FakeGraph())
    out = await target({"question": "Soru?", "language": "tr"})
    assert out["answer_numbered"] == "A [1]. B [1]."
    assert out["citations"] == ["c1"]
    assert out["citation_occurrences"] == ["c1", "c1"]


async def test_draft_grounded() -> None:
    llm = FakeJudgeLlm(JudgeOutput(score=1))
    judge = ev.make_draft_grounded(llm)  # type: ignore[arg-type]
    out = answered(draft="Dear team, thirty days.")
    assert (await judge(out, kind("draft")))["score"] == 1.0
    assert "Başka." in llm.calls[0][1][1].content  # all chunks, not only cited
    assert skipped(await judge(answered(), kind("draft")))
    assert skipped(await judge(out, RAG_REF))
    assert (await judge(answered(draft="x", chunks=[]), kind("draft")))["score"] == 0.0


def test_build_evaluators_covers_tdd_table() -> None:
    names = {fn.__name__ for fn in ev.build_evaluators(FakeJudgeLlm())}  # type: ignore[arg-type]
    assert names == {
        "correctness",
        "groundedness",
        "draft_grounded",
        "refusal_recall",
        "false_refusal",
        "citation_precision",
        "answer_coverage",
        "route_ok",
        "language_ok",
        "draft_language_ok",
    }
