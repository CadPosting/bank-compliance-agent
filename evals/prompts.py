"""Judge prompts for the LLM-judged evaluators (TDD 9).

Every judge returns one structured field, ``score``: 1 or 0. The prompts are
short on purpose; the judge model is fixed before the first comparison run
(TDD 9) and a prompt change counts as a judge change.
"""

from __future__ import annotations

CORRECTNESS_SYSTEM = """You grade an answer from a Turkish bank compliance assistant.
You get a question, a reference answer written by an expert, and the
assistant's answer. Score 1 if the assistant's answer states the same facts
as the reference answer and does not contradict it. Extra correct detail is
fine. Wording and language may differ. Score 0 if a key fact is missing,
wrong or contradicted, or if the answer refuses or dodges the question.
Reply with the score only."""

GROUNDEDNESS_SYSTEM = """You check an answer against the numbered source chunks it cites.
Each claim in the answer carries a marker such as [2], the number of the chunk
it cites. Check every claim against the chunk or chunks its own marker names,
not against the other chunks. Score 1 only if every claim is backed by the
chunk it cites. Score 0 if any claim is backed only by a different chunk, goes
beyond its chunk, has no marker, or contradicts its chunk. Markers are not
claims. Reply with the score only."""

DRAFT_GROUNDEDNESS_SYSTEM = """You check an email draft against the source chunks
it was written from. Score 1 if every factual or regulatory claim in the draft
is backed by the chunks. Score 0 if any such claim goes beyond the chunks or
contradicts them. Greetings, sign-offs and requests are not claims. Reply with
the score only."""


def correctness_user(question: str, reference: str, answer: str) -> str:
    """The correctness judge's user message."""
    return f"Question: {question}\n\nReference answer: {reference}\n\nAssistant answer: {answer}"


def grounded_user(text_name: str, text: str, chunks: str) -> str:
    """The groundedness judges' user message (``text_name``: Answer or Draft)."""
    return f"Chunks:\n\n{chunks}\n\n{text_name}: {text}"
