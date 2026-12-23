"""Run one evaluation experiment (TDD 9): ``python -m evals.run --experiment NAME``.

Uploads ``evals/dataset.jsonl`` to the LangSmith dataset
``bank-compliance-agent-v1``, runs the graph on every item (drafts stop at
the approval interrupt and are never resumed) and scores the runs with
``evals.evaluators``. This module makes real model calls; never run it from
tests.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import uuid
from pathlib import Path
from typing import Any, Literal, cast

from langgraph.checkpoint.memory import MemorySaver
from langsmith import Client, aevaluate

from app.cli import build_deps
from app.config import get_settings
from app.graph.build import build_graph
from app.graph.prompts import REFUSALS
from app.graph.state import new_turn_input
from app.llm import Llm
from app.logging import setup_logging
from app.mcp_client import McpTools
from app.pii import mask_pii
from app.tracing import configure_tracing
from evals.evaluators import build_evaluators, citation_precision_micro

DATASET_NAME = "bank-compliance-agent-v1"
DATASET_PATH = Path(__file__).parent / "dataset.jsonl"
MAX_CONCURRENCY = 2

#: Dataset item fields that are the target's input; the rest is reference data.
_INPUT_FIELDS = ("question", "language")
_NON_REFERENCE_FIELDS = ("id", *_INPUT_FIELDS)
_REFUSAL_TEXTS = frozenset(text for by_lang in REFUSALS.values() for text in by_lang.values())


def load_items(path: Path = DATASET_PATH, limit: int | None = None) -> list[dict[str, Any]]:
    """Read the JSONL dataset (one item per line, schema TDD 5.3)."""
    items = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    return items[:limit] if limit is not None else items


def _example_fields(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "inputs": {key: item[key] for key in _INPUT_FIELDS},
        "outputs": {k: v for k, v in item.items() if k not in _NON_REFERENCE_FIELDS},
        "metadata": {"item_id": item["id"], "kind": item["kind"]},
    }


def sync_dataset(client: Client, items: list[dict[str, Any]]) -> None:
    """Create the dataset if needed, then add new items and update changed ones.

    Items are matched by ``metadata.item_id``. Items removed from the file are
    left in the dataset (deleting would silently change old experiments).
    """
    if not client.has_dataset(dataset_name=DATASET_NAME):
        client.create_dataset(
            DATASET_NAME, description="Bank compliance agent eval items (TDD 5.3)"
        )
    existing = {
        (example.metadata or {}).get("item_id"): example.id
        for example in client.list_examples(dataset_name=DATASET_NAME)
    }
    creates: list[dict[str, Any]] = []
    updates: list[dict[str, Any]] = []
    for item in items:
        fields = _example_fields(item)
        if item["id"] in existing:
            updates.append({"id": existing[item["id"]], **fields})
        else:
            creates.append(fields)
    if creates:
        client.create_examples(dataset_name=DATASET_NAME, examples=creates)
    if updates:
        client.update_examples(dataset_name=DATASET_NAME, updates=updates)


def commit_hash() -> str:
    """The current commit, or ``no-git`` outside a repository."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return "no-git"
    return done.stdout.strip() or "no-git"


def make_target(graph: Any) -> Any:
    """The LangSmith target: one graph run per item, stopped at an interrupt."""

    async def target(inputs: dict[str, Any]) -> dict[str, Any]:
        language = cast(Literal["tr", "en"], inputs["language"])
        masked = mask_pii(str(inputs["question"]))
        config = {"configurable": {"thread_id": str(uuid.uuid4()), "request_id": str(uuid.uuid4())}}
        result: dict[str, Any] = await graph.ainvoke(
            new_turn_input(masked, language), config=config
        )
        # Drafts: the graph pauses at the approval interrupt; we never resume.
        interrupted = "__interrupt__" in result
        chunks = [
            {
                "chunk_id": str(c["chunk_id"]),
                "doc_id": c["doc_id"],
                "page": c.get("page"),
                "text": c["text"],
            }
            for c in result.get("chunks") or []
        ]
        doc_by_chunk = {c["chunk_id"]: c["doc_id"] for c in chunks}
        citations = [str(c) for c in result.get("citations") or []]
        citation_occurrences = [str(c) for c in result.get("citation_occurrences") or []]
        answer = result.get("answer")
        return {
            "answer": answer,
            "answer_numbered": result.get("answer_numbered"),
            "citations": citations,
            "citation_occurrences": citation_occurrences,
            # None for a citation that is not a retrieved chunk (an unknown [n]).
            "citation_doc_ids": [doc_by_chunk.get(c) for c in citations],
            "chunks": chunks,
            "route": result.get("route"),
            "guard_label": result.get("guard_label"),
            "grade": result.get("grade"),
            "draft": result.get("draft"),
            "interrupted": interrupted,
            "refused": (not interrupted) and answer in _REFUSAL_TEXTS,
        }

    return target


def pinned_version(client: Client, requested: str | None) -> str:
    """The dataset version (``as_of`` timestamp) this run uses.

    A requested version is used as-is. Otherwise the latest version after the
    sync. Pass the printed value as ``--dataset-version`` to the second
    comparison run so both runs see the identical dataset.
    """
    if requested is not None:
        return requested
    versions = list(client.list_dataset_versions(dataset_name=DATASET_NAME))
    if not versions:
        raise RuntimeError(f"dataset {DATASET_NAME} has no version")
    return max(versions, key=lambda v: v.as_of).as_of.isoformat()


async def run(
    experiment: str, use_grader: bool, limit: int | None, dataset_version: str | None
) -> None:
    """Sync the dataset, build the graph and run the experiment."""
    settings = get_settings()
    configure_tracing(settings)
    items = load_items()
    client = Client()
    if dataset_version is None:
        sync_dataset(client, items)
    version = pinned_version(client, dataset_version)
    print(f"dataset version: {version}")
    # Only the item ids in the local JSONL (the remote dataset may hold removed ones).
    wanted = {item["id"] for item in (items[:limit] if limit is not None else items)}
    examples = [
        e
        for e in client.list_examples(dataset_name=DATASET_NAME, as_of=version)
        if (e.metadata or {}).get("item_id") in wanted
    ]
    if len(examples) != len(wanted):
        raise RuntimeError(
            f"dataset version {version} has {len(examples)} of {len(wanted)} local items; "
            "run once without --dataset-version to sync"
        )
    # Tool items need the real rates MCP server: one owned, lazily started
    # session for the whole run, closed at the end (M3 Part A design).
    mcp = McpTools()
    deps = build_deps(settings, mcp)
    graph = build_graph(deps, checkpointer=MemorySaver(), use_grader=use_grader)
    try:
        await _evaluate(graph, deps, examples, experiment, client, settings, use_grader, version)
    finally:
        await mcp.close()


async def _evaluate(
    graph: Any,
    deps: Any,
    examples: Any,
    experiment: str,
    client: Client,
    settings: Any,
    use_grader: bool,
    version: str,
) -> None:
    await aevaluate(
        make_target(graph),
        data=examples,
        evaluators=cast(Any, build_evaluators(cast(Llm, deps.llm))),
        summary_evaluators=cast(Any, [citation_precision_micro]),
        experiment_prefix=experiment,
        max_concurrency=MAX_CONCURRENCY,
        client=client,
        metadata={
            "commit": commit_hash(),
            "use_grader": use_grader,
            "dataset": DATASET_NAME,
            "dataset_version": version,
            "model_smart": settings.model_smart,
            "model_fast": settings.model_fast,
            "model_judge": settings.model_judge,
        },
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(prog="python -m evals.run", description=__doc__)
    parser.add_argument("--experiment", required=True, help="experiment name (prefix)")
    parser.add_argument("--no-grader", action="store_true", help="build the graph without grade")
    parser.add_argument("--limit", type=int, default=None, help="only the first N items")
    parser.add_argument(
        "--dataset-version",
        default=None,
        help="pin an earlier run's printed dataset version (skips the sync)",
    )
    args = parser.parse_args(argv)
    setup_logging()
    asyncio.run(run(args.experiment, not args.no_grader, args.limit, args.dataset_version))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
