"""DRIFT search: a primer over community reports, then local searches for its follow-ups."""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from production_rag.core.deps import Deps
from production_rag.core.graph.base import (
    FALLBACK,
    GRAPH_ROOT,
    Retrieval,
    context_row,
    gather_all,
    prompt_tokens,
    sibling,
)
from production_rag.core.graph.communities import REPORT_MAX_TOKENS, Report, load_communities
from production_rag.core.graph.vectors import dense_fallback, embed_query, search_items
from production_rag.core.llm import Usage
from production_rag.core.models import Row, SpecResult
from production_rag.core.pipeline.merge import merge_max
from production_rag.core.query_llm import MAX_QUERY_CHARS, ask, merge_queries
from production_rag.core.registry import MethodConfig
from production_rag.methods.graphrag.local import retrieve_local

VARIANTS: dict[str, MethodConfig] = {}

DEFAULT: str | None = None

PRIMER_REPORTS = 5
FOLLOW_UPS = 3
DEPTH = 2
STEP_MAX_TOKENS = 500
CONTEXT_SECTION_CHARS = 4000

STEP_SCHEMA = {
    "name": "drift_step",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "follow_ups": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["answer", "follow_ups"],
        "additionalProperties": False,
    },
}

_PRIMER_SYSTEM = """Give an intermediate answer to the question from the community reports, then
up to 3 follow-up questions about specific entities or facts that would complete the answer.
Write in the language of the question. Reply with JSON only, matching the schema."""

_STEP_SYSTEM = """Answer the follow-up question from the context, as a step towards the main
question, then give up to 3 new follow-up questions that would still help.
Write in the language of the question. Reply with JSON only, matching the schema."""


@dataclass(frozen=True)
class Step:
    answer: str
    follow_ups: list[str]


def _parse(data: Any) -> Step | None:
    if not isinstance(data, dict):
        return None
    answer, follow_ups = data.get("answer"), data.get("follow_ups")
    if not isinstance(answer, str) or not isinstance(follow_ups, list):
        return None
    if not all(isinstance(f, str) for f in follow_ups):
        return None
    return Step(answer.strip(), follow_ups)


def _question(question: str) -> str:
    return f"<question>\n{question[:MAX_QUERY_CHARS]}\n</question>"


def primer_messages(question: str, reports: list[Report]) -> list[dict[str, str]]:
    body = "\n\n".join(f"{r.title}\n{r.summary}\n" + "\n".join(r.findings) for r in reports)
    user = f"{_question(question)}\n<reports>\n{body}\n</reports>"
    return [{"role": "system", "content": _PRIMER_SYSTEM}, {"role": "user", "content": user}]


def _context_text(rows: list[Row]) -> str:
    return "\n\n".join(r.text for r in rows)[:CONTEXT_SECTION_CHARS]


def step_messages(question: str, follow_up: str, local_context: list[Row]) -> list[dict[str, str]]:
    user = (
        f"{_question(question)}\n<follow_up>\n{follow_up[:MAX_QUERY_CHARS]}\n</follow_up>\n"
        f"<context>\n{_context_text(local_context)}\n</context>"
    )
    return [{"role": "system", "content": _STEP_SYSTEM}, {"role": "user", "content": user}]


async def _step(llm, messages: list[dict[str, str]]) -> tuple[Step | None, Usage]:
    return await ask(llm, messages, schema=STEP_SCHEMA, max_tokens=STEP_MAX_TOKENS, parse=_parse)


async def retrieve(
    question: str,
    collection: str,
    deps: Deps,
    llm,
    *,
    k: int = 5,
    deadline_ms: int = 4000,
    root: Path = GRAPH_ROOT,
) -> Retrieval:
    start = time.perf_counter()
    model = llm.model
    index = load_communities(collection, model, root)
    qvec = await embed_query(deps, question)
    hits = await search_items(deps, sibling(collection, "communities"), qvec, PRIMER_REPORTS)
    reports = [index.reports[h.doc_id] for h in hits if h.doc_id in index.reports]
    primer, usage = (None, Usage())
    if reports:
        primer, usage = await _step(llm, primer_messages(question, reports))
    first = merge_queries(question, primer.follow_ups, FOLLOW_UPS + 1)[1:] if primer else []
    if not first:
        return Retrieval(await dense_fallback(question, collection, deps, k, deadline_ms), usage)

    async def local(q: str) -> Retrieval:
        return await retrieve_local(
            q, collection, deps, model=model, k=k, deadline_ms=deadline_ms, root=root
        )

    locals_ = await gather_all([local(q) for q in first])
    answers: dict[str, str] = {}
    error = None
    second: list[str] = []
    if DEPTH >= 2:
        steps = await gather_all(
            [
                _step(llm, step_messages(question, q, got.context))
                for q, got in zip(first, locals_, strict=True)
            ]
        )
        pooled: list[str] = []
        for q, (step, used) in zip(first, steps, strict=True):
            usage += used
            if step is None:
                error = FALLBACK  # the follow-up keeps its local rows
                continue
            answers[q] = step.answer
            pooled += step.follow_ups
        seen = merge_queries(question, first + pooled, 1 + len(first) + FOLLOW_UPS)
        second = seen[1 + len(first) :]
        locals_ += await gather_all([local(q) for q in second])
    rows = merge_max([got.result.rows for got in locals_], k)
    context = [context_row("primer", primer.answer)]
    for i, (q, got) in enumerate(zip(first + second, locals_, strict=True), start=1):
        text = "\n".join(
            part for part in (q, answers.get(q, ""), _context_text(got.context)) if part
        )
        context.append(context_row(f"follow-up {i}", text))
    elapsed = round((time.perf_counter() - start) * 1000)
    return Retrieval(
        SpecResult(status="ok", rows=rows, elapsed_ms=elapsed, error=error), usage, context
    )


async def search(
    question: str,
    collection: str,
    deps: Deps,
    llm,
    *,
    k: int = 5,
    deadline_ms: int = 4000,
    root: Path = GRAPH_ROOT,
) -> tuple[SpecResult, Usage]:
    got = await retrieve(question, collection, deps, llm, k=k, deadline_ms=deadline_ms, root=root)
    return got.result, got.usage


def estimate_query(question: str) -> int:
    report = Report("", "x" * (REPORT_MAX_TOKENS * 3), [], 0.0)
    primer = prompt_tokens(primer_messages(question, [report] * PRIMER_REPORTS), STEP_MAX_TOKENS)
    context = [Row(id="x", doc_id="x", text="x" * CONTEXT_SECTION_CHARS, score=0.0)]
    step = prompt_tokens(step_messages(question, question, context), STEP_MAX_TOKENS)
    return primer + FOLLOW_UPS * step
