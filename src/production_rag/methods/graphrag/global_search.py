"""GraphRAG global search: dynamic community selection, then map-reduce over the reports."""

import time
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
)
from production_rag.core.graph.build import load_index_e
from production_rag.core.graph.communities import (
    REPORT_INPUT_CHARS,
    CommunityIndex,
    Report,
    children,
    load_communities,
)
from production_rag.core.graph.vectors import chunk_rows, dense_fallback, embed_query
from production_rag.core.llm import Usage
from production_rag.core.models import SpecResult
from production_rag.core.query_llm import MAX_QUERY_CHARS, ask

RATING_THRESHOLD = 5
MAX_RATING_CALLS = 100
MAX_MAP_REPORTS = 20
REDUCE_POINTS = 20
RATE_MAX_TOKENS = 50
MAP_MAX_TOKENS = 500


def _schema(name: str, properties: dict) -> dict:
    return {
        "name": name,
        "strict": True,
        "schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


RATE_SCHEMA = _schema("relevance", {"rating": {"type": "integer"}})
MAP_SCHEMA = _schema(
    "points",
    {
        "points": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"description": {"type": "string"}, "score": {"type": "integer"}},
                "required": ["description", "score"],
                "additionalProperties": False,
            },
        }
    },
)

_RATE_SYSTEM = """Rate how relevant the community report is to the question, from 0 (unrelated)
to 10 (answers it directly). Reply with JSON only, matching the schema."""

_MAP_SYSTEM = """Answer the question from the community report only.
Give the key points of a partial answer, each with a "score" from 0 to 100 for how much it
helps answer the question. Give no points if the report does not help.
Write in the language of the question. Reply with JSON only, matching the schema."""


def _question(question: str) -> str:
    return f"<question>\n{question[:MAX_QUERY_CHARS]}\n</question>"


def rate_messages(question: str, report: Report) -> list[dict[str, str]]:
    user = f"{_question(question)}\n<report>\n{report.title}\n{report.summary}\n</report>"
    return [{"role": "system", "content": _RATE_SYSTEM}, {"role": "user", "content": user}]


def map_messages(question: str, report: Report) -> list[dict[str, str]]:
    findings = "\n".join(f"- {f}" for f in report.findings)
    body = f"{report.title}\n{report.summary}\n{findings}"[:REPORT_INPUT_CHARS]
    user = f"{_question(question)}\n<report>\n{body}\n</report>"
    return [{"role": "system", "content": _MAP_SYSTEM}, {"role": "user", "content": user}]


def _parse_rating(data: Any) -> int | None:
    rating = data.get("rating") if isinstance(data, dict) else None
    return max(0, min(10, rating)) if type(rating) is int else None


def _parse_points(data: Any) -> list[tuple[str, int]] | None:
    points = data.get("points") if isinstance(data, dict) else None
    if not isinstance(points, list):
        return None
    out = []
    for p in points:
        if (
            not isinstance(p, dict)
            or not isinstance(p.get("description"), str)
            or type(p.get("score")) is not int
        ):
            return None
        if p["description"].strip():
            out.append((p["description"].strip(), max(0, min(100, p["score"]))))
    return out


async def select_communities(
    llm, question: str, index: CommunityIndex
) -> tuple[dict[str, int], Usage]:
    """Rate the top level; descend only into children of reports rated at the threshold or up."""
    kept: dict[str, int] = {}
    usage, calls = Usage(), 0
    level = children(index, None)
    while level and calls < MAX_RATING_CALLS:
        level = level[: MAX_RATING_CALLS - calls]
        rated = await gather_all(
            [
                ask(
                    llm,
                    rate_messages(question, index.reports[c.id]),
                    schema=RATE_SCHEMA,
                    max_tokens=RATE_MAX_TOKENS,
                    parse=_parse_rating,
                )
                for c in level
            ]
        )
        calls += len(level)
        nxt = []
        for c, (rating, used) in zip(level, rated, strict=True):
            usage += used
            if rating is not None and rating >= RATING_THRESHOLD:  # unusable = not relevant
                kept[c.id] = rating
                nxt += children(index, c.id)
        level = nxt
    return kept, usage


async def map_reduce(
    llm, question: str, index: CommunityIndex, kept: dict[str, int]
) -> tuple[list[str], Usage]:
    """Map: points from each of the most relevant reports. Reduce: the top points by score."""
    top = sorted(kept, key=lambda c: (-kept[c], -index.reports[c].rating, c))[:MAX_MAP_REPORTS]
    mapped = await gather_all(
        [
            ask(
                llm,
                map_messages(question, index.reports[c]),
                schema=MAP_SCHEMA,
                max_tokens=MAP_MAX_TOKENS,
                parse=_parse_points,
            )
            for c in top
        ]
    )
    usage, points = Usage(), []
    for got, used in mapped:
        usage += used
        points += got or []
    points.sort(key=lambda p: -p[1])
    return [d for d, _ in points[:REDUCE_POINTS]], usage


async def retrieve_global(
    question: str,
    collection: str,
    deps: Deps,
    llm,
    *,
    model: str,
    k: int,
    deadline_ms: int = 4000,
    root: Path = GRAPH_ROOT,
) -> Retrieval:
    """Chunks behind the kept communities; the context is the reduced answer points."""
    start = time.perf_counter()
    graph = load_index_e(collection, model, root)
    index = load_communities(collection, model, root)
    kept, usage = await select_communities(llm, question, index)
    if not kept:
        return Retrieval(await dense_fallback(question, collection, deps, k, deadline_ms), usage)
    points, used = await map_reduce(llm, question, index, kept)
    usage += used
    order: dict[str, None] = {}  # ordered set of chunk ids
    for c in sorted(kept, key=lambda c: (-kept[c], -index.reports[c].rating, c)):
        entities = sorted(index.communities[c].entities, key=lambda n: (-graph.degree(n), n))
        for n in entities:
            order.update(dict.fromkeys(graph.nodes[n]["chunk_ids"]))
    top = list(order)[:k]
    rows_by_id = await chunk_rows(deps, collection, await embed_query(deps, question), top)
    rows = [
        rows_by_id[c].model_copy(update={"score": float(k - i)})
        for i, c in enumerate(top)
        if c in rows_by_id
    ]
    context = [context_row(f"point {i}", p) for i, p in enumerate(points, start=1)]
    elapsed = round((time.perf_counter() - start) * 1000)
    result = SpecResult(
        status="ok", rows=rows, elapsed_ms=elapsed, error=None if points else FALLBACK
    )
    return Retrieval(result, usage, context)


def estimate_query_global(question: str) -> int:
    report = Report("x" * 30, "x" * 1170, [], 0.0)  # about 400 tokens
    rate = prompt_tokens(rate_messages(question, report), RATE_MAX_TOKENS)
    big = Report("", "x" * REPORT_INPUT_CHARS, [], 0.0)
    mapped = prompt_tokens(map_messages(question, big), MAP_MAX_TOKENS)
    return MAX_RATING_CALLS * rate + MAX_MAP_REPORTS * mapped
