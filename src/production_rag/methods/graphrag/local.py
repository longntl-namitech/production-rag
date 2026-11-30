"""GraphRAG local search: matched entities fan out to relations, reports and chunks (no LLM)."""

import time
from pathlib import Path

from production_rag.core.deps import Deps
from production_rag.core.graph.base import (
    GRAPH_ROOT,
    Retrieval,
    context_row,
    cut_lines,
    sibling,
)
from production_rag.core.graph.build import load_index_e
from production_rag.core.graph.communities import load_communities
from production_rag.core.graph.vectors import (
    chunk_rows,
    dense_fallback,
    embed_query,
    ranked,
    search_items,
)
from production_rag.core.models import SpecResult

LOCAL_ENTITIES = 10
LOCAL_RELATIONS = 20
LOCAL_REPORTS = 3
CONTEXT_SECTION_CHARS = 4000


def _section(label: str, lines: list[str]):
    return context_row(label, "\n".join(cut_lines(lines, CONTEXT_SECTION_CHARS)))


async def retrieve_local(
    question: str,
    collection: str,
    deps: Deps,
    *,
    model: str,
    k: int,
    deadline_ms: int = 4000,
    root: Path = GRAPH_ROOT,
) -> Retrieval:
    start = time.perf_counter()
    graph = load_index_e(collection, model, root)
    index = load_communities(collection, model, root)
    qvec = await embed_query(deps, question)
    hits = await search_items(deps, sibling(collection, "entities"), qvec, LOCAL_ENTITIES)
    matched = [h.doc_id for h in hits if h.doc_id in graph]
    rank = {n: i for i, n in enumerate(matched)}
    votes: dict[str, int] = {}
    best: dict[str, int] = {}
    for n in matched:
        for cid in graph.nodes[n]["chunk_ids"]:
            votes[cid] = votes.get(cid, 0) + 1
            best[cid] = min(best.get(cid, rank[n]), rank[n])
    scores = {cid: votes[cid] + 1 / (1 + best[cid]) for cid in votes}
    order = sorted(scores, key=lambda c: (-scores[c], c))[:k]
    if not order:
        return Retrieval(await dense_fallback(question, collection, deps, k, deadline_ms))
    rows = ranked(await chunk_rows(deps, collection, qvec, order), order, scores)

    edges = {tuple(sorted(e)) for n in matched for e in graph.edges(n)}
    edges = sorted(edges, key=lambda e: (-graph.edges[e]["weight"], e))[:LOCAL_RELATIONS]
    deepest: dict[str, str] = {}
    for c in sorted(index.communities.values(), key=lambda c: c.level):
        for n in c.entities:
            deepest[n] = c.id
    counts: dict[str, int] = {}
    for n in matched:
        if n in deepest:
            counts[deepest[n]] = counts.get(deepest[n], 0) + 1
    reports = sorted(counts, key=lambda c: (-counts[c], -index.reports[c].rating, c))
    context = [
        _section(
            "entities",
            [f"{graph.nodes[n]['name']}: {graph.nodes[n]['description']}" for n in matched],
        ),
        _section(
            "relations",
            [
                f"{graph.edges[e]['head']} - {graph.edges[e]['tail']}: "
                f"{graph.edges[e]['description']}"
                for e in edges
            ],
        ),
        _section(
            "reports",
            [
                f"{index.reports[c].title}: {index.reports[c].summary}"
                for c in reports[:LOCAL_REPORTS]
            ],
        ),
        *rows,
    ]
    elapsed = round((time.perf_counter() - start) * 1000)
    return Retrieval(SpecResult(status="ok", rows=rows, elapsed_ms=elapsed), context=context)
