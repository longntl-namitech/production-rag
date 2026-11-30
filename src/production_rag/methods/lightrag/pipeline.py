"""LLM keywords matched to graph entities and relations, then the chunks they point to."""

import time
from pathlib import Path

from production_rag.core.cache import DiskCache
from production_rag.core.deps import Deps
from production_rag.core.graph.base import (
    GRAPH_ROOT,
    Retrieval,
    context_row,
    cut_lines,
    prompt_tokens,
    sibling,
)
from production_rag.core.graph.build import ensure_index_e, load_index_e
from production_rag.core.graph.vectors import (
    chunk_rows,
    dense_fallback,
    ensure_entity_vectors,
    ensure_relation_vectors,
    ranked,
    search_items,
)
from production_rag.core.llm import Usage
from production_rag.core.models import Row, SpecResult
from production_rag.core.registry import MethodConfig
from production_rag.methods.lightrag.keywords import (
    KEYWORD_MAX_TOKENS,
    extract_keywords,
    keyword_messages,
)

VARIANTS: dict[str, MethodConfig] = {}

DEFAULT: str | None = None

MODES = ("lightrag_local", "lightrag_global", "lightrag_hybrid")
TOP_ENTITIES = 20
TOP_RELATIONS = 20
CONTEXT_SECTION_CHARS = 4000

Edge = tuple[str, str]


async def index(
    deps: Deps,
    llm,
    cache: DiskCache,
    collection: str,
    docs: dict[str, tuple[str | None, str]],
    *,
    root: Path = GRAPH_ROOT,
) -> Usage:
    built = await ensure_index_e(deps, llm, cache, collection, docs, root=root)
    await ensure_entity_vectors(deps, collection, built.graph)
    await ensure_relation_vectors(deps, collection, built.graph)
    return built.usage


def _edge(u: str, v: str) -> Edge:
    return (min(u, v), max(u, v))


def _keep_best(scores: dict, key, score: float) -> None:
    if score > scores.get(key, float("-inf")):
        scores[key] = score


def context_rows(graph, entities: list[str], edges: list[Edge], chunks: list[Row]) -> list[Row]:
    """The entity list, the relation list (each cut at the section size), then the chunks."""
    ent = [
        f"{graph.nodes[n]['name']} ({graph.nodes[n]['type']}): {graph.nodes[n]['description']}"
        for n in entities
    ]
    rel = [
        f"{graph.edges[e]['head']} - {graph.edges[e]['tail']}: {graph.edges[e]['description']}"
        for e in edges
    ]
    return [
        context_row("entities", "\n".join(cut_lines(ent, CONTEXT_SECTION_CHARS))),
        context_row("relations", "\n".join(cut_lines(rel, CONTEXT_SECTION_CHARS))),
        *chunks,
    ]


async def retrieve(
    question: str,
    collection: str,
    deps: Deps,
    llm,
    *,
    variant: str = "lightrag_hybrid",
    k: int = 5,
    deadline_ms: int = 4000,
    root: Path = GRAPH_ROOT,
) -> Retrieval:
    if variant not in MODES:
        raise KeyError(f"unknown variant {variant!r}, known: {', '.join(MODES)}")
    start = time.perf_counter()
    graph = load_index_e(collection, llm.model, root)
    keywords, usage = await extract_keywords(llm, question)
    low = keywords.low_level if keywords and variant != "lightrag_global" else []
    high = keywords.high_level if keywords and variant != "lightrag_local" else []
    entities: dict[str, float] = {}
    edges: dict[Edge, float] = {}
    queries = [question] + [" ".join(q) for q in (low, high) if q]
    vectors = await deps.embedder.embed_queries(queries)
    qvec = vectors.pop(0)
    if low:
        hits = await search_items(
            deps, sibling(collection, "entities"), vectors.pop(0), TOP_ENTITIES
        )
        for hit in hits:
            if hit.doc_id not in graph:
                continue
            _keep_best(entities, hit.doc_id, hit.score)
            for u, v in graph.edges(hit.doc_id):
                _keep_best(edges, _edge(u, v), hit.score)
    if high:
        hits = await search_items(
            deps, sibling(collection, "relations"), vectors.pop(0), TOP_RELATIONS
        )
        for hit in hits:
            u, _, v = hit.doc_id.partition("\x1f")
            if not graph.has_edge(u, v):
                continue
            _keep_best(edges, _edge(u, v), hit.score)
            _keep_best(entities, u, hit.score)
            _keep_best(entities, v, hit.score)
    votes: dict[str, int] = {}
    best: dict[str, float] = {}
    items = [(graph.nodes[n], s) for n, s in entities.items()]
    items += [(graph.edges[e], s) for e, s in edges.items()]
    for data, score in items:
        for cid in data["chunk_ids"]:
            votes[cid] = votes.get(cid, 0) + 1
            _keep_best(best, cid, score)
    scores = {cid: votes[cid] + best[cid] for cid in votes}
    order = sorted(scores, key=lambda c: (-scores[c], c))[:k]
    if not order:
        return Retrieval(await dense_fallback(question, collection, deps, k, deadline_ms), usage)
    rows = ranked(await chunk_rows(deps, collection, qvec, order), order, scores)
    by_score = sorted(entities, key=lambda n: -entities[n])
    edge_order = sorted(edges, key=lambda e: -edges[e])
    elapsed = round((time.perf_counter() - start) * 1000)
    result = SpecResult(status="ok", rows=rows, elapsed_ms=elapsed)
    return Retrieval(result, usage, context_rows(graph, by_score, edge_order, rows))


async def search(
    question: str,
    collection: str,
    deps: Deps,
    llm,
    *,
    variant: str = "lightrag_hybrid",
    k: int = 5,
    deadline_ms: int = 4000,
    root: Path = GRAPH_ROOT,
) -> tuple[SpecResult, Usage]:
    got = await retrieve(
        question, collection, deps, llm, variant=variant, k=k, deadline_ms=deadline_ms, root=root
    )
    return got.result, got.usage


def estimate_query(question: str) -> int:
    return prompt_tokens(keyword_messages(question), KEYWORD_MAX_TOKENS)
