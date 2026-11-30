"""Keywords matched to entities, then flow-pruned paths between them as the context."""

import time
from itertools import pairwise
from pathlib import Path

from production_rag.core.cache import DiskCache
from production_rag.core.deps import Deps
from production_rag.core.graph.base import GRAPH_ROOT, Retrieval, context_row, sibling
from production_rag.core.graph.build import ensure_index_e, load_index_e
from production_rag.core.graph.vectors import (
    chunk_rows,
    dense_fallback,
    ensure_entity_vectors,
    ranked,
    search_items,
)
from production_rag.core.llm import Usage
from production_rag.core.models import SpecResult
from production_rag.core.registry import MethodConfig
from production_rag.methods.lightrag.keywords import extract_keywords
from production_rag.methods.lightrag.pipeline import estimate_query
from production_rag.methods.pathrag.paths import TOP_PATHS, path_text, top_paths

__all__ = ["DEFAULT", "VARIANTS", "estimate_query", "index", "retrieve", "search"]

VARIANTS: dict[str, MethodConfig] = {}

DEFAULT: str | None = None

TOP_NODES = 10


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
    return built.usage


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
    """Context: one row per kept path, lowest score first so the best path sits last."""
    start = time.perf_counter()
    graph = load_index_e(collection, llm.model, root)
    keywords, usage = await extract_keywords(llm, question)
    if keywords is None:
        return Retrieval(await dense_fallback(question, collection, deps, k, deadline_ms), usage)
    qvec, kvec = await deps.embedder.embed_queries(
        [question, " ".join(keywords.low_level + keywords.high_level)]
    )
    hits = await search_items(deps, sibling(collection, "entities"), kvec, TOP_NODES)
    matched = [h.doc_id for h in hits if h.doc_id in graph]
    paths = top_paths(graph, matched) if len(matched) >= 2 else []
    if not paths:
        return Retrieval(await dense_fallback(question, collection, deps, k, deadline_ms), usage)
    scores: dict[str, float] = {}
    for rank, path in enumerate(paths):
        items = [graph.nodes[n] for n in path.nodes]
        items += [graph.edges[u, v] for u, v in pairwise(path.nodes)]
        for data in items:
            for cid in data["chunk_ids"]:
                scores.setdefault(cid, float(TOP_PATHS - rank))
    order = list(scores)[:k]
    rows = ranked(await chunk_rows(deps, collection, qvec, order), order, scores)
    context = [
        context_row(f"path {rank}", path_text(graph, path))
        for rank, path in reversed(list(enumerate(paths, start=1)))
    ]
    elapsed = round((time.perf_counter() - start) * 1000)
    return Retrieval(SpecResult(status="ok", rows=rows, elapsed_ms=elapsed), usage, context)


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
