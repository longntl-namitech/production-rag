"""Cluster and summarize chunks into a tree, then search every level at once."""

import time
from pathlib import Path

from production_rag.core.cache import DiskCache
from production_rag.core.chunking import chunk_documents
from production_rag.core.deps import Deps
from production_rag.core.graph.base import (
    CHUNK_CHARS,
    GRAPH_ROOT,
    Retrieval,
    context_row,
    default_model,
    sibling,
)
from production_rag.core.graph.vectors import chunk_rows, dense_fallback, embed_query, search_items
from production_rag.core.indexing import index_chunks
from production_rag.core.llm import Usage
from production_rag.core.models import Row, SpecResult
from production_rag.core.registry import MethodConfig
from production_rag.methods.raptor.tree import build_tree, load_tree

VARIANTS: dict[str, MethodConfig] = {}

DEFAULT: str | None = None


async def index(
    deps: Deps,
    llm,
    cache: DiskCache,
    collection: str,
    docs: dict[str, tuple[str | None, str]],
    *,
    root: Path = GRAPH_ROOT,
) -> Usage:
    await index_chunks(deps, collection, chunk_documents(docs, CHUNK_CHARS, strategy="recursive"))
    _, usage = await build_tree(deps, llm, cache, collection, root=root)
    return usage


async def retrieve(
    query: str,
    collection: str,
    deps: Deps,
    *,
    model: str | None = None,
    k: int = 10,
    deadline_ms: int = 4000,
    root: Path = GRAPH_ROOT,
) -> Retrieval:
    """Hits keep their order; a summary's chunks fill its slot, in their own dense order."""
    start = time.perf_counter()
    model = model or default_model()
    nodes = load_tree(collection, model, root)
    if nodes is None:
        raise FileNotFoundError(
            f"no RAPTOR tree for {collection!r} with model {model!r}; run the index step first"
        )
    vector = await embed_query(deps, query)
    found = await search_items(deps, sibling(collection, "raptor"), vector, k)
    hits = [nodes[h.doc_id] for h in found if h.doc_id in nodes]
    if not hits:
        return Retrieval(await dense_fallback(query, collection, deps, k, deadline_ms))
    rows = await chunk_rows(
        deps, collection, vector, sorted({c for n in hits for c in n.chunk_ids})
    )
    order: list[str] = []
    for node in hits:
        own = sorted((c for c in node.chunk_ids if c in rows), key=lambda c: -rows[c].score)
        order.extend(c for c in own if c not in order)
    order = order[:k]
    ranked = [rows[c].model_copy(update={"score": float(k - i)}) for i, c in enumerate(order)]
    context: list[Row] = [
        rows[n.key] if n.level == 0 else context_row(f"summary {n.key}", n.text)
        for n in hits
        if n.level > 0 or n.key in rows
    ]
    elapsed = round((time.perf_counter() - start) * 1000)
    result = SpecResult(status="ok", rows=ranked, elapsed_ms=elapsed)
    return Retrieval(result, Usage(), context[:k])


async def search(
    query: str,
    collection: str,
    deps: Deps,
    *,
    model: str | None = None,
    k: int = 10,
    deadline_ms: int = 4000,
    root: Path = GRAPH_ROOT,
) -> SpecResult:
    got = await retrieve(
        query, collection, deps, model=model, k=k, deadline_ms=deadline_ms, root=root
    )
    return got.result
