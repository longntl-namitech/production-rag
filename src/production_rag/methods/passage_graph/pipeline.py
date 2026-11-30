"""Dense seeds, then their neighbours in a passage graph, then rerank the union."""

import time
from functools import lru_cache
from pathlib import Path

from production_rag.core.chunking import chunk_documents
from production_rag.core.deps import Deps
from production_rag.core.graph.base import (
    CHUNK_CHARS,
    GRAPH_ROOT,
    Retrieval,
    graph_key,
    read_json,
    write_json_atomic,
)
from production_rag.core.graph.vectors import (
    chunk_rows,
    dense_fallback,
    embed_query,
    load_chunk_vectors,
)
from production_rag.core.indexing import index_chunks
from production_rag.core.models import SpecResult
from production_rag.core.pipeline.deadline import Deadline
from production_rag.core.pipeline.rerank_stage import apply_rerank
from production_rag.core.registry import MethodConfig
from production_rag.methods.passage_graph.graph import GRAPH_VERSION, passage_edges

VARIANTS: dict[str, MethodConfig] = {}

DEFAULT: str | None = None

SEEDS = 20


def passage_path(collection: str, root: Path = GRAPH_ROOT) -> Path:
    return root / graph_key(collection, "no-llm", GRAPH_VERSION) / "passage_graph.json"


async def index(
    deps: Deps,
    collection: str,
    docs: dict[str, tuple[str | None, str]],
    *,
    root: Path = GRAPH_ROOT,
) -> int:
    """Index the recursive-800 chunks and save the passage graph; returns the edge count."""
    chunks = chunk_documents(docs, CHUNK_CHARS, strategy="recursive")
    await index_chunks(deps, collection, chunks)
    path = passage_path(collection, root)
    saved = read_json(path)
    if saved is not None:
        return len(saved["edges"])
    points = await load_chunk_vectors(deps, collection)
    edges = passage_edges([r for r, _ in points], [v for _, v in points])
    write_json_atomic(path, {"edges": edges})
    return len(edges)


@lru_cache(maxsize=8)
def _neighbours(path: Path, mtime: int) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for a, b, _ in read_json(path)["edges"]:
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


def load_neighbours(collection: str, root: Path = GRAPH_ROOT) -> dict[str, set[str]]:
    path = passage_path(collection, root)
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        raise FileNotFoundError(
            f"no passage graph for {collection!r}; run the index step first"
        ) from None
    return _neighbours(path, mtime)


async def search(
    query: str,
    collection: str,
    deps: Deps,
    *,
    k: int = 10,
    deadline_ms: int = 4000,
    root: Path = GRAPH_ROOT,
) -> SpecResult:
    start = time.perf_counter()
    deadline = Deadline(deadline_ms)
    graph = load_neighbours(collection, root)
    vector = await embed_query(deps, query)
    seeds = await deps.store.search(
        collection, {"query": vector, "using": "dense"}, min(k, SEEDS), None
    )
    ids = [r.id for r in seeds]
    added = [n for r in seeds for n in sorted(graph.get(r.id, ())) if n not in ids]
    if not added:
        return await dense_fallback(query, collection, deps, k, deadline_ms)
    scored = await chunk_rows(deps, collection, vector, list(dict.fromkeys(ids + added)))
    pool = sorted(scored.values(), key=lambda r: r.score, reverse=True)
    pool = pool[: deps.settings.rerank_pool_max]
    rows, status, rerank_ms = await apply_rerank(
        deps.reranker, query, pool, deadline, deps.settings.rerank_min_budget_ms
    )
    return SpecResult(
        status="ok",
        rows=rows[:k],
        elapsed_ms=round((time.perf_counter() - start) * 1000),
        rerank=status,
        rerank_ms=rerank_ms,
    )


async def retrieve(
    query: str,
    collection: str,
    deps: Deps,
    *,
    k: int = 10,
    deadline_ms: int = 4000,
    root: Path = GRAPH_ROOT,
) -> Retrieval:
    return Retrieval(await search(query, collection, deps, k=k, deadline_ms=deadline_ms, root=root))
