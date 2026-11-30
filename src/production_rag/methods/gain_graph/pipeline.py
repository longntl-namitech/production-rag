"""Filtered seed chunks, then one diffusion step over a geometric gain graph."""

import time
from functools import lru_cache
from pathlib import Path

from production_rag.core.chunking import chunk_documents
from production_rag.core.deps import Deps
from production_rag.core.graph.base import (
    CHUNK_CHARS,
    FALLBACK,
    GRAPH_ROOT,
    Retrieval,
    graph_key,
    prompt_tokens,
    read_json,
    write_json_atomic,
)
from production_rag.core.graph.vectors import chunk_rows, embed_query, load_chunk_vectors
from production_rag.core.indexing import index_chunks
from production_rag.core.llm import Usage
from production_rag.core.models import Row, SpecResult
from production_rag.core.pipeline.deadline import Deadline
from production_rag.core.pipeline.rerank_stage import apply_rerank
from production_rag.core.registry import MethodConfig
from production_rag.methods.gain_graph import graph as gg
from production_rag.methods.llm_rerank.rerank import MAX_TOKENS, rerank_checked, rerank_messages

VARIANTS: dict[str, MethodConfig] = {}

DEFAULT: str | None = None

MODES = ("gain_graph", "gain_graph_llm")
SEEDS = 2
CANDIDATES = 10


def gain_path(collection: str, root: Path = GRAPH_ROOT) -> Path:
    # the edge parameters are part of the key, so changing one never reuses an old graph
    version = f"{gg.GRAPH_VERSION}-{gg.K}-{gg.WINDOW_LOW}-{gg.WINDOW_HIGH}-{gg.BETA}"
    return root / graph_key(collection, "no-llm", version) / "gain_graph.json"


async def index(
    deps: Deps,
    collection: str,
    docs: dict[str, tuple[str | None, str]],
    *,
    root: Path = GRAPH_ROOT,
) -> int:
    """Index the recursive-800 chunks and save the gain graph; returns the edge count."""
    chunks = chunk_documents(docs, CHUNK_CHARS, strategy="recursive")
    await index_chunks(deps, collection, chunks)
    path = gain_path(collection, root)
    saved = read_json(path)
    if saved is not None:
        return len(saved["edges"])
    points = await load_chunk_vectors(deps, collection)
    edges = gg.gain_edges(
        [r.id for r, _ in points],
        [v for _, v in points],
        k=gg.K,
        low=gg.WINDOW_LOW,
        high=gg.WINDOW_HIGH,
        beta=gg.BETA,
    )
    write_json_atomic(path, {"edges": edges})
    return len(edges)


@lru_cache(maxsize=8)
def _edges(path: Path, mtime: int) -> list[tuple[str, str, float]]:
    return [(a, b, w) for a, b, w in read_json(path)["edges"]]


def load_edges(collection: str, root: Path = GRAPH_ROOT) -> list[tuple[str, str, float]]:
    path = gain_path(collection, root)
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        raise FileNotFoundError(
            f"no gain graph for {collection!r}; run the index step first"
        ) from None
    return _edges(path, mtime)


async def _filter(
    variant: str, question: str, rows: list[Row], deps: Deps, llm, deadline: Deadline
) -> tuple[list[Row], Usage, str | None]:
    if variant == "gain_graph":
        rows, _, _ = await apply_rerank(
            deps.reranker, question, rows, deadline, deps.settings.rerank_min_budget_ms
        )
        return rows, Usage(), None
    rows, usage, usable = await rerank_checked(llm, question, rows)
    return rows, usage, None if usable else FALLBACK


async def retrieve(
    question: str,
    collection: str,
    deps: Deps,
    llm=None,
    *,
    variant: str = "gain_graph",
    k: int = 10,
    deadline_ms: int = 4000,
    root: Path = GRAPH_ROOT,
) -> Retrieval:
    """`llm` is needed only by `gain_graph_llm`."""
    if variant not in MODES:
        raise KeyError(f"unknown variant {variant!r}, known: {', '.join(MODES)}")
    if variant == "gain_graph_llm" and llm is None:
        raise ValueError("gain_graph_llm needs an LLM for the seed filter")
    start = time.perf_counter()
    deadline = Deadline(deadline_ms)
    edges = load_edges(collection, root)
    vector = await embed_query(deps, question)
    hits = await deps.store.search(
        collection, {"query": vector, "using": "dense"}, max(CANDIDATES, k), None
    )
    filtered, usage, error = await _filter(variant, question, hits, deps, llm, deadline)
    seeds = filtered[:SEEDS]
    scores = gg.diffuse(edges, [r.id for r in seeds])
    order = sorted(scores, key=lambda n: (-scores[n], n))[: max(k - len(seeds), 0)]
    fetched = await chunk_rows(deps, collection, vector, order)
    diffused = [fetched[n].model_copy(update={"score": scores[n]}) for n in order if n in fetched]
    if not diffused:
        error = FALLBACK
    rows: dict[str, Row] = {}
    for row in seeds + diffused + filtered[SEEDS:]:
        rows.setdefault(row.id, row)  # first wins: a diffused row keeps its diffusion score
    elapsed = round((time.perf_counter() - start) * 1000)
    return Retrieval(
        SpecResult(status="ok", rows=list(rows.values())[:k], elapsed_ms=elapsed, error=error),
        usage,
    )


async def search(
    question: str,
    collection: str,
    deps: Deps,
    llm=None,
    *,
    variant: str = "gain_graph",
    k: int = 10,
    deadline_ms: int = 4000,
    root: Path = GRAPH_ROOT,
) -> SpecResult:
    got = await retrieve(
        question, collection, deps, llm, variant=variant, k=k, deadline_ms=deadline_ms, root=root
    )
    return got.result


def estimate_query(question: str) -> int:
    """Upper bound of LLM tokens for the `gain_graph_llm` seed filter."""
    rows = [
        Row(id=str(i), doc_id=str(i), text="x" * CHUNK_CHARS, score=0.0) for i in range(CANDIDATES)
    ]
    return prompt_tokens(rerank_messages(question, rows), MAX_TOKENS)
