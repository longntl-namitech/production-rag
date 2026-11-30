"""Microsoft GraphRAG: local search over entities, global search over community reports."""

from pathlib import Path

from production_rag.core.cache import DiskCache
from production_rag.core.deps import Deps
from production_rag.core.graph.base import GRAPH_ROOT, Retrieval, default_model
from production_rag.core.graph.build import ensure_index_e
from production_rag.core.graph.communities import ensure_communities
from production_rag.core.graph.vectors import ensure_entity_vectors
from production_rag.core.llm import Usage
from production_rag.core.models import SpecResult
from production_rag.core.registry import MethodConfig
from production_rag.methods.graphrag.global_search import estimate_query_global, retrieve_global
from production_rag.methods.graphrag.local import retrieve_local

__all__ = ["DEFAULT", "MODES", "VARIANTS", "estimate_query_global", "index", "retrieve", "search"]

VARIANTS: dict[str, MethodConfig] = {}

DEFAULT: str | None = None

MODES = ("graphrag_local", "graphrag_global")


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
    communities = await ensure_communities(deps, llm, cache, collection, built.graph, root=root)
    return built.usage + communities.usage


async def retrieve(
    question: str,
    collection: str,
    deps: Deps,
    llm,
    *,
    variant: str = "graphrag_local",
    k: int = 5,
    deadline_ms: int = 4000,
    model: str | None = None,
    root: Path = GRAPH_ROOT,
) -> Retrieval:
    """`llm` may be None for `graphrag_local`."""
    if variant not in MODES:
        raise KeyError(f"unknown variant {variant!r}, known: {', '.join(MODES)}")
    model = model or (llm.model if llm else default_model())
    if variant == "graphrag_local":
        return await retrieve_local(
            question, collection, deps, model=model, k=k, deadline_ms=deadline_ms, root=root
        )
    return await retrieve_global(
        question, collection, deps, llm, model=model, k=k, deadline_ms=deadline_ms, root=root
    )


async def search(
    question: str,
    collection: str,
    deps: Deps,
    llm,
    *,
    variant: str = "graphrag_local",
    k: int = 5,
    deadline_ms: int = 4000,
    model: str | None = None,
    root: Path = GRAPH_ROOT,
) -> tuple[SpecResult, Usage]:
    got = await retrieve(
        question,
        collection,
        deps,
        llm,
        variant=variant,
        k=k,
        deadline_ms=deadline_ms,
        model=model,
        root=root,
    )
    return got.result, got.usage
