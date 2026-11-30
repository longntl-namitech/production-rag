"""Facts matched to the query seed Personalized PageRank over entities and passages."""

import time
from pathlib import Path

from production_rag.core.cache import DiskCache
from production_rag.core.deps import Deps
from production_rag.core.graph.base import (
    FALLBACK,
    GRAPH_ROOT,
    Retrieval,
    default_model,
    graph_dir,
    prompt_tokens,
    sibling,
)
from production_rag.core.graph.build import ensure_index_e, load_graph, save_graph
from production_rag.core.graph.ppr import personalized_pagerank
from production_rag.core.graph.vectors import (
    chunk_rows,
    dense_fallback,
    embed_query,
    index_items,
    ranked,
    search_items,
)
from production_rag.core.llm import Usage
from production_rag.core.models import SpecResult
from production_rag.core.registry import MethodConfig
from production_rag.methods.hipporag.facts import (
    FACT_CANDIDATES,
    FILTER_MAX_TOKENS,
    PASSAGE_NODE_WEIGHT,
    fact_text,
    filter_facts,
    filter_messages,
    hippo_graph,
    passage_node,
)

VARIANTS: dict[str, MethodConfig] = {}

DEFAULT: str | None = None

MODES = ("hipporag", "hipporag_nofilter")
DENSE_PASSAGES = 100
_EMBED_BATCH = 256


def hippo_path(collection: str, model: str, root: Path = GRAPH_ROOT) -> Path:
    return graph_dir(collection, model, root) / "hipporag.json"


async def index(
    deps: Deps,
    llm,
    cache: DiskCache,
    collection: str,
    docs: dict[str, tuple[str | None, str]],
    *,
    root: Path = GRAPH_ROOT,
) -> Usage:
    """Index E, the `__facts` collection, then `hipporag.json` with synonym edges (last)."""
    built = await ensure_index_e(deps, llm, cache, collection, docs, root=root)
    graph = built.graph
    facts = [(f"{min(u, v)}\x1f{max(u, v)}", fact_text(graph, u, v)) for u, v in graph.edges]
    await index_items(deps, sibling(collection, "facts"), facts)
    path = hippo_path(collection, llm.model, root)
    if load_graph(path) is None:
        names = list(graph.nodes)
        vectors: list[list[float]] = []
        for start in range(0, len(names), _EMBED_BATCH):
            batch = names[start : start + _EMBED_BATCH]
            vectors += await deps.embedder.embed_documents([graph.nodes[n]["name"] for n in batch])
        hippo = hippo_graph(graph, dict(zip(names, vectors, strict=True)))
        save_graph(path, hippo, {"model": llm.model})
    return built.usage


async def retrieve(
    question: str,
    collection: str,
    deps: Deps,
    llm,
    *,
    variant: str = "hipporag",
    k: int = 5,
    deadline_ms: int = 4000,
    model: str | None = None,
    root: Path = GRAPH_ROOT,
) -> Retrieval:
    """`llm` may be None for `hipporag_nofilter`."""
    if variant not in MODES:
        raise KeyError(f"unknown variant {variant!r}, known: {', '.join(MODES)}")
    start = time.perf_counter()
    model = model or (llm.model if llm else default_model())
    graph = load_graph(hippo_path(collection, model, root))
    if graph is None:
        raise FileNotFoundError(
            f"no HippoRAG graph for {collection!r} with model {model!r}; run the index step first"
        )
    qvec = await embed_query(deps, question)
    hits = await search_items(deps, sibling(collection, "facts"), qvec, FACT_CANDIDATES)
    facts = []
    for hit in hits:
        u, _, v = hit.doc_id.partition("\x1f")
        if graph.has_edge(u, v):
            facts.append((hit, u, v))
    usage, error = Usage(), None
    if variant == "hipporag" and facts:
        keep, usage = await filter_facts(
            llm, question, [fact_text(graph, u, v) for _, u, v in facts]
        )
        if keep is None:
            error = FALLBACK  # unusable filter reply: keep every candidate fact
        else:
            facts = [facts[i] for i in keep]
    if not facts:
        return Retrieval(await dense_fallback(question, collection, deps, k, deadline_ms), usage)
    seen: dict[str, list[float]] = {}
    for hit, u, v in facts:
        seen.setdefault(u, []).append(hit.score)
        seen.setdefault(v, []).append(hit.score)
    seeds = {n: sum(s) / len(s) for n, s in seen.items()}
    passages = await deps.store.search(
        collection, {"query": qvec, "using": "dense"}, max(k, DENSE_PASSAGES), None
    )
    for row in passages:
        seeds[passage_node(row.id)] = row.score * PASSAGE_NODE_WEIGHT
    scores = personalized_pagerank(graph, seeds)
    found = {
        graph.nodes[n]["chunk_id"]: s
        for n, s in scores.items()
        if graph.nodes[n].get("kind") == "passage" and s > 0
    }
    order = sorted(found, key=lambda c: (-found[c], c))[:k]
    if not order:
        return Retrieval(await dense_fallback(question, collection, deps, k, deadline_ms), usage)
    rows = ranked(await chunk_rows(deps, collection, qvec, order), order, found)
    elapsed = round((time.perf_counter() - start) * 1000)
    return Retrieval(SpecResult(status="ok", rows=rows, elapsed_ms=elapsed, error=error), usage)


async def search(
    question: str,
    collection: str,
    deps: Deps,
    llm,
    *,
    variant: str = "hipporag",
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


def estimate_query(question: str) -> int:
    facts = ["x" * 180] * FACT_CANDIDATES  # about 60 tokens per fact
    return prompt_tokens(filter_messages(question, facts), FILTER_MAX_TOKENS)
