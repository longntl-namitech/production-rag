"""RAPTOR tree: cluster the nodes of a level, summarize each cluster, repeat on the summaries."""

import asyncio
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from production_rag.core.cache import DiskCache
from production_rag.core.deps import Deps
from production_rag.core.graph.base import (
    GRAPH_ROOT,
    GraphIncomplete,
    graph_dir,
    read_json,
    require_extra,
    sibling,
    write_json_atomic,
)
from production_rag.core.graph.vectors import index_items, load_chunk_vectors
from production_rag.core.indexing import Chunk
from production_rag.core.llm import BudgetExceeded, Usage

if TYPE_CHECKING:
    import numpy as np

REDUCED_DIM = 10  # PCA replaces the paper's UMAP
MAX_CLUSTERS = 50
PROB_THRESHOLD = 0.1
MAX_LEVELS = 3
SEED = 13
SUMMARY_MAX_TOKENS = 300
SUMMARY_INPUT_CHARS = 12000
SUMMARY_PROMPT_VERSION = "s1"


@dataclass(frozen=True)
class Node:
    key: str  # level 0: the chunk id; summaries: f"s{level}-{n}"
    level: int
    text: str
    chunk_ids: list[str]  # the leaf chunks under the node


def cluster(vectors: "np.ndarray", seed: int = SEED) -> list[list[int]]:
    """Soft Gaussian-mixture clusters, the count chosen by BIC; every node is in one or more."""
    require_extra()
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture

    n = len(vectors)
    if n < 3:
        return [list(range(n))]
    dim = min(REDUCED_DIM, n - 1, vectors.shape[1])
    x = PCA(n_components=dim, random_state=seed).fit_transform(vectors)
    best = min(
        range(1, min(MAX_CLUSTERS, n - 1) + 1),
        key=lambda c: GaussianMixture(c, random_state=seed).fit(x).bic(x),
    )
    probs = GaussianMixture(best, random_state=seed).fit(x).predict_proba(x)
    groups = [[i for i in range(n) if probs[i, c] >= PROB_THRESHOLD] for c in range(best)]
    for i in range(n):  # a node under the threshold everywhere joins its best cluster
        if not any(i in g for g in groups):
            groups[int(probs[i].argmax())].append(i)
    return [g for g in groups if g]


_SYSTEM = """Summarize the passages below in one paragraph, in their language.
Keep the names, numbers and facts a reader would search for. Reply with the summary only."""


def summary_messages(texts: list[str]) -> list[dict[str, str]]:
    body = "\n\n".join(f"<passage>\n{t}\n</passage>" for t in texts)[:SUMMARY_INPUT_CHARS]
    return [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": body}]


def _key(model: str, messages: list[dict[str, str]]) -> str:
    return DiskCache.key(model, SUMMARY_PROMPT_VERSION + _SYSTEM, messages[-1]["content"])


async def _summarize(
    llm, cache: DiskCache, groups: list[list[str]], concurrency: int = 8
) -> tuple[list[str | None], Usage]:
    """One summary per group of texts; None where the call failed."""
    semaphore = asyncio.Semaphore(concurrency)
    out: list[str | None] = [None] * len(groups)
    usage = Usage()

    async def one(i: int, texts: list[str]) -> None:
        nonlocal usage
        messages = summary_messages(texts)
        key = _key(llm.model, messages)
        cached = cache.get(key)
        if cached:
            out[i] = cached
            return
        async with semaphore:
            try:
                got = await llm.complete(messages, max_tokens=SUMMARY_MAX_TOKENS)
            except BudgetExceeded:
                raise
            except Exception:
                return
        usage += got.usage
        if got.finish_reason == "length" or not got.text.strip():
            return
        cache.put(key, got.text.strip())
        out[i] = got.text.strip()

    tasks = [asyncio.ensure_future(one(i, g)) for i, g in enumerate(groups)]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        raise
    return out, usage


def tree_path(collection: str, model: str, root: Path = GRAPH_ROOT) -> Path:
    return graph_dir(collection, model, root) / "raptor.json"


def load_tree(collection: str, model: str, root: Path = GRAPH_ROOT) -> dict[str, Node] | None:
    data = read_json(tree_path(collection, model, root))
    if not data or data.get("prompt_version") != SUMMARY_PROMPT_VERSION:
        return None
    return {n["key"]: Node(**n) for n in data["nodes"]}


async def build_tree(
    deps: Deps, llm, cache: DiskCache, collection: str, *, root: Path = GRAPH_ROOT
) -> tuple[dict[str, Node], Usage]:
    """Load `raptor.json`, or build the tree, index every node and write the JSON last."""
    import numpy as np

    nodes = load_tree(collection, llm.model, root)
    usage = Usage()
    built = nodes is None
    if nodes is None:
        points = await load_chunk_vectors(deps, collection)
        level_nodes = [Node(r.id, 0, r.text, [r.id]) for r, _ in points]
        vectors = np.asarray([v for _, v in points], dtype=np.float32)
        nodes = {n.key: n for n in level_nodes}
        for level in range(1, MAX_LEVELS + 1):
            groups = cluster(vectors) if len(level_nodes) else []
            if len(groups) <= 1 and level > 1:
                break
            groups = [g for g in groups if len(g) >= 2]  # singletons do not go up
            texts, got = await _summarize(
                llm, cache, [[level_nodes[i].text for i in g] for g in groups]
            )
            usage += got
            failed = sum(t is None for t in texts)
            if failed:
                raise GraphIncomplete(
                    f"{failed} of {len(groups)} RAPTOR summaries failed at level {level}; tree "
                    f"for {collection!r} not written (rerun to retry only those)"
                )
            level_nodes = [
                Node(
                    f"s{level}-{n}",
                    level,
                    text,
                    sorted({c for i in g for c in level_nodes[i].chunk_ids}),
                )
                for n, (g, text) in enumerate(zip(groups, texts, strict=True))
            ]
            nodes.update((n.key, n) for n in level_nodes)
            if len(level_nodes) < 3:
                break
            embedded = await deps.embedder.embed_documents([n.text for n in level_nodes])
            vectors = np.asarray(embedded, dtype=np.float32)
    await index_items(deps, sibling(collection, "raptor"), [(k, n.text) for k, n in nodes.items()])
    if built:
        write_json_atomic(
            tree_path(collection, llm.model, root),
            {
                "prompt_version": SUMMARY_PROMPT_VERSION,
                "nodes": [asdict(n) for n in nodes.values()],
            },
        )
    return nodes, usage


def estimate_tree(chunks: list[Chunk]) -> tuple[int, int]:
    """Upper bound of calls and tokens, as if every level halved the node count."""
    prompt = math.ceil(len(_SYSTEM) / 3)
    nodes, chars = len(chunks), sum(len(c.text) for c in chunks)
    total_calls = total_tokens = 0
    for _ in range(MAX_LEVELS):
        calls = nodes // 2
        if not calls:
            break
        total_calls += calls
        total_tokens += math.ceil(chars / 3) + calls * (prompt + SUMMARY_MAX_TOKENS)
        nodes, chars = calls, calls * SUMMARY_MAX_TOKENS * 3
    return total_calls, total_tokens
