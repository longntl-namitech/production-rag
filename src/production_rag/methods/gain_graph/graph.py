"""Geometric gain edges between chunks, and one diffusion step from seed chunks."""

import math
from collections import defaultdict

from production_rag.methods.passage_graph.graph import _knn

K = 10
WINDOW_LOW = 0.25  # random-pair p90 on 2wiki with jina-v5-nano; the paper uses 0.1 for NV-Embed-v2
WINDOW_HIGH = 0.7
BETA = 0.1
GRAPH_VERSION = "g1"


def gain(x: float) -> float:
    """Relevance (cos) times novelty (sin); peaks at cos = 0.707."""
    x = min(max(x, 0.0), 1.0)
    return x * math.sqrt(1.0 - x * x)


def gain_edges(
    ids: list[str],
    vectors: list[list[float]],
    *,
    k: int = K,
    low: float = WINDOW_LOW,
    high: float = WINDOW_HIGH,
    beta: float = BETA,
) -> list[tuple[str, str, float]]:
    """Directed `(source, target, weight)` edges, sorted, to the top-k neighbours in the window.

    The weight is `gain(cos) * exp(-beta * rho[target])`, where `rho` is the target's mean cosine
    to every chunk, so edges into chunks that resemble the whole corpus (hubs) count less.
    """
    import numpy as np

    if len(ids) < 2:
        return []
    x = np.asarray(vectors, dtype=np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    rho = x @ x.sum(axis=0) / len(ids)
    edges = []
    for i, j in _knn(vectors, k):
        cos = float(x[i] @ x[j])
        if low <= cos <= high:
            edges.append((ids[i], ids[j], gain(cos) * math.exp(-beta * float(rho[j]))))
    return sorted(edges)


def diffuse(edges: list[tuple[str, str, float]], seeds: list[str]) -> dict[str, float]:
    """One step of `p'·T`: each seed spreads 1/len(seeds) over its out-edges by weight."""
    out: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for source, target, weight in edges:
        out[source].append((target, weight))
    scores: dict[str, float] = defaultdict(float)
    for seed in seeds:
        total = sum(w for _, w in out.get(seed, ()))
        for target, weight in out.get(seed, ()):
            if total > 0 and target not in seeds:
                scores[target] += weight / total / len(seeds)
    return {n: s for n, s in scores.items() if s > 0}
