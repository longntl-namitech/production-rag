"""Personalized PageRank over the entity graph."""

from typing import TYPE_CHECKING

from production_rag.core.graph.base import require_extra

if TYPE_CHECKING:
    import networkx as nx

DAMPING = 0.5  # HippoRAG 2 - value chosen, check against paper


def personalized_pagerank(
    graph: "nx.Graph", seeds: dict[str, float], damping: float = DAMPING
) -> dict[str, float]:
    require_extra()
    import networkx as nx

    seeds = {n: w for n, w in seeds.items() if n in graph and w > 0}
    total = sum(seeds.values())
    if not total:
        return {}
    seeds = {n: w / total for n, w in seeds.items()}
    return nx.pagerank(graph, alpha=damping, personalization=seeds, weight="weight")
