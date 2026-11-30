"""Flow-based pruning of relational paths between matched entity nodes."""

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import networkx as nx

# values chosen, check against the paper
DECAY = 0.8
THRESHOLD = 0.05
MAX_HOPS = 3
TOP_PATHS = 10


@dataclass(frozen=True)
class Path:
    nodes: tuple[str, ...]
    score: float


def prune_paths(
    graph: "nx.Graph",
    source: str,
    targets: set[str],
    *,
    decay: float = DECAY,
    threshold: float = THRESHOLD,
    max_hops: int = MAX_HOPS,
) -> list[Path]:
    """Resource starts at 1.0 on the source; a node passes resource * decay / degree to each
    neighbour, and a branch whose share is below the threshold is cut. A path ends at the first
    target it reaches. Path score = mean resource over the path's nodes."""
    found, frontier = [], [((source,), (1.0,))]
    for _ in range(max_hops):
        nxt = []
        for nodes, flows in frontier:
            share = flows[-1] * decay / max(graph.degree(nodes[-1]), 1)
            if share < threshold:
                continue
            for nb in graph.neighbors(nodes[-1]):
                if nb in nodes:
                    continue
                step = (nodes + (nb,), flows + (share,))
                (found if nb in targets else nxt).append(step)
        frontier = nxt
    return [Path(n, sum(f) / len(f)) for n, f in found]


def top_paths(graph: "nx.Graph", matched: list[str], limit: int = TOP_PATHS) -> list[Path]:
    """Paths between every ordered pair; a path and its reverse count once (the better one)."""
    targets = set(matched)
    paths = [p for s in matched for p in prune_paths(graph, s, targets - {s})]
    paths.sort(key=lambda p: (-p.score, len(p.nodes), p.nodes))
    out, seen = [], set()
    for p in paths:
        key = min(p.nodes, p.nodes[::-1])
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out[:limit]


def path_text(graph: "nx.Graph", path: Path) -> str:
    """`A --[relation]--> B ...`, then one line per node with its description."""
    chain = graph.nodes[path.nodes[0]]["name"]
    for u, v in pairwise(path.nodes):
        chain += f" --[{graph.edges[u, v]['description']}]--> {graph.nodes[v]['name']}"
    lines = [f"{graph.nodes[n]['name']}: {graph.nodes[n]['description']}" for n in path.nodes]
    return "\n".join([chain, *lines])
