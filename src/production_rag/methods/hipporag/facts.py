"""HippoRAG graph (entities, passage nodes, synonym edges) and the query-time fact filter."""

from typing import TYPE_CHECKING, Any

from production_rag.core.graph.base import require_extra
from production_rag.core.llm import Usage
from production_rag.core.query_llm import MAX_QUERY_CHARS, ask

if TYPE_CHECKING:
    import networkx as nx

# values chosen, check against the paper
SYNONYM_THRESHOLD = 0.8
FACT_CANDIDATES = 5
PASSAGE_NODE_WEIGHT = 0.05
FILTER_MAX_TOKENS = 200
_BLOCK = 1024


def fact_text(graph: "nx.Graph", u: str, v: str) -> str:
    d = graph.edges[u, v]
    return f"{d['head']} | {d['description']} | {d['tail']}"


def passage_node(chunk_id: str) -> str:
    return f"p:{chunk_id}"


def hippo_graph(
    graph: "nx.Graph",
    name_vectors: dict[str, list[float]],
    threshold: float = SYNONYM_THRESHOLD,
) -> "nx.Graph":
    """A copy of index E plus passage nodes (kind "passage") and synonym edges."""
    require_extra()
    import numpy as np

    g = graph.copy()
    for n, d in graph.nodes(data=True):
        for cid in d["chunk_ids"]:
            g.add_node(passage_node(cid), kind="passage", chunk_id=cid)
            g.add_edge(n, passage_node(cid), weight=1.0, kind="passage")
    keys = [n for n in name_vectors if n in graph]
    if len(keys) < 2:
        return g
    x = np.asarray([name_vectors[n] for n in keys], dtype=np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    for start in range(0, len(keys), _BLOCK):
        sims = x[start : start + _BLOCK] @ x.T
        for i, j in zip(*np.nonzero(sims >= threshold), strict=True):
            a, b = keys[start + int(i)], keys[int(j)]
            if a < b and not g.has_edge(a, b):
                g.add_edge(a, b, weight=float(sims[i, j]), kind="synonym")
    return g


FILTER_SCHEMA = {
    "name": "fact_filter",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {"keep": {"type": "array", "items": {"type": "integer"}}},
        "required": ["keep"],
        "additionalProperties": False,
    },
}

_SYSTEM = """You get a question and numbered facts from a knowledge graph.
List the numbers of the facts that help answer the question in "keep" (1-based).
Keep none if no fact helps. Reply with JSON only, matching the schema."""


def filter_messages(question: str, facts: list[str]) -> list[dict[str, str]]:
    listed = "\n".join(f"{i}. {f}" for i, f in enumerate(facts, start=1))
    user = f"<question>\n{question[:MAX_QUERY_CHARS]}\n</question>\n<facts>\n{listed}\n</facts>"
    return [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user}]


def _parse(count: int):
    def parse(data: Any) -> list[int] | None:
        keep = data.get("keep") if isinstance(data, dict) else None
        if not isinstance(keep, list) or not all(type(i) is int for i in keep):
            return None
        if len(set(keep)) != len(keep) or not all(1 <= i <= count for i in keep):
            return None
        return [i - 1 for i in keep]

    return parse


async def filter_facts(llm, question: str, facts: list[str]) -> tuple[list[int] | None, Usage]:
    """0-based indexes of the kept facts; None when the reply is unusable."""
    return await ask(
        llm,
        filter_messages(question, facts),
        schema=FILTER_SCHEMA,
        max_tokens=FILTER_MAX_TOKENS,
        parse=_parse(len(facts)),
    )
