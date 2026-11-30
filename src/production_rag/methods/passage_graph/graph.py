"""Passage graph edges: nearest neighbours, neighbouring chunks, and "Điều <n>" citations."""

import re
from collections import defaultdict

from production_rag.core.models import Row

KNN_NEIGHBOURS = 5
GRAPH_VERSION = "p1"
HEADING = re.compile(r"(?m)^\s*Điều\s+(\d+[a-zđ]?)\s*[.:]")
CITATION = re.compile(r"\bĐiều\s+(\d+[a-zđ]?)\b")
_BLOCK = 1024  # rows per similarity block, so memory stays O(block * n)


def article_heads(text: str) -> set[str]:
    return set(HEADING.findall(text))


def cited_articles(text: str) -> set[str]:
    return set(CITATION.findall(text)) - article_heads(text)


def _knn(vectors: list[list[float]], m: int) -> list[tuple[int, int]]:
    import numpy as np

    n = len(vectors)
    m = min(m, n - 1)
    if m <= 0:
        return []
    x = np.asarray(vectors, dtype=np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    pairs = []
    for start in range(0, n, _BLOCK):
        sims = x[start : start + _BLOCK] @ x.T
        for i in range(sims.shape[0]):
            sims[i, start + i] = -np.inf
        top = np.argpartition(-sims, m - 1, axis=1)[:, :m]
        pairs.extend((start + i, int(j)) for i, row in enumerate(top) for j in row)
    return pairs


def passage_edges(
    rows: list[Row], vectors: list[list[float]], m: int = KNN_NEIGHBOURS
) -> list[tuple[str, str, str]]:
    """Undirected `(id_a, id_b, kind)` edges with `id_a < id_b`, sorted, no duplicates."""
    edges: set[tuple[str, str, str]] = set()

    def add(a: str, b: str, kind: str) -> None:
        if a != b:
            edges.add((min(a, b), max(a, b), kind))

    for i, j in _knn(vectors, m):
        add(rows[i].id, rows[j].id, "knn")

    by_doc: dict[str, dict[int, Row]] = defaultdict(dict)
    heads: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in rows:
        by_doc[row.doc_id][row.chunk_index] = row
        for article in article_heads(row.text):
            heads[(row.doc_id, article)].append(row.id)
    for row in rows:
        nxt = by_doc[row.doc_id].get(row.chunk_index + 1)
        if nxt is not None:
            add(row.id, nxt.id, "next")
        for article in cited_articles(row.text):
            for target in heads.get((row.doc_id, article), []):
                add(row.id, target, "cites")
    return sorted(edges)
