import importlib
import sys

import pytest
from fakes import text_row

from production_rag.core.graph.base import FALLBACK
from production_rag.core.store import point_id
from production_rag.methods import METHOD_NAMES
from production_rag.methods.passage_graph import pipeline as passage_graph
from production_rag.methods.passage_graph.graph import article_heads, cited_articles, passage_edges

DOCS = {
    "solar": (None, "solar panels on roofs"),
    "wind": (None, "wind turbines offshore"),
    "bread": (None, "bread baking at home"),
}


class MarkerReranker:
    """Scores a text 1.0 when it contains the marker, else 0.0."""

    def __init__(self, marker: str):
        self.marker = marker

    async def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(self.marker in t) for t in texts]


def test_cited_articles_ignores_own_heading():
    text = "Điều 5. Phạm vi\nTheo quy định tại Điều 7 và Điều 12a của Luật này"
    assert article_heads(text) == {"5"}
    assert cited_articles(text) == {"7", "12a"}


def test_passage_edges_kinds():
    rows = [
        text_row("Điều 1. A\nxem Điều 2", doc_id="law", chunk_index=0),
        text_row("Điều 2. B", doc_id="law", chunk_index=1),
        text_row("Điều 2. other law", doc_id="other", chunk_index=0),
    ]
    edges = passage_edges(rows, [[1, 0], [0, 1], [0, 1]], m=1)
    assert ("law:0", "law:1", "cites") in edges
    assert ("law:0", "law:1", "next") in edges
    assert ("law:1", "other:0", "knn") in edges
    assert not any(k == "cites" and "other:0" in (a, b) for a, b, k in edges)  # same doc only
    assert not any(k == "next" and "other:0" in (a, b) for a, b, k in edges)


def test_passage_edges_single_row_has_none():
    assert passage_edges([text_row("x")], [[1.0, 0.0]]) == []


async def test_index_reuses_saved_graph(deps, tmp_path):
    assert await passage_graph.index(deps, "pg", DOCS, root=tmp_path) == 3  # 3 nodes, all knn
    calls = deps.embedder.calls
    assert await passage_graph.index(deps, "pg", DOCS, root=tmp_path) == 3
    assert deps.embedder.calls == calls


async def test_search_adds_neighbours(deps, tmp_path):
    await passage_graph.index(deps, "pg", DOCS, root=tmp_path)
    deps.reranker = MarkerReranker("bread")
    result = await passage_graph.search("solar panels", "pg", deps, k=1, root=tmp_path)
    assert result.error is None and result.rerank == "ok"
    assert [r.id for r in result.rows] == [point_id("bread", 0)]  # not a dense seed


async def test_isolated_seeds_fall_back(deps, tmp_path):
    await passage_graph.index(deps, "pg1", {"solar": DOCS["solar"]}, root=tmp_path)
    result = await passage_graph.search("solar panels", "pg1", deps, k=3, root=tmp_path)
    assert result.error == FALLBACK
    assert result.rows


async def test_missing_graph_asks_for_index(deps, tmp_path):
    with pytest.raises(FileNotFoundError, match="run the index step first"):
        await passage_graph.search("solar", "c", deps, root=tmp_path)


async def test_retrieve_wraps_search(deps, tmp_path):
    await passage_graph.index(deps, "pg", DOCS, root=tmp_path)
    got = await passage_graph.retrieve("solar panels", "pg", deps, k=2, root=tmp_path)
    assert got.context == [] and len(got.result.rows) == 2


def test_passage_graph_registered():
    assert "passage_graph" in METHOD_NAMES
    assert passage_graph.VARIANTS == {}
    assert passage_graph.DEFAULT is None


def test_methods_import_without_networkx(monkeypatch):
    monkeypatch.setitem(sys.modules, "networkx", None)
    monkeypatch.setitem(sys.modules, "sklearn", None)
    for name in METHOD_NAMES:
        importlib.reload(importlib.import_module(f"production_rag.methods.{name}.pipeline"))
