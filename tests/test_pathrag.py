import json

import pytest
from fakes import FakeLLM, extraction_json, graph_reply

from production_rag.core.cache import DiskCache
from production_rag.core.graph.base import FALLBACK
from production_rag.core.llm import Usage
from production_rag.core.store import point_id
from production_rag.methods import METHOD_NAMES
from production_rag.methods.pathrag import pipeline as pathrag
from production_rag.methods.pathrag.paths import Path, path_text, prune_paths, top_paths

nx = pytest.importorskip("networkx")

DOCS = {
    "c1": (None, "Alpha met Beta."),
    "c2": (None, "Beta hired Hal."),
}
PASSAGES = {
    "Alpha met Beta.": extraction_json(["Alpha", "Beta"], [("Alpha", "Beta", "met", "meeting")]),
    "Beta hired Hal.": extraction_json(["Beta", "Hal"], [("Beta", "Hal", "hired", "hiring")]),
}
KEYWORDS = json.dumps({"low_level": ["Alpha", "Hal"], "high_level": []})


async def _indexed(deps, tmp_path, reply=lambda m: KEYWORDS):
    llm = FakeLLM(graph_reply(PASSAGES, reply))
    await pathrag.index(deps, llm, DiskCache(tmp_path / "llm"), "pr", DOCS, root=tmp_path)
    return llm


def test_prune_paths_finds_short_path_and_cuts_weak_flow():
    g = nx.path_graph(["a", "b", "c"])
    [p] = prune_paths(g, "a", {"c"})
    assert p.nodes == ("a", "b", "c") and 0 < p.score <= 1
    hub = nx.star_graph(100)  # node 0 with 100 neighbours: 0.8 / 100 < 0.05
    assert prune_paths(hub, 1, {2}) == []


def test_prune_paths_respects_max_hops():
    assert prune_paths(nx.path_graph(6), 0, {5}, max_hops=3) == []
    assert len(prune_paths(nx.path_graph(4), 0, {3}, max_hops=3)) == 1


def test_top_paths_dedupes_reverse_and_orders():
    g = nx.Graph([("a", "b"), ("b", "c"), ("c", "d")])
    paths = top_paths(g, ["a", "c", "d"])
    assert len(paths) == len({min(p.nodes, p.nodes[::-1]) for p in paths})
    assert [p.score for p in paths] == sorted((p.score for p in paths), reverse=True)


def test_path_text():
    g = nx.Graph()
    for n in "ab":
        g.add_node(n, name=n.upper(), description=f"about {n}")
    g.add_edge("a", "b", description="knows")
    assert path_text(g, Path(("a", "b"), 1.0)) == "A --[knows]--> B\nA: about a\nB: about b"


async def test_search_returns_chunks_along_paths(deps, tmp_path):
    llm = await _indexed(deps, tmp_path)
    result, usage = await pathrag.search("Alpha and Hal", "pr", deps, llm, root=tmp_path)
    assert result.error is None and usage == Usage(10, 5)
    assert {r.id for r in result.rows} == {point_id("c1", 0), point_id("c2", 0)}


async def test_context_puts_best_path_last(deps, tmp_path, monkeypatch):
    llm = await _indexed(deps, tmp_path)
    fixed = [Path(("alpha", "beta"), 0.9), Path(("beta", "hal"), 0.5)]
    monkeypatch.setattr(pathrag, "top_paths", lambda g, m: fixed)
    got = await pathrag.retrieve("q", "pr", deps, llm, root=tmp_path)
    assert [r.title for r in got.context] == ["path 2", "path 1"]
    assert got.context[-1].text.startswith("Alpha --[met]--> Beta")
    assert got.result.rows[0].id == point_id("c1", 0)  # chunks of the best path first


async def test_one_matched_node_falls_back(deps, tmp_path, monkeypatch):
    llm = await _indexed(deps, tmp_path)
    monkeypatch.setattr(pathrag, "TOP_NODES", 1)
    result, _ = await pathrag.search("Alpha", "pr", deps, llm, root=tmp_path)
    assert result.error == FALLBACK and result.rows


async def test_unusable_keywords_fall_back(deps, tmp_path):
    llm = await _indexed(deps, tmp_path, lambda m: "nope")
    result, usage = await pathrag.search("Alpha", "pr", deps, llm, root=tmp_path)
    assert result.error == FALLBACK and usage == Usage(10, 5)


def test_pathrag_registered():
    assert "pathrag" in METHOD_NAMES
    assert pathrag.VARIANTS == {} and pathrag.DEFAULT is None
