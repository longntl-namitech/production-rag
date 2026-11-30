import math

import pytest
from fakes import FakeLLM

from production_rag.core.graph.base import FALLBACK
from production_rag.core.store import point_id
from production_rag.methods import METHOD_NAMES
from production_rag.methods.gain_graph import graph as gg
from production_rag.methods.gain_graph import pipeline as gain_graph
from production_rag.methods.gain_graph.graph import diffuse, gain, gain_edges


def test_gain_peaks_at_root_half():
    assert gain(0.7071) > gain(0.5)
    assert gain(0.7071) > gain(0.9)
    assert gain(0.0) == 0 and gain(1.0) == 0


def test_gain_edges_window_drops_duplicates_and_noise():
    edges = gain_edges(["a", "b", "c"], [[1, 0], [1, 0], [0.6, 0.8]], k=2, low=0.1, high=0.7)
    pairs = {(s, t) for s, t, _ in edges}
    assert ("a", "b") not in pairs and ("b", "a") not in pairs  # cosine 1.0, above the window
    assert {("a", "c"), ("b", "c"), ("c", "a"), ("c", "b")} <= pairs


def test_gain_edges_penalty_matches_formula():
    vectors = [[1, 0], [1, 0], [0.6, 0.8]]
    edges = gain_edges(["a", "b", "c"], vectors, k=2, low=0.1, high=0.7, beta=1.0)
    rho_c = (0.6 + 0.6 + 1.0) / 3
    weight = {(s, t): w for s, t, w in edges}
    assert weight[("a", "c")] == pytest.approx(gain(0.6) * math.exp(-rho_c))


def test_gain_edges_single_row_has_none():
    assert gain_edges(["a"], [[1.0, 0.0]]) == []


def test_diffuse_excludes_seeds_and_normalises():
    edges = [("a", "b", 1.0), ("a", "c", 3.0), ("b", "a", 1.0)]
    assert diffuse(edges, ["a"]) == pytest.approx({"b": 0.25, "c": 0.75})


def test_diffuse_seeds_pointing_at_each_other_is_empty():
    assert diffuse([("a", "b", 1.0), ("b", "a", 1.0)], ["a", "b"]) == {}


def test_diffuse_no_out_edges_is_empty():
    assert diffuse([], ["a"]) == {}


DOCS = {
    "solar": (None, "solar panels on roofs"),
    "farm": (None, "solar farm and wind power"),
    "wind": (None, "wind turbines offshore"),
    "bread": (None, "bread baking at home"),
}


class MarkerReranker:
    """Scores a text 1.0 when it contains the marker, else 0.0."""

    def __init__(self, marker: str):
        self.marker = marker

    async def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(self.marker in t) for t in texts]


@pytest.fixture
def wide_window(monkeypatch):
    monkeypatch.setattr(gg, "WINDOW_LOW", 0.0)
    monkeypatch.setattr(gg, "WINDOW_HIGH", 1.0)


async def test_index_reuses_saved_graph(deps, tmp_path, wide_window):
    edges = await gain_graph.index(deps, "gg", DOCS, root=tmp_path)
    assert edges > 0
    calls = deps.embedder.calls
    assert await gain_graph.index(deps, "gg", DOCS, root=tmp_path) == edges
    assert deps.embedder.calls == calls


def test_graph_key_changes_with_window(tmp_path, monkeypatch):
    before = gain_graph.gain_path("gg", tmp_path)
    monkeypatch.setattr(gg, "WINDOW_HIGH", 0.8)
    assert gain_graph.gain_path("gg", tmp_path) != before


async def test_search_returns_seed_then_diffused(deps, tmp_path, wide_window, monkeypatch):
    monkeypatch.setattr(gain_graph, "SEEDS", 1)
    await gain_graph.index(deps, "gg", DOCS, root=tmp_path)
    deps.reranker = MarkerReranker("panels")
    result = await gain_graph.search("solar panels", "gg", deps, k=2, root=tmp_path)
    assert result.error is None
    assert result.rows[0].id == point_id("solar", 0)
    assert result.rows[1].id in {point_id("farm", 0), point_id("wind", 0)}
    assert 0 < result.rows[1].score <= 1  # the diffusion score, not the reranker's 0.0


async def test_isolated_graph_falls_back_with_k_rows(deps, tmp_path, monkeypatch):
    monkeypatch.setattr(gg, "WINDOW_LOW", 0.99)
    monkeypatch.setattr(gg, "WINDOW_HIGH", 1.0)
    assert await gain_graph.index(deps, "gg", DOCS, root=tmp_path) == 0
    result = await gain_graph.search("solar panels", "gg", deps, k=3, root=tmp_path)
    assert result.error == FALLBACK
    assert len(result.rows) == 3


async def test_llm_unusable_reply_falls_back(deps, tmp_path, wide_window):
    await gain_graph.index(deps, "gg", DOCS, root=tmp_path)
    llm = FakeLLM(lambda m: "not json")
    got = await gain_graph.retrieve(
        "solar panels", "gg", deps, llm, variant="gain_graph_llm", k=3, root=tmp_path
    )
    assert got.result.error == FALLBACK
    assert len(got.result.rows) == 3
    assert llm.calls


async def test_llm_variant_needs_llm(deps, tmp_path, wide_window):
    await gain_graph.index(deps, "gg", DOCS, root=tmp_path)
    with pytest.raises(ValueError, match="needs an LLM"):
        await gain_graph.search("solar", "gg", deps, variant="gain_graph_llm", root=tmp_path)


async def test_unknown_variant_lists_modes(deps, tmp_path):
    with pytest.raises(KeyError, match="gain_graph_llm"):
        await gain_graph.search("solar", "gg", deps, variant="nope", root=tmp_path)


async def test_missing_graph_asks_for_index(deps, tmp_path):
    with pytest.raises(FileNotFoundError, match="run the index step first"):
        await gain_graph.search("solar", "c", deps, root=tmp_path)


def test_estimate_query_is_positive():
    assert gain_graph.estimate_query("q") > gain_graph.CANDIDATES * 800 // 3


def test_gain_graph_registered():
    assert "gain_graph" in METHOD_NAMES
    assert gain_graph.VARIANTS == {}
    assert gain_graph.DEFAULT is None
