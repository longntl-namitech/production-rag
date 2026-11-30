import pytest

from production_rag.core.eval.datasets import Dataset
from production_rag.core.eval.graph_arms import GRAPH_METHODS, estimate_index
from production_rag.core.eval.run_llm import ARMS, estimate

pytest.importorskip("networkx")

CONTEXT_ARMS = {
    "raptor",
    "lightrag_local",
    "lightrag_global",
    "lightrag_hybrid",
    "pathrag",
    "graphrag_local",
    "graphrag_global",
    "drift",
}


@pytest.fixture(autouse=True)
def _empty_llm_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # cost_e reads DiskCache() under .cache/llm


def _dataset() -> Dataset:
    corpus = {f"d{i}": (None, f"text {i} " * 50) for i in range(20)}
    queries = {f"q{i}": f"question {i}" for i in range(4)}
    return Dataset("scifact", corpus, queries, {q: {"d0": 1} for q in queries})


def test_all_graph_arms_registered():
    assert set(GRAPH_METHODS) == {
        "passage_graph",
        "gain_graph",
        "gain_graph_llm",
        "raptor",
        "lightrag_local",
        "lightrag_global",
        "lightrag_hybrid",
        "hipporag",
        "hipporag_nofilter",
        "pathrag",
        "graphrag_local",
        "graphrag_global",
        "drift",
    }
    assert set(GRAPH_METHODS) <= set(ARMS)
    assert all(ARMS[n].variant == "chunk_recursive_800" for n in GRAPH_METHODS)
    assert {n for n, m in GRAPH_METHODS.items() if m.builds_context} == CONTEXT_ARMS


def test_index_e_is_estimated_once_for_many_arms():
    corpus = _dataset().corpus
    names = ("lightrag_local", "lightrag_hybrid", "pathrag", "hipporag")
    one = estimate_index([GRAPH_METHODS["lightrag_hybrid"]], corpus)
    assert estimate_index([GRAPH_METHODS[n] for n in names], corpus) == one
    with_reports = estimate_index([GRAPH_METHODS["graphrag_local"], GRAPH_METHODS["drift"]], corpus)
    assert with_reports[1] > one[1]
    assert estimate_index([GRAPH_METHODS["passage_graph"]], corpus) == (0, 0)


def test_run_llm_estimate_counts_index_e_once():
    ds = _dataset()
    local, hybrid = ARMS["lightrag_local"], ARMS["lightrag_hybrid"]
    one_calls, one_tokens = estimate([local], ds)
    both_calls, both_tokens = estimate([local, hybrid], ds)
    queries = sum(hybrid.estimate(q) for q in ds.queries.values())
    assert both_tokens == one_tokens + queries
    assert both_calls == one_calls + len(ds.queries)


def test_graph_arms_share_index_hooks():
    assert ARMS["lightrag_local"].index is ARMS["pathrag"].index
    assert ARMS["graphrag_local"].index is ARMS["drift"].index
    assert ARMS["hipporag"].index is not ARMS["lightrag_local"].index


def test_no_llm_graph_arms_have_zero_query_estimate():
    for name in ("passage_graph", "gain_graph", "raptor", "graphrag_local", "hipporag_nofilter"):
        assert ARMS[name].estimate("q") == 0
    assert ARMS["graphrag_global"].estimate("q") > ARMS["drift"].estimate("q") > 0
