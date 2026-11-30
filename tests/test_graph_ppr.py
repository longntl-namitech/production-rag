import networkx as nx

from production_rag.core.graph.ppr import personalized_pagerank


def test_ppr_prefers_nodes_near_the_seed():
    g = nx.Graph([("a", "b"), ("b", "c"), ("c", "d"), ("x", "y")])
    scores = personalized_pagerank(g, {"a": 1.0})
    assert scores["b"] > scores["d"] and scores.get("x", 0) < 1e-4


def test_ppr_normalizes_and_ignores_unknown_seeds():
    g = nx.Graph([("a", "b")])
    assert personalized_pagerank(g, {"a": 5.0, "zz": 3.0}) == personalized_pagerank(g, {"a": 1.0})


def test_ppr_with_no_usable_seed_is_empty():
    assert personalized_pagerank(nx.Graph([("a", "b")]), {"zz": 1.0, "a": 0.0}) == {}
