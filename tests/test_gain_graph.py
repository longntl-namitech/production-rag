import math

import pytest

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
