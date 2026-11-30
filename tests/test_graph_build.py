import sys
import unicodedata

import pytest

from production_rag.core.graph.base import GraphIncomplete, graph_dir, graph_key, require_extra
from production_rag.core.graph.build import build_graph, entity_key, load_graph, save_graph
from production_rag.core.graph.extract import Entity, Extraction, Relation


def test_entity_key_normalizes_but_keeps_diacritics():
    assert entity_key('  "Bộ  luật Lao động." ') == "bộ luật lao động"
    assert entity_key(unicodedata.normalize("NFD", "Bộ luật")) == entity_key("Bộ luật")
    assert entity_key("Bà") != entity_key("Ba")
    assert entity_key("...") == ""


def _ex(entities, relations=()):
    return Extraction([Entity(*e) for e in entities], [Relation(*r) for r in relations])


def test_build_graph_merges_by_key_and_keeps_chunk_ids():
    g = build_graph(
        {
            "c1": _ex(
                [("Hanoi", "location", "capital")],
                [("Hanoi", "Vietnam", "capital of", "capital", 8)],
            ),
            "c2": _ex(
                [("hanoi", "location", "capital"), ("HANOI", "location", "old city")],
                [("Vietnam", "Hanoi", "has capital", "capital", 2)],
            ),
        }
    )
    node = g.nodes["hanoi"]
    assert node["name"] == "Hanoi"
    assert node["chunk_ids"] == ["c1", "c2"]
    assert node["description"].count("capital") == 1  # deduplicated
    assert "old city" in node["description"]
    edge = g.edges["hanoi", "vietnam"]
    assert edge["weight"] == 10 and edge["chunk_ids"] == ["c1", "c2"]
    assert edge["head"] == "Hanoi" and edge["tail"] == "Vietnam"
    assert g.nodes["vietnam"]["type"] == "other"  # endpoint not listed as an entity


def test_build_graph_drops_empty_names_and_self_loops():
    g = build_graph({"c1": _ex([("", "other", "x")], [("A", "a", "same", "k", 5)])})
    assert g.number_of_edges() == 0 and "" not in g


def test_description_is_capped():
    g = build_graph({f"c{i}": _ex([("X", "concept", f"fact {i} " * 50)]) for i in range(20)})
    assert len(g.nodes["x"]["description"]) <= 1000


def test_graph_json_round_trip(tmp_path):
    g = build_graph({"c1": _ex([("A", "person", "a")], [("A", "B", "knows", "k", 3)])})
    path = tmp_path / "graph.json"
    save_graph(path, g, {"model": "fake", "chunks": 1})
    back = load_graph(path)
    assert dict(back.nodes(data=True)) == dict(g.nodes(data=True))
    assert back.edges["a", "b"]["weight"] == 3
    assert list(tmp_path.iterdir()) == [path]  # no temp file left
    assert load_graph(tmp_path / "missing.json") is None


def test_graph_key_changes_with_model_and_prompt():
    assert graph_key("c", "m1") != graph_key("c", "m2")
    assert graph_key("c", "m1", "e1") != graph_key("c", "m1", "e2")
    assert graph_dir("c", "m1").parent.name == "graph"


def test_graph_extra_missing_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "networkx", None)
    with pytest.raises(ImportError, match="--extra graph"):
        require_extra()


def test_graph_incomplete_is_runtime_error():
    assert issubclass(GraphIncomplete, RuntimeError)
