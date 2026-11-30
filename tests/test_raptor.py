import numpy as np
import pytest
from fakes import FakeLLM

from production_rag.core.cache import DiskCache
from production_rag.core.graph.base import FALLBACK, GraphIncomplete
from production_rag.core.indexing import Chunk
from production_rag.core.llm import LLMError, Usage
from production_rag.core.models import Row
from production_rag.core.store import point_id
from production_rag.methods import METHOD_NAMES
from production_rag.methods.raptor import pipeline as raptor
from production_rag.methods.raptor.tree import (
    SUMMARY_INPUT_CHARS,
    Node,
    build_tree,
    cluster,
    estimate_tree,
    load_tree,
    summary_messages,
)

pytest.importorskip("sklearn")

WORDS = ["solar panels sun", "bread yeast oven", "river fish boat", "tea leaves japan"]
DOCS = {f"d{i}": (None, f"{WORDS[i % 4]} note {i}") for i in range(12)}


class Boom:
    model = "fake"

    async def complete(self, messages, *, max_tokens, json_schema=None):
        raise LLMError("x")


def test_cluster_separates_two_blobs():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0, 0.1, (20, 16)), rng.normal(5, 0.1, (20, 16))])
    groups = cluster(x)
    assert len(groups) >= 2
    assert set().union(*map(set, groups)) == set(range(40))


def test_cluster_tiny_input_is_one_group():
    assert cluster(np.ones((2, 4))) == [[0, 1]]


def test_summary_input_is_cut():
    assert len(summary_messages(["x" * 5000] * 5)[-1]["content"]) == SUMMARY_INPUT_CHARS


async def test_build_tree_writes_summaries_and_caches(deps, tmp_path):
    llm, cache = FakeLLM(lambda m: "a summary"), DiskCache(tmp_path / "llm")
    usage = await raptor.index(deps, llm, cache, "r", DOCS, root=tmp_path)
    assert usage.total > 0
    nodes = load_tree("r", "fake", tmp_path)
    summaries = [n for n in nodes.values() if n.level > 0]
    assert summaries and any(len(n.chunk_ids) >= 2 for n in summaries)
    assert sum(n.level == 0 for n in nodes.values()) == 12
    assert await deps.store.count("r__raptor") == len(nodes)
    calls = len(llm.calls)
    again, usage = await build_tree(deps, llm, cache, "r", root=tmp_path)
    assert len(llm.calls) == calls and usage == Usage()
    assert again == nodes


async def test_failed_summary_raises_and_writes_nothing(deps, tmp_path):
    with pytest.raises(GraphIncomplete, match="summaries failed"):
        await raptor.index(deps, Boom(), DiskCache(tmp_path / "llm"), "r", DOCS, root=tmp_path)
    assert list(tmp_path.rglob("raptor.json")) == []


async def test_summary_hit_expands_in_its_slot(deps, tmp_path, monkeypatch):
    await raptor.index(
        deps, FakeLLM(lambda m: "s"), DiskCache(tmp_path / "llm"), "r", DOCS, root=tmp_path
    )
    c1, c2, c3 = (point_id(f"d{i}", 0) for i in (1, 2, 3))
    nodes = {
        "S": Node("S", 1, "summary text", [c2, c3]),
        c1: Node(c1, 0, "x", [c1]),
        c2: Node(c2, 0, "y", [c2]),
    }
    monkeypatch.setattr(raptor, "load_tree", lambda *a: nodes)

    async def hits(deps, name, vector, limit):
        return [Row(id=k, doc_id=k, text="", score=1.0) for k in ("S", c1, c2)]

    monkeypatch.setattr(raptor, "search_items", hits)
    got = await raptor.retrieve(DOCS["d2"][1], "r", deps, k=10, root=tmp_path)
    ids = [r.id for r in got.result.rows]
    assert ids == [c2, c3, c1]  # c2 is the closer chunk to the query; no duplicate c2
    assert [r.score for r in got.result.rows] == [10.0, 9.0, 8.0]
    assert got.context[0].text == "summary text" and got.context[1].id == c1


async def test_empty_raptor_collection_falls_back(deps, tmp_path, monkeypatch):
    await raptor.index(
        deps, FakeLLM(lambda m: "s"), DiskCache(tmp_path / "llm"), "r", DOCS, root=tmp_path
    )

    async def nothing(*a):
        return []

    monkeypatch.setattr(raptor, "search_items", nothing)
    got = await raptor.retrieve("solar", "r", deps, model="fake", root=tmp_path)
    assert got.result.error == FALLBACK and got.result.rows


async def test_missing_tree_asks_for_index(deps, tmp_path):
    with pytest.raises(FileNotFoundError, match="run the index step first"):
        await raptor.search("solar", "c", deps, model="fake", root=tmp_path)


def test_estimate_tree_is_bounded():
    chunks = [Chunk("d", i, "x" * 300) for i in range(8)]
    calls, tokens = estimate_tree(chunks)
    assert calls == 4 + 2 + 1
    assert tokens > 8 * 100
    assert estimate_tree([]) == (0, 0)


def test_raptor_registered():
    assert "raptor" in METHOD_NAMES
    assert raptor.VARIANTS == {} and raptor.DEFAULT is None
