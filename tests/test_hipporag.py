import json
import math

import pytest
from fakes import FakeLLM, extraction_json, graph_reply

from production_rag.core.cache import DiskCache
from production_rag.core.graph.base import FALLBACK
from production_rag.core.llm import BudgetExceeded, LLMError, Usage
from production_rag.core.store import point_id
from production_rag.methods import METHOD_NAMES
from production_rag.methods.hipporag import pipeline as hipporag
from production_rag.methods.hipporag.facts import filter_facts, hippo_graph

nx = pytest.importorskip("networkx")

# names chosen so the 8-bucket fake embedder gives no false synonym edge
DOCS = {
    "c1": (None, "Alpha met Beta."),
    "c2": (None, "Beta hired Hal."),
    "c3": (None, "Delta sold Epsilon."),
}
PASSAGES = {
    "Alpha met Beta.": extraction_json(["Alpha", "Beta"], [("Alpha", "Beta", "met", "meeting")]),
    "Beta hired Hal.": extraction_json(["Beta", "Hal"], [("Beta", "Hal", "hired", "hiring")]),
    "Delta sold Epsilon.": extraction_json(
        ["Delta", "Epsilon"], [("Delta", "Epsilon", "sold", "sale")]
    ),
}


def keep_alpha(messages):
    """Keep only the fact that starts with Alpha."""
    lines = messages[-1]["content"].splitlines()
    return json.dumps({"keep": [int(x.split(".")[0]) for x in lines if ". Alpha |" in x]})


async def _indexed(deps, tmp_path, reply=keep_alpha):
    llm = FakeLLM(graph_reply(PASSAGES, reply))
    await hipporag.index(deps, llm, DiskCache(tmp_path / "llm"), "hr", DOCS, root=tmp_path)
    return llm


class Fails:
    model = "fake"

    def __init__(self, error):
        self.error = error

    async def complete(self, messages, *, max_tokens, json_schema=None):
        raise self.error


def test_hippo_graph_adds_passages_and_synonyms():
    g = nx.Graph()
    for n, cids in [("usa", ["c1"]), ("united states", ["c2"]), ("france", ["c1"])]:
        g.add_node(n, name=n, chunk_ids=cids)
    vectors = {
        "usa": [1.0, 0.0],
        "united states": [0.9, math.sqrt(1 - 0.81)],
        "france": [0.1, math.sqrt(1 - 0.01)],
    }
    h = hippo_graph(g, vectors)
    assert h.edges["usa", "united states"]["kind"] == "synonym"
    assert h.edges["usa", "united states"]["weight"] == pytest.approx(0.9, abs=1e-6)
    assert not h.has_edge("usa", "france") and not h.has_edge("united states", "france")
    assert h.nodes["p:c1"]["kind"] == "passage"
    assert set(h.neighbors("p:c1")) == {"usa", "france"}
    assert g.number_of_edges() == 0  # index E is not changed


async def test_ppr_ranks_the_two_hop_passage(deps, tmp_path):
    llm = await _indexed(deps, tmp_path)
    result, usage = await hipporag.search("who did Alpha meet", "hr", deps, llm, k=3, root=tmp_path)
    ids = [r.id for r in result.rows]
    assert result.error is None and usage == Usage(10, 5)
    assert ids[0] == point_id("c1", 0)
    assert ids.index(point_id("c2", 0)) < ids.index(point_id("c3", 0))


async def test_filter_failure_keeps_facts_and_flags(deps, tmp_path, monkeypatch):
    await _indexed(deps, tmp_path)

    async def no_dense(*a, **kw):
        raise AssertionError("PPR result expected, not dense")

    monkeypatch.setattr(hipporag, "dense_fallback", no_dense)
    result, _ = await hipporag.search("Alpha", "hr", deps, Fails(LLMError("x")), root=tmp_path)
    assert result.error == FALLBACK and result.rows


async def test_filter_drops_all_facts_falls_back_to_dense(deps, tmp_path):
    llm = await _indexed(deps, tmp_path, lambda m: '{"keep": []}')
    result, usage = await hipporag.search("Alpha", "hr", deps, llm, root=tmp_path)
    assert result.error == FALLBACK and result.rows and usage == Usage(10, 5)


async def test_nofilter_makes_no_llm_call(deps, tmp_path):
    await _indexed(deps, tmp_path)
    result, usage = await hipporag.search(
        "Alpha", "hr", deps, None, variant="hipporag_nofilter", model="fake", root=tmp_path
    )
    assert result.error is None and result.rows and usage == Usage()


async def test_budget_exceeded_propagates(deps, tmp_path):
    await _indexed(deps, tmp_path)
    with pytest.raises(BudgetExceeded):
        await hipporag.search("Alpha", "hr", deps, Fails(BudgetExceeded("full")), root=tmp_path)


@pytest.mark.parametrize("reply", ['{"keep": [0]}', '{"keep": [1, 1]}', '{"keep": [true]}'])
async def test_bad_fact_ids_are_unusable(reply):
    keep, _ = await filter_facts(FakeLLM(lambda m: reply), "q", ["a", "b"])
    assert keep is None


async def test_good_fact_ids_are_zero_based():
    keep, _ = await filter_facts(FakeLLM(lambda m: '{"keep": [2]}'), "q", ["a", "b"])
    assert keep == [1]


async def test_missing_graph_asks_for_index(deps, tmp_path):
    with pytest.raises(FileNotFoundError, match="run the index step first"):
        await hipporag.search("q", "c", deps, None, variant="hipporag_nofilter", root=tmp_path)


def test_hipporag_registered():
    assert "hipporag" in METHOD_NAMES
    assert hipporag.VARIANTS == {} and hipporag.DEFAULT is None
