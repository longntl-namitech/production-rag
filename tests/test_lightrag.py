import json

import pytest
from fakes import FakeLLM, extraction_json, graph_reply

from production_rag.core.cache import DiskCache
from production_rag.core.graph.base import FALLBACK
from production_rag.core.llm import BudgetExceeded, LLMError, Usage
from production_rag.core.store import point_id
from production_rag.methods import METHOD_NAMES
from production_rag.methods.lightrag import pipeline as lightrag
from production_rag.methods.lightrag.keywords import MAX_KEYWORDS, extract_keywords

pytest.importorskip("networkx")

DOCS = {
    "c1": (None, "Alice works at Acme."),
    "c2": (None, "Alice founded Rocketco with Bob."),
    "c3": (None, "Carol and Dave run a rocket launch site."),
}
PASSAGES = {
    "Alice works at Acme.": extraction_json(["Alice"]),
    "Alice founded Rocketco with Bob.": extraction_json(
        ["Alice", "Bob"], [("Alice", "Bob", "co-founders", "founding")]
    ),
    "Carol and Dave run a rocket launch site.": extraction_json(
        ["Carol", "Dave"], [("Carol", "Dave", "run a site together", "rocket launch")]
    ),
}


def kw(low, high):
    return lambda m: json.dumps({"low_level": low, "high_level": high})


async def _indexed(deps, tmp_path, keywords):
    llm = FakeLLM(graph_reply(PASSAGES, keywords))
    await lightrag.index(deps, llm, DiskCache(tmp_path / "llm"), "lr", DOCS, root=tmp_path)
    return llm


class Fails:
    model = "fake"

    def __init__(self, error):
        self.error = error

    async def complete(self, messages, *, max_tokens, json_schema=None):
        raise self.error


async def test_extract_keywords_parses_and_caps():
    words = [f" w{i} " for i in range(12)]
    got, usage = await extract_keywords(FakeLLM(kw(words, ["theme"])), "q")
    assert got.low_level == [f"w{i}" for i in range(MAX_KEYWORDS)]
    assert got.high_level == ["theme"] and usage == Usage(10, 5)


@pytest.mark.parametrize(
    "reply", ['{"low_level": [], "high_level": []}', "nope", '{"low_level": "x"}']
)
async def test_unusable_keywords_give_none(reply):
    got, _ = await extract_keywords(FakeLLM(lambda m: reply), "q")
    assert got is None


async def test_local_ranks_chunk_with_most_votes_first(deps, tmp_path):
    llm = await _indexed(deps, tmp_path, kw(["Alice"], []))
    result, usage = await lightrag.search(
        "who is Alice", "lr", deps, llm, variant="lightrag_local", root=tmp_path
    )
    assert result.error is None and usage == Usage(10, 5)
    assert result.rows[0].id == point_id("c2", 0)
    assert result.rows[0].score > result.rows[-1].score


async def test_global_uses_high_level_keywords(deps, tmp_path, monkeypatch):
    llm = await _indexed(deps, tmp_path, kw([], ["Carol Dave run a site together"]))
    monkeypatch.setattr(lightrag, "TOP_RELATIONS", 1)  # only the best-matching relation
    result, _ = await lightrag.search(
        "launch sites", "lr", deps, llm, variant="lightrag_global", root=tmp_path
    )
    assert result.rows[0].id == point_id("c3", 0)


async def test_mode_without_its_keywords_falls_back(deps, tmp_path):
    llm = await _indexed(deps, tmp_path, kw([], ["rocket launch"]))
    result, _ = await lightrag.search("q", "lr", deps, llm, variant="lightrag_local", root=tmp_path)
    assert result.error == FALLBACK


async def test_failed_keyword_call_falls_back_with_flag(deps, tmp_path):
    await _indexed(deps, tmp_path, kw(["Alice"], []))
    result, usage = await lightrag.search("Alice", "lr", deps, Fails(LLMError("x")), root=tmp_path)
    assert result.error == FALLBACK and result.rows and usage == Usage()


async def test_budget_exceeded_propagates(deps, tmp_path):
    await _indexed(deps, tmp_path, kw(["Alice"], []))
    with pytest.raises(BudgetExceeded):
        await lightrag.search("Alice", "lr", deps, Fails(BudgetExceeded("full")), root=tmp_path)


async def test_context_has_entities_relations_then_chunks(deps, tmp_path):
    llm = await _indexed(deps, tmp_path, kw(["Alice"], ["founding"]))
    got = await lightrag.retrieve("Alice", "lr", deps, llm, root=tmp_path)
    ctx = got.context
    assert [r.doc_id for r in ctx][:2] == ["graph:entities", "graph:relations"]
    assert "Alice (concept): about Alice" in ctx[0].text
    assert "Alice - Bob: co-founders" in ctx[1].text
    assert [r.id for r in ctx[2:]] == [r.id for r in got.result.rows]


async def test_unknown_variant_lists_modes(deps, tmp_path):
    with pytest.raises(KeyError, match="lightrag_hybrid"):
        await lightrag.search("q", "lr", deps, FakeLLM(lambda m: ""), variant="x", root=tmp_path)


def test_estimate_query_is_positive():
    assert lightrag.estimate_query("q") > 200


def test_lightrag_registered():
    assert "lightrag" in METHOD_NAMES
    assert lightrag.VARIANTS == {} and lightrag.DEFAULT is None
