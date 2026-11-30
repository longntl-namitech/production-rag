import json

import pytest
from fakes import FakeLLM, extraction_json, graph_reply

from production_rag.core.cache import DiskCache
from production_rag.core.graph.base import FALLBACK
from production_rag.core.graph.communities import (
    Community,
    CommunityIndex,
    Report,
    load_communities,
)
from production_rag.core.llm import BudgetExceeded, Usage
from production_rag.core.store import point_id
from production_rag.methods import METHOD_NAMES
from production_rag.methods.graphrag import global_search
from production_rag.methods.graphrag import local as local_search
from production_rag.methods.graphrag import pipeline as graphrag
from production_rag.methods.graphrag.global_search import map_reduce, select_communities

pytest.importorskip("networkx")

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
REPORT = json.dumps(
    {
        "title": "Team",
        "summary": "Alpha, Beta and Hal work together",
        "findings": ["f"],
        "rating": 7,
    }
)


def router(rating=8, points=None):
    points = points if points is not None else [{"description": "Beta hired Hal", "score": 90}]

    def reply(messages):
        system = messages[0]["content"]
        if system.startswith("You write a report"):
            return REPORT
        if system.startswith("Rate how relevant"):
            return json.dumps({"rating": rating})
        return json.dumps({"points": points})

    return graph_reply(PASSAGES, reply)


async def _indexed(deps, tmp_path, **kw):
    llm = FakeLLM(router(**kw))
    await graphrag.index(deps, llm, DiskCache(tmp_path / "llm"), "gr", DOCS, root=tmp_path)
    return llm


def _index(titles: dict[str, tuple[str | None, int]]) -> CommunityIndex:
    """Community id -> (parent, level); the report title is the id."""
    communities = {
        cid: Community(cid, level, parent, ["x"]) for cid, (parent, level) in titles.items()
    }
    reports = {cid: Report(cid, f"summary {cid}", [f"finding {cid}"], 5.0) for cid in titles}
    return CommunityIndex(communities, reports)


def _rate_by_title(ratings: dict[str, str]):
    def reply(messages):
        title = messages[-1]["content"].split("<report>\n")[1].splitlines()[0]
        return ratings[title]

    return FakeLLM(reply)


async def test_index_builds_one_community_with_a_report(deps, tmp_path):
    await _indexed(deps, tmp_path)
    index = load_communities("gr", "fake", tmp_path)
    assert [sorted(c.entities) for c in index.communities.values()] == [["alpha", "beta", "hal"]]


async def test_local_ranks_by_matched_entity_votes(deps, tmp_path, monkeypatch):
    llm = await _indexed(deps, tmp_path)
    monkeypatch.setattr(local_search, "LOCAL_ENTITIES", 2)
    result, usage = await graphrag.search("Beta Hal", "gr", deps, llm, k=3, root=tmp_path)
    assert usage == Usage()
    assert [r.id for r in result.rows][:2] == [point_id("c2", 0), point_id("c1", 0)]


async def test_local_context_sections(deps, tmp_path):
    llm = await _indexed(deps, tmp_path)
    got = await graphrag.retrieve("Beta", "gr", deps, llm, root=tmp_path)
    labels = [r.doc_id for r in got.context]
    assert labels[:3] == ["graph:entities", "graph:relations", "graph:reports"]
    assert "Team: Alpha, Beta and Hal work together" in got.context[2].text
    assert [r.id for r in got.context[3:]] == [r.id for r in got.result.rows]


async def test_local_needs_no_llm(deps, tmp_path):
    await _indexed(deps, tmp_path)
    got = await graphrag.retrieve("Beta", "gr", deps, None, model="fake", root=tmp_path)
    assert got.result.rows and got.usage == Usage()


async def test_selection_descends_only_into_relevant_parents():
    index = _index({"P1": (None, 0), "P2": (None, 0), "C1": ("P1", 1), "C2": ("P2", 1)})
    llm = _rate_by_title({"P1": '{"rating": 8}', "P2": '{"rating": 2}', "C1": '{"rating": 6}'})
    kept, usage = await select_communities(llm, "q", index)
    rated = {m[-1]["content"].split("<report>\n")[1].splitlines()[0] for m in llm.calls}
    assert rated == {"P1", "P2", "C1"}
    assert kept == {"P1": 8, "C1": 6}
    assert usage == Usage(30, 15)


async def test_selection_stops_at_rating_call_cap(monkeypatch):
    monkeypatch.setattr(global_search, "MAX_RATING_CALLS", 2)
    index = _index({"P1": (None, 0), "P2": (None, 0), "C1": ("P1", 1)})
    llm = FakeLLM(lambda m: '{"rating": 9}')
    kept, _ = await select_communities(llm, "q", index)
    assert len(llm.calls) == 2 and set(kept) == {"P1", "P2"}


@pytest.mark.parametrize("reply", ['{"rating": "high"}', '{"rating": true}', "nope"])
async def test_unusable_rating_counts_as_not_relevant(reply):
    kept, _ = await select_communities(FakeLLM(lambda m: reply), "q", _index({"P": (None, 0)}))
    assert kept == {}


async def test_map_reduce_keeps_top_points():
    index = _index({"A": (None, 0), "B": (None, 0), "C": (None, 0)})

    def reply(messages):
        title = messages[-1]["content"].split("<report>\n")[1].splitlines()[0]
        base = {"A": 0, "B": 1, "C": 2}[title]
        pts = [{"description": f"{title}{i}", "score": i * 3 + base} for i in range(10)]
        return json.dumps({"points": pts})

    points, usage = await map_reduce(FakeLLM(reply), "q", index, {"A": 9, "B": 8, "C": 7})
    assert len(points) == 20 and points[0] == "C9" and points[1] == "B9"
    assert usage == Usage(30, 15)


async def test_global_returns_community_chunks_and_points(deps, tmp_path):
    llm = await _indexed(deps, tmp_path)
    got = await graphrag.retrieve(
        "who works with Beta", "gr", deps, llm, variant="graphrag_global", root=tmp_path
    )
    assert got.result.error is None
    assert {r.id for r in got.result.rows} == {point_id("c1", 0), point_id("c2", 0)}
    assert [r.text for r in got.context] == ["Beta hired Hal"]


async def test_global_without_points_flags_but_keeps_chunks(deps, tmp_path):
    llm = await _indexed(deps, tmp_path, points=[])
    got = await graphrag.retrieve("q", "gr", deps, llm, variant="graphrag_global", root=tmp_path)
    assert got.result.error == FALLBACK and got.result.rows and got.context == []


async def test_global_with_nothing_relevant_falls_back(deps, tmp_path):
    llm = await _indexed(deps, tmp_path, rating=1)
    result, usage = await graphrag.search(
        "q", "gr", deps, llm, variant="graphrag_global", root=tmp_path
    )
    assert result.error == FALLBACK and result.rows and usage == Usage(10, 5)


async def test_global_budget_exceeded_propagates(deps, tmp_path):
    await _indexed(deps, tmp_path)

    class Budget:
        model = "fake"

        async def complete(self, messages, *, max_tokens, json_schema=None):
            raise BudgetExceeded("full")

    with pytest.raises(BudgetExceeded):
        await graphrag.search("q", "gr", deps, Budget(), variant="graphrag_global", root=tmp_path)


def test_estimate_query_global_is_large():
    assert graphrag.estimate_query_global("q") > 100 * 400


def test_graphrag_registered():
    assert "graphrag" in METHOD_NAMES
    assert graphrag.VARIANTS == {} and graphrag.DEFAULT is None
