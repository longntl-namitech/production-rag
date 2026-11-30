import itertools
import json
import math

import pytest
from fakes import FakeLLM

from production_rag.core.cache import DiskCache
from production_rag.core.graph.base import GraphIncomplete, sibling
from production_rag.core.graph.communities import (
    REPORT_INPUT_CHARS,
    REPORT_SCHEMA,
    REPORT_TOKENS,
    REPORTS_PER_CHUNK,
    Community,
    CommunityIndex,
    build_reports,
    children,
    ensure_communities,
    estimate_reports,
    load_communities,
    louvain_levels,
    report_messages,
)
from production_rag.core.llm import BudgetExceeded, LLMError, Usage

nx = pytest.importorskip("networkx")

REPORT = json.dumps({"title": "T", "summary": "S", "findings": ["f1", "f2"], "rating": 99})


def _node(g, n):
    g.add_node(n, name=n.upper(), type="concept", description=f"about {n}", chunk_ids=["x"])


def _clique(g, nodes, weight):
    for n in nodes:
        _node(g, n)
    for a, b in itertools.combinations(nodes, 2):
        g.add_edge(a, b, head=a, tail=b, description=f"{a} and {b}", weight=weight)


def _two_cliques(n=4):  # two n-cliques joined by one weak edge
    g = nx.Graph()
    _clique(g, [f"a{i}" for i in range(n)], 10)
    _clique(g, [f"b{i}" for i in range(n)], 10)
    g.add_edge("a0", "b0", head="a0", tail="b0", description="weak", weight=1)
    return g


def _clique_of_cliques():
    """8 groups of 8 in a chain; each group is two 4-cliques joined by every cross edge."""
    g, prev = nx.Graph(), None
    for s in range(8):
        a, b = [f"g{s}a{i}" for i in range(4)], [f"g{s}b{i}" for i in range(4)]
        _clique(g, a, 10)
        _clique(g, b, 10)
        for x, y in itertools.product(a, b):
            g.add_edge(x, y, head=x, tail=y, description="bridge", weight=5)
        if prev:
            g.add_edge(prev, a[0], head=prev, tail=a[0], description="chain", weight=1)
        prev = b[0]
    return g


class Boom:
    model = "boom"

    async def complete(self, messages, *, max_tokens, json_schema=None):
        raise LLMError("x")


class Budget:
    model = "fake"

    async def complete(self, messages, *, max_tokens, json_schema=None):
        raise BudgetExceeded("full")


def test_louvain_finds_two_top_communities():
    cs = louvain_levels(_two_cliques())
    assert [c.level for c in cs] == [0, 0]
    assert all(c.parent is None for c in cs)
    assert {frozenset(c.entities) for c in cs} == {
        frozenset(f"a{i}" for i in range(4)),
        frozenset(f"b{i}" for i in range(4)),
    }


def test_big_community_is_split_into_a_child_level():
    cs = louvain_levels(_clique_of_cliques(), max_size=6)
    assert {c.level for c in cs} == {0, 1}
    by_id = {c.id: c for c in cs}
    for child in (c for c in cs if c.level == 1):
        assert set(child.entities) <= set(by_id[child.parent].entities)


def test_levels_stop_at_max_levels():
    cs = louvain_levels(_clique_of_cliques(), max_size=6, max_levels=1)
    assert cs and {c.level for c in cs} == {0}
    assert max(c.level for c in louvain_levels(_clique_of_cliques(), max_size=2)) <= 2


def test_small_groups_and_edgeless_graph_give_no_community():
    assert louvain_levels(nx.empty_graph(5)) == []
    assert louvain_levels(nx.Graph()) == []


def test_louvain_is_deterministic():
    assert louvain_levels(_clique_of_cliques(), max_size=6) == louvain_levels(
        _clique_of_cliques(), max_size=6
    )


def test_children():
    cs = louvain_levels(_clique_of_cliques(), max_size=6)
    index = CommunityIndex({c.id: c for c in cs}, {})
    tops = children(index, None)
    assert tops and all(c.level == 0 for c in tops)
    assert {c.parent for c in children(index, tops[0].id)} == {tops[0].id}


async def test_build_reports_caches_and_clamps_rating(tmp_path):
    g = _two_cliques()
    cs = louvain_levels(g)
    llm, cache = FakeLLM(lambda m: REPORT), DiskCache(tmp_path)
    reports, usage = await build_reports(llm, cache, g, cs)
    assert set(reports) == {c.id for c in cs}
    assert reports[cs[0].id].rating == 10.0
    assert reports[cs[0].id].findings == ["f1", "f2"]
    assert usage == Usage(20, 10)
    assert llm.schemas[0] is REPORT_SCHEMA
    again, usage = await build_reports(llm, cache, g, cs)
    assert len(llm.calls) == 2
    assert usage == Usage()
    assert again == reports


@pytest.mark.parametrize(
    "llm",
    [
        Boom(),
        FakeLLM(lambda m: REPORT, finish_reason="length"),
        FakeLLM(lambda m: "not json"),
        FakeLLM(
            lambda m: json.dumps({"title": "T", "summary": "S", "findings": [], "rating": "9"})
        ),
    ],
)
async def test_failed_report_raises_graph_incomplete(tmp_path, llm):
    g = _two_cliques()
    with pytest.raises(GraphIncomplete, match=r"2 of 2 .*\((bad_report|length|llm_error) 2\)"):
        await build_reports(llm, DiskCache(tmp_path), g, louvain_levels(g))
    assert list(tmp_path.rglob("*.json")) == []


async def test_budget_exceeded_propagates(tmp_path):
    g = _two_cliques()
    with pytest.raises(BudgetExceeded):
        await build_reports(Budget(), DiskCache(tmp_path), g, louvain_levels(g))


def test_report_input_is_ordered_and_cut():
    g = nx.Graph()
    _clique(g, [f"n{i:03d}" for i in range(120)], 1)
    community = Community("0-0", 0, None, sorted(g.nodes))
    content = report_messages(g, community)[-1]["content"]
    assert len(content) <= REPORT_INPUT_CHARS + 200
    small = _two_cliques()
    small.add_edge("a1", "b1", head="a1", tail="b1", description="extra", weight=1)
    lines = report_messages(small, Community("0-0", 0, None, ["a0", "a1", "a2"]))[-1][
        "content"
    ].splitlines()
    assert lines[1].startswith("A0 (concept)") and lines[2].startswith("A1 (concept)")
    assert "a0 - a1: a0 and a1" in lines


async def test_ensure_communities_writes_json_last_and_reuses(deps, tmp_path):
    g, cache, root = _two_cliques(), DiskCache(tmp_path / "llm"), tmp_path / "graph"
    with pytest.raises(GraphIncomplete):
        await ensure_communities(deps, Boom(), cache, "c", g, root=root)
    assert list(root.rglob("communities.json")) == []

    llm = FakeLLM(lambda m: REPORT)
    index = await ensure_communities(deps, llm, cache, "c", g, root=root)
    assert len(index.communities) == len(index.reports) == 2
    assert index.usage == Usage(20, 10)
    assert await deps.store.count(sibling("c", "communities")) == 2

    again = await ensure_communities(deps, llm, cache, "c", g, root=root)
    assert len(llm.calls) == 2
    assert again.usage == Usage()
    assert again.communities == index.communities and again.reports == index.reports
    assert load_communities("c", "fake", root).reports == index.reports


def test_load_communities_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="run the index step first"):
        load_communities("c", "fake", tmp_path)


def test_estimate_reports():
    calls, tokens = estimate_reports(10)
    assert calls == math.ceil(10 * REPORTS_PER_CHUNK) and tokens == calls * REPORT_TOKENS
