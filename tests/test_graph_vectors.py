import networkx as nx

from production_rag.core.graph.base import FALLBACK
from production_rag.core.graph.vectors import (
    chunk_rows,
    dense_fallback,
    embed_query,
    ensure_entity_vectors,
    ensure_relation_vectors,
    index_items,
    load_chunk_vectors,
    ranked,
    search_items,
)
from production_rag.core.store import point_id

ITEMS = [("k1", "solar energy"), ("k2", "bread baking"), ("k3", "river fishing")]


async def test_index_items_reuses_complete_collection(deps):
    assert await index_items(deps, "items", ITEMS) == 3
    calls = deps.embedder.calls
    assert await index_items(deps, "items", ITEMS) == 3
    assert deps.embedder.calls == calls


async def test_search_items_returns_keys(deps):
    await index_items(deps, "items", ITEMS)
    rows = await search_items(deps, "items", await embed_query(deps, "bread baking"), 2)
    assert rows[0].doc_id == "k2"


async def test_chunk_rows_only_returns_asked_ids(deps):
    ids = [point_id("d1", 0), point_id("d3", 0)]
    rows = await chunk_rows(deps, "c", await embed_query(deps, "bread"), ids)
    assert set(rows) == set(ids)


async def test_chunk_rows_empty_ids(deps):
    assert await chunk_rows(deps, "c", [0.0] * 8, []) == {}


async def test_load_chunk_vectors_reads_all_points(deps):
    out = await load_chunk_vectors(deps, "c")
    assert len(out) == 8 and all(len(v) == 8 for _, v in out)


async def test_dense_fallback_is_flagged(deps):
    result = await dense_fallback("solar panels", "c", deps, 3, 4000)
    assert result.error == FALLBACK and result.rows


async def test_entity_and_relation_vectors(deps):
    g = nx.Graph()
    g.add_node("a", name="A", description="first")
    g.add_node("b", name="B", description="second")
    g.add_edge("b", "a", head="B", tail="A", keywords="link", description="d", weight=1)
    assert await ensure_entity_vectors(deps, "c", g) == "c__entities"
    assert await ensure_relation_vectors(deps, "c", g) == "c__relations"
    rows = await search_items(deps, "c__relations", await embed_query(deps, "link"), 1)
    assert rows[0].doc_id == "a\x1fb"


async def test_ranked_orders_and_skips_missing(deps):
    ids = [point_id("d1", 0), point_id("d3", 0)]
    rows = await chunk_rows(deps, "c", await embed_query(deps, "x"), ids)
    out = ranked(rows, [ids[1], "missing", ids[0]], {ids[0]: 0.1, ids[1]: 0.9})
    assert [r.id for r in out] == [ids[1], ids[0]] and out[0].score == 0.9
