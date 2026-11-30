import json

import pytest
from fakes import FakeLLM

from production_rag.core.cache import DiskCache
from production_rag.core.graph.base import GraphIncomplete
from production_rag.core.graph.build import IndexE, ensure_index_e, load_index_e
from production_rag.core.graph.extract import (
    ENTITY_TYPES,
    SCHEMA,
    estimate_extraction,
    extract_chunks,
    extract_messages,
    parse_extraction,
)
from production_rag.core.indexing import Chunk
from production_rag.core.llm import BudgetExceeded, Completion, LLMError, Usage
from production_rag.core.store import point_id

pytest.importorskip("networkx")

GOOD = json.dumps(
    {
        "entities": [{"name": "Hanoi", "type": "location", "description": "capital"}],
        "relations": [
            {
                "source": "Hanoi",
                "target": "Vietnam",
                "description": "capital of",
                "keywords": "capital",
                "strength": 9,
            }
        ],
    }
)
CHUNKS = [Chunk("d1", i, f"passage {i}", "T") for i in range(3)]
DOCS = {"d1": ("T", "Hanoi is the capital of Vietnam.")}


class Boom:
    model = "boom"

    async def complete(self, messages, *, max_tokens, json_schema=None):
        raise LLMError("x")


class BudgetAfter:
    model = "fake"

    def __init__(self, ok: int):
        self.ok = ok
        self.calls = 0

    async def complete(self, messages, *, max_tokens, json_schema=None):
        self.calls += 1
        if self.calls > self.ok:
            raise BudgetExceeded("full")
        return Completion(GOOD, Usage(10, 5), "stop", "fake")


async def test_extract_chunks_parses_and_caches(tmp_path):
    llm, cache = FakeLLM(lambda m: GOOD), DiskCache(tmp_path)
    run = await extract_chunks(llm, cache, CHUNKS)
    assert set(run.results) == {point_id("d1", i) for i in range(3)}
    assert run.usage == Usage(30, 15)
    assert run.failures == {}
    assert llm.schemas[0] is SCHEMA
    again = await extract_chunks(llm, cache, CHUNKS)
    assert len(llm.calls) == 3
    assert again.usage == Usage()
    assert len(again.results) == 3


@pytest.mark.parametrize(
    ("llm", "reason"),
    [
        (Boom(), "llm_error"),
        (FakeLLM(lambda m: GOOD, finish_reason="length"), "length"),
        (FakeLLM(lambda m: "not json"), "bad_json"),
        (FakeLLM(lambda m: '{"entities": 1}'), "bad_shape"),
    ],
)
async def test_failures_are_classified_and_not_cached(tmp_path, llm, reason):
    run = await extract_chunks(llm, DiskCache(tmp_path), CHUNKS[:1])
    assert run.failures == {point_id("d1", 0): reason}
    assert run.results == {}
    assert list(tmp_path.rglob("*.json")) == []


def test_parse_extraction_rejects_bool_strength_and_clamps():
    rel = {"source": "a", "target": "b", "description": "", "keywords": "", "strength": True}
    assert parse_extraction({"entities": [], "relations": [rel]}) is None
    ok = parse_extraction({"entities": [], "relations": [{**rel, "strength": 42}]})
    assert ok.relations[0].strength == 10
    low = parse_extraction({"entities": [], "relations": [{**rel, "strength": -3}]})
    assert low.relations[0].strength == 1


def test_schema_is_strict_and_lists_types():
    assert extract_messages("x")[0]["role"] == "system"
    props = SCHEMA["schema"]["properties"]
    assert props["entities"]["items"]["properties"]["type"]["enum"] == list(ENTITY_TYPES)
    assert SCHEMA["schema"]["additionalProperties"] is False
    assert props["relations"]["items"]["required"] == list(
        props["relations"]["items"]["properties"]
    )


async def test_budget_exceeded_propagates_and_keeps_earlier_cache(tmp_path):
    cache = DiskCache(tmp_path)
    with pytest.raises(BudgetExceeded):
        await extract_chunks(BudgetAfter(1), cache, CHUNKS, concurrency=1)
    assert len(list(tmp_path.rglob("*.json"))) == 1


async def test_ensure_index_e_raises_and_writes_nothing_then_repairs(deps, tmp_path):
    cache, root = DiskCache(tmp_path / "llm"), tmp_path / "graph"
    with pytest.raises(GraphIncomplete, match="1 of 1"):
        await ensure_index_e(deps, Boom(), cache, "c2", DOCS, root=root)
    assert list(root.rglob("graph.json")) == []
    out = await ensure_index_e(deps, FakeLLM(lambda m: GOOD), cache, "c2", DOCS, root=root)
    assert isinstance(out, IndexE)
    assert "hanoi" in out.graph
    assert len(list(root.rglob("graph.json"))) == 1


async def test_ensure_index_e_reuses_graph_without_llm(deps, tmp_path):
    cache, root = DiskCache(tmp_path / "llm"), tmp_path / "graph"
    await ensure_index_e(deps, FakeLLM(lambda m: GOOD), cache, "c2", DOCS, root=root)
    llm = FakeLLM(lambda m: "not json")
    out = await ensure_index_e(deps, llm, cache, "c2", DOCS, root=root)
    assert llm.calls == []
    assert out.usage == Usage()
    assert "hanoi" in load_index_e("c2", "fake", root)


def test_load_index_e_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="run the index step first"):
        load_index_e("c2", "fake", tmp_path)


async def test_chunk_with_no_entities_is_not_a_failure(deps, tmp_path):
    llm = FakeLLM(lambda m: '{"entities": [], "relations": []}')
    out = await ensure_index_e(
        deps, llm, DiskCache(tmp_path / "llm"), "c2", DOCS, root=tmp_path / "graph"
    )
    assert out.graph.number_of_nodes() == 0


def test_estimate_extraction_skips_cached_chunks(tmp_path):
    cache = DiskCache(tmp_path)
    all_calls, all_tokens = estimate_extraction(CHUNKS[:2], "fake", cache)
    assert all_calls == 2
    run_llm = FakeLLM(lambda m: GOOD)
    import asyncio

    asyncio.run(extract_chunks(run_llm, cache, CHUNKS[:1]))
    calls, tokens = estimate_extraction(CHUNKS[:2], "fake", cache)
    assert calls == 1
    assert 0 < tokens < all_tokens
