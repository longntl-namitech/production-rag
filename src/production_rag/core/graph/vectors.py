"""Sibling Qdrant collections for entities and relations, and chunk lookups by id."""

from qdrant_client import models

from production_rag.core.deps import Deps
from production_rag.core.graph.base import FALLBACK, sibling
from production_rag.core.indexing import Chunk, index_chunks
from production_rag.core.models import Row, SpecResult
from production_rag.core.store import _row
from production_rag.methods.dense import pipeline as dense


async def embed_query(deps: Deps, text: str) -> list[float]:
    return (await deps.embedder.embed_queries([text]))[0]


async def index_items(deps: Deps, name: str, items: list[tuple[str, str]]) -> int:
    return await index_chunks(deps, name, [Chunk(key, 0, text) for key, text in items])


async def search_items(deps: Deps, name: str, vector: list[float], limit: int) -> list[Row]:
    return await deps.store.search(name, {"query": vector, "using": "dense"}, limit, None)


async def chunk_rows(
    deps: Deps, collection: str, vector: list[float], ids: list[str]
) -> dict[str, Row]:
    if not ids:
        return {}
    query = {
        "query": vector,
        "using": "dense",
        "query_filter": models.Filter(must=[models.HasIdCondition(has_id=ids)]),
    }
    rows = await deps.store.search(collection, query, len(ids), None)
    return {r.id: r for r in rows}


async def load_chunk_vectors(deps: Deps, collection: str) -> list[tuple[Row, list[float]]]:
    out: list[tuple[Row, list[float]]] = []
    offset = None
    while True:
        points, offset = await deps.store.client.scroll(
            collection, limit=1000, offset=offset, with_payload=True, with_vectors=["dense"]
        )
        out.extend((_row(p), p.vector["dense"]) for p in points)  # type: ignore[index]
        if offset is None:
            return out


async def dense_fallback(
    query: str, collection: str, deps: Deps, k: int, deadline_ms: int
) -> SpecResult:
    result = await dense.search(query, collection, deps, k=k, deadline_ms=deadline_ms)
    return result.model_copy(update={"error": FALLBACK})


async def ensure_entity_vectors(deps: Deps, collection: str, graph) -> str:
    name = sibling(collection, "entities")
    items = [(n, f"{d['name']}\n{d['description']}") for n, d in graph.nodes(data=True)]
    await index_items(deps, name, items)
    return name


async def ensure_relation_vectors(deps: Deps, collection: str, graph) -> str:
    name = sibling(collection, "relations")
    items = [
        (
            f"{min(u, v)}\x1f{max(u, v)}",
            f"{d['keywords']}\n{d['head']} - {d['tail']}\n{d['description']}",
        )
        for u, v, d in graph.edges(data=True)
    ]
    await index_items(deps, name, items)
    return name


def ranked(rows: dict[str, Row], order: list[str], scores: dict[str, float]) -> list[Row]:
    return [rows[i].model_copy(update={"score": scores[i]}) for i in order if i in rows]
