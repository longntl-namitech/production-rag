"""Eval glue for the graph methods: one index hook, one retrieve hook and the costs per arm.

Used by `run_llm.py` (retrieval), `answer.py` and `global_eval.py`. Every arm searches the
`chunk_recursive_800` collection. Index hooks are idempotent (the `index_chunks` count rule and
the graph JSON files), so arms that share index E pay for it once; `estimate_index` counts each
distinct index-cost function once for the same reason.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from production_rag.core.cache import DiskCache
from production_rag.core.chunking import chunk_documents
from production_rag.core.deps import Deps
from production_rag.core.graph.base import CHUNK_CHARS, Retrieval, default_model
from production_rag.core.graph.communities import estimate_reports
from production_rag.core.graph.extract import estimate_extraction
from production_rag.core.indexing import Chunk
from production_rag.core.llm import Usage
from production_rag.methods.drift import pipeline as drift
from production_rag.methods.gain_graph import pipeline as gain_graph
from production_rag.methods.graphrag import pipeline as graphrag
from production_rag.methods.graphrag.global_search import MAX_MAP_REPORTS, MAX_RATING_CALLS
from production_rag.methods.hipporag import pipeline as hipporag
from production_rag.methods.lightrag import pipeline as lightrag
from production_rag.methods.passage_graph import pipeline as passage_graph
from production_rag.methods.pathrag import pipeline as pathrag
from production_rag.methods.raptor import pipeline as raptor
from production_rag.methods.raptor.tree import estimate_tree

Corpus = dict[str, tuple[str | None, str]]
# deps, llm, corpus, collection
IndexHook = Callable[[Deps, Any, Corpus, str], Awaitable[Usage]]
# question, collection, deps, llm, k
RetrieveHook = Callable[[str, str, Deps, Any, int], Awaitable[Retrieval]]
CostFn = Callable[[Corpus], tuple[int, int]]  # LLM calls, upper-bound tokens

DEADLINE_MS = 30000


@dataclass(frozen=True)
class GraphMethod:
    name: str
    index: IndexHook
    retrieve: RetrieveHook
    query_tokens: Callable[[str], int]  # upper bound per query, 0 without an LLM
    query_calls: int  # upper bound of LLM calls per query
    index_costs: tuple[CostFn, ...]
    builds_context: bool


def _chunks(corpus: Corpus) -> list[Chunk]:
    return chunk_documents(corpus, CHUNK_CHARS, strategy="recursive")


def cost_e(corpus: Corpus) -> tuple[int, int]:
    return estimate_extraction(_chunks(corpus), default_model(), DiskCache())


def cost_reports(corpus: Corpus) -> tuple[int, int]:
    return estimate_reports(len(_chunks(corpus)))


def cost_raptor(corpus: Corpus) -> tuple[int, int]:
    return estimate_tree(_chunks(corpus))


def estimate_index(methods: list[GraphMethod], corpus: Corpus) -> tuple[int, int]:
    """Each distinct index-cost function counted once."""
    calls = tokens = 0
    for cost in dict.fromkeys(c for m in methods for c in m.index_costs):
        c, t = cost(corpus)
        calls += c
        tokens += t
    return calls, tokens


def _model(llm: Any) -> str | None:
    return llm.model if llm is not None else None


async def _index_passage(deps: Deps, llm: Any, corpus: Corpus, collection: str) -> Usage:
    await passage_graph.index(deps, collection, corpus)
    return Usage()


async def _index_gain(deps: Deps, llm: Any, corpus: Corpus, collection: str) -> Usage:
    await gain_graph.index(deps, collection, corpus)
    return Usage()


def _index(module) -> IndexHook:
    async def index(deps: Deps, llm: Any, corpus: Corpus, collection: str) -> Usage:
        return await module.index(deps, llm, DiskCache(), collection, corpus)

    return index


_INDEX_RAPTOR = _index(raptor)
_INDEX_E = _index(lightrag)  # index E + entity and relation vectors: enough for pathrag too
_INDEX_HIPPO = _index(hipporag)
_INDEX_COMMUNITIES = _index(graphrag)


async def _passage(question: str, collection: str, deps: Deps, llm: Any, k: int) -> Retrieval:
    return await passage_graph.retrieve(question, collection, deps, k=k, deadline_ms=DEADLINE_MS)


def _gain(variant: str) -> RetrieveHook:
    async def retrieve(question: str, collection: str, deps: Deps, llm: Any, k: int) -> Retrieval:
        return await gain_graph.retrieve(
            question, collection, deps, llm, variant=variant, k=k, deadline_ms=DEADLINE_MS
        )

    return retrieve


async def _raptor(question: str, collection: str, deps: Deps, llm: Any, k: int) -> Retrieval:
    return await raptor.retrieve(
        question, collection, deps, model=_model(llm), k=k, deadline_ms=DEADLINE_MS
    )


def _lightrag(variant: str) -> RetrieveHook:
    async def retrieve(question: str, collection: str, deps: Deps, llm: Any, k: int) -> Retrieval:
        return await lightrag.retrieve(
            question, collection, deps, llm, variant=variant, k=k, deadline_ms=DEADLINE_MS
        )

    return retrieve


def _hipporag(variant: str) -> RetrieveHook:
    async def retrieve(question: str, collection: str, deps: Deps, llm: Any, k: int) -> Retrieval:
        return await hipporag.retrieve(
            question,
            collection,
            deps,
            llm,
            variant=variant,
            k=k,
            deadline_ms=DEADLINE_MS,
            model=_model(llm),
        )

    return retrieve


async def _pathrag(question: str, collection: str, deps: Deps, llm: Any, k: int) -> Retrieval:
    return await pathrag.retrieve(question, collection, deps, llm, k=k, deadline_ms=DEADLINE_MS)


def _graphrag(variant: str) -> RetrieveHook:
    async def retrieve(question: str, collection: str, deps: Deps, llm: Any, k: int) -> Retrieval:
        return await graphrag.retrieve(
            question,
            collection,
            deps,
            llm,
            variant=variant,
            k=k,
            deadline_ms=DEADLINE_MS,
            model=_model(llm),
        )

    return retrieve


async def _drift(question: str, collection: str, deps: Deps, llm: Any, k: int) -> Retrieval:
    return await drift.retrieve(question, collection, deps, llm, k=k, deadline_ms=DEADLINE_MS)


def _none(question: str) -> int:
    return 0


_E = (cost_e,)
_REPORTS = (cost_e, cost_reports)

GRAPH_METHODS: dict[str, GraphMethod] = {
    m.name: m
    for m in [
        GraphMethod("passage_graph", _index_passage, _passage, _none, 0, (), False),
        GraphMethod("gain_graph", _index_gain, _gain("gain_graph"), _none, 0, (), False),
        GraphMethod(
            "gain_graph_llm",
            _index_gain,
            _gain("gain_graph_llm"),
            gain_graph.estimate_query,
            1,
            (),
            False,
        ),
        GraphMethod("raptor", _INDEX_RAPTOR, _raptor, _none, 0, (cost_raptor,), True),
        *(
            GraphMethod(v, _INDEX_E, _lightrag(v), lightrag.estimate_query, 1, _E, True)
            for v in lightrag.MODES
        ),
        GraphMethod(
            "hipporag", _INDEX_HIPPO, _hipporag("hipporag"), hipporag.estimate_query, 1, _E, False
        ),
        GraphMethod(
            "hipporag_nofilter", _INDEX_HIPPO, _hipporag("hipporag_nofilter"), _none, 0, _E, False
        ),
        GraphMethod("pathrag", _INDEX_E, _pathrag, pathrag.estimate_query, 1, _E, True),
        GraphMethod(
            "graphrag_local",
            _INDEX_COMMUNITIES,
            _graphrag("graphrag_local"),
            _none,
            0,
            _REPORTS,
            True,
        ),
        GraphMethod(
            "graphrag_global",
            _INDEX_COMMUNITIES,
            _graphrag("graphrag_global"),
            graphrag.estimate_query_global,
            MAX_RATING_CALLS + MAX_MAP_REPORTS,
            _REPORTS,
            True,
        ),
        GraphMethod(
            "drift",
            _INDEX_COMMUNITIES,
            _drift,
            drift.estimate_query,
            1 + drift.FOLLOW_UPS,
            _REPORTS,
            True,
        ),
    ]
}
