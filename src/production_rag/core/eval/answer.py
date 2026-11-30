"""Answer eval: retrieve, generate an answer, then judge it with an LLM.

    docker compose up -d qdrant
    uv run --extra eval --extra local-models python -m production_rag.core.eval.answer \
        --dataset mini_wiki --sample 20 --estimate-only
    uv run --extra eval --extra local-models python -m production_rag.core.eval.answer \
        --dataset mini_wiki --sample 20 --max-tokens 400000

Every front end retrieves the top k chunks from the same 800-character chunk collection, the
shared generator answers from them, and two judges grade the answer: correctness against the
gold answer and faithfulness to the passages. An abstention (`NO_ANSWER`) scores incorrect and
faithful without a judge call. `OPENAI_API_KEY` is checked before any download or indexing.
`--estimate-only` indexes and retrieves, makes no LLM call and prints an upper bound of tokens.

Token budget: `--max-tokens` caps the run. The client checks the budget before a call and adds
the usage after it, so calls already in flight can pass the cap. Each question makes its calls
one after another, so at most `--concurrency` calls are in flight and the overshoot is at most
that many calls (each at most its prompt plus its max_tokens). A question cut by the budget is
dropped, the results are written with `"complete": false` and the exit code is 1. The meta
`tokens.total` is what the client counted (billed), including calls of dropped questions;
`rag` and `judge` sum the kept items and `dropped` is the difference.

Graph methods (`--methods lightrag_hybrid ...`): each builds its index (index E, communities, the
RAPTOR tree) on an `r800` collection of the same corpus and answers from the context it builds
(entity, relation, report or path text), which the faithfulness judge also sees. They run on
`vi_legal` and `2wiki` only, usually with `--sample-docs` (the sampled questions, all their gold
passages, other documents up to N). `--estimate-only` skips their index hooks (they need the
LLM), retrieves with `naive_rag` instead and adds their index and query costs.

Failures: an OpenAI 401 or 403 stops the run with a message naming `OPENAI_API_KEY` and writes
no results file. A run where every generation call failed is written as incomplete and exits 1.
Any other error in one question makes that item `failed` (exception class name only).
"""

import argparse
import asyncio
import dataclasses
import json
import math
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from production_rag.core.config import Settings
from production_rag.core.deps import Deps, build_deps, warm_up
from production_rag.core.eval.datasets import (
    ANSWER_DATASETS,
    DEFAULT_SAMPLE,
    AnswerDataset,
    load_answer_dataset,
    subsample,
)
from production_rag.core.eval.graph_arms import GRAPH_METHODS, estimate_index
from production_rag.core.eval.judge import MAX_TOKENS as JUDGE_MAX_TOKENS
from production_rag.core.eval.judge import (
    SCORES,
    correctness_messages,
    faithfulness_messages,
    format_passages,
    judge_correctness,
    judge_faithfulness,
)
from production_rag.core.eval.metrics import percentile
from production_rag.core.eval.report import answer_table
from production_rag.core.eval.run import doc_ranking
from production_rag.core.generation import build_messages, generate
from production_rag.core.graph.base import CHUNK_CHARS as GRAPH_CHUNK_CHARS
from production_rag.core.graph.base import FALLBACK
from production_rag.core.llm import (
    AuthFailed,
    BudgetExceeded,
    MissingAPIKey,
    OpenAIChat,
    TokenBudget,
    Usage,
    is_auth_error,
)
from production_rag.core.models import ContextOption, Row, SpecResult
from production_rag.methods.context_expansion import pipeline as context_expansion
from production_rag.methods.contextual_compression import pipeline as contextual_compression
from production_rag.methods.contextual_compression.compress import MAX_TOKENS as COMPRESS_MAX_TOKENS
from production_rag.methods.contextual_compression.compress import compress_messages
from production_rag.methods.drift.pipeline import FOLLOW_UPS as DRIFT_FOLLOW_UPS
from production_rag.methods.hybrid_fusion import pipeline as hybrid_fusion
from production_rag.methods.multi_query import pipeline as multi_query
from production_rag.methods.multi_query.rewrite import MAX_TOKENS as REWRITE_MAX_TOKENS
from production_rag.methods.multi_query.rewrite import rewrite, rewrite_messages
from production_rag.methods.naive_rag import pipeline as naive_rag
from production_rag.methods.rerank import pipeline as rerank

RESULTS = Path("results")
ANSWER_METHODS = (
    "naive_rag",
    "hybrid_fusion",
    "rerank",
    "multi_query",
    "context_expansion",
    "contextual_compression",
)
GRAPH_ANSWER_METHODS = tuple(n for n, m in GRAPH_METHODS.items() if m.builds_context)
GRAPH_DATASETS = ("vi_legal", "2wiki")  # mini_wiki has no gold passages to sample a corpus by
CONTEXT_SECTION_CHARS = 4000  # the section cap of every graph method's context
CONTEXT_SECTIONS = {"drift": 1 + 2 * DRIFT_FOLLOW_UPS}  # others: 4 or fewer
DEADLINE_MS = 30000
GEN_MAX_TOKENS = 512
ANSWER_IN_JUDGE = 512  # upper bound for the answer text inside each judge prompt
RERANK_NOT_APPLIED = ("failed", "skipped_budget")  # rows came back in retrieval order
NO_RERANKER = (
    "the rerank front end needs a reranker: install the local-models extra "
    "or set RERANK_BASE_URL and RERANK_API_KEY"
)


@dataclass
class Retrieved:
    rows: list[Row]
    usage: Usage
    ms: int
    rewrite_ms: int | None = None
    status: str = "ok"
    rerank: str = "off"
    context: list[Row] = field(default_factory=list)  # empty: answer from `rows`
    fallback: bool = False  # a graph method fell back to dense search


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


async def _timed(search: Awaitable[SpecResult]) -> Retrieved:
    start = time.perf_counter()
    result = await search
    return Retrieved(result.rows, Usage(), _ms(start), status=result.status, rerank=result.rerank)


async def _naive_rag(question: str, collection: str, deps: Deps, llm: Any, k: int) -> Retrieved:
    return await _timed(naive_rag.search(question, collection, deps, k=k, deadline_ms=DEADLINE_MS))


async def _hybrid_fusion(question: str, collection: str, deps: Deps, llm: Any, k: int) -> Retrieved:
    return await _timed(
        hybrid_fusion.search(question, collection, deps, k=k, deadline_ms=DEADLINE_MS)
    )


async def _rerank(question: str, collection: str, deps: Deps, llm: Any, k: int) -> Retrieved:
    if deps.reranker is None:  # the pipeline would silently skip the rerank stage
        raise RuntimeError(NO_RERANKER)
    return await _timed(rerank.search(question, collection, deps, k=k, deadline_ms=DEADLINE_MS))


async def _multi_query(question: str, collection: str, deps: Deps, llm: Any, k: int) -> Retrieved:
    """With `llm=None` (the estimate) it searches with the question alone."""
    rewrites, usage, rewrite_ms = [], Usage(), None
    if llm is not None:
        start = time.perf_counter()
        rewrites, usage = await rewrite(llm, question)
        rewrite_ms = _ms(start)
    got = await _timed(
        multi_query.search(
            [question, *rewrites],
            collection,
            deps,
            base="hybrid_weighted_rrf",
            k=k,
            deadline_ms=DEADLINE_MS,
        )
    )
    return dataclasses.replace(got, usage=usage, rewrite_ms=rewrite_ms)


async def _context_expansion(
    question: str, collection: str, deps: Deps, llm: Any, k: int
) -> Retrieved:
    return await _timed(
        context_expansion.search(
            question,
            collection,
            deps,
            context=ContextOption(prev=1, next=1),
            k=k,
            deadline_ms=DEADLINE_MS,
        )
    )


async def _contextual_compression(
    question: str, collection: str, deps: Deps, llm: Any, k: int
) -> Retrieved:
    """With `llm=None` (the estimate) it returns the passages uncompressed."""
    if llm is None:
        return await _naive_rag(question, collection, deps, llm, k)
    start = time.perf_counter()
    result, usage = await contextual_compression.search(
        question, collection, deps, llm, k=k, deadline_ms=DEADLINE_MS
    )
    return Retrieved(result.rows, usage, _ms(start), status=result.status, rerank=result.rerank)


def _graph(name: str) -> Callable[[str, str, Deps, Any, int], Awaitable[Retrieved]]:
    """With `llm=None` (the estimate) it returns `naive_rag` rows: the index needs the LLM."""

    async def front_end(question: str, collection: str, deps: Deps, llm: Any, k: int) -> Retrieved:
        if llm is None:
            return await _naive_rag(question, collection, deps, llm, k)
        start = time.perf_counter()
        got = await GRAPH_METHODS[name].retrieve(question, collection, deps, llm, k)
        return Retrieved(
            got.result.rows,
            got.usage,
            _ms(start),
            status=got.result.status,
            context=got.context,
            fallback=got.result.error == FALLBACK,
        )

    return front_end


FRONT_ENDS: dict[str, Callable[[str, str, Deps, Any, int], Awaitable[Retrieved]]] = {
    "naive_rag": _naive_rag,
    "hybrid_fusion": _hybrid_fusion,
    "rerank": _rerank,
    "multi_query": _multi_query,
    "context_expansion": _context_expansion,
    "contextual_compression": _contextual_compression,
    **{name: _graph(name) for name in GRAPH_ANSWER_METHODS},
}


def collection_for(dataset: str) -> str:
    return f"answer-{dataset}-c{naive_rag.CHUNK_CHARS}"


def collection_names(dataset: str, sample_docs: int | None, questions: int) -> tuple[str, str]:
    """`naive_rag` and graph collections; a sampled corpus carries its size in the name."""
    if sample_docs is None and dataset != "2wiki":
        return collection_for(dataset), f"answer-{dataset}-r{GRAPH_CHUNK_CHARS}"
    base = f"answer-{dataset}-s{sample_docs or 'all'}q{questions}"
    return f"{base}-c{naive_rag.CHUNK_CHARS}", f"{base}-r{GRAPH_CHUNK_CHARS}"


def sample_answer_corpus(
    ds: AnswerDataset, docs: int, gold_docs: dict[str, set[str]], seed: int = 13
) -> AnswerDataset:
    """The questions already sampled, all their gold docs, random others up to `docs`."""
    gold = {d for q in ds.questions for d in gold_docs.get(q, ()) if d in ds.corpus}
    others = [d for d in ds.corpus if d not in gold]
    keep = gold | set(subsample(others, max(0, docs - len(gold)), seed))
    corpus = {d: ds.corpus[d] for d in ds.corpus if d in keep}
    return dataclasses.replace(ds, corpus=corpus)


def estimate_tokens(text: str) -> int:
    """Conservative for both languages: measured 4.7 chars/token English, 3.5 Vietnamese."""
    return math.ceil(len(text) / 3)


def _prompt_tokens(messages: list[dict[str, str]]) -> int:
    return sum(estimate_tokens(m["content"]) for m in messages)


def llm_calls(method: str) -> int:
    graph = GRAPH_METHODS[method].query_calls if method in GRAPH_METHODS else 0
    return 3 + (method in ("multi_query", "contextual_compression")) + graph


def estimate_item(question: str, gold: str, rows: list[Row], method: str) -> int:
    """Upper bound of tokens for one question and front end: every output at its cap."""
    total = _prompt_tokens(build_messages(question, rows)) + GEN_MAX_TOKENS
    total += _prompt_tokens(correctness_messages(question, gold, "")) + ANSWER_IN_JUDGE
    total += _prompt_tokens(faithfulness_messages(question, "", rows)) + ANSWER_IN_JUDGE
    total += 2 * JUDGE_MAX_TOKENS
    if method == "multi_query":
        total += _prompt_tokens(rewrite_messages(question)) + REWRITE_MAX_TOKENS
    if method == "contextual_compression":  # generation is estimated on the uncompressed rows
        total += _prompt_tokens(compress_messages(question, rows)) + COMPRESS_MAX_TOKENS
    if method in GRAPH_METHODS:  # the built context, in the generation and faithfulness prompts
        sections = CONTEXT_SECTIONS.get(method, 4)
        total += GRAPH_METHODS[method].query_tokens(question)
        total += 2 * math.ceil(sections * CONTEXT_SECTION_CHARS / 3)
    return total


def _tokens(rag: Usage, judge: Usage) -> dict[str, int]:
    return {
        "rag": rag.total,
        "judge": judge.total,
        "reasoning": rag.reasoning_tokens + judge.reasoning_tokens,
    }


def _new_item(method: str, qid: str) -> dict[str, Any]:
    return {
        "qid": qid,
        "front_end": method,
        "status": "ok",
        "error": None,
        "abstained": False,
        "answer": None,
        "correctness": None,
        "faithfulness": None,
        "correctness_error": None,
        "faithfulness_error": None,
        "retrieval_ms": None,
        "rewrite_ms": None,
        "gen_ms": None,
        "passage_tokens": None,
        "doc_ids": [],
        "rerank": None,
        "context": "chunks",
        "fallback": False,
        "tokens": _tokens(Usage(), Usage()),
    }


async def run_one(
    method: str,
    qid: str,
    question: str,
    gold: str,
    deps: Deps,
    collection: str,
    llm,
    k: int,
    graph_collection: str | None = None,
) -> dict[str, Any]:
    """One question through one front end. `BudgetExceeded` and `AuthFailed` propagate.

    Graph methods search `graph_collection`; generation and faithfulness use their context.
    """
    item = _new_item(method, qid)
    if method in GRAPH_METHODS:
        collection = graph_collection or collection
    try:
        got = await FRONT_ENDS[method](question, collection, deps, llm, k)
    except BudgetExceeded:
        raise
    except Exception as exc:
        return {**item, "status": "failed", "error": f"retrieval {type(exc).__name__}"}
    rag = got.usage
    item.update(
        retrieval_ms=got.ms,
        rewrite_ms=got.rewrite_ms,
        rerank=got.rerank,
        tokens=_tokens(rag, Usage()),
    )
    if got.status != "ok":
        return {**item, "status": "failed", "error": "retrieval failed"}
    if got.rerank in RERANK_NOT_APPLIED:  # unreranked rows must not count as reranked
        return {**item, "status": "failed", "error": f"rerank {got.rerank}"}
    passages = got.context or got.rows
    item.update(
        doc_ids=doc_ranking(got.rows),
        passage_tokens=estimate_tokens(format_passages(passages)),
        context="graph" if got.context else "chunks",
        fallback=got.fallback,
    )
    try:
        gen = await generate(llm, question, passages, max_tokens=GEN_MAX_TOKENS)
    except BudgetExceeded:
        raise
    except Exception as exc:
        if is_auth_error(exc):
            raise AuthFailed(str(exc)) from None
        return {**item, "status": "failed", "error": f"generation {type(exc).__name__}"}
    rag += gen.usage
    item.update(
        answer=gen.text,
        abstained=gen.abstained,
        gen_ms=gen.ms if got.rows else None,
        tokens=_tokens(rag, Usage()),
    )
    if gen.abstained:
        return {**item, "correctness": "incorrect", "faithfulness": "faithful"}
    correctness = await judge_correctness(llm, question, gold, gen.text)
    faithfulness = await judge_faithfulness(llm, question, gen.text, passages)
    item.update(
        correctness=correctness.label,
        faithfulness=faithfulness.label,
        correctness_error=correctness.error,
        faithfulness_error=faithfulness.error,
        tokens=_tokens(rag, correctness.usage + faithfulness.usage),
    )
    if correctness.error or faithfulness.error:
        item["status"] = "judge_failed"
    return item


async def run_items(
    *,
    deps: Deps,
    collection: str,
    methods: list[str],
    questions: dict[str, str],
    gold: dict[str, str],
    llm,
    k: int = 5,
    concurrency: int = 4,
    graph_collection: str | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Items in method then question order, and False when the token budget stopped the run.

    Raises `AuthFailed` (after in-flight questions finish) when OpenAI refused the key.
    """
    semaphore = asyncio.Semaphore(concurrency)
    stopped = False
    auth_error: AuthFailed | None = None

    async def one(method: str, qid: str) -> dict[str, Any] | None:
        nonlocal stopped, auth_error
        async with semaphore:  # latency is measured inside, so queueing is not counted
            if stopped or auth_error:
                return None
            try:
                return await run_one(
                    method,
                    qid,
                    questions[qid],
                    gold[qid],
                    deps,
                    collection,
                    llm,
                    k,
                    graph_collection,
                )
            except BudgetExceeded:
                stopped = True
                return None
            except AuthFailed as exc:
                auth_error = exc
                return None
            except Exception as exc:  # one broken question must not lose the others
                return {**_new_item(method, qid), "status": "failed", "error": type(exc).__name__}

    items: list[dict[str, Any]] = []
    for method in methods:
        start = time.perf_counter()
        done = await asyncio.gather(*(one(method, qid) for qid in questions))
        items.extend(item for item in done if item is not None)
        if auth_error:
            raise auth_error
        print(f"{method:18} done in {time.perf_counter() - start:.0f}s", flush=True)
        if stopped:
            break
    return items, not stopped


def all_generations_failed(items: list[dict[str, Any]]) -> bool:
    """True when generation was tried and never succeeded (an outage, not a bad question)."""
    tried = [
        i for i in items if i["gen_ms"] is not None or (i["error"] or "").startswith("generation")
    ]
    return bool(tried) and all(i["status"] == "failed" for i in tried)


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _int_mean(values: list[int]) -> int | None:
    return round(sum(values) / len(values)) if values else None


def _p50(values: list[int]) -> int | None:
    return round(percentile(values, 50)) if values else None


def summarize_answers(items: list[dict], methods: list[str]) -> dict[str, dict]:
    summary: dict[str, dict] = {}
    for method in methods:
        mine = [i for i in items if i["front_end"] == method]
        ok = [i for i in mine if i["status"] != "failed"]
        entry = {
            "questions": len(mine),
            "failed": len(mine) - len(ok),
            "judge_failed": sum(i["status"] == "judge_failed" for i in mine),
            "correctness": _mean(
                [SCORES[i["correctness"]] for i in ok if i["correctness"] is not None]
            ),
            "faithfulness": _mean(
                [i["faithfulness"] == "faithful" for i in ok if i["faithfulness"] is not None]
            ),
            "abstained": _mean([i["abstained"] for i in ok]),
            "retrieval_p50_ms": _p50(
                [i["retrieval_ms"] for i in mine if i["retrieval_ms"] is not None]
            ),
            "generation_p50_ms": _p50([i["gen_ms"] for i in mine if i["gen_ms"] is not None]),
            "rag_tokens": _int_mean([i["tokens"]["rag"] for i in mine]),
            "passage_tokens": _int_mean(
                [i["passage_tokens"] for i in ok if i["passage_tokens"] is not None]
            ),
            "judge_tokens": _int_mean([i["tokens"]["judge"] for i in mine]),
            "context": "graph" if method in GRAPH_METHODS else "chunks",
        }
        if method in GRAPH_METHODS:
            entry["fallbacks"] = sum(i.get("fallback", False) for i in mine)
        if method == "multi_query":
            entry["rewrite_p50_ms"] = _p50(
                [i["rewrite_ms"] for i in mine if i["rewrite_ms"] is not None]
            )
        summary[method] = entry
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=ANSWER_DATASETS, required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(ANSWER_METHODS),
        help=f"front ends (default: all of {', '.join(ANSWER_METHODS)}; "
        f"graph: {', '.join(GRAPH_ANSWER_METHODS)})",
    )
    parser.add_argument("--sample", type=int, help="questions (default: per dataset)")
    parser.add_argument(
        "--sample-docs", type=int, help="corpus: the questions' gold passages plus others up to N"
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, help="token cap for the run")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--name")
    args = parser.parse_args(argv)
    known = ANSWER_METHODS + GRAPH_ANSWER_METHODS
    unknown = [m for m in args.methods if m not in known]
    if unknown:
        parser.error(f"unknown method {unknown[0]!r}, known: {', '.join(known)}")
    args.methods = list(dict.fromkeys(args.methods))
    graph = any(m in GRAPH_METHODS for m in args.methods)
    if (graph or args.sample_docs is not None) and args.dataset not in GRAPH_DATASETS:
        parser.error(
            f"{args.dataset} has no gold passages for corpus sampling; graph methods and "
            f"--sample-docs run on {', '.join(GRAPH_DATASETS)}"
        )
    if args.max_tokens is None and not args.estimate_only:
        parser.error("--max-tokens is required for a run that calls the LLM")
    if args.sample is None:
        args.sample = DEFAULT_SAMPLE[args.dataset]
    return args


def preflight(args: argparse.Namespace) -> OpenAIChat | None:
    """The LLM client, or None for `--estimate-only`. Runs before any download or indexing."""
    if args.estimate_only:
        return None
    try:
        return OpenAIChat.from_env(budget=TokenBudget(args.max_tokens))
    except MissingAPIKey:
        raise SystemExit(
            "set OPENAI_API_KEY to run the answer eval, or pass --estimate-only"
        ) from None


async def estimate(
    deps: Deps,
    collection: str,
    methods: list[str],
    questions: dict[str, str],
    gold: dict[str, str],
    k: int,
) -> tuple[int, int]:
    """LLM calls and upper-bound tokens, from real retrieval and no LLM call.

    Graph methods retrieve with `naive_rag` here; their index costs are added by the caller.
    """
    calls = tokens = 0
    for method in methods:
        for qid, question in questions.items():
            got = await FRONT_ENDS[method](question, collection, deps, None, k)
            tokens += estimate_item(question, gold[qid], got.rows, method)
            calls += llm_calls(method)
    return calls, tokens


async def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    llm = preflight(args)
    deps = build_deps(Settings.from_env())
    if "rerank" in args.methods and deps.reranker is None:
        raise SystemExit(NO_RERANKER)

    ds = load_answer_dataset(args.dataset, args.sample)
    if args.sample_docs is not None:
        ds = sample_answer_corpus(ds, args.sample_docs, ds.gold_docs)
    collection, graph_collection = collection_names(
        args.dataset, args.sample_docs, len(ds.questions)
    )
    graphs = [GRAPH_METHODS[m] for m in args.methods if m in GRAPH_METHODS]
    started = time.perf_counter()
    chunks = await naive_rag.index(deps, collection, ds.corpus)
    print(f"{collection}: {chunks} chunks ({time.perf_counter() - started:.0f}s)")
    print(f"{len(ds.corpus)} documents, {len(ds.questions)} questions")
    await warm_up(deps)

    if args.estimate_only:
        calls, tokens = await estimate(
            deps, collection, args.methods, ds.questions, ds.gold, args.k
        )
        index_calls, index_tokens = estimate_index(graphs, ds.corpus)
        calls += index_calls
        tokens += index_tokens
        if "multi_query" in args.methods:
            print("multi_query: estimated from the question's own retrieval plus the rewrite call")
        print(
            f"estimate: questions={len(ds.questions)} methods={len(args.methods)} "
            f"llm_calls={calls} upper_bound_tokens={tokens}"
        )
        return 0

    index_tokens = 0
    try:
        for hook in dict.fromkeys(m.index for m in graphs):  # arms sharing a hook build once
            started = time.perf_counter()
            index_tokens += (await hook(deps, llm, ds.corpus, graph_collection)).total
            print(f"{graph_collection}: graph index ({time.perf_counter() - started:.0f}s)")
    except BudgetExceeded as exc:
        raise SystemExit(f"{exc} while building the graph index: no results written") from None
    try:
        items, complete = await run_items(
            deps=deps,
            collection=collection,
            methods=args.methods,
            questions=ds.questions,
            gold=ds.gold,
            llm=llm,
            k=args.k,
            concurrency=args.concurrency,
            graph_collection=graph_collection,
        )
    except AuthFailed as exc:  # the label is status and error code only, never the key
        raise SystemExit(f"OpenAI refused OPENAI_API_KEY ({exc}); no results written") from None
    budget_stop = not complete
    outage = all_generations_failed(items)
    complete = complete and not outage
    summary = summarize_answers(items, args.methods)
    rag = sum(i["tokens"]["rag"] for i in items)
    judge = sum(i["tokens"]["judge"] for i in items)
    budget = getattr(llm, "budget", None)
    billed = budget.used if budget is not None else rag + judge + index_tokens
    meta = {
        "kind": "answer",
        "dataset": args.dataset,
        "date": date.today().isoformat(),
        "questions": len(ds.questions),
        "documents": len(ds.corpus),
        "chunks": {collection: chunks},
        "collections": {"chunks": collection, **({"graph": graph_collection} if graphs else {})},
        "model": llm.model,
        "k": args.k,
        "complete": complete,
        "tokens": {
            "total": billed,
            "rag": rag,
            "judge": judge,
            "dropped": billed - rag - judge - index_tokens,
            "reasoning": sum(i["tokens"]["reasoning"] for i in items),
        },
    }
    if graphs:
        meta["tokens"]["index"] = index_tokens
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{args.name or 'answer_' + args.dataset}.json"
    out.write_text(json.dumps({"meta": meta, "summary": summary, "per_item": items}, indent=1))
    print(answer_table(summary))
    dropped = billed - rag - judge - index_tokens
    print(f"tokens: rag={rag} judge={judge} index={index_tokens} dropped={dropped} total={billed}")
    if budget_stop:
        print("stopped at the token budget: partial results, questions cut mid-way dropped")
    if outage:
        print("every generation call failed: run marked incomplete")
    print(f"saved {out}")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
