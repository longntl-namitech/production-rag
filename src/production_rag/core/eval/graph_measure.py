"""Measure the real index-time tokens on a few chunks, and check the extraction prompt.

    uv run --extra eval --extra local-models --extra graph \
        python -m production_rag.core.eval.graph_measure --dataset tvpl --estimate-only

The chunks are a seeded sample of the recursive-800 chunks of the corpus the eval uses. The
run extracts entities from them, builds the graph and writes the community reports, then
reports tokens per extracted chunk and per report (cached outputs are not counted) and replaces
the placeholders in `estimate_index`. The prompt check: at least 95% valid JSON, under 5% of
replies cut at the token cap, at least 90% of entity names copied verbatim from the chunk. For
`tvpl` a failed check exits 1.
"""

import argparse
import asyncio
import json
import random
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from production_rag.core.cache import DiskCache
from production_rag.core.chunking import chunk_documents
from production_rag.core.eval.answer import sample_answer_corpus
from production_rag.core.eval.datasets import (
    DEFAULT_SAMPLE,
    load_answer_dataset,
    load_dataset,
)
from production_rag.core.eval.run_llm import sample_dataset
from production_rag.core.graph.base import CHUNK_CHARS, GraphIncomplete, default_model
from production_rag.core.graph.build import build_graph
from production_rag.core.graph.communities import (
    build_reports,
    estimate_reports,
    louvain_levels,
    report_key,
)
from production_rag.core.graph.extract import ExtractionRun, estimate_extraction, extract_chunks
from production_rag.core.indexing import Chunk
from production_rag.core.llm import BudgetExceeded, MissingAPIKey, OpenAIChat, TokenBudget
from production_rag.core.store import point_id

RESULTS = Path("results")
MEASURE_CHUNKS = 50
MIN_VALID_JSON = 0.95
MAX_LENGTH_STOPS = 0.05
MIN_VERBATIM_NAMES = 0.90
SAMPLES_SHOWN = 5
SEED = 13
RETRIEVAL_DOCS = {"scifact": 350, "tvpl": 500}  # the retrieval eval's samples, 100 queries
ANSWER_DOCS = 500


@dataclass(frozen=True)
class PromptCheck:
    valid_json: float
    length_stops: float
    verbatim_names: float  # 0.0 when no entity was extracted at all
    passed: bool


def prompt_check(run: ExtractionRun, chunks: list[Chunk]) -> PromptCheck:
    total = len(chunks)
    reasons = list(run.failures.values())
    valid_json = 1 - reasons.count("bad_json") / total
    length_stops = reasons.count("length") / total
    texts = {point_id(c.doc_id, c.chunk_index): c.text for c in chunks}
    names = [(e.name, texts[cid]) for cid, ex in run.results.items() for e in ex.entities]
    verbatim = sum(name in text for name, text in names) / len(names) if names else 0.0
    passed = (
        valid_json >= MIN_VALID_JSON
        and length_stops < MAX_LENGTH_STOPS
        and verbatim >= MIN_VERBATIM_NAMES
    )
    return PromptCheck(round(valid_json, 4), round(length_stops, 4), round(verbatim, 4), passed)


def _per(total: int, count: int) -> int | None:
    return round(total / count) if count else None


async def measure(llm, cache: DiskCache, chunks: list[Chunk]) -> dict:
    """Extraction, graph, Louvain and reports on `chunks`; per-unit tokens of uncached calls."""
    to_extract, _ = estimate_extraction(chunks, llm.model, cache)
    run = await extract_chunks(llm, cache, chunks)
    graph = build_graph(run.results)
    communities = louvain_levels(graph)
    to_report = sum(cache.get(report_key(llm.model, graph, c)) is None for c in communities)
    report_tokens, report_error = None, None
    try:
        _, usage = await build_reports(llm, cache, graph, communities)
        report_tokens = _per(usage.total, to_report)
    except GraphIncomplete as exc:  # measured anyway: the failures are counted, not fatal
        report_error = str(exc)
    return {
        "chunks": len(chunks),
        "extract_calls": to_extract,
        "extract_tokens_per_chunk": _per(run.usage.total, to_extract),
        "extract_failures": dict(sorted(Counter(run.failures.values()).items())),
        "entities": graph.number_of_nodes(),
        "relations": graph.number_of_edges(),
        "reports": len(communities),
        "reports_per_chunk": round(len(communities) / len(chunks), 4) if chunks else 0.0,
        "tokens_per_report": report_tokens,
        "report_error": report_error,
        "check": asdict(prompt_check(run, chunks)),
        "samples": list(run.raw.values())[:SAMPLES_SHOWN],
    }


def corpus_for(dataset: str) -> dict[str, tuple[str | None, str]]:
    """The corpus the eval of `dataset` indexes."""
    if dataset in RETRIEVAL_DOCS:
        return sample_dataset(load_dataset(dataset), 100, RETRIEVAL_DOCS[dataset]).corpus
    if dataset == "2wiki":
        return load_dataset("2wiki", 100).corpus
    ds = load_answer_dataset(dataset, DEFAULT_SAMPLE[dataset])
    gold = ds.gold_docs if dataset == "vi_legal" else {}  # mini_wiki: a random sample
    return sample_answer_corpus(ds, ANSWER_DOCS, gold).corpus


def sample_chunks(corpus, n: int, seed: int = SEED) -> list[Chunk]:
    chunks = chunk_documents(corpus, CHUNK_CHARS, strategy="recursive")
    picked = random.Random(seed).sample(range(len(chunks)), min(n, len(chunks)))
    return [chunks[i] for i in sorted(picked)]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=["scifact", "tvpl", "2wiki", "mini_wiki", "vi_legal"], required=True
    )
    parser.add_argument("--chunks", type=int, default=MEASURE_CHUNKS)
    parser.add_argument("--max-tokens", type=int, help="token cap for the run")
    parser.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.max_tokens is None and not args.estimate_only:
        parser.error("--max-tokens is required for a run that calls the LLM")
    return args


async def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    llm = None
    if not args.estimate_only:
        try:
            llm = OpenAIChat.from_env(budget=TokenBudget(args.max_tokens))
        except MissingAPIKey:
            raise SystemExit("set OPENAI_API_KEY to measure, or pass --estimate-only") from None
    chunks = sample_chunks(corpus_for(args.dataset), args.chunks)
    cache = DiskCache()
    if args.estimate_only:
        calls, tokens = estimate_extraction(chunks, default_model(), cache)
        report_calls, report_tokens = estimate_reports(len(chunks))
        print(
            f"estimate: chunks={len(chunks)} llm_calls={calls + report_calls} "
            f"upper_bound_tokens={tokens + report_tokens} (reports use the placeholder rate)"
        )
        return 0
    try:
        got = await measure(llm, cache, chunks)
    except BudgetExceeded as exc:
        raise SystemExit(f"{exc}: no results written") from None
    got = {"dataset": args.dataset, "model": llm.model, **got}
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"graph_measure_{args.dataset}.json"
    out.write_text(json.dumps(got, ensure_ascii=False, indent=1))
    check = got["check"]
    print(
        f"tokens per chunk: {got['extract_tokens_per_chunk']}, reports per chunk: "
        f"{got['reports_per_chunk']}, tokens per report: {got['tokens_per_report']}"
    )
    print(
        f"prompt check {'PASS' if check['passed'] else 'FAIL'}: valid JSON "
        f"{check['valid_json']:.0%}, length stops {check['length_stops']:.0%}, verbatim names "
        f"{check['verbatim_names']:.0%}"
    )
    print(f"saved {out}")
    return 1 if args.dataset == "tvpl" and not check["passed"] else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
