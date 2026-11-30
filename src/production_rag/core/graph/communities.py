"""Louvain community levels over the entity graph, one cached LLM report per community."""

import asyncio
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from production_rag.core.cache import DiskCache
from production_rag.core.deps import Deps
from production_rag.core.graph.base import (
    GRAPH_ROOT,
    GraphIncomplete,
    cut_lines,
    graph_dir,
    read_json,
    require_extra,
    sibling,
    write_json_atomic,
)
from production_rag.core.graph.vectors import index_items
from production_rag.core.llm import BudgetExceeded, Usage

if TYPE_CHECKING:
    import networkx as nx

LOUVAIN_SEED = 13
MAX_COMMUNITY_SIZE = 50
MAX_LEVELS = 3
MIN_COMMUNITY_ENTITIES = 3
REPORT_MAX_TOKENS = 1200  # r1 at 600 hit the cap on TVPL (measured 2026-11-30)
MAX_FINDINGS = 5
REPORT_INPUT_CHARS = 9000  # about 3,000 tokens at 3 chars/token
REPORT_PROMPT_VERSION = "r2"  # r1: no length limits, length stops
# max over 5 datasets, 50 chunks each, rounded up (results/graph_measure_*.json, 2026-11-30)
REPORTS_PER_CHUNK = 1.5
REPORT_TOKENS = 1200


@dataclass(frozen=True)
class Community:
    id: str
    level: int  # 0 is the top
    parent: str | None
    entities: list[str]


@dataclass(frozen=True)
class Report:
    title: str
    summary: str
    findings: list[str]
    rating: float


def louvain_levels(
    graph: "nx.Graph",
    *,
    seed: int = LOUVAIN_SEED,
    max_size: int = MAX_COMMUNITY_SIZE,
    max_levels: int = MAX_LEVELS,
) -> list[Community]:
    """Louvain on the graph gives level 0; a community above `max_size` is split again."""
    require_extra()
    import networkx as nx

    out: list[Community] = []

    def split(nodes, level: int, parent: str | None) -> None:
        parts = nx.community.louvain_communities(graph.subgraph(nodes), weight="weight", seed=seed)
        if parent is not None and len(parts) < 2:
            return  # cannot split further: the parent stays a leaf
        for part in sorted(parts, key=lambda p: (-len(p), min(p))):  # deterministic ids
            if len(part) < MIN_COMMUNITY_ENTITIES:
                continue
            c = Community(f"{level}-{len(out)}", level, parent, sorted(part))
            out.append(c)
            if len(part) > max_size and level + 1 < max_levels:
                split(part, level + 1, c.id)

    split(list(graph.nodes), 0, None)
    return out


_STR = {"type": "string"}
REPORT_SCHEMA = {
    "name": "community_report",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "title": _STR,
            "summary": _STR,
            "findings": {"type": "array", "items": _STR},
            "rating": {"type": "integer"},
        },
        "required": ["title", "summary", "findings", "rating"],
        "additionalProperties": False,
    },
}

_SYSTEM = f"""You write a report about one community of related entities from a knowledge graph.
- "title": a short name for the community.
- "summary": at most 3 sentences on what the community is about and how its entities relate.
- "findings": at most {MAX_FINDINGS} short, self-contained statements of the most important
  facts, one sentence each.
- "rating": how important this community is, from 0 (trivial) to 10 (central).
- Use only the entities and relations given. Write in their language.
- Reply with JSON only, matching the schema."""


def report_messages(graph: "nx.Graph", community: Community) -> list[dict[str, str]]:
    """Entity lines (by degree, highest first), then relation lines, cut at the char budget."""
    nodes = sorted(community.entities, key=lambda n: (-graph.degree(n), n))
    lines = []
    for n in nodes:
        d = graph.nodes[n]
        lines.append(f"{d['name']} ({d['type']}): {d['description']}")
    edges = sorted(
        graph.subgraph(community.entities).edges(data=True),
        key=lambda e: (-e[2]["weight"], e[2]["head"], e[2]["tail"]),
    )
    for _, _, d in edges:
        lines.append(f"{d['head']} - {d['tail']}: {d['description']}")
    body = cut_lines(lines, REPORT_INPUT_CHARS)
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": "<community>\n" + "\n".join(body) + "\n</community>"},
    ]


def parse_report(text: str) -> Report | None:
    """None when the text is not a report. `rating` is clamped to 0..10."""
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    title, summary, findings, rating = (
        data.get(k) for k in ("title", "summary", "findings", "rating")
    )
    if (
        not isinstance(title, str)
        or not isinstance(summary, str)
        or not isinstance(findings, list)
        or not all(isinstance(f, str) for f in findings)
        or type(rating) is not int
    ):
        return None
    return Report(title, summary, findings, float(max(0, min(10, rating))))


def _key(model: str, messages: list[dict[str, str]]) -> str:
    return DiskCache.key(model, REPORT_PROMPT_VERSION + _SYSTEM, messages[-1]["content"])


def report_key(model: str, graph: "nx.Graph", community: Community) -> str:
    """The cache key of a community's report."""
    return _key(model, report_messages(graph, community))


async def build_reports(
    llm, cache: DiskCache, graph: "nx.Graph", communities: list[Community], *, concurrency: int = 8
) -> tuple[dict[str, Report], Usage]:
    """Cached like extraction; raises `GraphIncomplete` once every call has finished."""
    semaphore = asyncio.Semaphore(concurrency)
    reports: dict[str, Report] = {}
    failures: list[str] = []  # llm_error | length | bad_report, one per failed community
    usage = Usage()

    async def one(c: Community) -> None:
        nonlocal usage
        messages = report_messages(graph, c)
        key = _key(llm.model, messages)
        cached = cache.get(key)
        if cached is not None and (report := parse_report(cached)) is not None:
            reports[c.id] = report
            return
        async with semaphore:
            try:
                out = await llm.complete(
                    messages, max_tokens=REPORT_MAX_TOKENS, json_schema=REPORT_SCHEMA
                )
            except BudgetExceeded:
                raise
            except Exception:
                failures.append("llm_error")
                return
        usage += out.usage
        if out.finish_reason == "length":
            failures.append("length")
            return
        report = parse_report(out.text)
        if report is None:
            failures.append("bad_report")
            return
        cache.put(key, out.text)
        reports[c.id] = report

    tasks = [asyncio.ensure_future(one(c)) for c in communities]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        raise
    if failures:
        reasons = ", ".join(f"{r} {failures.count(r)}" for r in sorted(set(failures)))
        raise GraphIncomplete(
            f"{len(failures)} of {len(communities)} community reports failed ({reasons}); "
            "communities not written (rerun to retry only those; the rest is cached)",
            usage,
        )
    return reports, usage


@dataclass(frozen=True)
class CommunityIndex:
    communities: dict[str, Community]
    reports: dict[str, Report]
    usage: Usage = Usage()


def _report_text(r: Report) -> str:
    return f"{r.title}\n{r.summary}\n" + "\n".join(r.findings)


def _from_json(data: Any) -> CommunityIndex | None:
    if not data or data.get("prompt_version") != REPORT_PROMPT_VERSION:
        return None
    communities = {c["id"]: Community(**c) for c in data["communities"]}
    reports = {k: Report(**r) for k, r in data["reports"].items()}
    return CommunityIndex(communities, reports)


async def ensure_communities(
    deps: Deps,
    llm,
    cache: DiskCache,
    collection: str,
    graph: "nx.Graph",
    *,
    root: Path = GRAPH_ROOT,
) -> CommunityIndex:
    """Load `communities.json`, or build levels, reports and vectors and write it last."""
    path = graph_dir(collection, llm.model, root) / "communities.json"
    index = _from_json(read_json(path))
    built = index is None
    if index is None:
        communities = louvain_levels(graph)
        reports, usage = await build_reports(llm, cache, graph, communities)
        index = CommunityIndex({c.id: c for c in communities}, reports, usage)
    items = [(cid, _report_text(r)) for cid, r in index.reports.items()]
    await index_items(deps, sibling(collection, "communities"), items)
    if built:
        write_json_atomic(
            path,
            {
                "prompt_version": REPORT_PROMPT_VERSION,
                "communities": [asdict(c) for c in index.communities.values()],
                "reports": {k: asdict(r) for k, r in index.reports.items()},
            },
        )
    return index


def load_communities(collection: str, model: str, root: Path = GRAPH_ROOT) -> CommunityIndex:
    index = _from_json(read_json(graph_dir(collection, model, root) / "communities.json"))
    if index is None:
        raise FileNotFoundError(
            f"no communities for {collection!r} with model {model!r}; run the index step first"
        )
    return index


def children(index: CommunityIndex, parent: str | None) -> list[Community]:
    return [c for c in index.communities.values() if c.parent == parent]


def estimate_reports(chunk_count: int) -> tuple[int, int]:
    calls = math.ceil(chunk_count * REPORTS_PER_CHUNK)
    return calls, calls * REPORT_TOKENS
