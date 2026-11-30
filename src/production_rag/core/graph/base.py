"""Shared helpers for the graph methods: keys, paths, JSON files, the retrieval result."""

import asyncio
import hashlib
import json
import math
import os
import uuid
from collections.abc import Awaitable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from production_rag.core.llm import DEFAULT_MODEL, Usage
from production_rag.core.models import Row, SpecResult

T = TypeVar("T")

GRAPH_ROOT = Path(".cache/graph")
EXTRACT_PROMPT_VERSION = "e2"  # e1: no length limits, too many length stops
CHUNK_CHARS = 800
FALLBACK = "graph fallback"


class GraphIncomplete(RuntimeError):
    def __init__(self, message: str, usage: Usage | None = None):
        super().__init__(message)
        self.usage = usage or Usage()  # tokens the failed build already spent


def require_extra() -> None:
    try:
        import networkx  # noqa: F401
        import sklearn  # noqa: F401
    except ImportError as e:
        raise ImportError("graph methods need the graph extra: uv run --extra graph ...") from e


@dataclass(frozen=True)
class Retrieval:
    """Empty `context` means "answer from `result.rows`"."""

    result: SpecResult
    usage: Usage = Usage()
    context: list[Row] = field(default_factory=list)


def default_model() -> str:
    return os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL


def graph_key(
    collection: str,
    model: str,
    prompt_version: str = EXTRACT_PROMPT_VERSION,
    chunk_chars: int = CHUNK_CHARS,
) -> str:
    raw = json.dumps([collection, chunk_chars, prompt_version, model])
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def graph_dir(collection: str, model: str, root: Path = GRAPH_ROOT) -> Path:
    return root / graph_key(collection, model)


def sibling(collection: str, suffix: str) -> str:
    return f"{collection}__{suffix}"


def context_row(label: str, text: str) -> Row:
    return Row(id=f"graph:{label}", doc_id=f"graph:{label}", text=text, score=0.0, title=label)


def cut_lines(lines: list[str], limit: int) -> list[str]:
    """The leading lines whose joined text (one newline each) fits in `limit` characters."""
    out, size = [], 0
    for line in lines:
        if size + len(line) + 1 > limit:
            break
        out.append(line)
        size += len(line) + 1
    return out


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def prompt_tokens(messages: list[dict[str, str]], max_tokens: int) -> int:
    """Upper bound: 3 characters per token (conservative for English and Vietnamese)."""
    return sum(math.ceil(len(m["content"]) / 3) for m in messages) + max_tokens


async def gather_all(aws: list[Awaitable[T]]) -> list[T]:
    """`asyncio.gather`, but the first exception (e.g. `BudgetExceeded`) cancels the rest."""
    tasks = [asyncio.ensure_future(a) for a in aws]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        raise
