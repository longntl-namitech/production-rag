"""One cached LLM extraction per chunk: entities and relations, as strict JSON.

Raw model text is cached in a `DiskCache` only when it parses, so a rerun pays only for the
chunks that failed. `BudgetExceeded` propagates and cancels the other calls.
"""

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from production_rag.core.cache import DiskCache
from production_rag.core.graph.base import EXTRACT_PROMPT_VERSION, prompt_tokens
from production_rag.core.indexing import Chunk
from production_rag.core.llm import BudgetExceeded, Usage
from production_rag.core.store import point_id

ENTITY_TYPES = ("person", "organization", "location", "event", "concept", "document", "other")
EXTRACT_MAX_TOKENS = 2000  # e1 at 1000 hit the cap on 30-92% of chunks (measured 2026-11-30)
MAX_ENTITIES = 15
MAX_RELATIONS = 15


@dataclass(frozen=True)
class Entity:
    name: str
    type: str
    description: str


@dataclass(frozen=True)
class Relation:
    source: str
    target: str
    description: str
    keywords: str
    strength: int


@dataclass(frozen=True)
class Extraction:
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)


@dataclass(frozen=True)
class ExtractionRun:
    results: dict[str, Extraction]
    failures: dict[str, str]  # chunk id -> llm_error | length | bad_json | bad_shape
    usage: Usage
    raw: dict[str, str] = field(default_factory=dict)  # model text per chunk id


def _obj(properties: dict) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


_STR = {"type": "string"}
SCHEMA = {
    "name": "extraction",
    "strict": True,
    "schema": _obj(
        {
            "entities": {
                "type": "array",
                "items": _obj(
                    {"name": _STR, "type": {"type": "string", "enum": list(ENTITY_TYPES)}}
                    | {"description": _STR}
                ),
            },
            "relations": {
                "type": "array",
                "items": _obj(
                    {
                        "source": _STR,
                        "target": _STR,
                        "description": _STR,
                        "keywords": _STR,
                        "strength": {"type": "integer"},
                    }
                ),
            },
        }
    ),
}

_SYSTEM = f"""Extract the entities and the relations between them from the passage.
- At most {MAX_ENTITIES} entities and {MAX_RELATIONS} relations: the most important ones.
- Skip generic phrases and bare clause or point numbers ("khoản 1", "điểm a") as entities.
- Copy every entity name exactly as it is written in the passage.
- Keep each description to one short sentence (at most 20 words).
- Write descriptions in the language of the passage.
- Use only these entity types: {", ".join(ENTITY_TYPES)}. Laws, decrees and articles are "document".
- Give each relation a "strength" from 1 (weak) to 10 (strong) and a few comma-separated "keywords".
- A relation's source and target must be entity names.
- Reply with JSON only, matching the schema."""


def extract_messages(text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": f"<passage>\n{text}\n</passage>"},
    ]


def _str(x: Any) -> bool:
    return isinstance(x, str)


def parse_extraction(data: Any) -> Extraction | None:
    """None when the shape is wrong. `strength` is clamped to 1..10."""
    if not isinstance(data, dict):
        return None
    ents, rels = data.get("entities"), data.get("relations")
    if not isinstance(ents, list) or not isinstance(rels, list):
        return None
    entities, relations = [], []
    for e in ents:
        if not isinstance(e, dict) or not all(
            _str(e.get(k)) for k in ("name", "type", "description")
        ):
            return None
        entities.append(Entity(e["name"], e["type"], e["description"]))
    for r in rels:
        if (
            not isinstance(r, dict)
            or not all(_str(r.get(k)) for k in ("source", "target", "description", "keywords"))
            or type(r.get("strength")) is not int
        ):
            return None
        strength = max(1, min(10, r["strength"]))
        relations.append(
            Relation(r["source"], r["target"], r["description"], r["keywords"], strength)
        )
    return Extraction(entities, relations)


def _parse_text(text: str) -> tuple[Extraction | None, str]:
    """The extraction, or None with the failure reason."""
    try:
        data = json.loads(text)
    except ValueError:
        return None, "bad_json"
    ex = parse_extraction(data)
    return (ex, "") if ex is not None else (None, "bad_shape")


def _key(model: str, text: str) -> str:
    return DiskCache.key(model, EXTRACT_PROMPT_VERSION + _SYSTEM, text)


async def extract_chunks(
    llm, cache: DiskCache, chunks: list[Chunk], *, concurrency: int = 8
) -> ExtractionRun:
    semaphore = asyncio.Semaphore(concurrency)
    results: dict[str, Extraction] = {}
    failures: dict[str, str] = {}
    raw: dict[str, str] = {}
    usage = Usage()

    async def one(chunk: Chunk) -> None:
        nonlocal usage
        cid = point_id(chunk.doc_id, chunk.chunk_index)
        key = _key(llm.model, chunk.text)
        cached = cache.get(key)
        if cached is not None:
            ex, _ = _parse_text(cached)
            if ex is not None:
                results[cid], raw[cid] = ex, cached
                return
        async with semaphore:
            try:
                out = await llm.complete(
                    extract_messages(chunk.text),
                    max_tokens=EXTRACT_MAX_TOKENS,
                    json_schema=SCHEMA,
                )
            except BudgetExceeded:
                raise
            except Exception:
                failures[cid] = "llm_error"
                return
        usage += out.usage
        raw[cid] = out.text
        if out.finish_reason == "length":
            failures[cid] = "length"
            return
        ex, reason = _parse_text(out.text)
        if ex is None:
            failures[cid] = reason
            return
        cache.put(key, out.text)
        results[cid] = ex

    tasks = [asyncio.ensure_future(one(c)) for c in chunks]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        raise
    return ExtractionRun(results, failures, usage, raw)


def estimate_extraction(chunks: list[Chunk], model: str, cache: DiskCache) -> tuple[int, int]:
    """LLM calls and an upper bound of tokens for the chunks not already cached."""
    todo = [c for c in chunks if cache.get(_key(model, c.text)) is None]
    return len(todo), sum(prompt_tokens(extract_messages(c.text), EXTRACT_MAX_TOKENS) for c in todo)
