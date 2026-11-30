"""One LLM call that splits a question into low-level (entity) and high-level (theme) keywords."""

from dataclasses import dataclass
from typing import Any

from production_rag.core.llm import Usage
from production_rag.core.query_llm import MAX_QUERY_CHARS, ask

KEYWORD_MAX_TOKENS = 200
MAX_KEYWORDS = 10


@dataclass(frozen=True)
class Keywords:
    low_level: list[str]
    high_level: list[str]


_LIST = {"type": "array", "items": {"type": "string"}}
SCHEMA = {
    "name": "keywords",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {"low_level": _LIST, "high_level": _LIST},
        "required": ["low_level", "high_level"],
        "additionalProperties": False,
    },
}

_SYSTEM = """List the keywords of the question for a search over a knowledge graph.
- "low_level": the specific names, entities, terms and details the question mentions.
- "high_level": the broader themes or concepts the question is about.
- Keep the language of the question. At most 10 of each.
- Reply with JSON only, matching the schema."""


def keyword_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": f"<question>\n{question[:MAX_QUERY_CHARS]}\n</question>"},
    ]


def _clean(items: Any) -> list[str] | None:
    if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
        return None
    return [i.strip() for i in items if i.strip()][:MAX_KEYWORDS]


def parse_keywords(data: Any) -> Keywords | None:
    if not isinstance(data, dict):
        return None
    low, high = _clean(data.get("low_level")), _clean(data.get("high_level"))
    if low is None or high is None or not (low or high):
        return None
    return Keywords(low, high)


async def extract_keywords(llm, question: str) -> tuple[Keywords | None, Usage]:
    return await ask(
        llm,
        keyword_messages(question),
        schema=SCHEMA,
        max_tokens=KEYWORD_MAX_TOKENS,
        parse=parse_keywords,
    )
