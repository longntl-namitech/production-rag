import asyncio
import os

from production_rag.core.cache import DiskCache
from production_rag.core.config import Settings
from production_rag.core.deps import build_deps, warm_up
from production_rag.core.example_data import EXAMPLE_CHUNKS, print_rows
from production_rag.core.llm import OpenAIChat, TokenBudget
from production_rag.methods.raptor.pipeline import index, retrieve

DOCS = {f"{c.doc_id}-{c.chunk_index}": (c.title, c.text) for c in EXAMPLE_CHUNKS}
QUERY = "what is the history of japanese tea"


async def main() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        print("set OPENAI_API_KEY to write the summaries")
        return
    deps = build_deps(Settings.from_env())
    await warm_up(deps)
    llm = OpenAIChat.from_env(budget=TokenBudget(20_000))
    usage = await index(deps, llm, DiskCache(), "example-raptor", DOCS)
    print(f"tree built, tokens: {usage.total} (a rerun uses .cache/llm)")
    got = await retrieve(QUERY, "example-raptor", deps, model=llm.model, k=3)
    print_rows("raptor", got.result.rows)
    print_rows("raptor context", got.context)


if __name__ == "__main__":
    asyncio.run(main())
