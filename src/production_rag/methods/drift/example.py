import asyncio
import os

from production_rag.core.cache import DiskCache
from production_rag.core.config import Settings
from production_rag.core.deps import build_deps, warm_up
from production_rag.core.example_data import EXAMPLE_CHUNKS, print_rows
from production_rag.core.llm import OpenAIChat, TokenBudget
from production_rag.methods.drift.pipeline import retrieve
from production_rag.methods.graphrag.pipeline import index

DOCS = {f"{c.doc_id}-{c.chunk_index}": (c.title, c.text) for c in EXAMPLE_CHUNKS}
QUESTION = "where did japanese tea come from and where is it grown"


async def main() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        print("set OPENAI_API_KEY to extract the graph")
        return
    deps = build_deps(Settings.from_env())
    await warm_up(deps)
    llm = OpenAIChat.from_env(budget=TokenBudget(30_000))
    usage = await index(deps, llm, DiskCache(), "example-graph", DOCS)
    print(f"graph built, tokens: {usage.total} (a rerun uses .cache/llm and .cache/graph)")
    got = await retrieve(QUESTION, "example-graph", deps, llm, k=3)
    print_rows("drift", got.result.rows)
    print_rows("drift context", got.context)


if __name__ == "__main__":
    asyncio.run(main())
