import asyncio

from production_rag.core.config import Settings
from production_rag.core.deps import build_deps, warm_up
from production_rag.core.example_data import print_rows
from production_rag.methods.passage_graph.pipeline import index, search

DOCS = {
    "law": (
        "Luật mẫu",
        "Điều 1. Phạm vi\nLuật này áp dụng cho người lao động theo quy định tại Điều 3.\n\n"
        "Điều 2. Giải thích từ ngữ\nNgười lao động là người làm việc theo hợp đồng.\n\n"
        "Điều 3. Thời giờ làm việc\nThời giờ làm việc không quá 8 giờ trong một ngày.",
    ),
    "tea": ("History of tea", "Tea reached Japan from China around the ninth century."),
    "solar": ("Solar", "Solar panels turn sunlight into electricity using photovoltaic cells."),
}
QUERY = "luật áp dụng cho ai"


async def main() -> None:
    deps = build_deps(Settings.from_env())
    await warm_up(deps)
    edges = await index(deps, "example-passage-graph", DOCS)
    print(f"passage graph: {edges} edges")
    print_rows("passage_graph", (await search(QUERY, "example-passage-graph", deps, k=3)).rows)


if __name__ == "__main__":
    asyncio.run(main())
