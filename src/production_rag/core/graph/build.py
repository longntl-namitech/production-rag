"""Merge per-chunk extractions into one graph, and save/load it as JSON."""

import string
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from production_rag.core.graph.base import read_json, require_extra, write_json_atomic
from production_rag.core.graph.extract import Extraction

if TYPE_CHECKING:
    import networkx as nx

MAX_DESCRIPTION_CHARS = 1000
_STRIP = string.punctuation + "“”‘’«»…–—"


def entity_key(name: str) -> str:
    name = " ".join(unicodedata.normalize("NFC", name).casefold().split())
    return name.strip(_STRIP).strip()


def _join(parts: list[str], sep: str) -> str:
    return sep.join(dict.fromkeys(p for p in parts if p))


def build_graph(extractions: dict[str, Extraction]) -> "nx.Graph":
    require_extra()
    import networkx as nx

    names: dict[str, list[str]] = {}
    types: dict[str, list[str]] = {}
    descs: dict[str, list[str]] = {}
    node_chunks: dict[str, set[str]] = {}
    edges: dict[frozenset, dict] = {}

    def touch(key: str, name: str, chunk_id: str) -> None:
        names.setdefault(key, []).append(name)
        types.setdefault(key, [])
        descs.setdefault(key, [])
        node_chunks.setdefault(key, set()).add(chunk_id)

    for chunk_id, ex in extractions.items():
        for e in ex.entities:
            key = entity_key(e.name)
            if not key:
                continue
            touch(key, e.name.strip(), chunk_id)
            types[key].append(e.type)
            descs[key].append(e.description)
        for r in ex.relations:
            a, b = entity_key(r.source), entity_key(r.target)
            if not a or not b or a == b:
                continue
            touch(a, r.source.strip(), chunk_id)
            touch(b, r.target.strip(), chunk_id)
            edge = edges.setdefault(
                frozenset((a, b)),
                {
                    "head": r.source.strip(),
                    "tail": r.target.strip(),
                    "d": [],
                    "k": [],
                    "w": 0,
                    "c": set(),
                },
            )
            edge["d"].append(r.description)
            edge["k"].extend(k.strip() for k in r.keywords.split(","))
            edge["w"] += r.strength
            edge["c"].add(chunk_id)

    g = nx.Graph()
    for key, surface in names.items():
        g.add_node(
            key,
            name=Counter(surface).most_common(1)[0][0],
            type=Counter(types[key]).most_common(1)[0][0] if types[key] else "other",
            description=_join(descs[key], "\n")[:MAX_DESCRIPTION_CHARS],
            chunk_ids=sorted(node_chunks[key]),
        )
    for pair, e in edges.items():
        a, b = tuple(pair)
        g.add_edge(
            a,
            b,
            head=e["head"],
            tail=e["tail"],
            description=_join(e["d"], "\n"),
            keywords=_join(e["k"], ", "),
            weight=e["w"],
            chunk_ids=sorted(e["c"]),
        )
    return g


def save_graph(path: Path, graph: "nx.Graph", meta: dict) -> None:
    import networkx as nx

    write_json_atomic(path, {"meta": meta, "graph": nx.node_link_data(graph, edges="edges")})


def load_graph(path: Path) -> "nx.Graph | None":
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return None
    return _load(path, mtime)


@lru_cache(maxsize=8)
def _load(path: Path, mtime: int) -> "nx.Graph | None":
    import networkx as nx

    data = read_json(path)
    if not data:
        return None
    return nx.node_link_graph(data["graph"], edges="edges")
