<div align="center">

# LightRAG

**LLM keywords matched to graph entities and relations; chunks ranked by votes.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/lightrag.svg" alt="An LLM extracts entities and relations from every chunk; at query time an LLM gives low-level and high-level keywords, which match entities and relations; the chunks they point to are ranked by votes and the entities, relations and chunks become the context." width="100%"></p>

| | |
|---|---|
| **Stage** | Graph |
| **Extra** | `graph`, `local-models` |
| **LLM** | at index time (graph extraction) and one call per query (`OPENAI_API_KEY`) |
| **Eval variants** | retrieval and answer eval `lightrag_local`, `lightrag_global`, `lightrag_hybrid`; global eval `lightrag_global` |
| **Compare with** | [`hipporag`](../hipporag/README.md): same graph, but ranked by Personalized PageRank instead of votes |
| **Headline** | Not measured yet |

## When to use
- Questions that name entities (local) or ask about a relation or theme (global) across documents.

## When not to
- Corpora where the extraction is poor (check the prompt with `core/eval/graph_measure.py` first), or when one LLM call per query is too slow.

## How it works
- Index E, shared with `hipporag`, `pathrag`, `graphrag` and `drift` ([`core/graph/`](../../core/graph/)): one LLM call per chunk extracts entities and relations as strict JSON (at most 15 of each, short descriptions), cached under `.cache/llm`. Entities are merged by a normalized name (Unicode NFC, case-folded, outer punctuation stripped; diacritics kept). The graph is saved as JSON; entity and relation vectors go to `<collection>__entities` and `__relations`. Any failed chunk raises `GraphIncomplete` and writes nothing.
- [`keywords.py`](keywords.py): one LLM call returns `low_level` (names, terms) and `high_level` (themes) keywords, at most 10 each.
- [`pipeline.py`](pipeline.py): `local` matches the low-level keywords to the top 20 entities and adds their relations; `global` matches the high-level keywords to the top 20 relations and adds their two entities; `hybrid` does both. A chunk's score is the number of matched items that list it plus the best match score. The context is the entity list, the relation list (each cut at 4,000 characters) and the chunks.
- Unusable keywords, no keyword for the mode, or no chunk: plain dense search, flagged `graph fallback`.

Source: Guo et al., [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779). Own prompts, reimplemented from the paper.

## Run

```bash
OPENAI_API_KEY=... uv run --extra graph --extra local-models python -m production_rag.methods.lightrag.example
```

## Results
Not run yet. The eval arms exist (retrieval: `core/eval/run_llm.py`, answer: `core/eval/answer.py`, global questions: `core/eval/global_eval.py`), but the paid runs were not done. Index cost was measured on 50 chunks of each dataset: [`results/graph_measure_*.json`](../../../../results/). Run any eval with `--estimate-only` first; the shared graph index alone is about 4M tokens on a 350-500 document sample.
