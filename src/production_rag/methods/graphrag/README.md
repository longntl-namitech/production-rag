<div align="center">

# GraphRAG

**Local search over entities, global search over rated community reports.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/graphrag.svg" alt="The entity graph is split into Louvain communities with one LLM report each; local search fans out from matched entities to relations, reports and chunks; global search has an LLM rate reports from the top level down, then map-reduces the kept reports into answer points." width="100%"></p>

| | |
|---|---|
| **Stage** | Graph |
| **Extra** | `graph`, `local-models` |
| **LLM** | at index time (extraction and reports); `graphrag_local` none per query, `graphrag_global` up to 100 rating and 20 map calls per query |
| **Eval variants** | retrieval and answer eval `graphrag_local`, `graphrag_global`; global eval `graphrag_global` |
| **Compare with** | [`drift`](../drift/README.md): starts like global search, then runs local searches for follow-up questions |
| **Headline** | Not measured yet |

## When to use
- Global: questions about the whole corpus ("what are the main themes?"), which no top-k search answers.
- Local: entity questions where the community report adds useful background.

## When not to
- Global on a tight budget: the worst case is 120 LLM calls per question.

## How it works
GraphRAG groups the entity graph into communities and has an LLM write a report on each. Local search uses the reports as background for entity questions; global search answers questions about the whole corpus from the reports alone.

### Communities and reports
- Index E as in [`lightrag`](../lightrag/README.md). Louvain (seed 13) gives the top level; a community over 50 entities is split again, down to 3 levels; groups under 3 entities get no report.
- Louvain (networkx) replaces the paper's Leiden: the Leiden packages are GPL-3.0 and this repo is MIT.
- One LLM report per community: a title, a summary of at most 3 sentences, at most 5 findings and a rating from 0 to 10. Reports are cached; any failure raises `GraphIncomplete`. They are embedded in `<collection>__communities`.

### Local search
- The top 10 entities by query embedding, their relations (top 20 by weight) and the reports of their deepest communities (top 3).
- Chunks are ranked by how many matched entities list them, then by entity rank. No LLM call before the answer.

### Global search
- Dynamic community selection: an LLM rates each top-level report 0 to 10 for the question, and only children of reports rated 5 or more are rated next, up to 100 calls.
- Map: the 20 most relevant kept reports each give scored answer points. Reduce: the top 20 points are the context.
- The chunks are those behind the kept communities, by relevance and then entity degree.

### Fallback
No entity hit (local) or no relevant community (global): plain dense search, flagged `graph fallback`. Kept communities but no usable point: the chunks are returned, flagged.

Source: Edge et al., [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130). Dynamic community selection: [Microsoft Research blog](https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/). Own prompts, reimplemented from the paper and the blog.

Code: [`local.py`](local.py), [`global_search.py`](global_search.py), [`pipeline.py`](pipeline.py), [`core/graph/communities.py`](../../core/graph/communities.py).

## Run

```bash
OPENAI_API_KEY=... uv run --extra graph --extra local-models python -m production_rag.methods.graphrag.example
```

## Results
Not run yet. The eval arms exist (retrieval: `core/eval/run_llm.py`, answer: `core/eval/answer.py`, global questions: `core/eval/global_eval.py`), but the paid runs were not done. Index cost was measured on 50 chunks of each dataset: [`results/graph_measure_*.json`](../../../../results/). Run any eval with `--estimate-only` first; the shared graph index alone is about 4M tokens on a 350-500 document sample.
