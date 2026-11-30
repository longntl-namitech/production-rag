<div align="center">

# DRIFT search

**A primer over community reports, then local searches for its follow-up questions.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/drift.svg" alt="The top community reports go to an LLM, which gives an intermediate answer and follow-up questions; each follow-up runs a GraphRAG local search, one more LLM step per follow-up gives new follow-ups, which run local search again; all chunks are merged by best score." width="100%"></p>

| | |
|---|---|
| **Stage** | Graph |
| **Extra** | `graph`, `local-models` |
| **LLM** | at index time (the [`graphrag`](../graphrag/README.md) index) and up to 4 calls per query (`OPENAI_API_KEY`) |
| **Eval variants** | retrieval and answer eval `drift`; global eval `drift` |
| **Compare with** | [`graphrag`](../graphrag/README.md) global: that one rates many reports; this one reads the top 5 and then searches locally |
| **Headline** | Not measured yet |

## When to use
- Broad questions that still need specific facts, where global search alone stays too abstract.

## When not to
- Simple lookups: up to 4 LLM calls and 6 local searches per query.

## How it works
- Index: the [`graphrag`](../graphrag/README.md) index, reused.
- [`pipeline.py`](pipeline.py): primer: the top 5 community reports by query embedding go to one LLM call, which returns an intermediate answer and follow-up questions; the first 3 that differ from the question are kept. Round 1: a GraphRAG local search per follow-up. Round 2 (depth 2): one LLM step per follow-up, with its local context, returns that follow-up's answer and new follow-ups; up to 3 new ones run a local search with no further call.
- Chunks from every local search are merged by best score and cut to k. The context is the primer answer, then each follow-up with its answer and local context (cut at 4,000 characters).
- Unusable primer: plain dense search, flagged `graph fallback`. A failed step keeps that follow-up's local results and flags the query.
- Constants chosen here: 5 primer reports, 3 follow-ups, depth 2.

Source: Microsoft Research blog, [Introducing DRIFT Search](https://www.microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency). There is no paper. Own prompts, reimplemented from the blog.

## Run

```bash
OPENAI_API_KEY=... uv run --extra graph --extra local-models python -m production_rag.methods.drift.example
```

## Results
Not run yet. The eval arms exist (retrieval: `core/eval/run_llm.py`, answer: `core/eval/answer.py`, global questions: `core/eval/global_eval.py`), but the paid runs were not done. Index cost was measured on 50 chunks of each dataset: [`results/graph_measure_*.json`](../../../../results/). Run any eval with `--estimate-only` first; the shared graph index alone is about 4M tokens on a 350-500 document sample.
