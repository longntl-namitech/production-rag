<div align="center">

# RAPTOR

**Chunks are clustered and summarized into a tree; one search covers every level.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/raptor.svg" alt="Chunk embeddings are clustered with a Gaussian mixture, each cluster is summarized by an LLM, the summaries are clustered again up to 3 levels, and a query searches chunks and summaries together; a summary hit is expanded to its chunks." width="100%"></p>

| | |
|---|---|
| **Stage** | Graph |
| **Extra** | `graph`, `local-models` |
| **LLM** | at index time (`OPENAI_API_KEY`) |
| **Eval variants** | retrieval eval `raptor`; answer eval `raptor` (answers from the hit summaries and chunks); global eval |
| **Compare with** | [`contextual_headers`](../contextual_headers/README.md): that one adds a sentence to each chunk; this one adds new summary nodes over groups of chunks |
| **Headline** | Not measured yet |

## When to use
- Questions about a theme spread over many chunks, where no single chunk says it.

## When not to
- Single-fact questions: a leaf chunk answers them and the summaries only cost index tokens.

## How it works
- [`tree.py`](tree.py): level 0 is the chunk vectors. Each level reduces them with PCA to 10 dimensions, fits Gaussian mixtures for 1 to 50 clusters, keeps the count with the lowest BIC, and puts a node in every cluster where its probability is at least 0.1. Every cluster of 2 or more nodes gets one LLM summary (cached, capped at 300 tokens). The summaries are embedded and clustered again, up to 3 levels. PCA replaces the paper's UMAP so no dependency is added.
- Every node (chunks and summaries) goes into one Qdrant collection `<collection>__raptor`; the tree is saved as `raptor.json`, written last. Any failed summary raises `GraphIncomplete` and writes nothing; the successful ones stay cached.
- [`pipeline.py`](pipeline.py): `retrieve` searches all nodes at once (the paper's collapsed tree). Hits keep their order; a summary hit is replaced by its chunks, in their own dense order, in the summary's slot; duplicates keep the first slot. The context for the answer eval is the hit summaries and chunks.
- No hit: plain dense search, flagged `graph fallback`.

Source: Sarthi et al., [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059), ICLR 2024. Own prompt, reimplemented from the paper.

## Run

```bash
OPENAI_API_KEY=... uv run --extra graph --extra local-models python -m production_rag.methods.raptor.example
```

## Results
Not run yet. The eval arms exist (retrieval: `core/eval/run_llm.py`, answer: `core/eval/answer.py`, global questions: `core/eval/global_eval.py`), but the paid runs were not done. Index cost was measured on 50 chunks of each dataset: [`results/graph_measure_*.json`](../../../../results/). Run any eval with `--estimate-only` first; the tree is about 0.6M tokens on a 350-500 document sample.
