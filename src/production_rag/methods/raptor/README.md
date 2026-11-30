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
A top-k search returns chunks, and a question about a theme spread over many chunks matches none of them well. RAPTOR adds new nodes that summarize groups of similar chunks, and summaries of those, so the search can hit a node at the right level of detail.

### Clustering
- Level 0 is the chunk vectors. Each level reduces them with PCA to 10 dimensions and fits Gaussian mixtures with 1 to 50 clusters, keeping the count with the lowest BIC.
- Assignment is soft: a node joins every cluster where its probability is at least 0.1, and a node under the threshold everywhere joins its best cluster.
- PCA replaces the paper's UMAP so no dependency is added.

### Summaries and levels
- Every cluster of 2 or more nodes gets one LLM summary (capped at 300 tokens, in the language of the passages); single-node clusters do not go up.
- The summaries are embedded and clustered again, up to 3 levels, stopping when a level has fewer than 3 nodes.
- Summaries are cached under `.cache/llm`. Any failed summary raises `GraphIncomplete` and writes nothing; a rerun pays only for the missing ones. The tree is saved as `raptor.json`, written last.

### Collapsed-tree search
- Every node, chunks and summaries alike, is in one Qdrant collection `<collection>__raptor`, and the query searches it once.
- Hits keep their order. A summary hit is replaced by its chunks, in their own dense order, in the summary's slot; a chunk that appears twice keeps its first slot.
- The context for the answer eval is the hit summaries and chunks, which is what the paper gives the reader. No hit: plain dense search, flagged `graph fallback`.

Source: Sarthi et al., [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059), ICLR 2024. Own prompt, reimplemented from the paper.

Code: [`tree.py`](tree.py), [`pipeline.py`](pipeline.py).

## Run

```bash
OPENAI_API_KEY=... uv run --extra graph --extra local-models python -m production_rag.methods.raptor.example
```

## Results
Not run yet. The eval arms exist (retrieval: `core/eval/run_llm.py`, answer: `core/eval/answer.py`, global questions: `core/eval/global_eval.py`), but the paid runs were not done. Index cost was measured on 50 chunks of each dataset: [`results/graph_measure_*.json`](../../../../results/). Run any eval with `--estimate-only` first; the tree is about 0.6M tokens on a 350-500 document sample.
